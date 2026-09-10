"""GPU-only frozen V0 inference, matching the Kaggle constrained decoder and OOD score."""
from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter

from intent_mlops.inference.batch import sha256_file

SYSTEM_PROMPT = (
    "You are an intent classification model. "
    "Given one user utterance, predict its canonical intent label. "
    "Return exactly one label. "
    "If the utterance is out of scope, return oos. "
    "Output only the label without explanation, JSON, prefix, "
    "punctuation, or additional text."
)


def messages(text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Classify the intent of the following utterance:\n{text.strip()}"}]


def verify_bundle(bundle: Path) -> dict:
    manifest = json.loads((bundle / "serving_manifest.json").read_text())
    for name, digest in manifest["artifact_sha256"].items():
        path = bundle / name
        if not path.resolve().is_relative_to(bundle.resolve()) or sha256_file(path) != digest:
            raise ValueError(f"Serving artifact hash mismatch: {name}")
    threshold = json.loads((bundle / "threshold.json").read_text())
    if (threshold["detector_name"] != "prototype_cosine_distance"
            or threshold["threshold"] != manifest["threshold"]):
        raise ValueError("Frozen detector mismatch")
    return manifest


class FrozenQwenRuntime:
    def __init__(self, bundle: Path):
        import torch
        from peft import PeftModel
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        started = perf_counter()
        self.manifest = verify_bundle(bundle)
        self.manifest_sha256 = sha256_file(bundle / "serving_manifest.json")
        if not torch.cuda.is_available():
            raise RuntimeError("Frozen Qwen serving requires a CUDA GPU")
        self.device = "cuda:0"
        self.tokenizer = AutoTokenizer.from_pretrained(bundle / "adapter")
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(
            self.manifest["base_model"], revision=self.manifest["base_model_revision"],
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16),
            device_map={"": 0}, dtype=torch.float16, low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        self.model = PeftModel.from_pretrained(base, bundle / "adapter", is_trainable=False)
        self.model.eval()
        self.model.config.use_cache = True
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.labels = json.loads((bundle / "prototype_labels.json").read_text())["labels"]
        schema = json.loads((bundle / "label_schema.json").read_text())
        if set(self.labels) != {item["name"] for item in schema["intents"]}:
            raise ValueError("Prototype labels differ from adapter schema")
        self.prototypes = load_file(str(bundle / "prototype_detector.safetensors"))[
            "prototypes"].to(device=self.device, dtype=torch.float32)
        if self.prototypes.shape != (len(self.labels), self.model.config.hidden_size):
            raise ValueError("Prototype dimensions differ from model")
        dummy = messages("x")
        prompt = self.tokenizer.apply_chat_template(dummy, tokenize=True, add_generation_prompt=True)
        self.sequences = {}
        for label in [*self.labels, "oos"]:
            full = self.tokenizer.apply_chat_template(
                [*dummy, {"role": "assistant", "content": label}],
                tokenize=True, add_generation_prompt=False)
            if full[:len(prompt)] != prompt:
                raise ValueError("Cannot construct constrained label sequence")
            suffix = full[len(prompt):]
            eos = self.tokenizer.eos_token_id
            suffix = suffix[:suffix.index(eos) + 1] if eos in suffix else [*suffix, eos]
            self.sequences[label] = tuple(suffix)
        self.known_sequences = [self.sequences[label] for label in self.labels]
        self.all_sequences = list(self.sequences.values())
        self.first_request = True
        self.load_ms = (perf_counter() - started) * 1000

    def allowed_next(self, sequences: list[tuple], prefix: tuple) -> list[int]:
        return sorted({seq[len(prefix)] for seq in sequences
                       if len(seq) > len(prefix) and seq[:len(prefix)] == prefix}) or [
                           self.tokenizer.eos_token_id]

    def predict(self, text: str) -> dict:
        import torch
        import torch.nn.functional as F

        if not isinstance(text, str) or not text.strip() or len(text) > 4096:
            raise ValueError("text must contain 1–4096 characters")
        torch.cuda.synchronize()
        started = perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            messages(text), tokenize=False, add_generation_prompt=True)
        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                                 max_length=self.manifest["max_length"]).to(self.device)
        width = encoded.input_ids.shape[1]
        with torch.inference_mode():
            generated = self.model.generate(
                **encoded, max_new_tokens=max(map(len, self.known_sequences)), do_sample=False,
                prefix_allowed_tokens_fn=lambda _, ids: self.allowed_next(
                    self.known_sequences, tuple(ids[width:].tolist())),
                pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id,
            )
            # Same constrained P(oos) and last-prompt-token embedding as Kaggle evaluation.
            oos = self.sequences["oos"]
            forced = torch.tensor([oos[:-1]], device=self.device)
            attention = torch.cat([encoded.attention_mask, torch.ones_like(forced)], dim=1)
            outputs = self.model(
                input_ids=torch.cat([encoded.input_ids, forced], dim=1),
                attention_mask=attention, position_ids=(attention.cumsum(-1) - 1).clamp_min(0),
                output_hidden_states=True, use_cache=False, return_dict=True)
            logp = torch.zeros(1, device=self.device)
            for index, token in enumerate(oos):
                candidates = self.allowed_next(self.all_sequences, oos[:index])
                branch = outputs.logits[:, width - 1 + index, candidates]
                logp += torch.log_softmax(branch.float(), -1)[:, candidates.index(token)]
            probability = math.exp(max(-60.0, logp.item()))
            embedding = F.normalize(outputs.hidden_states[-1][:, width - 1, :].float(), dim=-1)
            score = float((1 - (embedding @ self.prototypes.T).max().clamp(-1, 1)).item())
        label = self.tokenizer.decode(generated[0, width:], skip_special_tokens=True).strip()
        if label not in self.labels:
            raise RuntimeError("Constrained decoder produced an unknown label")
        torch.cuda.synchronize()
        result = {
            "known_label": label, "explicit_oos_score": probability, "ood_score": score,
            "model_version": self.manifest["model_version"],
            "schema_version": self.manifest["schema_version"],
            "manifest_sha256": self.manifest_sha256, "threshold": self.manifest["threshold"],
            "server_latency_ms": (perf_counter() - started) * 1000,
            "cold_start": self.first_request, "model_load_ms": self.load_ms,
            "gpu": torch.cuda.get_device_name(), "prediction_source": "live_modal_gpu",
        }
        self.first_request = False
        return result

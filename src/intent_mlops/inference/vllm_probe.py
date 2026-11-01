"""Experimental M7 adapter; never selected by the production gateway.

Use one generate engine. Capture prompt hidden states with vLLM's extraction
connector and apply the frozen final RMSNorm before the existing cosine detector.
Token-level allowed IDs reproduce the existing greedy label trie. Raw logprobs
are renormalized over the exact oos trie branches, not the entire vocabulary.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

from intent_mlops.inference.batch import sha256_file
from intent_mlops.inference.qwen_runtime import FrozenQwenRuntime, messages, verify_bundle


class VllmProbeRuntime:
    allowed_next = FrozenQwenRuntime.allowed_next

    def __init__(self, bundle: Path):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoTokenizer
        from vllm import LLM
        from vllm.config.kv_transfer import KVTransferConfig
        from vllm.lora.request import LoRARequest

        started = perf_counter()
        self.manifest = verify_bundle(bundle)
        self.manifest_sha256 = sha256_file(bundle / "serving_manifest.json")
        self.tokenizer = AutoTokenizer.from_pretrained(bundle / "adapter", local_files_only=True)
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.labels = json.loads((bundle / "prototype_labels.json").read_text())["labels"]
        self.prototypes = load_file(str(bundle / "prototype_detector.safetensors"))[
            "prototypes"].float()
        self.sequences = {}
        prompt = self.tokenizer.apply_chat_template(messages("x"), tokenize=True,
                                                   add_generation_prompt=True, return_dict=False)
        for label in [*self.labels, "oos"]:
            full = self.tokenizer.apply_chat_template(
                [*messages("x"), {"role": "assistant", "content": label}],
                tokenize=True, add_generation_prompt=False, return_dict=False)
            if full[:len(prompt)] != prompt:
                raise ValueError("Tokenizer template cannot reproduce label sequences")
            suffix = full[len(prompt):]
            eos = self.tokenizer.eos_token_id
            self.sequences[label] = tuple(suffix[:suffix.index(eos) + 1] if eos in suffix
                                          else [*suffix, eos])
        self.known_sequences = [self.sequences[label] for label in self.labels]
        self.all_sequences = list(self.sequences.values())
        if max(map(len, self.known_sequences)) + len(self.sequences["oos"]) > 32:
            raise ValueError("Internal token passes exceed the locked sample limit")
        config = AutoConfig.from_pretrained(self.manifest["base_model"],
                                            revision=self.manifest["base_model_revision"])
        adapter = json.loads((bundle / "adapter/adapter_config.json").read_text())
        self.storage = tempfile.TemporaryDirectory(prefix="m7-hidden-")
        self.engine = LLM(
            model=self.manifest["base_model"], revision=self.manifest["base_model_revision"],
            tokenizer=str(bundle / "adapter"), dtype="float16", quantization="bitsandbytes",
            enable_lora=True, max_lora_rank=adapter["r"], max_loras=1,
            max_model_len=288, max_num_seqs=1, max_num_batched_tokens=288,
            gpu_memory_utilization=0.75, enforce_eager=True, enable_prefix_caching=False,
            enable_chunked_prefill=False, async_scheduling=False, seed=0,
            logprobs_mode="raw_logprobs", max_logprobs=-1,
            generation_config="vllm",
            worker_extension_cls="intent_mlops.inference.vllm_compat.M7WorkerExtension",
            speculative_config={"method": "extract_hidden_states", "num_speculative_tokens": 1,
                                "draft_model_config": {"hf_config": {
                                    "eagle_aux_hidden_state_layer_ids": [config.num_hidden_layers]}}},
            kv_transfer_config=KVTransferConfig(
                kv_connector="ExampleHiddenStatesConnector", kv_role="kv_producer",
                kv_connector_extra_config={"shared_storage_path": self.storage.name}),
        )
        self.lora = LoRARequest("frozen-champion", 1, str(bundle / "adapter"))
        norm = self.engine.collective_rpc("m7_final_norm")[0]
        self.norm_weight = torch.tensor(norm["weight"], dtype=torch.float16)
        self.norm_epsilon = norm["epsilon"]
        self.first_request = True
        self.load_ms = (perf_counter() - started) * 1000

    def _one(self, tokens, allowed, *, score_ids=None, embedding=False):
        from vllm import SamplingParams
        from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (
            load_hidden_states,
        )

        output = self.engine.generate(
            [{"prompt_token_ids": tokens}],
            SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=allowed,
                           # Sparse token logprobs break the extraction/speculative
                           # sampler in v0.32.0. Request full raw logprobs, then
                           # retain the exact frozen trie branches locally.
                           logprob_token_ids=None,
                           logprobs=None if score_ids is None else -1),
            lora_request=self.lora, use_tqdm=False,
        )[0]
        hidden_path = (output.kv_transfer_params or {}).get("hidden_states_path")
        hidden = None
        if hidden_path:
            path = Path(hidden_path)
            if not path.resolve().is_relative_to(Path(self.storage.name).resolve()):
                raise ValueError("Hidden output escaped experiment directory")
            if embedding:
                obj = load_hidden_states(str(path))
                ids = obj["token_ids"].reshape(-1).tolist()
                if ids[:len(tokens)] != tokens:
                    raise ValueError("Hidden states do not belong to exact prompt tokens")
                hidden = obj["hidden_states"][len(tokens) - 1].reshape(-1).cpu()
            path.unlink(missing_ok=True)
        if embedding and hidden is None:
            raise ValueError("Candidate did not return prompt hidden states")
        completion = output.outputs[0]
        if score_ids is not None:
            if not completion.logprobs:
                raise ValueError("Candidate returned no token logprobs")
            completion.logprobs = [{token: step[token] for token in score_ids}
                                   for step in completion.logprobs]
        return completion, hidden

    def predict(self, text: str) -> dict:
        import torch
        import torch.nn.functional as F

        torch.cuda.synchronize()
        started = perf_counter()
        prompt = self.tokenizer.apply_chat_template(messages(text), tokenize=False,
                                                   add_generation_prompt=True)
        tokens = self.tokenizer(prompt, truncation=True,
                                max_length=self.manifest["max_length"])["input_ids"]
        prefix = []
        hidden = None
        for _ in range(max(map(len, self.known_sequences))):
            allowed = self.allowed_next(self.known_sequences, tuple(prefix))
            output, state = self._one(tokens + prefix, allowed, embedding=not prefix)
            if not prefix:
                hidden = state
            token = output.token_ids[0]
            prefix.append(token)
            if token == self.tokenizer.eos_token_id:
                break
        label = self.tokenizer.decode(prefix, skip_special_tokens=True).strip()
        if label not in self.labels:
            raise ValueError("Candidate emitted an unknown label")
        logp = 0.0
        oos = self.sequences["oos"]
        for index, token in enumerate(oos):
            allowed = self.allowed_next(self.all_sequences, oos[:index])
            output, _ = self._one(tokens + list(oos[:index]), [token], score_ids=allowed)
            values = [output.logprobs[0][t].logprob for t in allowed]
            pivot = max(values)
            logp += values[allowed.index(token)] - pivot - math.log(
                sum(math.exp(v - pivot) for v in values))
        # HF Qwen RMSNorm computes variance in fp32, then casts back before
        # multiplying by the frozen weight. A plain L2 norm of pre-norm states
        # would silently change the prototype detector.
        normalized = hidden.float() * torch.rsqrt(
            hidden.float().pow(2).mean(-1, keepdim=True) + self.norm_epsilon)
        normalized = self.norm_weight * normalized.to(torch.float16)
        embedding = F.normalize(normalized.float().reshape(1, -1), dim=-1)
        if embedding.shape[1] != self.prototypes.shape[1]:
            raise ValueError("Candidate hidden dimensions differ from prototypes")
        score = float((1 - (embedding @ self.prototypes.T).max().clamp(-1, 1)).item())
        torch.cuda.synchronize()
        raw = {"known_label": label, "explicit_oos_score": math.exp(max(-60, logp)),
               "ood_score": score, "threshold": self.manifest["threshold"],
               "model_version": self.manifest["model_version"],
               "schema_version": self.manifest["schema_version"],
               "manifest_sha256": self.manifest_sha256, "prediction_source": "live_modal_gpu",
               "server_latency_ms": (perf_counter() - started) * 1000,
               "cold_start": self.first_request, "model_load_ms": self.load_ms,
               "gpu": torch.cuda.get_device_name(), "prompt_token_ids": tokens,
               "generated_token_ids": prefix, "runtime": "vllm-0.32.0-experimental"}
        self.first_request = False
        return raw

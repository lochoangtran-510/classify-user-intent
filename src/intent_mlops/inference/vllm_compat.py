"""Narrow, version-guarded M7 fix for the weightless extraction helper.

Installed only in the ephemeral experiment image, never the production runtime.
The target Qwen loader and quantization configuration remain untouched.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

PROPOSER_AST = "a6a87a77fa7618e637a5283a21af8261b10c16c1636cccd4c1f50a2cdfe2e839"
HELPER_AST = "91240309d51a1f97ecf8f0beebb46184a8509d2a7c0f2efa3178852bb6537285"
OLD_CALL = '''            self.model = get_model(
                vllm_config=self.vllm_config, model_config=draft_model_config
            )'''
NEW_CALL = '''            from intent_mlops.inference.vllm_compat import load_extraction_helper

            self.model = load_extraction_helper(
                vllm_config=self.vllm_config, model_config=draft_model_config
            )'''


def _ast_hash(source: str, class_name: str, method: str | None = None) -> str:
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.ClassDef) and n.name == class_name)
    if method:
        node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method)
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def patched_source(proposer: str, helper: str, version: str) -> str:
    if version != "0.32.0":
        raise ValueError("M7 extraction fix only reviewed for vLLM 0.32.0")
    original = proposer.replace(NEW_CALL, OLD_CALL) if proposer.count(NEW_CALL) == 1 else proposer
    if (_ast_hash(original, "ExtractHiddenStatesProposer", "load_model") != PROPOSER_AST
            or _ast_hash(helper, "ExtractHiddenStatesModel") != HELPER_AST
            or original.count(OLD_CALL) != 1):
        raise ValueError("Upstream extraction implementation changed; refuse unreviewed patch")
    return original.replace(OLD_CALL, NEW_CALL)


def apply_installed_patch() -> None:
    """Build-time only: modify the installed copy inside the disposable image."""
    from importlib.metadata import distribution

    dist = distribution("vllm")
    proposer = Path(dist.locate_file("vllm/v1/spec_decode/extract_hidden_states.py"))
    helper = Path(dist.locate_file("vllm/model_executor/models/extract_hidden_states.py"))
    before = proposer.read_text()
    after = patched_source(before, helper.read_text(), dist.version)
    proposer.write_text(after)
    print("M7 extraction loader patch installed; SHA256=" + hashlib.sha256(after.encode()).hexdigest())


def load_extraction_helper(*, vllm_config, model_config):
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.model_executor.models.extract_hidden_states import ExtractHiddenStatesModel

    if (vllm_config.speculative_config is None
            or vllm_config.speculative_config.method != "extract_hidden_states"
            or model_config is not vllm_config.speculative_config.draft_model_config
            or model_config is vllm_config.model_config):
        raise ValueError("Weightless loader must only load the extraction helper")

    class WeightlessExtractionLoader(BaseModelLoader):
        def download_model(self, model_config):
            raise RuntimeError("The extraction helper must never download weights")

        def load_weights(self, model, model_config):
            # Check exact type and all parameters, including frozen ones. Never
            # turn a real model's failed weight load into silent random inference.
            if type(model) is not ExtractHiddenStatesModel or any(
                True for _ in model.parameters()
            ):
                raise ValueError("Refuse to bypass weights for a parameterized model")
            if model.load_weights(()) != set():
                raise ValueError("Extraction helper unexpectedly loaded weights")

    # Retain upstream device/dtype, initialization, buffer defaults and post-load
    # processing. Only replace BNB's weight loader for the verified weightless helper.
    return WeightlessExtractionLoader(vllm_config.load_config).load_model(
        vllm_config=vllm_config, model_config=model_config)


class M7WorkerExtension:
    """Read-only named RPC; avoids sending executable callables via pickle."""

    def m7_final_norm(self):
        norm = self.get_model().model.norm
        return {"weight": norm.weight.detach().cpu().tolist(),
                "epsilon": float(norm.variance_epsilon)}

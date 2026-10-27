from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from intent_mlops.domain import PredictionResult


class ModelGateway(ABC):
    """Stable boundary between the MLOps system and an inference runtime."""

    @abstractmethod
    def predict(self, text: str) -> PredictionResult:
        raise NotImplementedError


JsonPost = Callable[[str, dict[str, Any], float], dict[str, Any]]


class UnavailableModelGateway(ModelGateway):
    """Preserve manual intake when a configured serving bundle cannot be initialized."""

    configuration_unavailable = True

    def predict(self, text: str):
        raise RemoteInferenceError("Inference configuration is unavailable")


class RemoteInferenceError(RuntimeError):
    """Raised when a remote OpenAI-compatible inference service cannot be used."""


class BatchReplayOnlyGateway(ModelGateway):
    """Dashboard-only view of imported GPU inference; never substitute mock predictions."""

    def predict(self, text: str) -> PredictionResult:
        raise RemoteInferenceError("Batch replay mode has no live inference endpoint")


class OpenAICompatibleModelGateway(ModelGateway):
    """Prompt-only intent classification through an OpenAI-compatible cloud endpoint."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        api_key: str,
        remote_model: str,
        label_registry_path: Path,
        known_stage: str,
        model_version: str,
        schema_version: str,
        timeout_seconds: float = 60.0,
        max_tokens: int = 80,
        temperature: float = 0.0,
        structured_output: bool = False,
        post_json: JsonPost | None = None,
    ):
        registry = self._load_registry(label_registry_path)
        try:
            allowed_intents = registry["known_intents_after_stage"][known_stage]
        except KeyError as exc:
            raise ValueError(f"known stage not found in label registry: {known_stage}") from exc
        if not allowed_intents:
            raise ValueError("the remote classifier needs at least one allowed intent")
        self.endpoint_url = self._chat_completions_url(endpoint_url)
        self.api_key = api_key
        self.remote_model = remote_model
        self.allowed_intents = tuple(sorted(str(intent) for intent in allowed_intents))
        self.intent_to_domain = {
            str(intent): str(domain)
            for intent, domain in registry.get("intent_to_domain", {}).items()
        }
        self.model_version = model_version
        self.schema_version = schema_version
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.structured_output = structured_output
        self.post_json = post_json or self._http_post_json

    def predict(self, text: str) -> PredictionResult:
        started = perf_counter()
        payload: dict[str, Any] = {
            "model": self.remote_model,
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": f"Utterance:\n{text}\n/no_think"},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.structured_output:
            payload["response_format"] = {"type": "json_object"}
        response = self.post_json(self.endpoint_url, payload, self.timeout_seconds)
        content = self._extract_content(response)
        intent, confidence = self._parse_classification(content)
        if intent == "oos":
            probabilities = {"oos": confidence, "known": round(1.0 - confidence, 6)}
            domain = "out_of_scope"
        else:
            probabilities = {intent: confidence, "oos": round(1.0 - confidence, 6)}
            domain = self.intent_to_domain.get(intent, "unknown")
        return PredictionResult(
            predicted_domain=domain,
            predicted_intent=intent,
            confidence=confidence,
            probabilities=probabilities,
            model_version=self.model_version,
            schema_version=self.schema_version,
            latency_ms=(perf_counter() - started) * 1000,
        )

    def _system_prompt(self) -> str:
        labels = ", ".join(self.allowed_intents)
        return (
            "You are a strict intent classifier. Classify the user utterance into exactly one allowed "
            "intent, or oos if it matches none. Do not explain. Return one JSON object only with keys "
            '"intent" and "confidence". Confidence must be a number from 0 to 1 for the selected '
            "intent. Allowed intents: "
            f"{labels}."
        )

    def _parse_classification(self, content: str) -> tuple[str, float]:
        try:
            payload = json.loads(self._json_object_from_content(content))
            intent = str(payload["intent"]).strip()
            confidence = float(payload["confidence"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return "oos", 1.0
        if intent not in self.allowed_intents and intent != "oos":
            return "oos", 1.0
        return intent, max(0.0, min(1.0, confidence))

    @staticmethod
    def _json_object_from_content(content: str) -> str:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end < start:
            raise json.JSONDecodeError("No JSON object found", content, 0)
        return content[start : end + 1]

    @staticmethod
    def _extract_content(response: dict[str, Any]) -> str:
        try:
            content = response["choices"][0]["message"]["content"]
        except (IndexError, KeyError, TypeError) as exc:
            raise RemoteInferenceError(
                "Remote response does not match chat-completions format"
            ) from exc
        if not isinstance(content, str):
            raise RemoteInferenceError("Remote response content is not text")
        return content

    def _http_post_json(self, url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RemoteInferenceError(
                f"Remote inference returned HTTP {exc.code}: {detail}"
            ) from exc
        except URLError as exc:
            raise RemoteInferenceError(
                f"Cannot reach remote inference endpoint: {exc.reason}"
            ) from exc

    @staticmethod
    def _chat_completions_url(endpoint_url: str) -> str:
        normalized = endpoint_url.rstrip("/")
        if normalized.endswith("/chat/completions"):
            return normalized
        if normalized.endswith("/v1"):
            return f"{normalized}/chat/completions"
        return f"{normalized}/v1/chat/completions"

    @staticmethod
    def _load_registry(path: Path) -> dict[str, Any]:
        with path.open(encoding="utf-8") as handle:
            registry = json.load(handle)
        if not isinstance(registry, dict):
            raise TypeError("label registry must be a JSON object")
        return registry


class MockModelGateway(ModelGateway):
    """Deterministic development model used until the QLoRA artifact is ready."""

    def __init__(self, model_version: str = "mock-v1", schema_version: str = "schema-v1"):
        self.model_version = model_version
        self.schema_version = schema_version

    def predict(self, text: str) -> PredictionResult:
        started = perf_counter()
        normalized = text.casefold()

        if any(token in normalized for token in ("crypto", "bitcoin", "usdt", "wallet")):
            intent = "transfer_money"
            probabilities = {
                "transfer_money": 0.42,
                "card_payment": 0.31,
                "cash_withdrawal": 0.27,
            }
        elif "cancel" in normalized and "transfer" in normalized:
            intent = "cancel_transfer"
            probabilities = {
                "cancel_transfer": 0.94,
                "transfer_money": 0.04,
                "card_payment": 0.02,
            }
        elif any(token in normalized for token in ("cash", "withdraw", "atm")):
            intent = "cash_withdrawal"
            probabilities = {
                "cash_withdrawal": 0.92,
                "card_payment": 0.05,
                "transfer_money": 0.03,
            }
        elif "card" in normalized:
            intent = "card_payment"
            probabilities = {
                "card_payment": 0.91,
                "cash_withdrawal": 0.05,
                "transfer_money": 0.04,
            }
        elif any(token in normalized for token in ("balance", "account")):
            intent = "check_balance"
            probabilities = {
                "check_balance": 0.90,
                "transfer_money": 0.06,
                "cash_withdrawal": 0.04,
            }
        else:
            intent = "general_help"
            probabilities = {
                "general_help": 0.56,
                "transfer_money": 0.24,
                "card_payment": 0.20,
            }

        return PredictionResult(
            predicted_domain="banking",
            predicted_intent=intent,
            confidence=max(probabilities.values()),
            probabilities=probabilities,
            model_version=self.model_version,
            schema_version=self.schema_version,
            latency_ms=(perf_counter() - started) * 1000,
        )

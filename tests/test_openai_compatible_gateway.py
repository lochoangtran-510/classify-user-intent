from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from intent_mlops.inference.gateway import OpenAICompatibleModelGateway
from intent_mlops.monitoring.model_output import ModelOutputOODDetector


def _registry(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "known_intents_after_stage": {"stage0": ["balance", "pin_change"]},
                "intent_to_domain": {"balance": "banking", "pin_change": "banking"},
            }
        ),
        encoding="utf-8",
    )


def test_prompt_only_gateway_uses_openai_chat_contract(tmp_path: Path) -> None:
    registry_path = tmp_path / "labels.json"
    _registry(registry_path)
    requests: list[tuple[str, dict[str, Any], float]] = []

    def fake_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        requests.append((url, payload, timeout))
        return {"choices": [{"message": {"content": '{"intent":"balance","confidence":0.82}'}}]}

    gateway = OpenAICompatibleModelGateway(
        endpoint_url="https://example.test/v1",
        api_key="test-key",
        remote_model="Qwen/Qwen3-4B",
        label_registry_path=registry_path,
        known_stage="stage0",
        model_version="qwen3-4b-prompt-stage0",
        schema_version="stage0-v1",
        post_json=fake_post,
    )

    prediction = gateway.predict("What is my account balance?")

    assert prediction.predicted_intent == "balance"
    assert prediction.predicted_domain == "banking"
    assert prediction.probabilities == {"balance": 0.82, "oos": 0.18}
    assert ModelOutputOODDetector().score("ignored", prediction) == 0.18
    url, payload, timeout = requests[0]
    assert url == "https://example.test/v1/chat/completions"
    assert timeout == 60.0
    assert payload["model"] == "Qwen/Qwen3-4B"
    assert "balance, pin_change" in payload["messages"][0]["content"]
    assert payload["messages"][1]["content"] == "Utterance:\nWhat is my account balance?\n/no_think"


def test_prompt_only_gateway_turns_invalid_label_into_oos(tmp_path: Path) -> None:
    registry_path = tmp_path / "labels.json"
    _registry(registry_path)

    gateway = OpenAICompatibleModelGateway(
        endpoint_url="https://example.test",
        api_key="test-key",
        remote_model="Qwen/Qwen3-4B",
        label_registry_path=registry_path,
        known_stage="stage0",
        model_version="qwen3-4b-prompt-stage0",
        schema_version="stage0-v1",
        post_json=lambda *_: {
            "choices": [{"message": {"content": '{"intent":"invented_label","confidence":0.91}'}}]
        },
    )

    prediction = gateway.predict("A request outside the Stage 0 scope")

    assert prediction.predicted_intent == "oos"
    assert prediction.predicted_domain == "out_of_scope"
    assert prediction.confidence == 1.0
    assert ModelOutputOODDetector().score("ignored", prediction) == 1.0

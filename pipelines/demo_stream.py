from __future__ import annotations

import json
from dataclasses import asdict

from intent_mlops.bootstrap import build_container

DEMO_REQUESTS = (
    "I want to check my account balance",
    "Please cancel my transfer",
    "Where can I withdraw cash?",
    "My card payment was declined",
    "Show my account balance",
    "I want to connect my crypto wallet",
    "Can I send USDT?",
    "Pay with bitcoin",
    "Please cancel my transfer",
    "How much cash can I withdraw?",
)


def main() -> None:
    container = build_container()
    events = [container.prediction_service.predict(text) for text in DEMO_REQUESTS]
    metrics, reasons = container.monitoring_service.process_latest_window()
    payload = {
        "events_created": len(events),
        "database_counts": container.repository.counts(),
        "monitoring": asdict(metrics),
        "trigger_reasons": reasons,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

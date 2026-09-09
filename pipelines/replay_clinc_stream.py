from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from intent_mlops.simulation import replay_stream

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Cannot reach {url}: {exc.reason}") from exc


def parse_args() -> argparse.Namespace:
    default_data = PROJECT_ROOT / "data/processed/clinc_cgid_90_20_20_20_v1"
    parser = argparse.ArgumentParser(description="Replay CLINC events through the serving API")
    parser.add_argument("--stream", type=Path, default=default_data / "stream.jsonl")
    parser.add_argument("--oracle", type=Path, default=default_data / "oracle.jsonl")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--stage", choices=("stage1", "stage2", "stage3", "all"), default="stage1")
    parser.add_argument(
        "--speed",
        type=float,
        default=0.0,
        help="0=instant; 1=realtime; 60=60x accelerated",
    )
    parser.add_argument("--monitor-every", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runtime/replay/clinc_cgid_v1",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = replay_stream(
        args.stream,
        args.oracle,
        args.output_dir,
        post_json,
        args.base_url,
        stage=None if args.stage == "all" else args.stage,
        speed=args.speed,
        monitor_every=args.monitor_every,
        limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

# CLINC150 staged stream: 90 → 110 → 130 → 150

## Protocol

The 150 CLINC intents are divided domain-by-domain using seed 42. Every one of the 10 domains
contributes 9 stage-0 intents and 2 intents to each later stage:

| Checkpoint | Newly introduced | Known after retraining |
| --- | ---: | ---: |
| Stage 0 | 90 | 90 |
| Stage 1 | 20 | 110 |
| Stage 2 | 20 | 130 |
| Stage 3 | 20 | 150 |

Stage 0 trains on 80 examples per known intent plus 25 original OOS-train examples. Training
sources and stream sources are disjoint. Official validation (3,100 including OOS) and official
test (5,500 including OOS) are untouched.

Each of stages 1–3 has 2,000 sequential events:

| Phase | Events | Known | Original OOS | Current-stage new |
| --- | ---: | ---: | ---: | ---: |
| Stable | 500 | 475 (95%) | 25 (5%) | 0 |
| Early emergence | 500 | 425 (85%) | 25 (5%) | 50 (10%) |
| Strong emergence | 1,000 | 675 (67.5%) | 50 (5%) | 275 (27.5%) |

Only five domain-diverse new intents appear in early emergence. All 20 appear in strong
emergence. These are scenario variables, not claimed as fixed values from a paper.

The public `stream.jsonl` contains scheduling metadata but no true label. The HTTP runner sends
only `{"text": "..."}` to `/predict`. `oracle.jsonl` is evaluator-only and releases each label 50
events after its prediction. If an API prediction was queued as OOD, the runner completes that
review only when the delayed label becomes available.

Known utterances may recur in a later stage, as production requests can recur. Within one stage,
every non-OOS source is unique. OOS traffic is sampled from 75 frozen OOS-train rows withheld from
stage-0 training; sampling with replacement is explicit in the manifest because each stage needs
100 OOS events. No official validation or test utterance is used.

## Generate and validate

```bash
.venv/bin/python -m pipelines.build_clinc_staged
.venv/bin/python -m pipelines.validate_clinc_staged
```

The outputs are under `data/processed/clinc_cgid_90_20_20_20_v1/`.

## HTTP replay

Start the API in terminal 1:

```bash
INTENT_MLOPS_CONFIG=configs/replay.yaml \
  .venv/bin/uvicorn apps.api.main:app --reload
```

Quick 120-event demonstration in terminal 2:

```bash
.venv/bin/python -m pipelines.replay_clinc_stream \
  --stage stage1 \
  --limit 120 \
  --speed 60
```

Replay all 2,000 stage-1 events immediately:

```bash
.venv/bin/python -m pipelines.replay_clinc_stream \
  --stage stage1 \
  --speed 0
```

Use `--speed 1` for simulated realtime based on the 1–3 second timestamp gaps, or another positive
number as an acceleration factor. Monitoring runs after every event by default over the latest
100 API predictions. Prediction, delayed-label, monitoring, and summary logs are written to
`runtime/replay/clinc_cgid_v1/`.

The current API still uses the deterministic mock model. The replay, logging, rolling windows, and
delayed-review mechanics are real, but OOD behavior is not a scientific CLINC result until the
stage-specific Qwen/QLoRA adapters and semantic OOD detector replace the mock components.

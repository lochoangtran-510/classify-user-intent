# CLINC150 open-world data protocol v1

This protocol converts only the official CLINC150 training split into a deterministic replay
scenario. The official validation set (3,100 rows including OOS) and test set (5,500 rows
including OOS) are never sampled by the builder.

## Intent split

Each of the 10 domains contributes exactly 12 initial, 2 emerging, and 1 future-unseen intent:

| Group | Intents | Model behavior |
| --- | ---: | --- |
| Initial | 120 | Known by model v1 and model v2 |
| Emerging | 20 | OOS for v1, learned by model v2 |
| Future unseen | 10 | Never used for retraining; OOS for model v2 |

The exact label registry and seed are fixed in
`data/scenarios/clinc_openworld_v1.json`.

## Sample split

| Source group | Initial train | Pre-retrain stream | Post-retrain stream |
| --- | ---: | ---: | ---: |
| 120 initial intents | 80/intent (9,600) | 10/intent (1,200) | 10/intent (1,200) |
| 20 emerging intents | 0 | 70/intent (1,400) | 30/intent (600) |
| 10 future-unseen intents | 0 | 0 | 100/intent (1,000) |
| Original OOS train | 80 | 10 | 10 |
| **Total** | **9,680** | **2,610** | **2,810** |

The original 100 OOS-train rows are split 80/10/10. This avoids reusing an OOS utterance across
initial, pre, and post datasets while leaving official validation/test untouched.

## Temporal replay

The pre-stream introduces emerging intents in three domain-diverse cohorts. Traffic progresses
through `stable`, `emerging`, `strong_emergence`, and `retrain_ready`. The post-stream first tests
old/new intent retention, then introduces all future-unseen intents through `future_emerging` and
`future_drift`.

The stream proportions are derived from the fixed non-overlapping source pools. In particular,
pre-stream contains 1,400 emerging versus 1,200 initial samples, so late phases intentionally show
a strong shift instead of fabricating or duplicating known-intent events to reach a cosmetic ratio.

Timestamps use the `+07:00` offset, increase by a seeded random gap of 1–10 seconds, and are exactly
reproducible with seed 42.

## Leakage boundary

`stream_pre.jsonl` and `stream_post.jsonl` contain only:

```json
{"event_id":"evt_pre_000001","phase":"stable","text":"...","timestamp":"..."}
```

The evaluator/review simulator gets a separate oracle file:

```json
{"domain":"banking","event_id":"evt_pre_000001","intent_group":"initial","source_sample_id":"clinc_train_00001","true_intent":"pin_change"}
```

This is a **simulated human review using withheld ground-truth labels**, not a real annotation
process.

## Build and validate

```bash
.venv/bin/python -m pipelines.build_clinc_openworld
.venv/bin/python -m pipelines.validate_clinc_openworld
```

The validator checks source hashes, exact group/sample counts, label isolation, source-sample
disjointness, event uniqueness, timestamp ordering, oracle alignment, phase order, and public-stream
label leakage. A successful run returns `DATA PROTOCOL READY`.

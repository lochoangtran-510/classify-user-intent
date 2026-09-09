# Generic continual promotion policy

## Phạm vi

Promotion engine so sánh hai label set bất kỳ, ví dụ `90 -> 92`, `92 -> 97` hoặc benchmark
`90 -> 110`. Nó không hard-code stage hay số lượng 20:

```text
old intents = label set champion
new intents = label set candidate - label set champion

G1 Data AND G2 Old AND G3 New AND G4 OOD AND G5 Serving => PROMOTE
```

- G1: schema, lineage, hash, duplicate/leakage, train-validation disjoint và minimum samples.
- G2: lower confidence bound của paired delta old Macro-F1.
- G3: lower confidence bound của candidate new Macro-F1.
- G4: paired OOD-F1 delta, FPR@95TPR delta và Wilson upper bound của known FPR.
- G5: invalid output, peak VRAM, p95 latency ratio, model load và API smoke test.

## Evidence contract

```text
promotion_evidence/
  manifest.json
  old_predictions.jsonl
  new_predictions.jsonl
  ood_predictions.jsonl
```

Old samples chạy cả champion và candidate:

```json
{"sample_id":"old-1","true_label":"balance","champion_label":"balance","candidate_label":"balance"}
```

New samples chỉ chấm candidate và phải tách khỏi train:

```json
{"sample_id":"new-1","true_label":"card_declined","candidate_label":"card_declined"}
```

OOD samples dùng cùng frozen set cho hai model:

```json
{"sample_id":"ood-1","is_ood":true,"champion_score":0.8,"candidate_score":0.9,"champion_is_ood":true,"candidate_is_ood":true}
```

Manifest tối thiểu:

```json
{
  "evidence_version": "2.0",
  "comparison_id": "qwen3-v0-90--candidate-92",
  "evaluation_mode": "development",
  "champion_version": "qwen3-v0-90",
  "candidate_version": "candidate-92",
  "expected_schema_version": "schema-92",
  "observed_schema_version": "schema-92",
  "schema_valid": true,
  "duplicate_count": 0,
  "leakage_count": 0,
  "old_intents": ["champion labels"],
  "new_intents": ["confirmed candidate additions"],
  "new_intent_train_counts": {"new_label": 10},
  "new_intent_evaluation_counts": {"new_label": 20},
  "train_evaluation_overlap_count": 0,
  "calibration": {
    "candidate_threshold": 0.12,
    "future_intent_samples": 0,
    "threshold_locked_before_evaluation": true
  },
  "serving": {
    "invalid_output_rate": 0.0,
    "peak_vram_gb": 4.0,
    "candidate_p95_latency_ms": 120.0,
    "champion_p95_latency_ms": 110.0,
    "model_load_success": true,
    "api_smoke_test_passed": true
  }
}
```

Declared old/new sets phải đúng bằng labels thực tế trong prediction slices. Mọi sample ID giữa ba
slice phải disjoint. Calibration bắt buộc có `future_intent_samples=0`.

## Development, freeze và confirmatory evaluation

Stage-1 evidence được đánh dấu `evaluation_mode=development`:

```bash
.venv/bin/python -m pipelines.manage_promotion_policy sensitivity \
  --evidence-dir runtime/promotion/development/evidence

cp configs/promotion_policy_selection.example.yaml configs/promotion_policy_selection.yaml
.venv/bin/python -m pipelines.manage_promotion_policy freeze \
  --selection configs/promotion_policy_selection.yaml

.venv/bin/python -m pipelines.manage_promotion_policy evaluate-development \
  --evidence-dir runtime/promotion/development/evidence \
  --output runtime/promotion/development/decision.json
```

Lệnh `evaluate` từ chối development evidence, nên không thể vô tình báo cáo nó như kết quả
confirmatory. Các lần sau đặt `evaluation_mode=confirmatory` và dùng:

```bash
.venv/bin/python -m pipelines.manage_promotion_policy evaluate \
  --evidence-dir runtime/promotion/candidate/evidence \
  --output runtime/promotion/candidate/decision.json
```

Exit code `0` là pass toàn bộ G1-G5; `3` là reject. Policy frozen được bảo vệ bằng SHA-256 và có
scope `generic_label_set_comparison`.

## Không dùng promotion set để chọn checkpoint

Mọi checkpoint chỉ được so trên validation bằng old Macro-F1, new Macro-F1 và
`H_old_new`. Sau khi đã chọn đúng một checkpoint, promotion evidence mới được mở và đánh giá đúng
một lần. Candidate reject không được quay lại chọn checkpoint khác bằng cùng promotion set.

## Preflight trước GPU

`promotion_data_manifest.json` trong snapshot chứa old/new partition, sample counts, overlap và hash
của sáu input artifacts. `run_kaggle_qwen3_continual prepare` tự chạy development G1; với
confirmatory run truyền thêm `--promotion-policy runtime/promotion/frozen_policy.json`.

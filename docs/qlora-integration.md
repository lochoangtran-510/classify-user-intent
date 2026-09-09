# Continual QLoRA integration

## Training input

Một candidate nhận snapshot bất biến:

```text
train.jsonl                 # confirmed new-intent reviews được chọn
replay.jsonl                # old replay: 0/5/10/20 mỗi old intent
validation.jsonl            # old + chỉ new labels đã được unlock
label_schema.json
parent_model.json
training_config.yaml
promotion_data_manifest.json
```

Future labels chưa được review không xuất hiện trong train hoặc validation. Test pool không được
đọc khi train/chọn checkpoint.

Tạo snapshot:

`parent_model.json` tối thiểu chứa `{"model_version":"qwen3-v0-90"}`; runner sẽ đối chiếu nó với
manifest và hash của bundle champion trước khi submit.

```bash
.venv/bin/python -m pipelines.build_continual_snapshot \
  --champion-schema runtime/kaggle/qwen3-v0-90/qwen3_v0_90_bundle/label_schema.json \
  --parent-model runtime/training/parent_model.json \
  --confirmed-new runtime/training/confirmed-new.jsonl \
  --old-training data/processed/clinc_cgid_90_20_20_20_v1/initial_train_stage0.jsonl \
  --validation-pool data/processed/clinc_cgid_90_20_20_20_v1/validation_pool.jsonl \
  --candidate-version qwen3-candidate-001 \
  --data-version continual-data-001 \
  --schema-version continual-schema-001 \
  --n-min 10 --total-min 50 --replay-per-old-intent 10 \
  --output runtime/training/qwen3-candidate-001
```

## Kaggle continual job

Job warm-start từ adapter champion; nó không quay lại fine-tune một adapter mới từ base Qwen.
Base model vẫn được load 4-bit NF4 và chỉ LoRA parameters tiếp tục update.

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_continual prepare \
  --owner KAGGLE_USERNAME \
  --snapshot runtime/training/qwen3-candidate-001 \
  --parent-kernel KAGGLE_USERNAME/qwen3-4b-qlora-v0-90

.venv/bin/python -m pipelines.run_kaggle_qwen3_continual submit \
  --owner KAGGLE_USERNAME \
  --snapshot runtime/training/qwen3-candidate-001 \
  --parent-kernel KAGGLE_USERNAME/qwen3-4b-qlora-v0-90
```

`prepare` chạy G1 ở local trước khi dùng GPU. Các lần confirmatory thêm:

```text
--promotion-policy runtime/promotion/frozen_policy.json
```

## Train đến khi nào

- tối đa 3 epochs trong Stage-1 draft;
- evaluate/save mỗi 100 steps;
- mỗi checkpoint tính old Macro-F1, new Macro-F1 và harmonic mean;
- checkpoint vi phạm old/new floor nhận score `-1`;
- chọn checkpoint có `H_old_new` cao nhất trong feasible set;
- early stop khi score không tăng ít nhất `0.001` sau patience `2/3` evaluations.

Đây là validation-only selection. Promotion gate không tham gia chọn checkpoint.

## Candidate output trước promotion

```text
adapter/
label_schema.json
metrics.json
predictions.parquet
training_manifest.json
```

`ContinualTrainingOutputContract` chỉ yêu cầu validation metrics:

```json
{
  "macro_f1": 0.91,
  "old_intent_f1": 0.92,
  "new_intent_f1": 0.86,
  "harmonic_f1": 0.889,
  "forgetting": 0.018,
  "training_time_sec": 2180
}
```

OOD metrics chưa tồn tại ở bước này. Manifest phải ghi
`promotion_evaluation_performed=false` và
`ood_metrics_status=pending_frozen_promotion_evaluation`. Contract từ chối các OOD sentinel giả.

## Replay và training-policy freeze

Stage 1 chạy tuần tự, không Cartesian grid:

1. new-only/R5/R10/R20 để chọn replay;
2. giữ replay đã shortlist, thử `n_min=5/10/20`;
3. thử early-stopping patience `2/3`;
4. ghi mỗi job vào observation JSONL, kèm `initialized_from_champion_adapter=true` và kết quả
   promotion;
5. freeze bằng `pipelines.manage_training_policy`.

Sau mỗi candidate đã được đánh giá một lần, tạo observation có lineage tự động:

```bash
.venv/bin/python -m pipelines.manage_training_policy observe \
  --snapshot runtime/training/qwen3-candidate-001 \
  --candidate-bundle runtime/kaggle/qwen3-continual/qwen3_continual_bundle \
  --promotion-decision runtime/promotion/candidate-001/decision.json \
  --output runtime/training/stage1_observations.jsonl --append

.venv/bin/python -m pipelines.manage_training_policy sensitivity \
  --observations runtime/training/stage1_observations.jsonl
```

Snapshot builder từ chối replay hoặc `n_min` khác frozen training policy. Full-old + new chỉ là
upper-bound tùy chọn, không phải production policy mặc định.

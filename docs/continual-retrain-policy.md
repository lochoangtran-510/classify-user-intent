# Task-free retrain policy

## Nguyên tắc

Mốc `90 -> 110 -> 130 -> 150` chỉ là benchmark ẩn để chấm điểm. Controller không được biết
stage, task boundary, tổng số future intent hoặc thời điểm một nhóm 20 intent đã xuất hiện hết.

```text
Public stream + model outputs
        -> monitoring window
        -> discovery review + random audit
        -> confirmed-intent accumulator
        -> frozen retrain policy
        -> NO_ACTION / REVIEW / ACCUMULATE / CALIBRATE / RETRAIN_REQUEST
```

`RetrainEvidence.from_dict()` từ chối các field `transition`, `stage`, `phase`,
`future_intent_count`, `remaining_future_intents`, `hidden_ground_truth` và
`expected_stage_size`.

## Điều kiện retrain

Với tập intent đã xác nhận và đủ `n_min` mẫu là `E_t`, policy tính:

```text
data_ready = |E_t| >= 1 AND tổng mẫu của E_t >= N_min

retrain_signal = unsupported_traffic_high
                 OR known_performance_degraded
                 OR oldest_ready_intent_reached_max_wait

operational_guards = cooldown_ok
                     AND no_candidate_in_flight
                     AND training_budget_available
                     AND evidence_differs_from_last_failed_candidate

RETRAIN_REQUEST = data_ready AND retrain_signal AND operational_guards
```

Không có điều kiện “đủ 20 intent”. Một intent chiếm nhiều traffic có thể kích hoạt sớm; intent
hiếm vẫn được bảo vệ bởi `max_ready_wait_windows`.

Unsupported traffic chỉ được ước lượng từ random-audit stratum. Code dùng Hájek
inverse-probability weighting và Wilson interval với Kish effective sample size. Top-OOD discovery
review chỉ dùng để tìm và tích lũy intent mới, không được dùng để tuyên bố tỷ lệ traffic thực.

## Sensitivity trên CPU

Chạy simulator không cần GPU:

```bash
.venv/bin/python -m pipelines.simulate_retrain_policy \
  --max-policy-candidates 96
```

Simulator tạo episode với số intent active `1/3/5/10/20`, traffic mass
`2%/5%/10%/20%`, arrival abrupt/gradual/bursty, uniform/long-tail và stable-control episodes.
Mỗi policy được đo trigger delay, review cost, unsupported requests trước adaptation, false alert và
false retrain. Output có Pareto shortlist và các observation đã flatten để đưa thẳng vào report.

Sau khi chạy một số candidate Kaggle trên shortlist, ghi thêm JSONL chứa kết quả thật. Ít nhất các
row xác nhận data-readiness cần có:

```json
{"min_train_samples_per_new_intent":10,"min_total_new_train_samples":50,"promotion_passed":true,"gpu_minutes":42.0}
```

Gộp evidence CPU và GPU:

```bash
.venv/bin/python -m pipelines.manage_retrain_policy sensitivity \
  --observations runtime/retraining/task_free_sensitivity.json \
  --observations runtime/retraining/gpu_promotion_observations.jsonl
```

Freeze chỉ chấp nhận một tổ hợp controller đã thực sự được mô phỏng, và cặp
`n_min/N_min` đã tạo ít nhất một candidate pass promotion:

```bash
cp configs/retrain_policy_selection.example.yaml configs/retrain_policy_selection.yaml
.venv/bin/python -m pipelines.manage_retrain_policy freeze \
  --selection configs/retrain_policy_selection.yaml
```

Các giá trị trong YAML hiện là grid nghiên cứu, chưa phải kết luận tốt nhất.

## Review, evidence và dữ liệu train

Chọn review trong một window:

```bash
.venv/bin/python -m pipelines.manage_retrain_policy select-reviews \
  --candidates runtime/retraining/window-candidates.jsonl \
  --output runtime/retraining/review-selection.json
```

Sau khi người gán nhãn hoặc oracle trả `ReviewRecord` đã resolve, materialize đúng các intent được
quyết định retrain:

```bash
.venv/bin/python -m pipelines.materialize_confirmed_rows \
  --events data/processed/clinc_cgid_90_20_20_20_v1/stream.jsonl \
  --reviews runtime/retraining/resolved-reviews.jsonl \
  --decision runtime/retraining/decisions/retrain-decision.json \
  --output runtime/training/confirmed-new.jsonl
```

Bước này join text từ public stream với label từ review; không đọc oracle/hidden ground truth.
Review `EXISTING_INTENT`, `TRUE_OOS`, hoặc new intent chưa được decision chọn sẽ không vào candidate.

## Baseline và calibration

Mỗi champion có monitoring baseline riêng. Sau promotion phải reset active baseline và thu stable
windows mới. Fitting baseline:

```bash
.venv/bin/python -m pipelines.manage_retrain_policy fit-baseline \
  --windows runtime/retraining/stable-windows.jsonl \
  --baseline-version baseline-v1
```

`CALIBRATION_REQUEST` tạo threshold candidate riêng; calibration chỉ dùng known + true OOS, không
dùng future intents. Threshold phải được khóa trước held-out evaluation và có rollback.

## Chỉ số báo cáo KLTN

- false-alert windows và false retrains trên stable-control episodes;
- trigger delay và unsupported requests trước adaptation;
- review samples;
- retrain jobs, candidate pass rate và GPU minutes;
- old/new/OOD/serving metrics sau mỗi candidate.

Stage 1 dùng để phát triển và freeze policy. Stage 2/3 là confirmatory benchmark; stage metadata chỉ
tồn tại ở simulator/scorer, không truyền vào controller.

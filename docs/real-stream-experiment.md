# Thực nghiệm phát lại stream với mô hình thật và candidate V1

## Kết quả đã có

Nguồn câu hỏi là CLINC150; thứ tự xuất hiện intent và timestamp được tạo theo kịch bản.
Đây là **stream phát lại với prediction từ mô hình thật**, không phải dữ liệu thu thập
realtime từ người dùng. Inference stream được chạy batch trên Kaggle trước khi replay local.

Ngày 07/09/2026, đã chạy V0 và prototype detector bằng GPU Kaggle trên 2.000 sự kiện
đầu tiên của stream. Job chỉ nhận `event_id`, `text`, `timestamp`; adapter, prototype,
schema và threshold được đối chiếu SHA-256. Không huấn luyện hoặc chọn lại threshold
trên stream. Prediction được lưu tại `runtime/kaggle/qwen3-stream/qwen3_stream_bundle/`.

Replay development dừng tại yêu cầu retrain đầu tiên:

| Chỉ số | Kết quả |
|---|---:|
| Sự kiện đã phát lại | 1.300 |
| Cửa sổ monitoring hoàn chỉnh | 5 × 250 |
| Mẫu đã review | 500 |
| Review discovery / random audit | 375 / 125 |
| Mẫu xác nhận intent mới | 106 |
| Intent mới đủ ít nhất 5 mẫu | 9 |
| Mẫu train thuộc 9 intent được chọn | 80 |
| Label set candidate | 90 → 99 |
| Replay intent cũ | 10 × 90 mẫu |
| Replay true OOS | 25 mẫu |

Đây là kết quả của cấu hình thăm dò, **không phải policy đã freeze**. Threshold cảnh báo
window 0,08 được khai báo trước trong cấu hình development, chưa được fit từ 100 stable
windows. `n_min=5`, tổng tối thiểu 20 mẫu và replay R10 là điểm khởi đầu để kiểm chứng.

`confidence` của batch là `1 - explicit_oos_probability`: xác suất thuộc phạm vi known,
không phải xác suất dự đoán đúng intent. Không tạo probability vector giả.

## Ranh giới nhãn và thời gian

- Monitoring dùng các cửa sổ không chồng lặp.
- Random audit lấy từ toàn bộ cửa sổ, kể cả mẫu không bị phát hiện OOD.
- Discovery lấy các mẫu OOD score cao còn lại, trong cùng ngân sách review.
- Oracle chỉ trả nhãn cho mẫu đã chọn, sau `label_release_sequence`.
- Chờ đủ nhãn của toàn bộ cohort review trước khi ước lượng traffic của cửa sổ; không
  dùng một phần nhãn đến sớm để ước lượng traffic của cả cửa sổ.
- Controller không nhận stage, số future intents, oracle hoặc benchmark phase.
- Snapshot chỉ chứa intent mà quyết định retrain đã chọn và mẫu đã được review.
- 50 sự kiện cuối tại thời điểm dừng chưa tạo thành một window; được ghi rõ trong summary.

## Chạy lại với một thư mục kết quả mới

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_stream prepare --owner trnhongxunlc
.venv/bin/python -m pipelines.run_kaggle_qwen3_stream submit --owner trnhongxunlc
.venv/bin/python -m pipelines.run_kaggle_qwen3_stream status --owner trnhongxunlc
.venv/bin/python -m pipelines.run_kaggle_qwen3_stream download --owner trnhongxunlc
.venv/bin/python -m pipelines.replay_qwen3_batch --output runtime/experiments/stream-v1-repeat
```

Nếu đã có bundle prediction đúng SHA-256, chỉ cần chạy bước replay cuối, không cần chạy
GPU lại. Output replay không được ghi đè để giữ nguyên evidence và thời điểm quyết định.

## V1 và đánh giá

Snapshot đầu tiên nằm tại `runtime/experiments/stream-v1-development/snapshot/`.
Kaggle job `trnhongxunlc/qwen3-v1-development-r10` tiếp tục adapter V0 bằng QLoRA.
Snapshot được nhúng vào script, khôi phục và kiểm tra hash trên Kaggle.

Chọn checkpoint bằng **prompt-only constrained generation** trên validation. Nhãn thật
không được đưa vào prompt khi chấm F1. Với snapshot đầu tiên, evaluation/save mỗi 32
optimizer steps để có checkpoint ngay cả khi job nhỏ hơn 100 steps.

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_continual status \
  --owner trnhongxunlc --slug qwen3-v1-development-r10
.venv/bin/python -m pipelines.run_kaggle_qwen3_continual download \
  --owner trnhongxunlc --slug qwen3-v1-development-r10 \
  --output runtime/kaggle/qwen3-v1-r10
.venv/bin/python -m pipelines.manage_mlflow import-continual \
  --bundle runtime/kaggle/qwen3-v1-r10/qwen3_continual_bundle
```

Sau khi có adapter, runner paired evaluation dùng cùng mẫu cho V0/V1. Old classification
và known-OOD dùng các phần test disjoint; new classification chỉ mở nhãn đã có trong
candidate. Stage 2/3 không được đưa vào job development. Loại trừ text trùng train/test
trước khi chạy và ghi số lượng loại trừ trong evaluation plan.

Candidate chọn threshold trên validation known + true OOS, khóa trước test. Champion giữ
nguyên prototype và threshold đã lưu. API smoke và p95 latency đo qua FastAPI trong
process Kaggle với model thật, không phải phép đo endpoint public hoặc production load.

```bash
.venv/bin/python -m pipelines.run_kaggle_continual_eval prepare --owner trnhongxunlc
.venv/bin/python -m pipelines.run_kaggle_continual_eval submit --owner trnhongxunlc
.venv/bin/python -m pipelines.run_kaggle_continual_eval status --owner trnhongxunlc
.venv/bin/python -m pipelines.run_kaggle_continual_eval download --owner trnhongxunlc
.venv/bin/python -m pipelines.evaluate_continual_candidate
```

Các ngưỡng G1–G5 thăm dò được lưu cùng job trước evaluation. Quyết định development
không tự đổi champion và không được báo cáo thành kết quả confirmatory.

Đã đối chiếu toàn bộ dữ liệu train của V0, thay vì chỉ replay buffer, để loại trùng
train/test nhất quán giữa R0 và R10. Có hai câu trùng (`clinc_test_00599`,
`clinc_test_00938`). Job R10 ban đầu đã loại một câu trước inference; câu còn lại
được loại trước tính metric paired, giữ prediction gốc và ghi trong evidence manifest.
Job R0 loại cả hai ngay từ input. Quy tắc loại dựa vào ID/text, không dựa vào prediction.

## MLflow và dashboard

Replay log một experiment run riêng vào `clinc150-continual-qwen3`, không thay alias
champion. Run chứa summary và policy, không chứa text request thô. Candidate training
log validation metrics cùng adapter; OOD metrics còn thiếu không được điền bằng số giả.

```bash
INTENT_MLOPS_CONFIG=configs/stream_runtime.yaml \
  .venv/bin/uvicorn apps.api.main:app --host 127.0.0.1 --port 8001
```

Tại terminal thứ hai, chạy `.venv/bin/python -m streamlit run apps/dashboard/streamlit_app.py`
và mở `http://127.0.0.1:8501`. Xem [hướng dẫn Streamlit](streamlit-dashboard.md).

Dashboard đọc prediction/review/monitoring thật từ database replay và đọc registry từ
MLflow. Chế độ `batch_replay` không nhận inference trực tuyến, mock retrain hoặc sửa nhãn
đã được quản lý bằng replay. Dùng `configs/mlflow.yaml` nếu muốn demo mock + xem MLflow;
mock retrain trong cấu hình đó được tách sang model/experiment có hậu tố `-demo`.

## Kết quả đánh giá đã hoàn tất ngày 08/09/2026

Đã tải hai job đánh giá hoàn tất và tính quyết định local theo ngưỡng được lưu trước
khi chạy. Cả hai candidate được **reject**, giữ nguyên V0 champion. Không thay ngưỡng
để làm candidate đạt. Đây là quyết định development với `policy_frozen=false`.

| Thí nghiệm | Old F1 | New F1 | OOD F1 | Forgetting (điểm %) | Phút train trên 2 T4 | G1–G5 |
|---|---|---|---|---|---|---|
| V0 champion, cùng tập đánh giá | 98,38% | Chưa hỗ trợ 9 intent mới | 86,94% | — | — | Baseline |
| V1 R10, 80 mẫu mới | 98,12% | 96,47% | 84,06% | 0,263 | 14,78 | Reject G4 |
| V1 new-only, cùng 80 mẫu mới | 97,85% | 93,03% | 85,10% | 0,523 | 7,35 | Reject G4 |

Old và new là macro-F1 sau quyết định OOD; OOD F1 là binary-F1. Hai candidate dùng
cùng 4.298 sample IDs: 1.350 old, 270 new và 2.678 mẫu đánh giá OOD; ba phần không
chồng lặp. OOD gồm known negatives, true OOS và các intent Stage 1 chưa được học.
Stage 2/3 không được đưa vào đánh giá này. Forgetting là mức giảm Old F1 so với V0
trên đúng cùng mẫu, không dùng giá trị mặc định trong training bundle.

### Vì sao không promote?

| Tiêu chí | R10 | R0 |
|---|---|---|
| G1 — dữ liệu và schema | Đạt | Đạt |
| G2 — giữ chất lượng intent cũ | Đạt | Đạt |
| G3 — chất lượng intent mới | Đạt | Đạt |
| G4 — phát hiện OOD | Không đạt | Không đạt |
| G5 — tải model, API smoke, VRAM và latency | Đạt | Đạt |

Ngưỡng đã đặt yêu cầu cận dưới khoảng tin cậy 95% của chênh lệch OOD F1 so với V0
không thấp hơn **−2 điểm phần trăm**. Bootstrap ghép cặp dùng 2.000 lần lấy mẫu, seed 42:

- **R10:** chênh lệch −2,883 điểm %, khoảng tin cậy **[−3,824; −1,939]**.
- **R0:** chênh lệch −1,836 điểm %, khoảng tin cậy **[−2,614; −0,987]**.

R0 giảm dưới 2 điểm % ở ước lượng điểm, nhưng cận dưới vẫn vượt mức giảm cho phép.
Cả hai chỉ thất bại ở `G4_ood:paired_f1_delta_lcb`; các kiểm tra FPR95 và known-FPR
còn lại trong G4 đều đạt. Kết quả cho thấy R10 cải thiện học intent mới và giữ intent
cũ so với R0 trong lần chạy này, nhưng detector chưa đủ điều kiện thay champion.

P95 đo qua FastAPI trong process Kaggle là **625,54 ms (R10)** và **577,52 ms (R0)**;
baseline tương ứng là 579,87 và 555,24 ms. Mỗi phép đo có 34 request sau warm-up,
không phải kiểm thử tải endpoint production hay bằng chứng dịch vụ realtime đã triển khai.

Quyết định và dữ liệu tái tính được lưu tại:

- `runtime/promotion/v1-development/decision.json` và `evidence/` cho R10.
- `runtime/promotion/v1-r0-development/decision.json` và `evidence/` cho R0.
- Mỗi thư mục còn có policy development, evaluation plan, manifest GPU và prototype
  detector/threshold. Các artifact được gắn vào đúng training run trên MLflow.

MLflow model `intent-classifier`: version **2 = R0**, version **3 = R10**, cả hai có
`evaluation_status=rejected`. Alias `candidate` trỏ tới version 3; alias `champion`
vẫn là **version 1, qwen3-v0-90**. Training run R10 là
`05fdc6841d6648f292cc9e1c91d7245f`, R0 là `dafb1fad5c604525a00a92b817297bbf`;
không tạo lại training run khi nhập quyết định.

Vòng **stream → review trễ → snapshot → adapter V1 → đánh giá → reject → MLflow**
đã hoàn tất. Chọn lại cấu hình detector, freeze policy và triển khai inference trực tuyến
là công việc tiếp theo, ngoài mốc bàn giao này.

Validation dùng chọn checkpoint, trình bày riêng với điểm paired evaluation:

| Candidate | Old F1 validation | New F1 validation | Harmonic F1 | Checkpoint |
|---|---:|---:|---:|---|
| R10 | 97,636% | 95,976% | 96,799% | step 32 |
| R0 (new-only) | 97,032% | 91,181% | 94,016% | step 9 |

Cả hai chạy 3 epochs, cùng learning rate và cùng 80 mẫu mới. R10 có thêm 900 mẫu old
và 25 true OOS; R0 không có replay. Số optimizer steps khác nhau do kích thước dữ liệu.
Thời gian train gồm evaluation trong training, chưa tính tải model, xuất prediction và
job paired evaluation. GPU-phút theo tổng số thiết bị tương ứng là 29,56 và 14,69.
Đây là một seed; chưa đủ để kết luận replay tối ưu hoặc hiệu quả có ý nghĩa thống kê.

### Số mẫu tối thiểu và chi phí review trên prediction thật

Chạy lại cùng batch 2.000 prediction, seed 42, window 250 và cùng độ trễ oracle:

```bash
.venv/bin/python -m pipelines.compare_stream_readiness
```

| Review / window | Mẫu tối thiểu / intent | Sự kiện retrain đầu | Review đã trả nhãn | Intent sẵn sàng | Mẫu mới trong snapshot |
|---|---:|---:|---:|---:|---:|
| 50 | 5 | 1.795 | 350 | 12 | 121 |
| 50 | 10 | 1.795 | 350 | 5 | 68 |
| 50 | 20 | Chưa trong 2.000 | 350 | — | — |
| 100 | 5 | 1.300 | 500 | 9 | 80 |
| 100 | 10 | 1.300 | 500 | 5 | 58 |
| 100 | 20 | Chưa trong 2.000 | 700 | — | — |

Hai cấu hình `n_min=20` còn lần lượt 50/100 nhãn đang chờ khi batch kết thúc; không
ép oracle trả sớm để tạo retrain. Ngân sách 50 chỉ có 12 random-audit mẫu mỗi window,
dưới ngưỡng 20 của traffic estimate; quyết định còn phụ thuộc nhánh chờ tối đa.
Sweep này đo readiness và review cost, chưa đo chất lượng adapter cho từng cấu hình.
Kết quả máy đọc được: `runtime/experiments/stream-readiness/summary.json`.

### Sensitivity bằng mô phỏng CPU

Đã chạy 96 cấu hình × 123 episodes, có 13 cấu hình trên Pareto front trong
`runtime/retraining/task_free_sensitivity.json`. Cấu hình development hiện tại còn
được chạy riêng trên đúng 123 episodes: 0 false retrain, 17 false-alert windows ở
stable controls. Đây là mô phỏng có tín hiệu tổng hợp, không thay thế bảng prediction
thật phía trên và không được báo cáo là accuracy của V0/V1.

Chỉ freeze retrain/training/promotion sau khi đã có evidence phù hợp từ các thí nghiệm;
không suy ra ngưỡng tốt nhất từ một candidate duy nhất.

# Intent Classification MLOps

Khung MLOps cho phân loại intent open-world bằng Qwen3-4B QLoRA. Project có mock runtime để demo
miễn phí tại local, đồng thời có pipeline thật để train V0 và continual-fine-tune candidate từ
adapter champion trên Kaggle.

## Ứng dụng Demo chính: Luma Travel & Dining — Social Care & Continual MLOps Hub

Kiến trúc tách bạch Model-as-a-Service (phân loại ý định & OOD tách khỏi tầng nghiệp vụ xác định) gồm 3 cổng
phân quyền theo vai trò:

- **Cổng Khách hàng (`http://127.0.0.1:8010/`):** Cửa hàng Du lịch, Ẩm thực, Thuê xe & Ưu đãi thẻ
  hỗ trợ bình luận công khai song ngữ `EN/VI` (tầng dịch `VI → EN` 3 cấp + fallback offline),
  nhắn tin riêng bảo mật (`DM`), tự động bảo vệ quyền riêng tư (`Privacy Redirect` + ẩn danh PII +
  `Opt-out`), Rich Cards lưu đặt chỗ thật vào SQLite (`BK-xxxx`).
- **Bàn Nhân viên CSKH (`http://127.0.0.1:8010/staff` — yêu cầu RBAC `staff` / `mlops_admin`):**
  Hộp thư đa kênh hợp nhất, phản hồi tay gửi thẳng tới khách hàng, hàng đợi Ticket SLA (cập nhật
  trạng thái & ghi chú xử lý), Social Listening & Radar gom cụm OOD (`fastembed_local`) có mở rộng
  xem/duyệt từng mẫu lẻ hoặc duyệt cụm 1-click.
- **Trung tâm MLOps (`http://127.0.0.1:8010/mlops` — yêu cầu RBAC `mlops_admin`):** Biểu đồ
  thực nghiệm 6.000 request (24 cửa sổ) + bảng 7 vòng G1–G5 nối 1-1 sang MLflow UI, kiểm định
  M7 vLLM Parity Gate (`NO-GO`), giám sát Latency P50/P95 & tỷ lệ fallback (`/metrics` chuẩn
  Prometheus), công tắc `Modal GPU ↔ Offline Local Fallback`, đối chứng `Static V0 vs Champion`,
  bộ kiểm thử 250 câu không rò rỉ dữ liệu (`clinc150_raw_train_unused`, 0% trùng lặp với
  `validation_pool`/`test_pool`), vòng lặp Live CT (đóng gói Snapshot bất biến trên đĩa + 5 cổng
  G1–G5 + ghi live MLflow + 1-Click Rollback khôi phục `@champion`/`@rollback`) và Auto-Scheduler.

### Khởi chạy nhanh bằng Docker Compose

Chế độ mặc định kèm **Modal GPU T4 thật** (tự fallback an toàn khi mất mạng):

```bash
docker compose -f compose.demo.yaml -f compose.demo-modal.yaml up -d --build --wait
```

Chế độ chạy hoàn toàn **local / không cần Modal token**:

```bash
docker compose -f compose.demo.yaml up -d --build --wait
```

Bật kèm **Airflow UI** (cổng `8183`, tùy chọn khi trình chiếu DAG `luma_continual_lifecycle`):

```bash
docker compose -f compose.demo.yaml --profile airflow --env-file airflow.env up -d
```

- **Website Demo:** `http://127.0.0.1:8010/` (`/` · `/staff` · `/mlops` · `/metrics`)
- **MLflow UI (đủ 0 → 6.000 request + Live runs):** `http://127.0.0.1:5001`
- **Tài khoản RBAC phiên demo** (có nút đăng nhập nhanh trên modal; tắt bằng `SOCIAL_CARE_ENFORCE_RBAC=0`):
  - CSKH (`staff`): `staff@luma.vn` / `luma-staff`
  - MLOps Admin (`mlops_admin`): `mlops@luma.vn` / `luma-admin`
- **Đồng bộ MLflow đầy đủ & nạp/kiểm tra lại dữ liệu demo:**

```bash
.venv/bin/python -m pipelines.sync_mlflow_full_stream
.venv/bin/python -m pipelines.build_trigger_test_pack
.venv/bin/python -m pipelines.seed_social_care_demo --reset
.venv/bin/python -m pipelines.smoke_social_care --base-url http://127.0.0.1:8010
```

- **Kiểm thử End-to-End bằng CMD (Đủ 4/4 Trigger → Gọi Kaggle 2x Tesla T4 GPU → G1–G5 → Tự động Promote lên MLflow & Web UI):**

```bash
# 1) Chạy THẬT trên Kaggle 2x Tesla T4 GPU (bắt buộc world_size=2, hiển thị tiến trình & ETA từng phút):
.venv/bin/python pipelines/demo_live_retrain_kaggle.py --mode kaggle_live

# 2) Chạy THẬT đầy đủ 2 Kaggle 2x T4 job (Train QLoRA 2xT4 + Paired Bootstrap Eval 2xT4):
.venv/bin/python pipelines/demo_live_retrain_kaggle.py --mode kaggle_live --eval-mode paired_kaggle

# 3) Chạy kiểm thử nhanh chế độ mock (~15 giây, không tốn quota Kaggle GPU) để xác nhận toàn bộ UI & MLflow:
.venv/bin/python pipelines/demo_live_retrain_kaggle.py --mode mock
```

- **Sao lưu nóng SQLite WAL (`demo.db` & `mlflow.db`) + Kiểm chứng khôi phục SHA-256 & Reset sạch giữa các phiên demo:**

```bash
# Sao lưu nóng & kiểm chứng khôi phục (0 mất dữ liệu, khớp SHA-256 & khóa ngoại):
.venv/bin/python -m pipelines.backup_social_care backup --tag rehearsal
.venv/bin/python -m pipelines.backup_social_care verify --bundle runtime/social_care/backups/rehearsal

# Reset nhanh Web Demo + trả @champion về V6 (giữ lịch sử MLflow):
.venv/bin/python pipelines/reset_demo_clean.py

# Reset sạch tuyệt đối cả MLflow UI về đúng 10 mốc gốc v1..v10 (giữ cache V6):
.venv/bin/python pipelines/reset_demo_clean.py --reset-mlflow
```

- **Triển khai trực tuyến lên GCP `e2-medium` (HTTPS tự động + MLflow `/mlflow/` + Modal GPU T4):** xem hướng dẫn từng bước tại [`docs/deploy-gcp-e2-medium.md`](docs/deploy-gcp-e2-medium.md) và cấu hình [`compose.gcp.yaml`](compose.gcp.yaml).

---

## Những phần đã chạy

Luồng **prediction GPU thật → delayed review → quyết định retrain → snapshot V1** đã chạy
trên Stage 1. Xem kết quả, giới hạn protocol, MLflow và lệnh chạy tại
[`docs/real-stream-experiment.md`](docs/real-stream-experiment.md).

- FastAPI: `/health`, `/predict`, `/events`, `/reviews`, `/monitoring/run`, `/models`.
- `ModelGateway` tách inference runtime khỏi API.
- Mock model trả top label, confidence và toàn bộ probability vector.
- SQLite lưu prediction lineage, review queue, drift windows, retraining jobs và model versions.
- OOD mock có hành vi xác định để kiểm thử các nhánh pipeline.
- Sliding-window monitoring và `HIGH_OOD_RATE` trigger.
- Training input/output contract cho Kaggle QLoRA job.
- Fake training backend tạo candidate bundle đúng contract.
- Task-free retrain controller không biết stage, tổng future intents hoặc mốc 20 intent.
- CPU simulator thử variable arrival/traffic/long-tail và tạo Pareto shortlist trước khi dùng GPU.
- Snapshot builder hỗ trợ new-only/R5/R10/R20, chỉ unlock validation cho intent đã xác nhận.
- Continual QLoRA warm-start từ adapter champion, early-stop và chọn checkpoint bằng `H_old_new`.
- Generic promotion gate tách Data, Old, New, OOD và Serving cho mọi label-set expansion.
- Retrain policy tách anomaly/review/recalibration/retrain, có cooldown chỉ khóa launch, random-audit
  sampling, versioned monitoring baseline và immutable decision lineage.
- OOD threshold recalibration dùng candidate gate trên held-out split, version hóa và rollback.
- Local registry có alias `candidate`/`champion` và MLflow registry adapter.
- Deployment pointer cập nhật nguyên tử và hỗ trợ rollback.
- State machine chặn các chuyển trạng thái không hợp lệ.

## Kiến trúc hiện tại

```text
Request
   |
FastAPI
   |
PredictionService ---- ModelGateway ---- MockModelGateway
   |                                         |
   +---- OODDetector                         +---- QLoRAModelGateway (sau này)
   |
SQLite ---- Review Queue ---- Window Monitor ---- Trigger Engine

Reviewed stream -> task-free decision -> immutable training snapshot
   |
   +---- local CPU sensitivity
   |
TrainingBackend ---- FakeTrainingBackend / Kaggle continual QLoRA
   v
Output Contract ---- Quality Gate ---- Registry ---- Deployment pointer
```

## Cài đặt

Để chạy cùng lúc FastAPI, Streamlit và MLflow bằng Docker, từ thư mục gốc dự án:

```bash
docker compose up -d --build --wait
```

Dashboard: <http://127.0.0.1:8501>; API: <http://127.0.0.1:8001/docs>;
MLflow: <http://127.0.0.1:5001>. Database, artifact và snapshot được lưu ở máy,
không mất khi xóa/tạo lại container. Xem [hướng dẫn Docker Compose](docs/docker-compose.md)
về demo batch không cần GPU, quyền thư mục và cấu hình Modal tùy chọn.

Nếu chạy trực tiếp bằng Python:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,mlflow]'
```

MLflow là optional. Nếu chỉ phát triển core pipeline, có thể bỏ `mlflow` khỏi extras.

## Chạy kiểm thử

```bash
.venv/bin/pytest -q
.venv/bin/ruff check --config pyproject.toml src apps pipelines tests deploy
```

GitHub Actions chạy kiểm tra CPU và smoke test Docker khi push hoặc mở pull request.
Smoke test dùng mock backend, dữ liệu tạm và không gọi GPU. Xem
[hướng dẫn CI](docs/ci.md) để chạy lại trên máy và biết phạm vi kiểm tra.

`POST /predict` nhận header `Idempotency-Key` để retry mà không ghi trùng event/review.
Xem [quy ước gửi lại prediction](docs/prediction-retry.md) về timeout và request đồng thời.

Trang Review hỗ trợ tìm nội dung/intent, phân trang hàng đợi chờ và lưu rồi sang mẫu
tiếp theo. Xem [hướng dẫn review](docs/review-interface.md).

## Demo stream và drift trigger

```bash
.venv/bin/python -m pipelines.demo_stream
```

Demo tạo 10 prediction events, trong đó có các câu crypto giả lập OOD. Cửa sổ monitoring
sau đó tạo `DRIFT_ALERT` khi OOD rate vượt threshold trong `configs/base.yaml`.

## Tạo CLINC150 staged scenario

Protocol chính hiện chia cân bằng theo 10 domain thành 90 intent stage 0 và ba nhóm 20 intent mới,
tạo tiến trình `90 → 110 → 130 → 150`. Chạy:

```bash
.venv/bin/python -m pipelines.build_clinc_staged
.venv/bin/python -m pipelines.validate_clinc_staged
```

Kết quả nằm tại `data/processed/clinc_cgid_90_20_20_20_v1/`. Ba stage có tổng cộng 6.000 events,
oracle tách nhãn và label delay 50 events. Official validation 3.100 mẫu và official test 5.500
mẫu được giữ nguyên. Cách chạy replay HTTP thật xem
[`docs/clinc-staged-replay.md`](docs/clinc-staged-replay.md).

Protocol 120/20/10 trước đó vẫn được giữ tại `data/scenarios/clinc_openworld_v1.json` để đối chiếu.

## Qwen3-4B cloud baseline

Có sẵn gateway `openai_compatible` để gọi Qwen/Qwen3-4B nguyên bản trên cloud, không dùng adapter.
Nó chọn trong 90 Stage-0 intents bằng prompt và đưa OOS score vào monitoring. Hướng dẫn deploy endpoint
và chạy thử nằm tại [`docs/qwen3-cloud-baseline.md`](docs/qwen3-cloud-baseline.md).

Nếu chưa có endpoint cloud, có thể dùng Kaggle API để chạy private GPU batch smoke test của base
`Qwen/Qwen3-4B` (không adapter), kiểm tra GPU thực tế rồi tải result về. Hướng dẫn tại
[`docs/kaggle-qwen3-api.md`](docs/kaggle-qwen3-api.md). Kaggle notebook không phải inference
endpoint lâu dài; nó phù hợp cho job test/train/evaluation trong pipeline.

Job QLoRA V0 thật cho `Qwen/Qwen3-4B-Instruct-2507` cũng đã có sẵn. Local runner kiểm tra
lineage của split 90 intent, gửi private kernel qua Kaggle API, theo dõi job, tải adapter và
validate output contract. Cách chạy tại
[`docs/kaggle-qwen3-v0.md`](docs/kaggle-qwen3-v0.md).

## Demo retraining lifecycle không cần GPU

```bash
.venv/bin/python -m pipelines.demo_retraining
```

Luồng demo:

```text
RETRAIN_QUEUED
  -> TRAINING
  -> EVALUATING
  -> candidate
  -> quality gate
  -> champion
  -> DEPLOYED
```

Kết quả được ghi vào:

- `runtime/app.db`
- `runtime/registry.json`
- `runtime/deployment/current.json`
- `runtime/demo_training_output/`

## Chạy API và dashboard Streamlit

```bash
.venv/bin/pip install -e '.[dashboard,mlflow]'
INTENT_MLOPS_CONFIG=configs/stream_runtime.yaml \
  .venv/bin/uvicorn apps.api.main:app --host 127.0.0.1 --port 8001
```

Mở terminal thứ hai tại thư mục project:

```bash
.venv/bin/python -m streamlit run apps/dashboard/streamlit_app.py
```

Dashboard: `http://127.0.0.1:8501`, gồm Tổng quan, Luồng request, Review và Thực nghiệm & model.
Mặc định đọc FastAPI tại cổng 8001; cấu hình trên hiển thị dữ liệu batch thật và khóa thao tác
online/review thủ công. Dùng `configs/mlflow.yaml` cho backend mock nếu muốn thử form gửi
request và gán nhãn. Xem [hướng dẫn dashboard](docs/streamlit-dashboard.md).

Để dùng **V0 + prototype detector suy luận trực tuyến trên Modal**, thay cấu hình bằng
`configs/modal_runtime.yaml`. Trang Luồng request có phát/dừng CLINC, đổi tốc độ,
review oracle trễ và tạo snapshot khi policy yêu cầu. Xem
[triển khai Modal và demo realtime](docs/modal-realtime.md).

`/dashboard` của FastAPI chuyển sang Streamlit; HTML cũ còn ở `/dashboard/legacy`.
Stack chính thức và phần nào chạy local/Kaggle được chốt tại
[`docs/tech-stack.md`](docs/tech-stack.md).

Ví dụ request:

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"I want to connect my crypto wallet"}'
```

Swagger UI: `http://127.0.0.1:8001/docs`. Ví dụ gửi request áp dụng cho backend mock/online,
không áp dụng cho cấu hình batch chỉ đọc.

## Dùng MLflow Registry

Project dùng MLflow local cho experiment tracking và Model Registry; request/review/monitoring vẫn
được lưu trong operational SQLite riêng. V0 thật có thể được nhập idempotent bằng:

```bash
.venv/bin/python -m pipelines.manage_mlflow import-v0 --promote
.venv/bin/python -m pipelines.manage_mlflow status
```

Khởi động MLflow UI local khi cần xem:

```bash
.venv/bin/mlflow server \
  --backend-store-uri sqlite:///runtime/mlflow.db \
  --default-artifact-root ./runtime/mlartifacts \
  --host 127.0.0.1 \
  --port 5000
```

Ở terminal khác:

```bash
INTENT_MLOPS_CONFIG=configs/mlflow.yaml \
  .venv/bin/python -m pipelines.demo_retraining
```

Đổi `registry.backend` giữa `local` và `mlflow` không làm thay đổi retraining orchestrator.
Thiết lập đầy đủ và quy trình V1-V3 xem tại
[`docs/mlflow-local.md`](docs/mlflow-local.md).

## Generic promotion policy

Engine dùng label set champion/candidate nên chạy được `90 → 92`, `92 → 97` hoặc benchmark
`90 → 110 → 130 → 150`. Stage 1 dùng development evidence để chọn policy; Stage 2/3 áp dụng
policy SHA-256 đã khóa. OOD threshold calibrate riêng và khóa trước evaluation. Chi tiết tại
[`docs/continual-promotion-policy.md`](docs/continual-promotion-policy.md).

## Retrain policy

Policy dùng data readiness + unsupported traffic/performance/max-wait + operational guards, không
chờ đủ 20 intent. Top-OOD review phục vụ discovery; production traffic estimate chỉ lấy từ
random-audit stratum. Chạy sensitivity local:

```bash
.venv/bin/python -m pipelines.simulate_retrain_policy --max-policy-candidates 96
```

Contract, CLI, cách nối reviewed stream thành train data và quy trình freeze nằm trong
[`docs/continual-retrain-policy.md`](docs/continual-retrain-policy.md).

## Contract để tích hợp QLoRA

Training backend nhận một thư mục có:

```text
train.jsonl
validation.jsonl
replay.jsonl
label_schema.json
parent_model.json
training_config.yaml
```

Kaggle job phải trả về:

```text
adapter/
  adapter_config.json
  adapter_model.safetensors
label_schema.json
metrics.json
predictions.parquet
training_manifest.json
```

Candidate continual chưa qua promotion không được ghi OOD metric giả. Nó dùng
`ContinualTrainingOutputContract`; OOD/serving metrics chỉ được tạo bởi one-shot promotion
evaluation. `classifier/head.pt` chỉ bắt buộc với serving mode dùng classifier head.

Chi tiết các field bắt buộc và hai điểm cần tích hợp nằm trong
[`docs/qlora-integration.md`](docs/qlora-integration.md).

## Phần còn phải chạy bằng dữ liệu thực nghiệm

- Đã so sánh chọn review theo cụm với OOD ở ngân sách 10/20/40% trên Stage 1;
  xem [kết quả và cách chạy lại](docs/review-clustering-experiment.md).
  Cluster 20% là cấu hình thử tiếp, chưa thay policy đang phục vụ.
- Backend mock vẫn dùng keyword để kiểm thử. Backend Modal đã dùng V0 + frozen prototype
  cosine distance; confidence là P(known scope), không phải xác suất đúng intent.
- `predictions.parquet` của fake backend chỉ là placeholder để kiểm thử contract.
- Monitoring API demo cũ chưa có cursor; retrain policy mới dùng explicit non-overlapping window
  observations và immutable evidence artifacts.
- SQLite đang phù hợp demo/single-process; production có concurrency cao cần backend khác.
- Các grid retrain/training/promotion hiện là giả thuyết Stage-1, chưa phải ngưỡng đã freeze.
- Cần chạy shortlist replay/n_min/patience trên Kaggle rồi đánh giá promotion đúng một lần/candidate.
- Dashboard Streamlit và Airflow đã tích hợp; M3/M6 đã nghiệm thu recovery và
  stop/start trong phạm vi demo theo phiên. DVC chưa được tích hợp. Xem
  [trạng thái hiện tại](docs/luma-status.md) để phân biệt nghiệm thu pilot với nghiên cứu stream.

### Triển khai theo đặc tả Luma

Bản hiện tại có xác nhận thao tác ghi dữ liệu, phân trang, gửi lại an toàn, OIDC/HTTPS,
phân quyền, readiness, backup/restore và Airflow. Các bước triển khai nằm trong
[hướng dẫn triển khai](docs/luma-implementation.md); báo cáo
[nghiệm thu local 24/10](docs/luma-acceptance-20261024.md) là mốc lịch sử.

M5 đã bật **tra khoảng cách demo** và **nhắc lại kết quả đã lưu**; catalog có 30
handler trong 10 domain. Xem [báo cáo M5](docs/luma-m5-20261025.md).

M3/M6 đã hoàn tất nghiệm thu pilot ngày 30/10, gồm CD chọn image đã kiểm thử,
Airflow trên VM, GCS backup/restore, rollback, stop/start và xác nhận sử dụng từ
điện thoại khi máy phát triển đã tắt. Xem [bằng chứng nghiệm thu GCP](docs/luma-gcp-pilot.md#completion-of-m3-and-m6-pilot-acceptance--2026-10-30).
Các tài liệu [chuẩn bị M6](docs/luma-m6-preparation.md) và
[OIDC/HTTPS](docs/luma-m6-auth.md) giữ vai trò hướng dẫn và lịch sử triển khai.

M7 đã đóng ngày 31/10: cấu hình vLLM được thử không đạt điều kiện thay thế;
giữ runtime Modal hiện có. Xem [kết luận M7](docs/luma-m7.md#final-repair-result-and-shutdown--october-31).
Kết quả 72 câu tuần tự chỉ là baseline inference; bằng chứng mới về 4 người dùng
trình duyệt local và giới hạn phép đo nằm tại [trang bàn giao](docs/luma-status.md).

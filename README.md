# Intent Classification MLOps — Phân loại Ý định Mở & Học Liên tục bằng Qwen3-4B QLoRA

Mã nguồn, notebooks thực nghiệm, dữ liệu kết quả gốc và ứng dụng trình diễn cho đề tài Khóa luận tốt nghiệp (*Xây dựng hệ thống MLOps cho phân loại ý định người dùng trong môi trường mở sử dụng mô hình ngôn ngữ lớn tinh chỉnh bằng QLoRA*) và bài báo hội nghị FIT.IUH SSRC 2026 (*Đánh giá mô hình ngôn ngữ sinh tinh chỉnh hiệu quả cho phân loại và cập nhật ý định mở*).

---

## Hướng dẫn nhanh cho Phản biện (Reviewer Navigation & Reproducibility)

| Hạng mục trong Khóa luận / Bài báo | Thư mục / Tệp đối chiếu trực tiếp | Ghi chú kiểm chứng |
| :--- | :--- | :--- |
| **Notebooks Chương 3 (5 LLM, PEFT, Zero-shot, ModernBERT)** | [`notebooks/README.md`](notebooks/README.md) · [`notebooks/chapter3_static_benchmark/`](notebooks/chapter3_static_benchmark/) · [`kaggle/modernbert_10epoch/`](kaggle/modernbert_10epoch/) | 11 notebook Kaggle `2 × Tesla T4` (9 LLM/PEFT + 2 ModernBERT 10-epoch), kèm log chạy gốc cho Phi-4-mini, Zero-shot NF4 & QPiSSA; 0 khóa bí mật |
| **Kết quả gốc Chương 3 (Bảng 3.1–3.7 & Hình 3.2–3.4)** | [`results/chapter3/README.md`](results/chapter3/README.md) · [`results/chapter3/summary_tables.json`](results/chapter3/summary_tables.json) | Đủ JSON/CSV 5.500 mẫu dự đoán, điểm OOS liên tục 3.100/5.500, `training_log.csv` 10-epoch ModernBERT, quét ngưỡng `τ*`, đối chứng V0 OOD (Bảng 3.7) & biểu đồ 300 DPI |
| **Kiểm định Bootstrap ghép cặp 95% CI (B = 2.000, seed = 42)** | [`results/chapter3/paired_bootstrap_95ci.json`](results/chapter3/paired_bootstrap_95ci.json) · [`pipelines/analyze_exp_a_bootstrap.py`](pipelines/analyze_exp_a_bootstrap.py) | Chạy lại trực tiếp trên CPU (~5 giây): `.venv/bin/python -m pipelines.analyze_exp_a_bootstrap` |
| **Luồng 6.000 request, Đa hạt giống & Bằng chứng Chương 4** | [`results/chapter4_continual/`](results/chapter4_continual/) · [`kaggle/`](kaggle/) · [`docs/full-stream-completion.md`](docs/full-stream-completion.md) | Tổng hợp đa hạt giống (`Qwen3-4B` seeds 42–44 & `all-MiniLM-L6-v2` seeds 42–46), 6 ví dụ truy vấn (Bảng V), độ trễ 6.000 request Modal & bằng chứng GCP `e2-medium` |
| **Ứng dụng Demo 3 phân cổng & Hệ thống MLOps vòng lặp kép** | [`apps/social_care/`](apps/social_care/) · [`src/intent_mlops/`](src/intent_mlops/) · [`pipelines/`](pipelines/) | Chạy hoàn toàn offline/local bằng Docker Compose không cần GPU hoặc nối trực tiếp Modal GPU T4 & Kaggle 2×T4 |
| **Bộ kiểm thử tự động & CI/CD** | [`tests/`](tests/) · [`.github/workflows/ci.yaml`](.github/workflows/ci.yaml) | 338+ unit/integration tests (Pytest), Ruff lint, Playwright E2E 3 phân cổng, WAL Hot Backup/Restore SHA-256, Docker Smoke, Trivy & Gitleaks |

### Kiểm chứng nhanh bằng lệnh (CPU-only, không cần GPU hay API key)

```bash
# 1. Cài đặt môi trường phát triển & kiểm thử
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,mlflow,dashboard,review]'

# 2. Kiểm tra lint, toàn bộ unit/integration tests và tính toàn vẹn hiện vật Chương 3
.venv/bin/ruff check --config pyproject.toml src apps pipelines tests deploy kaggle/qwen3_4b_continual/qwen3_continual.py kaggle/qwen3_4b_v0_eval/qwen3_v0_eval.py
INTENT_MLOPS_CONFIG=configs/ci_mock.yaml HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/pytest -q

# 3. Tái lập kiểm định Bootstrap ghép cặp 95% CI (Chương 3 / Bảng II Bài báo) từ 10 tệp CSV 5.500 mẫu
.venv/bin/python -m pipelines.analyze_exp_a_bootstrap

# 4. Chạy demo web 3 phân cổng + MLflow hoàn toàn local (không cần Modal token)
docker compose -f compose.demo.yaml up -d --build --wait
```

---

## Ứng dụng Demo chính: Luma Travel & Dining — Social Care & Continual MLOps Hub

Kiến trúc tách bạch Model-as-a-Service (phân loại ý định & OOD tách khỏi tầng nghiệp vụ xác định) gồm 3 cổng
phân quyền theo vai trò:

- **Cổng Khách hàng (`http://127.0.0.1:8010/`):** Cửa hàng Du lịch, Ẩm thực, Thuê xe & Ưu đãi thẻ
  hỗ trợ bình luận công khai song ngữ `EN/VI` (tầng dịch `VI → EN` 3 cấp + fallback offline),
  nhắn tin riêng bảo mật (`DM`), tự động bảo vệ quyền riêng tư (`Privacy Redirect` + ẩn danh PII +
  `Opt-out`), lớp bảo vệ near-OOD cho ý định chưa học (như `book_hotel` trên V6 trước khi mở khóa ở V7),
  và Rich Cards lưu đặt chỗ thật vào SQLite (`BK-xxxx`).
- **Bàn Nhân viên CSKH (`http://127.0.0.1:8010/staff` — yêu cầu RBAC `staff` / `mlops_admin`):**
  Hộp thư đa kênh hợp nhất, phản hồi tay gửi thẳng tới khách hàng, hàng đợi Ticket SLA (cập nhật
  trạng thái & ghi chú xử lý), và tab **Kiểm duyệt Dữ liệu HITL** (chế độ tập trung ẩn KPI, gom cụm OOD
  bằng `fastembed_local`, duyệt từng mẫu lẻ thay vì duyệt hàng loạt để chống nhiễm nhãn, kèm nhật ký kiểm
  toán danh tính nhân viên & thời điểm cho từng mẫu đã xác nhận).
- **Trung tâm MLOps (`http://127.0.0.1:8010/mlops` — yêu cầu RBAC `mlops_admin`):** Biểu đồ
  thực nghiệm 6.000 request (24 cửa sổ) + bảng 7 vòng G1–G5 nối 1-1 sang MLflow UI, tab **Phiên bản
  MLflow & Dữ liệu huấn luyện bổ sung** (mở modal xem chi tiết mẫu tăng thêm + danh tính người duyệt
  nối trực tiếp artifact & MLflow Dataset Input), trung tâm thông báo biến động Champion, kiểm định
  M7 vLLM Parity Gate (`NO-GO`), giám sát Latency P50/P95 & tỷ lệ fallback (`/metrics` chuẩn
  Prometheus), công tắc `Modal GPU ↔ Offline Local Fallback`, đối chứng `Static V0 vs Champion`,
  bộ kiểm thử 250 câu không rò rỉ dữ liệu (`data/demo/trigger_policy_250_test.csv` và bản thô không nhãn
  `data/demo/trigger_policy_250_raw.csv`, 0% trùng lặp với `validation_pool`/`test_pool`), vòng lặp Live CT
  (đóng gói Snapshot bất biến trên đĩa + 5 cổng G1–G5 + ghi live MLflow + 1-Click Rollback khôi phục
  `@champion`/`@rollback`) và Auto-Scheduler.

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
  - CSKH #1 (`staff`): `staff@luma.vn` / `luma-staff` (*Nguyễn Minh Anh*)
  - CSKH #2 (`staff`): `staff2@luma.vn` / `luma-staff` (*Trần Quốc Bảo*)
  - MLOps Admin (`mlops_admin`): `mlops@luma.vn` / `luma-admin` (*Lê Hoàng Phúc*)
- **Đồng bộ MLflow đầy đủ, điền bù truy vết dữ liệu huấn luyện & nạp/kiểm tra lại dữ liệu demo:**

```bash
.venv/bin/python -m pipelines.sync_mlflow_full_stream
.venv/bin/python -m pipelines.backfill_mlflow_training_data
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

## Phạm vi, giới hạn và trạng thái nghiệm thu

- **Chương 3 (Đối chứng tĩnh CLINC150 OOS+):** Đã hoàn thành đầy đủ trên Kaggle `2 × Tesla T4`
  (5 LLM nền, 4 kỹ thuật PEFT, Zero-shot NF4, ModernBERT 3 & 10 epoch, loại trừ hàm mất mát,
  quét độ nhạy ngưỡng `τ*`, đối chứng OOD tâm cụm trên V0 và kiểm định Bootstrap ghép cặp 95% CI).
  Xem toàn bộ notebooks tại [`notebooks/`](notebooks/README.md) và kết quả gốc tại
  [`results/chapter3/`](results/chapter3/README.md).
- **Chương 4 (Luồng 6.000 request & Đa hạt giống):** Đã hoàn thành trọn 6.000 request trên
  Modal GPU T4 + Kaggle 2×T4 DDP (hạt giống 42 đạt 117/150 lớp với 2 vòng promote và 5 vòng bị chặn
  tại cổng G4; hạt giống 43–44 khóa chế độ ngưỡng `(b)` từ đầu cùng đối chứng 5 hạt giống
  `all-MiniLM-L6-v2` khẳng định nút thắt nằm nhất quán ở cổng `G4_ood`). Do tập kiểm tra 5.500 mẫu
  tham gia kiểm duyệt dọc chuỗi, kết quả Chương 4 được định vị rõ là **đánh giá phát triển**
  (*development evaluation*). Chi tiết tại [`docs/full-stream-completion.md`](docs/full-stream-completion.md)
  và [`results/chapter4_continual/`](results/chapter4_continual/).
- **Hạ tầng & Giới hạn vận hành:** SQLite WAL phù hợp cho triển khai demo đơn nút trên GCP `e2-medium`
  (kèm sao lưu nóng SHA-256 và diễn tập khôi phục); môi trường sản xuất chịu tải đồng thời cao cần
  chuyển sang PostgreSQL/cloud object store và bổ sung tầng quản lý phiên bản dữ liệu DVC. Trọng số
  adapter lớn không lưu trực tiếp trong Git (tránh phình repository), được quản lý qua manifest SHA-256
  tại `configs/modal_*_manifest.json` và tải qua `pipelines/fetch_demo_assets.py`.
- **Chiến lược Review & Chẩn đoán G4:** Đã hoàn thành đối chứng gom cụm 10/20/40% tại
  [`docs/review-clustering-experiment.md`](docs/review-clustering-experiment.md) và chuỗi thực nghiệm
  chẩn đoán biên OOD Stage 1 (`contrastive_stage1`, `frozen_detector`, `frozen_boundary`,
  `intent_exclusion`, `unknown_stage1`).

### Triển khai và nghiệm thu Luma

Bản hiện tại tích hợp đầy đủ 3 phân cổng Social Care & Continual MLOps Hub, xác thực RBAC HMAC-SHA256,
Caddy TLS tự động trên GCP `e2-medium`, sao lưu nóng SQLite WAL kèm kiểm chứng SHA-256, MLflow Model
Registry kèm truy vết dữ liệu huấn luyện bổ sung, và Airflow DAG tùy chọn.

- Bằng chứng nghiệm thu trực tuyến GCP `e2-medium` (04/12): [`results/chapter4_continual/gcp_e2_medium_verification.json`](results/chapter4_continual/gcp_e2_medium_verification.json) và [`docs/deploy-gcp-e2-medium.md`](docs/deploy-gcp-e2-medium.md).
- Các mốc lịch sử triển khai Luma: [hướng dẫn triển khai](docs/luma-implementation.md), [báo cáo M5](docs/luma-m5-20261025.md), [bằng chứng nghiệm thu GCP M3/M6](docs/luma-gcp-pilot.md#completion-of-m3-and-m6-pilot-acceptance--2026-10-30), [kết luận M7 vLLM Parity Gate (`NO-GO`)](docs/luma-m7.md#final-repair-result-and-shutdown--october-31) và [trang bàn giao](docs/luma-status.md).

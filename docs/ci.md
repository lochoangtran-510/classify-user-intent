# CI CPU, Browser E2E, Docker Smoke & Security Scan

Workflow [`.github/workflows/ci.yaml`](../.github/workflows/ci.yaml) (*Social Care MLOps CI*) chạy tự động khi `push`, mở/cập nhật `pull_request` hoặc chạy thủ công (`workflow_dispatch`) trên GitHub Actions. Chỉ cần quyền `contents: read`; không cần GPU hay API secret.

## 1. Ba job chính trong CI

### Job 1 — `cpu-tests`
Chạy trên `ubuntu-latest` với `INTENT_MLOPS_CONFIG=configs/ci_mock.yaml`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`:
1. **Dependency & environment check:** Cài PyTorch CPU + `requirements/ci.txt` + package extras (`dev,mlflow,dashboard,modal`) và xác minh `pip check`.
2. **Static linting (`ruff`):** Kiểm tra `src`, `apps`, `pipelines`, `tests`, `deploy` cùng các script Kaggle chính (`kaggle/qwen3_4b_continual/qwen3_continual.py`, `kaggle/qwen3_4b_v0_eval/qwen3_v0_eval.py`).
3. **Full Pytest suite (`pytest -q -ra`):** Chạy toàn bộ 338+ bài test đơn vị & tích hợp (core open-world pipeline, continual learning, promotion gate G1–G5, MLflow registry, Social Care Hub 3 phân cổng, multi-staff reviewer audit trail, MLflow added training data lineage, và kiểm tra tính toàn vẹn notebooks & kết quả Chương 3 tại `tests/test_chapter3_artifacts.py`).
4. **SQLite WAL Hot Backup & SHA-256 Restore drill:** Nạp dữ liệu mẫu (`pipelines.seed_social_care_demo`), sao lưu nóng không gián đoạn (`pipelines.backup_social_care backup`) và kiểm chứng khôi phục khớp SHA-256 + khóa ngoại (`pipelines.backup_social_care verify`).
5. **Browser E2E 3 phân cổng (Playwright Chromium):** Chạy `node tests/browser/social_care.cjs` kiểm chứng luồng người dùng thật trên `/`, `/staff` (chế độ tập trung kiểm duyệt từng mẫu, nhật ký kiểm toán nhân viên), `/mlops` (đối chứng V0 vs V6, G4 Reject → Champion giữ nguyên, Promote → Champion thay đổi, modal dữ liệu huấn luyện bổ sung MLflow & hộp thông báo) với 0 lỗi JS.
6. **Compose validation:** Kiểm tra cú pháp `compose.yaml`, `compose.demo.yaml`, `compose.demo-modal.yaml` và `compose.gcp.yaml`.

### Job 2 — `docker-smoke` (chạy sau khi `cpu-tests` đạt)
1. Dựng image `intent-mlops:local` từ `Dockerfile` (bản `python:3.12-slim` kèm vá hệ thống và non-root user `1000:1000`).
2. Khởi chạy stack `mlflow` + `social-care` bằng `compose.demo.yaml` ở chế độ offline (`SOCIAL_CARE_ENABLE_MODAL=0`, `SOCIAL_CARE_ENFORCE_RBAC=1`).
3. Chạy bộ smoke test trực tiếp bên trong container (`python -m pipelines.smoke_social_care --base-url http://127.0.0.1:8010`) xác nhận RBAC, bình luận song ngữ, đặt chỗ SQLite, và `/metrics` Prometheus.
4. Quét lỗ hổng container bằng **Trivy (`aquasec/trivy:0.67.2`)**, chặn mọi lỗ hổng `HIGH`/`CRITICAL` có bản vá (`--ignore-unfixed --exit-code 1`).

### Job 3 — `secret-scan`
- Chạy **Gitleaks (`zricethezav/gitleaks:v8.24.3`)** với cấu hình [`.gitleaks.toml`](../.gitleaks.toml) (kế thừa toàn bộ bộ luật mặc định; chỉ allowlist đúng các dòng checksum SHA-256 của manifest tokenizer đã đóng băng và bằng chứng nghiệm thu).

## 2. Chạy lại toàn bộ bước kiểm tra tại máy

```bash
# 1. Lint
.venv/bin/ruff check --config pyproject.toml src apps pipelines tests deploy \
  kaggle/qwen3_4b_continual/qwen3_continual.py \
  kaggle/qwen3_4b_v0_eval/qwen3_v0_eval.py

# 2. Full Pytest (offline CPU)
INTENT_MLOPS_CONFIG=configs/ci_mock.yaml HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/pytest -q -ra

# 3. SQLite WAL hot backup & SHA-256 restore drill
.venv/bin/python -m pipelines.seed_social_care_demo --db /tmp/ci-demo.db --reset --limit 40
.venv/bin/python -m pipelines.backup_social_care backup --demo-db /tmp/ci-demo.db --skip-mlflow --output-dir /tmp/ci-backups --tag ci-drill
.venv/bin/python -m pipelines.backup_social_care verify --bundle /tmp/ci-backups/ci-drill

# 4. Validate Docker Compose configs
docker compose config --quiet
docker compose -f compose.demo.yaml config --quiet
docker compose -f compose.demo.yaml -f compose.demo-modal.yaml config --quiet
PUBLIC_HOST=ci.sslip.io SOCIAL_CARE_SESSION_SECRET=ci-secret docker compose -f compose.gcp.yaml config --quiet

# 5. Docker live smoke (tùy chọn khi có Docker daemon)
docker compose -f compose.demo.yaml build mlflow social-care
SOCIAL_CARE_ENABLE_MODAL=0 SOCIAL_CARE_ENABLE_ONLINE_TRANSLATION=0 SOCIAL_CARE_ENFORCE_RBAC=1 \
  docker compose -f compose.demo.yaml up --no-build --detach --wait --wait-timeout 120
docker compose -f compose.demo.yaml exec -T social-care \
  python -m pipelines.smoke_social_care --base-url http://127.0.0.1:8010
docker compose -f compose.demo.yaml down --volumes --remove-orphans
```

## 3. Tính nguyên tử của Prediction, Review và Idempotency

- `PredictionService` ghi sự kiện OOD và bản ghi review tương ứng trong cùng một transaction SQLite; nếu thao tác ghi review hoặc cập nhật trạng thái lỗi, toàn bộ transaction tự rollback.
- `POST /predict` hỗ trợ header `Idempotency-Key` và lưu biên nhận trong cùng transaction; xem chi tiết tại [`docs/prediction-retry.md`](prediction-retry.md).

Để bảo vệ nhánh chính khi cộng tác hoặc phản biện, cấu hình branch protection với 3 required checks: `cpu-tests`, `docker-smoke`, và `secret-scan`.

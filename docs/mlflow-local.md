# MLflow local cho dự án

MLflow chỉ quản lý experiment, metrics, model bundle và alias `candidate`/`champion`.
Request online, review queue, monitoring window và retrain decision vẫn nằm trong SQLite vận hành
của hệ thống. Cách tách này tránh biến MLflow thành dependency của đường inference.

## Cấu hình

[`configs/mlflow.yaml`](../configs/mlflow.yaml) sử dụng hoàn toàn tài nguyên local:

- metadata: `runtime/mlflow.db`;
- artifacts: `runtime/mlartifacts/`;
- experiment: `clinc150-continual-qwen3`;
- registered model: `intent-classifier`.

Không cần tài khoản MLflow, cloud database hoặc dịch vụ trả phí.

## V0 baseline

Nhập adapter V0 và bundle prototype-OOD đã tải từ Kaggle:

```bash
.venv/bin/python -m pipelines.manage_mlflow import-v0 --promote
```

V0 là champion khởi tạo của Stage 0 nên không đi qua gate so sánh candidate với champion. Historical
quality-gate artifact vẫn được lưu để audit. Lệnh import dùng SHA-256 của bundle để chống tạo trùng.

Kiểm tra registry mà không cần chạy web server:

```bash
.venv/bin/python -m pipelines.manage_mlflow status
```

## Mở MLflow UI khi cần

Từ thư mục gốc của project:

```bash
.venv/bin/mlflow server \
  --backend-store-uri sqlite:///runtime/mlflow.db \
  --default-artifact-root ./runtime/mlartifacts \
  --host 127.0.0.1 \
  --port 5000
```

Mở `http://127.0.0.1:5000`. Có thể tắt server sau khi xem; database và artifacts vẫn được giữ.

## Continual candidates

Sau khi Kaggle trả candidate bundle, `RetrainingOrchestrator` dùng
`build_model_registry(settings)` với `configs/mlflow.yaml` để:

1. log parameters, metrics và `lineage/metadata.json` vào experiment;
2. lưu candidate bundle vào local artifact store;
3. tạo model version và alias `candidate`;
4. chỉ chuyển alias `champion` sau khi frozen promotion gate pass;
5. gắn champion cũ trạng thái `archived` khi model mới được promote;
6. rollback bằng cách chuyển alias về model version trước.

Kaggle không gọi ngược vào MLflow local. Quy trình miễn phí là submit job, tải bundle về local,
validate contract rồi mới ghi vào MLflow.

Với vòng chạy Stage 1 thăm dò, nhập training trước rồi gắn quyết định paired evaluation:

```bash
.venv/bin/python -m pipelines.manage_mlflow import-continual \
  --bundle runtime/kaggle/qwen3-v1-r10/qwen3_continual_bundle
.venv/bin/python -m pipelines.manage_mlflow import-decision \
  --bundle runtime/kaggle/qwen3-v1-r10/qwen3_continual_bundle \
  --promotion runtime/promotion/v1-development
```

Hai bước sử dụng cùng training run. Bước đầu chỉ có các metric `validation.*`; bước sau
thêm chỉ số old/new/OOD, khoảng tin cậy, evidence G1–G5 và model version. Candidate bị
reject vẫn được lưu với lý do. Hash adapter và evidence được kiểm tra trước khi nhập;
nhập lại cùng quyết định không tạo phiên bản trùng. Quyết định development không tự
đổi alias `champion`.

API `/models`, `/models/registry` và `/dashboard/state` đọc registry được cấu hình.
Dùng `configs/stream_runtime.yaml` để xem stream thật cùng MLflow. `/models/current`
biểu diễn model đã triển khai; một champion trong MLflow không đồng nghĩa với việc
đã có endpoint Qwen chạy trực tuyến. Xem [vòng thực nghiệm thật](real-stream-experiment.md).

## Dữ liệu cần log cho mỗi candidate

- source/parent model version;
- champion/candidate version và promotion comparison ID;
- data/schema/replay version;
- QLoRA parameters;
- bundle, dataset và policy SHA-256;
- Old/New/OOD/serving metrics;
- threshold và detector version;
- promotion/retrain decision artifact.

Không ghi raw request text vào MLflow.

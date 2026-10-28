# CI CPU và Docker mock

Workflow `.github/workflows/ci.yaml` chạy khi push, mở/cập nhật pull request hoặc
chạy thủ công trong GitHub Actions. Chỉ cần quyền đọc repository; không cần secret.

## Phạm vi

1. Python 3.12, PyTorch CPU và các thư viện để chạy test API, registry MLflow cục bộ,
   dashboard, quality gate, contract artifact, checkpoint và rollback.
2. Ruff kiểm tra `src`, `apps`, `pipelines`, `tests`, `deploy`, dùng cấu hình dự án.
   Notebook Kaggle và thư mục kết quả nghiên cứu nằm ngoài phạm vi lint ứng dụng.
3. Toàn bộ `pytest`; các test cần checkpoint thực cục bộ vẫn có điều kiện bỏ qua
   sẵn trong test. Test đóng gói V0 dùng bundle tổng hợp trong thư mục tạm, không
   cần tải adapter thật. File weights/parquet tổng hợp chỉ dùng kiểm tra đóng gói,
   không chứng minh chất lượng mô hình hay khả năng nạp weights.
4. Kiểm tra cấu hình Compose, build `Dockerfile.assistant`, chờ `/health`, rồi gọi HTTP
   thật để kiểm tra prediction known/OOD → lưu event → hàng đợi review → xác nhận
   nhãn. Kiểm tra thêm retry giữ nguyên kết quả, mã trùng với nội dung khác trả 409,
   input rỗng trả 422 và lineage model/schema. Cùng image đó chạy thêm Assistant
   để kiểm tra intake, phân quyền sở hữu, ticket và feedback/retry.
5. Trivy chặn image có lỗ hổng HIGH/CRITICAL. Lưu image và bằng chứng kiểm thử làm
   artifact để triển khai đúng phiên bản đã kiểm tra.
6. Gitleaks quét secret trong mã nguồn. `.gitleaks.toml` kế thừa toàn bộ rule mặc định;
   chỉ bỏ qua các dòng checksum SHA-256 đúng tên trường và đúng file manifest/bằng chứng
   đã xác minh. Không bỏ qua cả thư mục cấu hình hay tắt rule phát hiện API key.

Job Docker chỉ chạy sau khi job CPU thành công. `compose.ci.yaml` chạy API và Assistant
mock riêng biệt, dùng `/tmp` trong container, filesystem gốc chỉ đọc, không mount dữ liệu máy,
không mở port ra máy và không có mạng ngoài. Smoke test chạy bên trong container
qua loopback và từ chối gọi prediction nếu backend không phải mock/môi trường CI.
Container được dọn sau khi kiểm tra, kể cả khi lỗi.

## Image ứng dụng và bản vá hệ thống

`Dockerfile.assistant` dùng Wolfi, khóa base image bằng digest và giữ Python 3.12.
Nền này dùng glibc nên giữ khả năng cài các wheel NumPy/Pandas/PyArrow hiện tại.
Ngày 2026-10-27, image Debian mới nhất còn các cảnh báo HIGH chưa có bản vá trong
kho ổn định, dù kiểm thử ứng dụng đã đạt; chuyển nền giúp sử dụng các gói hệ thống
đã vá mà không trộn kho Debian unstable vào production.

Pip chỉ dùng trong lúc build, kiểm tra dependency rồi gỡ khỏi virtualenv chạy
ứng dụng cùng các thư viện vendored của nó. Cập nhật ứng dụng bằng cách build image
mới, không cài thêm package trực tiếp trong container đang chạy.

CI vẫn chặn **mọi HIGH/CRITICAL**, kể cả lỗi chưa có bản vá: không dùng
`--ignore-unfixed`, không có ngoại lệ CVE và không bỏ qua lỗi quét. Kết quả chỉ áp
dụng cho image cụ thể và dữ liệu lỗ hổng tại thời điểm quét; không khẳng định image
sẽ luôn không có lỗ hổng. Bằng chứng và image trong artifact gắn với cùng lần build.

## Image HTTPS

Workflow `https.yaml` build và quét `Dockerfile.https` độc lập, kiểm tra Caddyfile,
rồi lưu image cùng image ID và báo cáo trong artifact `https-image-and-evidence`.
Caddy 2.11.7 được build bằng Go 1.27.3 với `golang.org/x/net` 0.60.0; dependency
được khóa trong `deploy/https/go.mod` và `go.sum`. Image chạy chỉ chứa binary
Caddy và Wolfi, không chứa compiler. Các bản Caddy đóng sẵn được kiểm tra ngày
2026-10-27 còn HIGH, nên không dùng chúng cho bản cloud này.

Gate HTTPS vẫn chặn mọi HIGH/CRITICAL, kể cả lỗi chưa có bản vá. Thay proxy
không yêu cầu build lại image ứng dụng đã qua CI. Trước phát hành, chạy thêm
`pipelines.luma_https_evidence` với `--caddy-image` bất biến để kiểm tra TLS,
phân quyền, WebSocket, restart và thu hồi phiên trên đúng cặp image.

## Chạy lại trên máy

Từ thư mục gốc, trong môi trường Python 3.12 dành cho kiểm thử:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/ci.txt -e '.[dev,mlflow,dashboard,modal]'
python -m pip check
ruff check --config pyproject.toml src apps pipelines tests deploy
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q
docker compose config --quiet
docker compose -f compose.ci.yaml up --build --detach --wait --wait-timeout 120
docker compose -f compose.ci.yaml exec -T api python -m pipelines.smoke_api
docker compose -f compose.ci.yaml exec -T assistant python -m pipelines.smoke_assistant --output /tmp/luma-report
docker compose -f compose.ci.yaml down --volumes --remove-orphans
```

Các dependency trực tiếp của CI được ràng buộc qua `requirements/ci.txt` và
`requirements/docker.txt`; đây chưa phải lockfile đầy đủ cho dependency gián tiếp.
Workflow dùng cách cấu hình Python/cache theo [GitHub Actions Python guide](https://docs.github.com/en/actions/tutorials/build-and-test-code/python).

## Tính nguyên tử của prediction và review

`PredictionService` ghi event OOD và review tương ứng trong cùng transaction SQLite.
Inference và tính OOD score hoàn tất trước khi mở transaction. Nếu INSERT review
hoặc UPDATE trạng thái event lỗi, cả event lẫn review đều rollback.
`test_review_failure_rolls_back_prediction_and_allows_clean_retry` dùng SQLite trigger
chủ động gây lỗi ở cả hai điểm và kiểm tra dữ liệu đã commit bằng repository mới.
Đường batch replay vẫn có thể lưu prediction riêng và chọn review theo cửa sổ sau.

`/predict` hỗ trợ `Idempotency-Key` và lưu biên nhận trong cùng transaction với
prediction/review. Test bao gồm mất phản hồi sau commit, restart, request đồng thời,
claim hết hạn và lỗi ghi biên nhận. Xem [quy ước retry](prediction-retry.md).

## Chưa bao gồm

- Tối ưu khóa/checkpoint của Modal demo, đo p50/p95 và benchmark GPU/vLLM.
- CD, đẩy image lên registry, triển khai AWS hoặc tự động promote model.

Workflow được kích hoạt bởi push, pull request hoặc chạy thủ công. Kết quả chính thức
là trạng thái của lần chạy trên GitHub Actions gắn với commit đã push; kết quả local
không thay thế trạng thái này. Các kiểm thử nghiên cứu cần checkpoint riêng được skip
khi checkout không có artifact đó; CI không tải model hay gọi GPU.

Với mục tiêu chặn merge khi CI lỗi, quản trị repository cần chọn `cpu-tests` và
`docker-smoke` và `secret-scan` làm required status checks trong branch protection/ruleset.

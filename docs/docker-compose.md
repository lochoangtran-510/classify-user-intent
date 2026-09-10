# Chạy hệ thống bằng Docker Compose

Ba dịch vụ CPU chạy local; GPU V0 vẫn thuộc Modal. Compose không deploy Modal,
không gọi GPU lúc khởi động và không tự chạy stream hoặc training.

## Khởi động

Chạy lệnh từ **thư mục gốc dự án** (nơi có `compose.yaml`):

```bash
docker compose up -d --build --wait
```

| Dịch vụ | Địa chỉ trên máy | Địa chỉ trong mạng Compose |
| --- | --- | --- |
| Streamlit | http://127.0.0.1:8501 | dashboard:8501 |
| FastAPI / Swagger | http://127.0.0.1:8001/docs | api:8000 |
| MLflow | http://127.0.0.1:5001 | mlflow:5000 |

Các cổng chỉ mở trên localhost. API chờ MLflow healthy; dashboard chờ API healthy.
`configs/docker_runtime.yaml` trỏ registry tới `http://mlflow:5000`; dashboard gọi
`http://api:8000`. Dịch vụ không dùng `localhost` để gọi sang container khác.

Nếu đang chạy các dịch vụ bằng Python local, dừng chúng trước khi dùng cùng cổng.
Có thể đổi cổng, ví dụ `API_PORT=8011 DASHBOARD_PORT=8511 MLFLOW_PORT=5011 docker compose up -d --wait`.
Container chạy với UID/GID 1000 mặc định. Nếu tài khoản Linux dùng ID khác, chạy với
`LOCAL_UID=$(id -u) LOCAL_GID=$(id -g) docker compose up -d --build --wait` và dùng cùng
giá trị trong các lệnh Compose sau đó.

## Demo không cần Modal

Trên dashboard, vào **Luồng request**, chọn **Batch Kaggle có sẵn**, đặt tối đa 1.300
câu và bắt đầu. Hoặc chạy bằng client bên trong API container:

```bash
docker compose exec api python -m pipelines.run_stream_demo \
  --api http://127.0.0.1:8000 --mode batch --rate 100 --limit 1300
```

Phiên mới có thư mục riêng và được ghi vào cùng MLflow registry. Đây là phát lại
prediction đã có, không phải đo tốc độ GPU. Dữ liệu CLINC trong Git chưa đủ để chạy
demo này trên một bản clone mới: cần khôi phục bundle prediction trong
`runtime/kaggle/qwen3-stream/qwen3_stream_bundle/` và schema V0 tại
`runtime/modal/v0/label_schema.json` để tạo snapshot. Máy dự án hiện đã có các artifact này.

## Bật suy luận Modal khi cần

Chỉ dùng sau khi app `intent-v0-inference` đã được deploy. Cấu hình xác thực được mount
read-only vào **API**, không vào dashboard hoặc image:

```bash
docker compose -f compose.yaml -f compose.modal.yaml up -d --build --wait
```

Mặc định đọc `~/.modal.toml`; có thể đặt `MODAL_CONFIG_FILE` thành đường dẫn file khác.
Không dán token vào YAML hay Git. Khi thực sự chọn **GPU Modal từng câu** hoặc gửi
request nhập tay thì mới gọi dịch vụ GPU. File Compose mặc định không cấp credential.
Khi dùng cấu hình Modal, thêm cùng hai tham số `-f` vào các lệnh quản lý Compose.

## Dữ liệu và tắt–mở lại

| Thư mục trên máy | Vai trò | Container sử dụng |
| --- | --- | --- |
| `runtime/` | SQLite, MLflow artifacts, các phiên stream, snapshot và kết quả cũ | API và MLflow, đọc/ghi |
| `data/` | CLINC, public stream, oracle local, dữ liệu replay | Chỉ API, read-only |
| `artifacts/` | Artifact model do pipeline local tạo | API, đọc/ghi |

Dashboard chỉ đọc/gửi thao tác qua API, không mount database hoặc oracle.
Build context dùng danh sách cho phép: không gồm `.venv`, `.git`, runtime, dữ liệu,
trọng số, tài liệu cá nhân hoặc thông tin đăng nhập. Các thư viện runtime trực tiếp
được ghim phiên bản trong `requirements/docker.txt`; image không cài Torch/QLoRA.

Trước khi tắt khi đang có stream, bấm **Dừng stream** và đợi `STOPPED` hoặc
`COMPLETED` để lưu báo cáo và MLflow. Sau đó:

```bash
docker compose down
docker compose up -d --wait
```

`down` xóa container và mạng của dự án; các thư mục bind mount ở máy vẫn còn.
Không chạy đồng thời API Python local và API Docker trên cùng runtime. Nếu container
bị tắt đột ngột giữa phiên, lần khởi động sau đánh dấu phiên `INTERRUPTED`; chưa hỗ trợ
resume, cần tạo phiên mới. Compose không tự khởi động lại phiên GPU.

MLflow cũ lưu file URI tuyệt đối. Image dùng đường dẫn dự án từ `${PWD}` làm working
directory, các thư mục dữ liệu được mount vào đúng đường dẫn đó trong container.
Nhờ vậy không cần sửa database, quyết định có hash hoặc lineage cũ. Nếu chuyển thư mục
dự án/máy, phải build lại image; dữ liệu lịch sử có đường dẫn tuyệt đối vẫn cần khôi
phục tại đường dẫn cũ hoặc có bước migration riêng. Không coi việc copy riêng SQLite
là đủ: cần sao lưu cả artifact, snapshot và bằng chứng đi kèm.

## Kiểm tra và chẩn đoán

```bash
docker compose ps
docker compose logs --tail 80 api mlflow dashboard
```

Healthcheck xác nhận dịch vụ HTTP đang trả lời, không chứng minh GPU Modal đang sẵn
sàng. Lỗi app Modal đã dừng hoặc thiếu credential chỉ xuất hiện khi gọi inference;
batch replay và xem kết quả cũ vẫn hoạt động.

## Kết quả kiểm tra ngày 10/09/2026

- Build và khởi động cả ba dịch vụ thành công; tất cả healthcheck đạt.
- Replay trong API container: phiên `20260910T152820-3ec60eb2`, 1.300 request,
  500 review, snapshot 9 intent mới / 80 mẫu mới, cùng 925 mẫu replay.
- MLflow qua HTTP ghi run `6b2c00d6f82d46e1bc2bcc9a38f4e7eb`; đọc lại được artifact.
- Sau `docker compose down` và `docker compose up -d --build --wait`, session ID,
  run ID, số request/review và SHA-256 của cả 7 file snapshot đều khớp trước khi tắt.
- 14 run có sẵn trước kiểm tra được giữ lại; alias model không đổi và dashboard đọc
  được cả hai quyết định đánh giá V1 trước đó.
- Dashboard đã được kiểm tra trong trình duyệt. Đã sửa lệnh khởi động thành
  `python -m streamlit` để import được package `apps` trong image.
- Kiểm tra dependency bằng `pip check` đạt. Không cài Torch hoặc copy `.venv`;
  API mặc định không có credential Modal. Không gọi GPU trong lần kiểm tra này.

Bằng chứng: `runtime/docker-verification/persistence-passed.json`. Bản sao SQLite
trước khi khởi động Compose và danh sách run ban đầu nằm trong cùng thư mục này.
Các file runtime không được commit vào Git. Chưa kiểm tra inference GPU từ container;
cần bật app Modal và dùng cấu hình credential tùy chọn khi thực hiện mốc đó.

Tham khảo: [thứ tự khởi động Compose](https://docs.docker.com/compose/how-tos/startup-order/),
[MLflow tracking server và artifact](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/).

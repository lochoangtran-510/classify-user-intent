# Dashboard Streamlit

Dashboard chạy riêng với FastAPI. Toàn bộ dữ liệu được đọc qua API; giao diện không đọc
trực tiếp SQLite, không giữ model GPU và không tự khởi chạy training khi trang cập nhật.

## Chạy local

Tại thư mục gốc project, cài một lần:

```bash
.venv/bin/pip install -e '.[dashboard,mlflow]'
```

Terminal 1 — backend với dữ liệu thực nghiệm đã có:

```bash
INTENT_MLOPS_CONFIG=configs/stream_runtime.yaml \
  .venv/bin/uvicorn apps.api.main:app --host 127.0.0.1 --port 8001
```

Terminal 2 — giao diện:

```bash
.venv/bin/python -m streamlit run apps/dashboard/streamlit_app.py
```

Mở http://127.0.0.1:8501. Các tiến trình cần tiếp tục chạy trong lúc sử dụng.
`http://127.0.0.1:8001/dashboard` chuyển tới Streamlit; giao diện HTML cũ nằm tại
`/dashboard/legacy`. MLflow UI là dịch vụ riêng: [cách mở](mlflow-local.md).

## Bốn trang

- **Tổng quan:** tổng request/review, cửa sổ OOD, confidence, champion/candidate và thời
  điểm yêu cầu retrain đầu. Chỉ số cập nhật mỗi 2 giây khi trang mở.
- **Luồng request:** tìm nội dung hoặc intent, lọc Known/OOD trên 300 request gần nhất.
  Form gửi request và chạy monitoring chỉ bật khi backend hỗ trợ; không gửi lại POST
  theo nhịp tự làm mới. Request mới lưu latency; bản ghi cũ/batch chưa đo thì để trống.
  Cấu hình Modal có phát/dừng stream, đổi tốc độ và tải báo cáo phiên.
- **Review:** xem tối đa 1.000 mẫu gần nhất, nội dung, nhánh audit/discovery và nhãn.
  Backend online/mock có form xác nhận nhãn; form không tự refresh trong lúc nhập.
  Chế độ batch khóa gán nhãn thủ công để giữ protocol oracle trễ.
- **Thực nghiệm & model:** bảng old/new/OOD, từng gate, khoảng tin cậy OOD, trạng thái
  model registry và liên kết run MLflow. FastAPI chỉ trả quyết định khi SHA-256 khớp
  `completion.json` trong runtime được cấu hình. Kết quả development được phân biệt
  với validation và không tự chuyển champion.

## Cấu hình

- `INTENT_API_URL`: API backend, mặc định `http://127.0.0.1:8001` (đặt khi chạy Streamlit).
- `INTENT_MLFLOW_UI_URL`: MLflow UI, mặc định `http://127.0.0.1:5000`.
- `INTENT_DASHBOARD_URL`: đích chuyển hướng `/dashboard`, mặc định `http://127.0.0.1:8501`
  (đặt khi chạy FastAPI).
- `.streamlit/config.toml`: màu sắc, cổng và địa chỉ lắng nghe local.

Dùng `configs/mlflow.yaml` thay `configs/stream_runtime.yaml` nếu cần thử thao tác với
mock. Giao diện sẽ gắn nhãn DEMO; không trình bày kết quả mock là inference Qwen.
Khi mất kết nối API, dashboard hiển thị lỗi, không thay bằng dữ liệu giả.

`configs/stream_runtime.yaml` vẫn đọc kết quả batch trên Kaggle. Dùng
`configs/modal_runtime.yaml` cho inference Qwen V0 + detector từng câu và stream có điều
khiển; xem [Modal realtime](modal-realtime.md). Cả hai chế độ stream đều phát lại CLINC,
không phải dữ liệu người dùng thật.

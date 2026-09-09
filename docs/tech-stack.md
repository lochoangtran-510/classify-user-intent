# Tech stack chính thức của dự án

## Stack đã chọn

| Lớp | Công nghệ | Vai trò |
|---|---|---|
| Ngôn ngữ | Python 3.11+ | Toàn bộ data, inference, evaluation và orchestration |
| API | FastAPI + Uvicorn | `/predict`, monitoring, review và dashboard state |
| Dashboard | Streamlit + FastAPI | Giao diện Python riêng trên cổng 8501, đọc API cổng 8001; chạy local miễn phí |
| Model | Qwen3-4B-Instruct-2507 | Backbone phân loại intent bằng constrained generation |
| Fine-tuning | QLoRA/PEFT 4-bit | Adapter nhỏ, phù hợp Kaggle 2×T4 |
| OOD | Prototype distance + threshold version | Reject intent ngoài phạm vi và kích hoạt review |
| Training compute | Kaggle private kernel qua API | Batch train/evaluate miễn phí theo quota tài khoản |
| Operational DB | SQLite WAL | Event, review, monitoring, retrain job và model lineage |
| Dataset/artifact | JSON/JSONL/Parquet + SHA-256 | Contract rõ, kiểm tra leakage và tái lập thí nghiệm |
| Registry | Local JSON; MLflow optional | Candidate/champion metadata và rollback |
| Testing | Pytest + Ruff | Regression test và kiểm tra chất lượng code |

## Phân chia local và Kaggle

Local chạy các phần nhẹ và cần phản hồi liên tục:

- FastAPI/dashboard;
- stream simulation;
- SQLite, monitoring và review;
- retrain/promotion decision;
- sensitivity analysis và artifact validation.

Kaggle chỉ chạy các phần cần GPU:

- QLoRA training;
- inference/evaluation batch của Qwen3-4B;
- xuất adapter, predictions, metrics và manifest.

Kaggle không được dùng như API production luôn bật. Local process có thể dừng sau khi submit job.

## Những thứ chưa cần đưa vào KLTN

- Kubernetes, Kafka và Airflow;
- cloud database hoặc object storage trả phí;
- paid inference endpoint;
- microservices tách nhỏ;
- frontend framework riêng;
- DVC/MLflow server bắt buộc.

Các công nghệ này có thể ghi ở phần future work. Với một người triển khai và mục tiêu zero-cost,
chúng làm tăng vận hành nhưng không giúp trả lời câu hỏi nghiên cứu chính.

## Hai chế độ demo

Backend được chọn qua `INTENT_MLOPS_CONFIG`. Hướng dẫn Streamlit dùng
`configs/stream_runtime.yaml` để xem batch thật; backend `mock` chỉ phục vụ demo:

- hành vi xác định, nhanh và không dùng GPU;
- cho phép nhìn request, OOD, monitoring và review queue;
- nút mock retrain ở giao diện legacy chạy `FakeTrainingBackend`, không thể submit Kaggle;
- kết quả demo không được dùng làm số liệu luận văn.

Khi đổi cấu hình sang `openai_compatible`, inference có thể gọi model endpoint thật. Các job QLoRA
thật vẫn được submit bằng Kaggle runner riêng và chỉ được promote sau frozen policy gates.

## Quyết định kiến trúc

Đây là modular monolith, không phải microservices. Các module có contract và artifact riêng nhưng
chạy trong cùng Python project. Cách này phù hợp KLTN vì dễ debug, chạy được trên laptop, không tốn
phí và vẫn chứng minh được monitoring, retraining, promotion, lineage và rollback.

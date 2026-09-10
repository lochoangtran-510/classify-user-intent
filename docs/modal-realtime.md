# V0 inference trên Modal và stream demo

## Kiến trúc đang chạy

Streamlit → FastAPI local → phương thức Modal có xác thực → Qwen3 V0 + prototype detector.
Kết quả quay về local để lưu SQLite, monitoring, review trễ, policy và snapshot.

Modal app: `intent-v0-inference`, class `V0Classifier`, method `predict`.
Đây là phương thức riêng tư qua Modal SDK; HTTP API cho người dùng là `/predict` của
FastAPI local. Không có endpoint GPU công khai không xác thực. Dashboard tự refresh chỉ
đọc dữ liệu; không gọi GPU nếu người dùng không gửi câu hoặc bắt đầu phiên live.

Môi trường GPU được đóng gói bằng `modal.Image` trong `deploy/modal_v0.py`:
Python 3.12, Torch 2.8.0, Transformers 4.57.1, PEFT 0.18.1, Accelerate 1.10.1,
BitsAndBytes 0.48.2 và Safetensors 0.6.2. Không cài Torch vào máy local.
Một GPU T4, tối đa một container, không duy trì container tối thiểu, scaledown sau
60 giây không có request. HF cache nằm trong Modal Volume `intent-v0-hf-cache`.
Giới hạn này kiểm soát số container; không thay thế giới hạn chi tiêu của workspace.

Base model giữ nguyên revision đã chạy Kaggle. Adapter, tokenizer, prototype, schema
và threshold có SHA-256 trong `configs/modal_v0_manifest.json`. Chỉ gói phục vụ model
được upload; không upload oracle, tập train/test, database, token hay cả repository.
Decoder dùng cùng prompt, constrained known-label generation, constrained P(oos) và
cosine distance của embedding tại token cuối prompt như evaluation trên Kaggle.

## Chuẩn bị và triển khai

Từ thư mục gốc dự án:

```bash
.venv/bin/pip install -e '.[dashboard,mlflow,modal]'
.venv/bin/python -m modal setup
.venv/bin/python -m pipelines.prepare_modal_v0
.venv/bin/python -m modal deploy deploy/modal_v0.py --env main
.venv/bin/python -m pipelines.check_modal_v0
```

`prepare_modal_v0` cần các bundle V0, detector và stream đã tải từ Kaggle trong
`runtime/kaggle/`. Nó kiểm tra hash nguồn trước khi tạo `runtime/modal/v0` và manifest.
Tài khoản được lưu ngoài repo ở `~/.modal.toml`; không sao chép token vào cấu hình hoặc Git.
Lệnh kiểm tra cuối thực sự gọi GPU ba lần, lưu `runtime/modal/smoke.json`.
Đây là kiểm tra tương thích kết quả, không phải benchmark chất lượng hay throughput.

## Chạy API và giao diện

Terminal 1:

```bash
INTENT_MLOPS_CONFIG=configs/modal_runtime.yaml \
  .venv/bin/uvicorn apps.api.main:app --host 127.0.0.1 --port 8001
```

Terminal 2:

```bash
.venv/bin/python -m streamlit run apps/dashboard/streamlit_app.py
```

Mở <http://127.0.0.1:8501>, chọn **Luồng request**.

- Khi không xem phiên stream, nhập một câu tiếng Anh và bấm **Gửi request** để gọi V0 thật.
- Chọn **Batch Kaggle có sẵn** để phát prediction đã tính trước; không dùng GPU.
- Chọn **GPU Modal từng câu** để tính prediction khi mỗi câu đến.
- Đặt số câu (tối đa 2.000 câu Stage 1), tốc độ rồi bấm **Bắt đầu phiên mới**.
- Có thể đổi tốc độ hoặc dừng. Dừng chờ câu đang suy luận hoàn tất rồi lưu báo cáo.
- Khi kết thúc, tải báo cáo JSON; bấm **Quay về request nhập tay** để rời phiên đang xem.

Mỗi phiên có thư mục riêng `runtime/modal/live/sessions/<session-id>/`. Dữ liệu thực
nghiệm cũ `runtime/experiments/stream-v1-development` được giữ nguyên. Trang thực nghiệm
đọc các quyết định V1 đã hoàn tất thông qua `experiment_reference` trong cấu hình.

Cũng có thể điều khiển qua CLI:

```bash
.venv/bin/python -m pipelines.run_stream_demo --mode batch --rate 100 --limit 2000
.venv/bin/python -m pipelines.run_stream_demo --mode live --rate 2 --limit 300
```

CLI gửi lệnh bắt đầu qua FastAPI; worker trong API đọc từng dòng public stream rồi gọi
inference. Nó không gửi sẵn toàn bộ prediction qua HTTP và không phải bài đo tải nhiều
client đồng thời. API điều khiển gồm `/stream/start`, `/stream/status`, `/stream/stop`,
`/stream/rate`, `/stream/close`. Chỉ chạy **một worker Uvicorn** cho demo này.

## Protocol và giới hạn

- Nguồn dữ liệu là CLINC phát lại, không phải người dùng thật. Timestamp lưu trong demo
  là thời điểm tiếp nhận local; thứ tự mẫu và độ trễ oracle vẫn tính theo arrival sequence.
- Giữ policy development hiện tại: cửa sổ 250, budget review 100, có discovery và random
  audit; không đổi ngưỡng để tạo kết quả đẹp. Chờ toàn bộ cohort được chọn đủ độ trễ mới
  giải phóng nhãn. Cấm gán nhãn tay hoặc gọi monitoring thủ công khi đang xem phiên stream.
- Dùng chung bộ xử lý policy với replay đã kiểm chứng. Khi có `RETRAIN_REQUEST`, tạo
  confirmed rows và snapshot gồm mẫu mới + replay cũ, lưu job `SNAPSHOT_READY`. Chưa tự
  gửi job training lên Kaggle, chưa đổi champion.
- Xử lý tuần tự có backpressure: tốc độ đặt là trần; GPU chậm thì không dồn một hàng đợi
  request không giới hạn. Đây không phải cam kết thời gian thực cứng.
- Lỗi inference làm phiên dừng và lưu phần bằng chứng đã hoàn thành. Không thay bằng
  mock, không tự phát lại request bị lỗi. Khi API khởi động lại, phiên dang dở được đánh
  dấu `INTERRUPTED`; tạo phiên mới, không giả lập tiếp tục từ checkpoint chưa có.
- `latency_ms` đo từ trước khi gọi Modal tới lúc nhận kết quả, gồm chờ/container/network.
  `server_latency_ms` chỉ đo xử lý trong GPU container. `cold_start` đánh dấu request đầu
  của container; báo cáo tính p50/p95 trên các request còn lại. Bản ghi lịch sử không có
  đo latency được để trống. Confidence là P(known scope), không phải xác suất đúng intent.
- Khi hoàn tất, `summary.json`, `report.md`, các bằng chứng review/policy và snapshot
  (nếu có) được giữ local. MLflow lưu summary, policy và settings, không upload nội dung
  request. Lỗi MLflow hiển thị riêng, không xóa bằng chứng local.

## Kiểm tra thực tế ngày 09/09/2026

Ba câu qua Modal đều khớp known label với bản Kaggle. Chênh lệch OOD score lớn nhất
0,00015045. Request đầu, bao gồm cold start và tải model, mất 118,41 giây; hai request
sau mất 1,84 và 1,20 giây (cả lượt đi về). Không suy ra p95 từ ba mẫu này.

Phiên batch qua API `20260909T160803-6453b786` tự dừng ở request 1.300, trả 500 nhãn
review, tạo snapshot tại `runtime/modal/live/sessions/20260909T160803-6453b786/snapshot`.
MLflow run: `42cb2e60fad64d329fb3dc548e7c5535`. Đây là kiểm tra pipeline bằng prediction
có sẵn, không tính tốc độ batch này là tốc độ inference GPU.

### Mốc tạm dừng và công việc tiếp theo

Phiên GPU thật `20260909T160840-f7e0e5d6` đã dừng theo yêu cầu ở **191 câu**, trạng thái
`STOPPED`, không có lỗi inference. MLflow run: `943ab615552144ce8e9fdc0172f91990`.
Một request cold start mất 104,26 giây; 190 request warm có latency đi về p50 1,315 giây
và p95 1,828 giây. Tốc độ toàn phiên, gồm cold start, là 0,524 request/giây.
Đây là kết quả một phiên tuần tự, không phải benchmark tải đồng thời.

Phiên này chưa đủ cửa sổ 250 câu nên chưa chọn/trả nhãn review và chưa tạo snapshot.
Bằng chứng được giữ trong `runtime/modal/live/sessions/20260909T160840-f7e0e5d6/`;
runtime, trọng số và thông tin đăng nhập không được đưa lên Git.

Kiểm tra code trước khi tạm dừng: toàn bộ 87 test đã qua; sau khi bổ sung một test giao
diện, nhóm 4 test Streamlit đã qua. Chưa chạy lại toàn bộ suite với test bổ sung đó.

Hai việc kiểm tra phiên GPU 300 câu và dashboard đã hoàn tất ngày 10/09/2026 như dưới đây.
Docker Compose cho API, Streamlit và MLflow local đã triển khai và kiểm tra tắt–mở lại
ngày 10/09/2026; xem [hướng dẫn và bằng chứng](docker-compose.md).

## Phiên GPU hoàn chỉnh ngày 10/09/2026

Phiên `20260910T021634-414bfdb0` hoàn tất **300 request suy luận thật trên Modal**,
không có lỗi inference cuối cùng trả về API. Có một lần Modal preemption được nền tảng
tự phục hồi như mô tả dưới đây. MLflow run: `97b1fbc454454b88be7ed414179646a5`.

| Chỉ số | Kết quả |
| --- | ---: |
| Request đã lưu | 300 |
| Review discovery / random audit | 75 / 25 |
| Request bắt đầu chọn 100 mẫu review | 250 |
| Request trả nhãn cho cả nhóm | 299 |
| Nhãn trả sớm / review ngoài tập đã chọn | 0 / 0 |
| Độ trễ nhãn tối thiểu, tính từ khi mẫu đến | 50 request |
| Review intent cũ / OOS thật / intent mới | 83 / 17 / 0 |
| Warm request | 298 |
| Warm latency p50 / p95, cả lượt API–GPU–API | 1,012 / 1,418 giây |
| Request đầu container | 2; 36,49 và 45,46 giây |
| Tổng thời gian / throughput gồm cold start | 396,25 giây / 0,757 request/giây |

Quan sát trực tiếp tại request 250 cho thấy queue có 100 mẫu được chọn nhưng chưa có
nhãn; đến request 299 mới có 100 nhãn. Kiểm tra sau phiên đối chiếu toàn bộ review với
oracle, chronology, tập được chọn và database. Việc đọc oracle để kiểm tra này diễn ra
sau suy luận, không đưa nhãn vào đầu vào GPU. Cửa sổ monitoring đầu ghi nhận OOD 6,4%.

Không có intent mới được xác nhận trong 100 review nên phiên này không yêu cầu retrain
và không tạo snapshot. Snapshot 9 intent mới thuộc phiên **batch 1.300 request** trước
đó, không phải kết quả của phiên GPU 300 câu. Champion vẫn là V0, model version 1 trong
MLflow; không gửi job training hay promote model.

Hai request được dịch vụ đánh dấu đầu container đã được tách khỏi thống kê warm.
Log Modal xác nhận lúc **09:20:18 GMT+7**, container
`ta-01M24HMKMQ7XS7EHSGGAZY8KMR` bị **preemption** (nền tảng thu hồi container) và Modal
tự chạy lại cùng input trên container `ta-01M24HVJE8QB7GC7MWGNTKAYSR`. Request
`evt_000180` bắt đầu lúc 09:20:14,36, mất 45,46 giây cả lượt và vẫn trả prediction thành
công; phần suy luận trong container mới mất 1,14 giây. Database có đủ 300 event ID duy
nhất, không mất hoặc ghi trùng request. Đây là một gián đoạn hạ tầng được phục hồi,
không phải phiên hoàn toàn không có sự cố. `inference_error=null` chỉ phản ánh kết quả
cuối cùng ở phía API; không đếm các lần thực thi bị gián đoạn bên Modal. Cơ chế khôi
phục container của Modal vẫn có thể chạy lại input dù cấu hình `retries=0` cho lỗi hàm.

Không coi p95 warm là p95 của toàn bộ traffic. Đây là demo CLINC phát lại tuần tự, không phải dữ liệu người dùng thật hay
bài kiểm tra tải đồng thời. Tốc độ đặt 2 request/giây là trần, không phải throughput đạt được.

Bằng chứng local nằm tại `runtime/modal/live/sessions/20260910T021634-414bfdb0/`:
`summary.json`, `report.md`, `verification.json`, `observed-progress.jsonl`, selection,
resolved reviews và policy evidence. MLflow đã lưu summary, settings, policy, báo cáo
và audit tổng hợp; không upload nội dung request hoặc nhãn từng mẫu. Tag
`live_review_audit=passed` xác nhận audit hoàn tất.

Trước phiên thành công, phiên `20260910T021348-ec3cb584` thất bại ở 0 request khi Modal
không có app đang triển khai. Bằng chứng lỗi được giữ trong run
`4c0d3258f31748c698f083ef14805bbf`; sau đó triển khai lại app từ artifact đã kiểm tra.
Không thay thế đầu ra GPU bằng mock và không gộp lần lỗi vào số liệu phiên thành công.

Toàn bộ **88 test đạt** trong lần chạy ngày 10/09/2026. Dashboard được kiểm tra cập nhật
số request trong lúc chạy và trạng thái hoàn tất cùng 100 review ở cuối phiên.

Tài liệu nền tảng: [Modal lifecycle](https://modal.com/docs/guide/lifecycle-functions),
[gọi dịch vụ đã triển khai](https://modal.com/docs/guide/trigger-deployed-functions),
[giới hạn chi tiêu](https://modal.com/docs/guide/budgets).

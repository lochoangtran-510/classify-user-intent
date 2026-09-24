# Demo online trên Modal

Ngày triển khai: 24/09/2026. Workspace: `lochoangtran-510`, environment: `main`.

- Dashboard: https://lochoangtran-510--intent-thesis-demo-dashboard.modal.run
- API: https://lochoangtran-510--intent-thesis-demo-api.modal.run
- App CPU: `intent-thesis-demo`.
- Model: `intent-candidate5-inference`, champion registry v5, 107 intent.

## Truy cập và chi phí

Mật khẩu dashboard nằm trong `runtime/modal/demo-access/ACCESS.md` trên máy chủ sở hữu.
Token API nằm trong `runtime/modal/demo-access/secrets.json`; không đưa hai file này lên Git.
Modal Secret `intent-thesis-demo-auth` cấp thông tin xác thực cho hai web service.
API từ chối request thiếu/sai Bearer token, kể cả health và tài liệu API.
Dashboard yêu cầu mật khẩu trước mọi lần đọc API; đăng xuất xóa session.

Đã xác minh giao diện Usage & Billing: tổng usage 1,39 USD, credits 30 USD/tháng,
tiền thực trả 0 USD trước smoke test. Đã hạ workspace usage limit từ 42,50 xuống
30 USD; giới hạn này tính trước credits. Đây không phải cam kết usage miễn phí
vĩnh viễn: cần kiểm tra lại credit mỗi chu kỳ và giữ dữ liệu dưới quota lưu trữ.

Tất cả function có `min_containers=0`, `max_containers=1`. CPU scale down window
15 giây, GPU 60 giây. Dashboard cloud không polling định kỳ. WebSocket khi tab
còn mở có thể giữ container hoạt động; đóng tab sau khi dùng. Cold start vẫn
tiêu thụ compute. Không chạy cron hoặc training trong bản triển khai này.

## Dữ liệu bền vững

Đây là phiên demo riêng, không chuyển hoặc sửa dữ liệu thực nghiệm tại request
3.046. `prepare_modal_demo` xuất metadata champion có kiểm chứng từ MLflow local.
Registry online là bản xuất local JSON, **không phải MLflow server online**.

Mỗi thao tác API:

1. Lấy mutex nguyên tử bằng Modal Dict `intent-thesis-demo-writer`.
2. Reload Volume `intent-thesis-demo-state`; xác minh SHA-256 của checkpoint.
3. Khôi phục vào thư mục tạm; mở SQLite trên ổ cục bộ.
4. Chạy thao tác; với thao tác ghi thành công, tạo SQLite backup nhất quán.
5. Commit bộ checkpoint bất biến rồi commit con trỏ `current.json`.
6. Chỉ trả kết quả thành công sau khi commit hoàn tất; giải phóng mutex.

Giữ lại các generation để khôi phục; chưa tự xóa checkpoint. Phù hợp demo lưu
lượng thấp, không thiết kế cho tải lớn. Request POST hỗ trợ `Idempotency-Key`:
gửi lại cùng key/body trả receipt cũ; cùng key khác body bị từ chối. Dashboard
tạo key cho mỗi lần gửi form. HTTP timeout ở client có thể xảy ra sau commit;
API client phải giữ nguyên key khi retry để tránh tạo một sự kiện mới.

Stream thực nghiệm, fake retraining và thay champion bị chặn trong HTTP boundary.
File checkpoint khởi tạo ghi rõ `experiment_migrated=false`; không coi checkpoint
demo là bằng chứng đã tiếp tục thực nghiệm 3.046.

## Kiểm thử và bằng chứng

- `tests/test_modal_demo.py`: phục hồi SQLite có WAL và checkpoint; lỗi commit;
  checksum hỏng; xác thực; chặn endpoint điều khiển stream/training.
- `tests/test_streamlit_dashboard.py`: thiếu/sai mật khẩu không gọi API.
- Chạy cùng `tests/test_api.py`: 14 tests pass.
- Bằng chứng smoke online: `runtime/modal/demo-access/smoke-before-restart.json`.
- Bằng chứng sau khởi động lại: `runtime/modal/demo-access/smoke-after-restart.json`
  đã được tạo bởi kiểm thử có assertion: 2 events, 1 review đã hoàn tất và
  champion v5 giữ nguyên sau khi toàn bộ container demo cũ đã tự dừng.
- Smoke GPU thật: câu về nhiên liệu trả `gas_type`; câu về quantum entanglement
  được đánh dấu OOD và review thành TRUE_OOS. Gửi lại cùng idempotency key giữ
  nguyên event ID. Đây là smoke demo, không phải số liệu đánh giá luận văn.
- Backup tải về `runtime/modal/demo-access/backup`: 5 file khớp SHA-256,
  SQLite integrity check đạt; checkpoint xác nhận chưa migrate thực nghiệm.
- Chưa kiểm chứng kill tại mọi điểm giữa commit hoặc rollback champion; khóa
  bị bỏ lại khi crash cần phục hồi thủ công theo quy trình dưới đây.

## Khôi phục khi bị ngắt giữa thao tác

Nếu tiến trình bị kill hoặc kết quả commit không chắc chắn, mutex có thể còn giữ.
Hệ thống trả 503 thay vì tự bỏ khóa và chấp nhận hai writer. Không tự xóa mutex
theo tuổi khóa: thao tác cũ có thể còn chạy. Quy trình người vận hành:

1. Dừng app `intent-thesis-demo` và xác nhận không còn container writer.
2. Sao lưu Volume ra máy local; kiểm tra `current.json`, hash và integrity của DB.
3. Chỉ sau khi xác nhận trạng thái hợp lệ mới xóa key `writer` khỏi Dict.
4. Deploy lại cùng cấu hình; kiểm tra số event/review và champion trước khi dùng.

Không rollback code bằng cách ghi đè checkpoint mới nhất bằng seed. Nếu muốn
khôi phục generation cũ, thực hiện ngoại tuyến khi app đã dừng, sau khi sao lưu
generation hiện tại; ghi lại các event có thể mất do rollback dữ liệu.

## Tái triển khai

```bash
.venv/bin/python -m pipelines.prepare_modal_demo
.venv/bin/python -m modal deploy deploy/modal_demo.py --env main
```

Secret cần tạo một lần bằng `modal secret create --from-json` từ file cục bộ.
Không tạo lại token ở mỗi lần deploy. Chỉ redeploy GPU khi deployment bị thiếu
hoặc bundle được đổi có chủ đích; kiểm tra checksum trước khi thực hiện.

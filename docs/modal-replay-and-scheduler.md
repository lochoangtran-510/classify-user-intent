# Replay vận hành và scheduler trên Modal

Ngày 24/09/2026. Đây là kiểm thử tích hợp riêng, không phải kết quả mô hình hay
phần tiếp nối của stream luận văn tại request 3.046.

## Kết quả GPU thật

App `intent-thesis-demo-replay-20260924` dùng Volume/Dict riêng. Cùng champion v5,
cùng cửa sổ monitoring 250 mẫu, ngưỡng OOD-rate 8% với demo online.

- 200 câu từ tập train Stage 0 và 50 lần lặp một câu OOS mô phỏng; không đọc test,
  oracle hoặc stream thực nghiệm để tạo bộ kiểm thử.
- 250/250 prediction lưu bền vững; 55 mục review; OOD-rate 22%.
- Một cửa sổ monitoring phát `HIGH_OOD_RATE` / `DRIFT_ALERT`.
- Một review được hoàn tất với `TRUE_OOS`; 54 mục còn pending.
- Retry POST cùng idempotency key trả nguyên response; không tạo event trùng.
- Sau khi tất cả container cũ về 0, gọi lại API xác minh nguyên 250 event ID,
  counts, review, monitoring window và champion. Không retrain trong app replay.

Bằng chứng local (không chứa thông tin đăng nhập):
`runtime/modal/replay-check-20260924/{plan,before-restart,containers-before-restart,after-restart}.json`.
Đây là restart sau scale-down sạch; không kết luận chịu được crash tại mọi điểm commit.
Cảnh báo là quy tắc tỷ lệ OOD đơn giản; không chứng minh phát hiện mọi loại drift.

## Scheduler demo

`intent-thesis-demo.scheduled_monitor` chạy CPU lúc **09:00 Asia/Ho_Chi_Minh mỗi ngày**.
Không giữ container chờ, không gọi GPU hoặc training. Khi chưa đủ 250 prediction,
hoặc chưa có một cửa sổ 250 mẫu hoàn toàn mới sau lần monitoring trước, bỏ qua.
Khi đủ, lấy cửa sổ demo mới nhất và gọi monitoring qua transaction lưu bền vững.
Key theo tập event ID giúp retry cùng cửa sổ không tạo thêm bản ghi. Tối đa 2 retry
khi lỗi; lỗi khóa lưu trữ không bị bỏ qua. Lịch không xử lý mọi cửa sổ backlog.

Đã chạy thử scheduler thật: `WAITING_FOR_DATA`, available=2, minimum=250, gpu_calls=0.
Scheduler này là lịch monitoring demo; **tách biệt với coordinator tự động
retrain/evaluate/promote và runner tiếp diễn thí nghiệm** trong `intent-cycle3046`.

```bash
INTENT_DEMO_SCHEDULE=1 .venv/bin/modal deploy deploy/modal_demo.py --env main
```

Không đặt `INTENT_DEMO_SCHEDULE=1` khi redeploy sẽ bỏ lịch. Lịch đánh thức CPU mỗi
ngày nên vẫn có lượng usage nhỏ, không phải chi phí tuyệt đối 0 khi không có user.

## Tái lập replay riêng

```bash
INTENT_DEMO_APP=intent-thesis-demo-replay-YYYYMMDD .venv/bin/modal deploy deploy/modal_demo.py --env main
.venv/bin/python -m pipelines.check_online_replay run --api URL_API_RIENG --output runtime/modal/replay-check-YYYYMMDD
# Xác nhận container app replay đã dừng, rồi gọi lại:
.venv/bin/python -m pipelines.check_online_replay verify --api URL_API_RIENG --output runtime/modal/replay-check-YYYYMMDD
```

Mỗi lần mới dùng một app và output riêng. Giữ nguyên output để nối phiên bị ngắt;
script sử dụng cùng plan/key, lưu từng response bằng thay file nguyên tử. Không xóa
Volume giữa lúc nối. Script từ chối URL của demo chính.

Bộ điều phối riêng cho vòng training/evaluation tại 3.046 được mô tả trong
[continuation-3046-cycle.md](continuation-3046-cycle.md); không dùng scheduler demo
để thay thế policy thực nghiệm.

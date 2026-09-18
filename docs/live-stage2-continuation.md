# Phiên tiếp diễn GPU ngày 18/09/2026

Phiên `20260918T011955-1e8985b1` hoàn tất với policy đã khóa, không tune lại.
V0 vẫn champion; không gửi job train hay promote.

| Chỉ số | Kết quả |
|---|---:|
| Request đã giữ từ phiên trước | 1.800 |
| Request GPU mới | 742 |
| Điểm tự dừng | 2.542 |
| Tổng review đã trả nhãn | 500 (tăng 150) |
| Intent đủ điều kiện trong snapshot | 17 |
| Mẫu train mới / replay | 179 / 925 |
| Mẫu validation | 2.140 |
| Thời gian phiên | 786,54 giây |
| Warm p50 / p95, API–GPU–API | 925,08 / 1.325,75 ms |
| Cold start | 1 request, 36,29 giây |
| Nhãn trả sớm / review ngoài selection | 0 / 0 |

Trigger: `DATA_READY`, `READY_INTENT_MAX_WAIT_REACHED`, `RETRAIN_GUARDS_PASSED`.
Lần đánh giá trước đó vẫn bị cooldown chặn; runner không tự reset mốc retrain khi
đổi phiên. Phiên tiếp tục từ 1.801, qua ranh giới Stage 2 ở 2.001, không bỏ 200
request cuối Stage 1 và không truyền stage vào controller.

**17 intent là mới so với V0, không phải 17 intent mới xuất hiện ở Stage 2.**
179 mẫu train gồm 135 mẫu đến trong Stage 1 và 44 mẫu đến trong Stage 2; tất cả
thuộc các intent có origin Stage 1. Đây là kết quả tích lũy backlog sau reject.
Phiên dừng trước khi tích lũy được intent origin Stage 2 đủ điều kiện; không kết
luận đã học intent Stage 2. Phân tích origin này chỉ được thực hiện sau phiên để
báo cáo, không được dùng bởi controller.

Snapshot giữ đủ 89 mẫu đã dùng train candidate cluster20 trước đó và bổ sung
các review đã được trả nhãn. Candidate kế tiếp phải khởi tạo từ V0 champion,
không từ adapter V1 bị reject; dùng calibration policy 3% rồi đánh giá G1–G5.
Tập test đã từng được đánh giá nên vẫn gọi đây là thí nghiệm phát triển tiếp diễn.

MLflow run: `0a6bed716db74a4aacc5751cc03031d5`.
Artifact local: `runtime/modal/live/sessions/20260918T011955-1e8985b1/`.
Lệnh kiểm tra: `python -m pipelines.verify_stream_session <thư mục phiên>`.
Báo cáo kiểm tra xác nhận prefix stream đầy đủ, review trễ, random audit, cấu hình
đã khóa, provenance train và train/validation disjoint. Không có lỗi inference
cuối cùng ở API; số liệu này không phải benchmark tải đồng thời.

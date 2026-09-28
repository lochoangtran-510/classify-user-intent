# Kiểm tra hệ thống ngày 27/09/2026

> Cập nhật 28/09/2026: stream đã hoàn tất 6.000 request. Xem [kết quả cuối và xử lý review pending](full-stream-completion.md). Các số liệu bên dưới là lịch sử tại thời điểm ghi.

Kết luận: luồng tự động đã hoàn tất horizon 4.000 theo protocol hiện tại. Không phát
hiện lỗi trong các kiểm tra dưới đây. Không mở rộng sang Stage 3 hoặc gọi GPU mới
trong lần kiểm tra này.

## Trạng thái online đã đọc trực tiếp

- API health, dashboard/state: HTTP 200; request không token: HTTP 401.
- Streamlit health: HTTP 200. Đây là kiểm tra sức khỏe, không phải kiểm tra trực quan
  toàn bộ dashboard.
- Champion online registry v6: `candidate-auto-807e6fe469bb45b3`, 117 intent.
  API, deployment pointer và registry cùng chỉ về model này.
- Demo giữ nguyên 2 prediction và 1 review từ smoke test trước; dữ liệu demo tách
  khỏi stream thực nghiệm.
- Coordinator `intent-cycle3046`: COMPLETED, LOCKED_HORIZON_REACHED, sequence 4000.
  Modal lifecycle APP_STATE_STOPPED; writer lock đã được nhả.
- Một job training bổ sung đã dùng trong giới hạn tối đa hai job.

## Kết quả vòng tại 3.548

Candidate đạt G1–G5, tự triển khai sang app `intent-auto-66e5db1930067cbe`, kiểm tra
phục vụ và chuyển route thành công. Sau đó stream tiếp tục với model mới.

| Chỉ số paired development | Champion cũ | Candidate mới |
|---|---:|---:|
| Old-intent macro F1 | 95,843% | 96,257% |
| New-intent macro F1 (10 intent) | — | 97,021% |
| OOD F1 | 85,428% | 85,760% |

Đây là evaluation phát triển theo policy, không phải kiểm chứng độc lập.
Decision SHA256: `66e5db1930067cbe4890549398075a4e37e7a54a2526b4e532ed8736508ac923`.
Promotion thật đã được xác minh; rollback sau sự cố thật chưa được kích hoạt/thử
trên champion này (các nhánh lỗi rollback có kiểm thử mô phỏng).

## Lưu trữ và kiểm thử

- 4.000 event theo đúng prefix stream; sáu hash checkpoint và hash decision khớp.
- 750 review hoàn tất, 16 cửa sổ monitoring; 700 review ở checkpoint 3.548 giữ nguyên.
- 50 review của cửa sổ cuối đang chờ trễ nhãn. Runner dừng đúng horizon, không tự
  đọc trước oracle để hoàn tất nhãn. Đây là phần chưa xử lý tại ranh giới thực nghiệm.
- Phân bố model: V0 2.542 request, v5 1.006 request, v6 452 request.
- Toàn bộ kiểm thử local: 141 passed trong 29,47 giây.
- Bằng chứng: `runtime/modal/audit-20260927/` chứa state, decision, HTTP, lifecycle,
  checkpoint và verification; log kiểm thử `runtime/modal/audit-tests-20260927.log`.

Không suy ra hệ thống chịu được mọi loại lỗi từ lần audit này. Không cần bật lại
coordinator khi chưa chốt phạm vi tiếp theo; demo vẫn hoạt động độc lập. Code của
các thay đổi gần đây còn trong working tree, chưa được commit/push ở lần audit này.

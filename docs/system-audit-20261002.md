# Kiểm tra vận hành ngày 02/10/2026

**Kết luận:** dịch vụ vẫn phục vụ được tại thời điểm kiểm tra. Không phát hiện lỗi
trong các phép kiểm tra dưới đây. Đây là kiểm tra tức thời, không chứng minh uptime
liên tục, khả năng chịu tải đồng thời hoặc mọi tình huống phục hồi.

## Kiểm tra thực tế

| Hạng mục | Kết quả |
|---|---|
| Kiểm thử local | 145 passed, 29,38 giây |
| Coordinator | COMPLETED, sequence 6.000, LOCKED_HORIZON_REACHED |
| Checkpoint online | Cả 6 hash khớp state đã khóa |
| Checkpoint local | Đúng 6.000 ID/text; giữ nguyên prefix 4.000 prediction và 750 review cũ |
| API nội bộ: health, current model, registry, dashboard/state | Đều HTTP 200 qua transaction đã xác thực bằng Modal |
| Public API không token | HTTP 401, chặn đúng |
| Streamlit health | HTTP 200; chưa kiểm tra trực quan mọi màn hình |
| Champion route / registry | Cùng registry v6, candidate-auto-807e6fe469bb45b3 |
| Dữ liệu demo đọc trước smoke | 2 prediction, 1 review; tách biệt 6.000 request thực nghiệm |

Không khởi động lại coordinator, không replay lại stream, không review/training thêm,
không đổi champion hoặc policy. Kiểm tra không bao gồm một phiên ghi POST qua public
API có token; không suy ra mọi thao tác ghi đều đã được kiểm tra online lần này.

## Hai câu smoke inference GPU thật

Gọi trực tiếp phương thức inference của model đang phục vụ, không ghi vào database
prediction/review của demo hoặc stream thực nghiệm. Cả hai response có model version,
schema version và manifest SHA256 khớp champion đã khóa.

| Câu thử | Kết quả | Điểm OOD / threshold | Latency client | Latency server |
|---|---|---|---:|---:|
| what type of gas does my car take | known_label=gas_type; không OOD | 0,01821 / 0,12086 | 52,97 giây; cold start | 1.385,80 ms |
| Explain quantum entanglement and black hole evaporation | Điểm vượt threshold, được đánh dấu OOD; known_label nội bộ=definition | 0,18720 / 0,12086 | 1,22 giây; warm | 618,79 ms |

`known_label` vẫn có giá trị ngay cả khi detector đánh dấu OOD; không diễn giải nhãn
nội bộ đó thành việc hệ thống chấp nhận câu ngoài phạm vi. Đây là hai ví dụ kiểm tra
khả năng phục vụ, không phải tập test để tính accuracy. Một mẫu warm không đủ tính
p95 hay kết luận latency ổn định. Khi demo sau thời gian idle nên dự trù cold start.

## Điểm cần lưu ý khi đọc dashboard

Registry v6 chứa chỉ số có nguồn khác nhau: old/new F1 trong metadata là paired
evaluation, còn harmonic_f1 khoảng 0,97956 tương ứng validation training. Giá trị
`forgetting=0` không thay thế phép tính chênh lệch Old F1 so cặp. Vì vậy không lấy
nguyên các trường registry làm một bảng kết quả cùng tập đánh giá. Báo cáo phân tích
sử dụng `decision.json` và prediction evidence, không dùng các trường này để suy luận.

## Bằng chứng

`runtime/modal/audit-20261002/online.json`: thời điểm UTC, health, registry, state,
public HTTP và hai response GPU. `state.json`: state coordinator đọc mới.
`local-verification.json`: kết quả kiểm chứng checkpoint local. `analysis-metrics.json`:
ước lượng của 7 vòng và confusion counts tính lại từ prediction evidence; F1 tính
lại khớp quyết định. Không lưu credential trong báo cáo.

Xem [phân tích kết quả](results-analysis-6000.md) và
[báo cáo hoàn tất thực nghiệm](full-stream-completion.md).

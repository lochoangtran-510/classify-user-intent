# Calibration theo ngân sách báo nhầm và intent giả lập chưa biết

## Kết quả đã hoàn tất

Job version 1 hoàn tất; kiểm tra hash/lineage đạt. Sai lệch lớn nhất giữa nearest
distance tính lại và score đã lưu là **0,000467**, dưới tolerance 0,005 đã đặt trước.
Không thay fold, alpha, phương pháp hoặc tolerance sau kết quả.

| Fold | Recall pseudo-unknown: F1 reference | Recall: quantile 3% | Known FPR: reference | Known FPR: quantile |
|---|---:|---:|---:|---:|
| 1 (210 câu bị giấu) | 60,95% | 80,48% | 0,12% | 1,98% |
| 2 (210 câu bị giấu) | 63,33% | 86,67% | 0,12% | 2,10% |
| 3 (200 câu bị giấu) | 49,50% | 78,00% | 0,37% | 1,95% |
| 4 (200 câu bị giấu) | 59,00% | 86,00% | 0,00% | 2,20% |
| 5 (200 câu bị giấu) | 45,50% | 75,50% | 0,24% | 2,44% |

Mỗi câu pseudo-unknown được đánh giá trong đúng một fold: tổng phát hiện tăng
**569/1.020 (55,78%) → 830/1.020 (81,37%)**, tức thêm 261 câu, +25,59 điểm phần trăm.
Known FPR trung bình theo năm fold tăng từ 0,17% lên 2,13%; đây là trung bình mô tả,
không cộng known audit lặp lại thành một tập mẫu độc lập. Recall true OOS theo fold
tăng từ 82–92% lên 94–98%; cùng 50 câu OOS audit được dùng lại giữa các fold.

Ngân sách 3% giúp phát hiện nhóm bị giấu tốt hơn ở cả năm fold, đổi lại báo nhầm
known nhiều hơn. FPR quan sát vẫn dưới 3% mỗi fold, nhưng **chưa đồng nghĩa cận trên
known-FPR đạt gate promote**, cũng không bảo đảm traffic mới sẽ có cùng FPR.
Không tính quyết định promote từ phép thử này.

Kết quả ủng hộ nghiên cứu calibration theo ngân sách cho detector V1. Adapter và
checkpoint đã từng thấy các intent/validation này, nên không khẳng định recall
81,37% cho intent thực sự chưa học. Bước xác nhận tiếp theo cần khóa detector và
protocol trên dữ liệu tách biệt; chưa tự đổi threshold phục vụ hoặc chạy GPU tiếp.

Kết quả lưu tại `runtime/experiments/pseudo-unknown-budget/results.json`;
MLflow run `f1ee163807554a949e4e032721b140ef`. Lịch theo dõi đã được tạm dừng
sau khi xử lý kết quả. Champion vẫn giữ nguyên.

## Protocol chốt trước khi lấy đặc trưng

Giữ nguyên adapter V1 và 102 prototype đã tạo. Không train, không dùng test đã xem,
không dùng tám intent Stage 1 chưa học hoặc dữ liệu Stage 2/3. Chỉ dùng 2.140 câu
validation sẵn có: 2.040 known và 100 true OOS.

Chia mỗi intent thành hai nửa theo SHA-256 của seed, nhãn và sample ID, không dựa
vào score hoặc lỗi. Mỗi intent known có 10 câu calibration và 10 câu audit;
true OOS chia 50/50. Dữ liệu audit không dùng chọn threshold trong thử nghiệm mới.
Tuy nhiên, **adapter/checkpoint trước đây đã sử dụng validation**, nên audit này
không phải kiểm chứng độc lập toàn hệ thống.

Chia 102 intent thành năm nhóm cố định theo hash seed 42, phân tầng old/new.
Mỗi lượt loại toàn bộ cột prototype của một nhóm trước khi tính nearest distance.
Calibration chỉ lấy câu của các intent còn lại; câu audit của nhóm bị giấu là
pseudo-unknown. Không chỉ sửa nhãn của score gần nhất đã lưu: phải tính lại minimum
trên các cột prototype còn giữ.

Adapter vẫn từng học các intent bị giấu. Do đó đây là **holdout ở detector**, không
phải mô phỏng chính xác intent chưa từng được toàn mô hình học. Các câu audit known
và true OOS lặp lại giữa một số fold: không cộng chúng thành mẫu độc lập để làm
khoảng tin cậy lớn giả tạo. Báo cáo từng fold và độ phân tán.

## Hai cách đặt ngưỡng, không tìm thêm biến thể

1. **Reference:** tối đa OOD F1 trên nửa calibration known + true OOS, giữ giới hạn
   giảm known Macro-F1 0,02 như trước.
2. **Known quantile:** chỉ dùng score known calibration, alpha = **0,03**, lấy từ
   ngân sách known-FPR trong policy hiện tại. Sắp score tăng dần; lấy thứ hạng
   `ceil((n+1)*(1-alpha))`, rồi đặt threshold ngay trên score đó để xử lý ties khi
   điều kiện báo OOD là `score >= threshold`.

Alpha là lựa chọn thiết kế đã ghi trước, không lấy từ kết quả test. Đây là mục
tiêu kiểm soát báo nhầm, **không bảo đảm FPR audit sẽ ≤3%**. Không tuyên bố bảo đảm
conformal vì validation đã tham gia chọn adapter và dữ liệu được lấy mẫu phân tầng.
Gate promote hiện yêu cầu cận trên known-FPR ≤3%; việc đặt quantile alpha=3% không
đồng nghĩa vượt qua gate đó. G1–G5 và quyết định reject cũ không thay đổi.

Báo cáo cho mỗi phương pháp/fold: FPR known, recall pseudo-unknown, recall true OOS,
số mẫu và OOD F1. Đây là phép so sánh phát triển hai phương pháp đã chốt; chưa đặt
quy tắc tự thay detector hoặc promote từ kết quả này.

## Kết quả CPU ban đầu: chưa giấu prototype

Chỉ dùng score đã có, chia calibration/audit đúng protocol trên:

| Chỉ số audit | Reference tối đa F1 | Known quantile 3% |
|---|---:|---:|
| Threshold | 0,14022845 | 0,10637081 |
| Known báo nhầm /1.020 | 1 (0,10%) | 21 (2,06%) |
| True OOS phát hiện /50 | 42 (84%) | 48 (96%) |
| OOD F1 | 90,32% | 80,67% |

Phương pháp ngân sách tăng recall với chi phí false positive, chưa thể kết luận
tốt hơn. Không so trực tiếp các số này với test cũ hoặc validation đầy đủ vì tập
mẫu và quy trình calibration khác nhau.

## Job đặc trưng

Job riêng tư: `trnhongxunlc/cluster20-pseudo-unknown-features`.
Chỉ forward 2.140 câu validation qua adapter V1 và lưu ma trận 2.140 × 102 khoảng
cách đến prototype. Không generation, không cập nhật trọng số. Model, adapter,
prototype, label order và plan có hash; GPU chỉ nhận ID và văn bản validation.

Prompt giữ nguyên như pipeline gốc và không chứa danh sách intent. Việc giấu cột
prototype không cần tính lại embedding cho từng fold. Sau tải về, so minimum full
bank với score cũ; dừng phân tích nếu sai lệch tuyệt đối lớn nhất vượt 0,005 — đây
là tolerance kiểm tra nhất quán số học của lần trích xuất, không phải gate chất lượng.

Plan đã khóa: `runtime/kaggle/prepared-pseudo-unknown/plan.json`, SHA-256
`e5ec10f32de7c84e4a4ffccc2853007635816bc4fabf6712adc54e1ca3ebd1b9`.
Kết quả CPU: `runtime/experiments/pseudo-unknown-budget-baseline/results.json`.

Sau khi job hoàn tất:

```bash
python -m pipelines.run_pseudo_unknown analyze \
  --features runtime/kaggle/pseudo-unknown-features/detector_features \
  --output runtime/experiments/pseudo-unknown-budget
```

Kết quả năm fold và giới hạn diễn giải được ghi ở đầu tài liệu sau khi kiểm tra
feature parity. Protocol dưới đây được giữ nguyên để đối chiếu với lần chuẩn bị.

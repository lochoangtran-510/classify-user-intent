# Kiểm tra OOD score và calibration sau cập nhật adapter

## Kết luận

Đã kiểm tra trên prediction tải sẵn, không chạy GPU hoặc train lại. Chưa thấy bằng
chứng lỗi công thức hoặc dùng nhầm threshold. Sau cập nhật, score thay đổi; calibration
đã chọn một điểm đánh đổi phù hợp validation nhưng kém hơn trên OOD slice phát triển.
**Chưa đủ cơ sở kết luận chỉ cần hạ threshold, hoặc phải train lại adapter.**

## Score được tính như thế nào?

Code lấy hidden state cuối prompt, chuẩn hóa L2 thành embedding `h`. Với mỗi intent,
lấy trung bình các embedding train rồi chuẩn hóa thành prototype `p_k`.

`OOD score = 1 − max_k cosine(h, p_k)`; score ≥ threshold thì báo OOD.

V0 dùng prototype và threshold đã lưu. V1 xây lại prototype bằng adapter V1 cho
102 intent: 90 intent cũ có 80 mẫu/prototype; 12 intent mới chỉ có 5–13 mẫu/prototype.
Việc thêm prototype, thay adapter và mở rộng schema cùng diễn ra; prompt trích
embedding không chứa danh sách intent và giữ nguyên cấu trúc.
không thể quy toàn bộ chênh lệch cho riêng một yếu tố.

Trên cùng 1.800 câu known cũ và 100 true OOS validation:

| Score prototype | V0 | V1 |
|---|---:|---:|
| Median known cũ | 0,01850 | 0,02235 |
| P95 known cũ | 0,07117 | 0,08333 |
| Median true OOS | 0,15828 | 0,18196 |
| AUROC known cũ / true OOS | 0,98966 | 0,98863 |

Score tăng cho cả known và OOS; khả năng xếp hạng trên tập chung chỉ thay đổi nhỏ.
Không suy ra adapter mới mất hoàn toàn khả năng phân biệt OOD từ F1 tại một ngưỡng.

## Tách ảnh hưởng của tập calibration và threshold

Hiệu chỉnh lại bằng đúng hàm tối đa validation OOD F1, giữ giới hạn giảm known F1 0,02:

- V1 dùng 90 intent cũ + true OOS: threshold **0,13625050**.
- V1 dùng đầy đủ 102 intent + true OOS: threshold **0,13625050**.
- Threshold V1 đã khóa trước test cũng chính là **0,13625050**.

Như vậy, ở phép kiểm tra này việc thêm 240 câu validation của 12 intent mới không
làm thay đổi ngưỡng được chọn. Đây không phải phép cô lập tác động thêm prototype:
cả hai lần vẫn dùng score từ bộ 102 prototype và adapter V1.

V0 hiệu chỉnh lại trên prediction validation của job paired cho 0,11415118, rất gần
ngưỡng đã lưu 0,11420935; không thay ngưỡng V0 bằng kết quả tính lại này.

## Vì sao không lấy luôn ngưỡng V0 cho V1?

Giữ nguyên score V1, chỉ thay threshold trong phép phân tích:

| Tập và chỉ số | Ngưỡng V1 0,13625050 | Ngưỡng V0 0,11420935 |
|---|---:|---:|
| Validation: true OOS phát hiện /100 | 88 | 92 |
| Validation: known báo nhầm /2.040 | 12 | 42 |
| Validation OOD F1 | **88,00%** | 78,63% |
| Test chẩn đoán: OOD bỏ sót /1.239 | 308 | 190 |
| Test chẩn đoán: known báo nhầm /1.349 | 12 | 25 |
| Test chẩn đoán OOD F1 | 85,33% | **90,70%** |

Ngưỡng thấp hơn cứu được nhiều OOD trên test, nhưng validation phải đánh đổi thêm
30 false positive để tìm thêm 4 true OOS. Hàm chọn ngưỡng ban đầu chọn mức cao hơn
là nhất quán với mục tiêu validation đã đặt.

Một khác biệt quan trọng: OOD chỉ chiếm **4,67%** calibration (100/2.140), nhưng
chiếm **47,87%** OOD slice đánh giá (1.239/2.588). Thành phần cũng khác: calibration
chỉ có true OOS, đánh giá còn có intent chưa học. Với
`F1 = 2TP / (2TP + FP + FN)`, thay tỷ lệ lớp có thể làm thay đổi ngưỡng tối ưu ngay
cả khi các tỷ lệ lỗi có điều kiện không đổi. Đây là cơ chế có thể góp phần vào
chênh lệch, không phải bằng chứng toàn bộ lỗi đều do tỷ lệ lớp. Các tỷ lệ benchmark
này không phải ước lượng traffic người dùng thật.

**Không chọn ngưỡng V0 chỉ vì 90,70% trên test:** test đã được xem để chẩn đoán,
và validation không ủng hộ lựa chọn đó. Không chạy lại gate để ép promote.

## Độ nhạy của calibration

30 lần lấy mẫu lại validation có hoàn lại, phân tầng theo intent/true OOS, seed 42:
threshold nằm trong **[0,127426; 0,152365]**, median **0,136250**; tứ phân vị
25%–75% là **[0,136250; 0,138518]**. Đây là kiểm tra độ nhạy mô tả với số lượt nhỏ,
không phải khoảng tin cậy promotion. Calibration hiện chỉ có 100 true OOS nên cần
thận trọng với kết luận ngưỡng ổn định trên các nguồn OOD khác.

## Hướng tiếp theo được xác định rõ hơn

1. Ưu tiên nghiên cứu calibration theo ngân sách false positive hoặc chi phí đã
   định trước, thay vì mặc nhiên tối đa F1 ở một tỷ lệ known/OOS cố định. Phải chọn
   và kiểm tra bằng dữ liệu phát triển; không lấy tỷ lệ test 47,87% làm mục tiêu.
2. Thêm kiểm tra intent giả lập chưa biết để kiểm tra OOD gần nghĩa. Chia nhóm trước,
   không chọn riêng các nhãn lỗi đã xem; ghi rõ adapter có thể đã học nhóm bị giấu.
3. Khóa phương pháp và đánh giá độc lập trước khi xem xét promote; giữ nguyên giới
   hạn G1–G5 hoặc hoàn thiện policy development theo protocol công khai trước giai đoạn sau.

Chưa thực hiện thí nghiệm giấu prototype trong lần audit này. Artifact hiện lưu
nearest distance/nearest label, không lưu embedding từng câu hay toàn bộ khoảng
cách đến từng prototype. Không thể giả vờ xóa một prototype rồi suy ra chính xác
prototype gần thứ hai từ các trường đó. Cần trích xuất thêm đặc trưng trong một job
đã lên kế hoạch nếu thực hiện phép thử đó; chưa gửi job mới.

## Tái lập

`python -m pipelines.audit_detector_shift` tạo ba JSON tại
`runtime/experiments/cluster20-detector-shift/`. Calibration chỉ dùng validation;
test chỉ mở sau khi lưu các ngưỡng chẩn đoán. Script từ chối ghi đè kết quả cũ.
Không đổi model, prototype hoặc threshold đang phục vụ. Kết quả này là audit
development, không thay thế [quyết định reject](cluster20-paired-evaluation.md).

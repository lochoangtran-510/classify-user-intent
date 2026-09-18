# Chẩn đoán và thử cải thiện OOD — 14/09/2026

## Kết luận

V1 giảm chất lượng OOD chủ yếu vì **bỏ sót**, không phải nhận nhầm nhiều câu đã biết.
Đã thử một detector kết hợp hai tín hiệu có sẵn, giữ nguyên adapter V1, hoàn toàn
trên CPU. Phương án này không được chọn vì validation kém hơn. Không thay champion,
không hạ ngưỡng promote, không gửi thêm job GPU.

## Lỗi nào tăng?

Phân tích đúng OOD slice của lần đánh giá trước: 1.349 mẫu known, 1.000 true OOS
và 239 mẫu thuộc tám intent Stage 1 chưa có trong schema V1.

| Chỉ số | V0 | V1 gốc | Fusion thử nghiệm |
|---|---:|---:|---:|
| Known bị nhận nhầm OOD | 17 | 12 | 16 |
| True OOS bị bỏ sót /1.000 | 120 | 138 | 104 |
| Intent chưa học bị bỏ sót /239 | 149 | 170 | 170 |
| Tổng OOD bị bỏ sót | 269 | 308 | 274 |
| OOD precision | 98,28% | 98,73% | 98,37% |
| OOD recall | 78,29% | 75,14% | 77,89% |
| OOD F1 | 87,15% | 85,33% | 86,94% |

V1 mất 50 mẫu OOD mà V0 phát hiện được, đồng thời khôi phục 11 mẫu V0 từng bỏ sót:
chênh lệch ròng là 39 mẫu. Trong 50 mẫu mất, 24 mẫu có prototype gần nhất thuộc
intent mới; riêng 15 câu `gas_type` có prototype gần nhất là `gas`.
Tổng bỏ sót `gas_type` tăng từ 7 lên 23. Điều này gợi ý nhầm lẫn giữa intent gần
nghĩa khi mở rộng schema, nhưng chưa cô lập được tác động của adapter, prototype
và threshold để kết luận quan hệ nhân quả. Không áp quy tắc riêng cho `gas_type`
từ nhãn test để sửa kết quả.

Ngưỡng prototype V0 là 0,114209, V1 là 0,136250. Không thể chỉ từ hai số này kết
luận ngưỡng V1 quá cao: không gian biểu diễn và bộ prototype đã thay đổi.

## Một phương án thử, protocol được ghi rõ

Dùng hai tín hiệu đã có trong prediction: prototype cosine distance và xác suất
OOS của mô hình. Đổi xác suất thành logit, chặn ở [10^-6, 1−10^-6] để tránh vô hạn.
Chuẩn hóa từng tín hiệu bằng mean/std trên **2.040 câu known validation** của V1.
Score kết hợp là max của hai z-score; không tìm trọng số hay thử nhiều biến thể.

Chọn threshold bằng cùng hàm calibration hiện có: tối đa OOD F1 trên validation
known + 100 true OOS, giữ mức giảm known macro-F1 không quá 0,02. Không đưa intent
tương lai vào calibration. So sánh hai lựa chọn: prototype gốc và fusion; chỉ chọn
fusion nếu validation OOD F1 tăng, hòa thì giữ bản gốc.

`detector.json` được lưu trước khi chạy lệnh đánh giá fusion trên test. Artifact
ghi mean/std, clipping, threshold, hash validation và adapter, thời điểm khóa.
Không sửa ngưỡng gate G1–G5. Mức 0,02 của calibration và mức dung sai promotion
là hai điều kiện khác nhau, dù hiện có cùng giá trị số.

| Validation | Prototype gốc | Fusion |
|---|---:|---:|
| OOD F1 | 88,00% | 85,99% |
| OOD recall | 88,00% | 89,00% |
| OOD precision | 88,00% | 83,18% |

Fusion tăng nhẹ recall validation nhưng giảm precision; **không được chọn**.
Ngưỡng fusion thử nghiệm là 4,098752 trên thang z-score kết hợp, không so trực tiếp
với ngưỡng cosine distance. Trên test chẩn đoán, old F1 giữ 98,44%, new F1 giảm
từ 96,35% xuống 96,19%.

## Vì sao không promote dù test có cải thiện?

Tập Stage 1 này đã được xem để chẩn đoán lỗi và đề xuất phương pháp. Đánh giá lại
chỉ là **thăm dò trên dữ liệu đã xem**, không phải kiểm chứng độc lập. Hơn nữa,
fusion không qua quy tắc chọn bằng validation; chọn nó vì test tốt sẽ dùng test
để chọn detector. Vì vậy không tính lại một quyết định promote chính thức cho
fusion, không sửa quyết định reject trước đó và chưa đo lại serving với detector mới.

Kết quả cho thấy thêm tín hiệu OOS có ích với true OOS nhưng chưa giải quyết các
intent gần nghĩa chưa học. Bước tiếp theo nếu mở rộng nghiên cứu là thiết kế kiểm
tra pseudo-unknown trên các intent phát triển được tách khỏi bước fit detector,
để xem detector có nhận ra intent chưa học hay không. Việc này cần protocol tách
dữ liệu trước; chưa chạy và không lấy nhãn future/test vừa xem làm calibration.
Chỉ khi có phương án được chọn bằng dữ liệu phát triển mới khóa detector và đánh
giá đầy đủ, giữ nguyên các giới hạn promote; không cần train lại adapter chỉ để thử.

## Tái lập và lưu vết

```bash
python -m pipelines.refine_cluster20_ood calibrate --output runtime/experiments/NEW_RUN
python -m pipelines.refine_cluster20_ood evaluate --output runtime/experiments/NEW_RUN
```

Lệnh đầu chỉ đọc validation, dùng mã calibration từ repository. Lệnh sau mới đọc
test; từ chối ghi đè một diagnostic đã có. Không import script Kaggle tải về để chạy.
Kết quả hiện tại nằm tại `runtime/experiments/cluster20-ood-fusion-v1/`, gồm
`detector.json` và `diagnostic.json`. MLflow lưu đây là thử nghiệm development
không được chọn, tách khỏi quyết định candidate gốc.

Tham chiếu: [đánh giá V0/V1 ban đầu](cluster20-paired-evaluation.md).

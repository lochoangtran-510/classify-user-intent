# GPU thật với cluster 20% — kết quả Stage 1

Phiên `20260913T091311-75b24ac1` ngày 13/09/2026 tự dừng tại request 1.800
do policy yêu cầu retrain. Đầu ra từng câu được tính bằng V0 + prototype detector
trên Modal; embedding MiniLM và clustering chạy trên CPU sau khi đủ cửa sổ 250 câu.
Không dùng prediction hoặc embedding tính trước cho phiên này.

## Kết quả và so sánh

| Chỉ số tại lần yêu cầu retrain đầu | OOD 40% trước đây | Cluster 20% |
|---|---:|---:|
| Request GPU | 1.300 | 1.800 |
| Nhãn review đã trả | 500 | 350 |
| Discovery / random audit | 375 / 125 | 266 / 84 |
| Mẫu intent mới đã xác nhận | 106 | 111 |
| Intent mới trong snapshot | 9 | 12 |
| Mẫu mới trong snapshot | 80 | 89 |
| Mẫu replay | 925 | 925 |
| Mẫu validation | 1.980 | 2.040 |
| Warm latency p50 / p95 | 1,011 / 1,375 giây | 0,911 / 1,315 giây |
| Tổng thời gian phiên | 1.391,45 giây | 1.827,33 giây |

Cluster xác nhận **19 intent mới**, trong đó **12 intent đủ ít nhất 5 mẫu** để vào
snapshot; bảy intent còn lại chưa đủ mẫu. Tổng 111 nhãn mới gồm 89 mẫu vào snapshot
và 22 mẫu tiếp tục tích lũy. 350 review còn gồm 175 mẫu intent cũ và 64 OOS thật.
Không còn review được chọn đang chờ; có 50 request cuối chưa tạo cửa sổ mới.

So với phiên nền, số nhãn tại retrain giảm **30%**, nhưng cần thêm 500 request
và tổng thời gian tăng khoảng 31%. Không thể kết luận giảm chi phí GPU từ số nhãn
review; chưa đo hóa đơn. Đây là so sánh hai phiên ở hai thời điểm khác nhau, không
phải bằng chứng cluster làm inference nhanh hơn. Nhãn review do oracle CLINC mô
phỏng, không phải người thật; không lan truyền nhãn cho cả cụm.

## Policy và kiểm tra

Ngân sách là 50 câu/cửa sổ: 38 discovery, 12 audit ngẫu nhiên. Seed 42; các ngưỡng
retrain khác giữ nguyên. Nhánh kích hoạt là `READY_INTENT_MAX_WAIT_REACHED` cùng
điều kiện đủ dữ liệu và các điều kiện vận hành. **12 audit/cửa sổ chưa đủ ngưỡng
bằng chứng traffic**, nên không diễn giải lần retrain này là đã chứng minh traffic
intent mới vượt ngưỡng bằng audit.

Đã kiểm tra một lần bằng `pipelines.verify_stream_session`: đủ 1.800 event duy nhất
đúng thứ tự và văn bản; audit khớp cách lấy mẫu ngẫu nhiên nền; không trả nhãn sớm,
không review ngoài tập đã chọn. Các nhóm trả nhãn tại request
299, 548, 797, 1.039, 1.300, 1.541 và 1.800.
Nguồn mẫu train, hash snapshot và tách train/replay với validation đều đạt.
Hash cấu hình và model so với preflight không đổi; champion vẫn là V0, version 1.

Một request cold start mất 62,48 giây; 1.799 request warm được dùng tính p50/p95.
Tổng thời gian chọn review, gồm embedding và clustering, là 9,21 giây cho bảy cửa sổ.
Không có lỗi inference cuối cùng trả về API; chưa kiểm tra toàn bộ log hạ tầng Modal.
93 bài kiểm thử đã đạt trước khi chạy; nhóm 13 bài liên quan cũng đạt sau thay đổi
hiển thị cuối. Không chạy training, không promote candidate.

## Đối chiếu offline và bước tiếp

Offline cluster 20%, seed 42 tìm thấy 19 intent với 350 nhãn, tạo snapshot 12 intent
và kích hoạt tại request 1.796. GPU thật cũng tìm thấy 19 intent và tạo snapshot
12 intent, nhưng kích hoạt tại 1.800; không ép khớp prediction Kaggle.
Offline có 110 mẫu mới được review, phiên GPU có 111. Đây là xác nhận luồng hoạt động,
chưa chứng minh chất lượng V1 hoặc khả năng tổng quát trên Stage 2/3.

Bước tiếp theo là dùng snapshot này để tiếp tục QLoRA từ V0 trên Kaggle, đánh giá
old/new/OOD và quyết định promote hoặc reject. Chưa cần chạy thêm phiên Modal.

MLflow run: `4fa1bd69294e4659a5b507b9902c20cf`, tag `live_cluster20_audit=passed`.
Bằng chứng local: `runtime/modal/live/sessions/20260913T091311-75b24ac1/`.
MLflow lưu audit, provenance encoder và manifest snapshot, không upload văn bản
hoặc nhãn từng câu. Modal được xác nhận đã dừng; lịch kiểm tra đã tạm dừng.

Tham chiếu: [phiên nền GPU](live-stage1-baseline.md),
[thí nghiệm clustering offline](review-clustering-experiment.md).

# Đánh giá candidate backlog — đăng ký trước khi chạy

Candidate `candidate-20260918T011955-1e8985b1`, training run
`b7480ff47889401495cd659f9218305e`. Giữ adapter đã train và checkpoint step 35.

- Cặp V0/candidate trên cùng 4.898 mẫu test sau loại trùng train, phạm vi intent
  đến Stage 2 (không Stage 3). Đây là test phát triển đã từng được dùng, không độc lập.
- Old: 90 intent V0; new: 17 intent candidate bổ sung (origin Stage 1).
- OOD reference: true OOS và intent đến Stage 2 nằm ngoài schema candidate 107 intent.
- Giữ prototype/threshold V0. Candidate xây prototype theo adapter mới từ dữ liệu train.
- Calibration candidate: 1.070 mẫu known validation, nửa mỗi intent theo hash seed42
  đã khóa. Ngưỡng = nextafter(scores_sorted[ceil((n+1)*.97)-1], +inf).
  Không tối ưu F1 hoặc dùng true OOS/future/test để chọn ngưỡng. Khóa trước test.
- G1–G5 giữ nguyên. Serving là kiểm tra FastAPI in-process trên Kaggle, không phải
  latency Modal thực tế. Ngân sách calibration 3% không bảo đảm Wilson upper <=3%.
- Không train, không đổi checkpoint, không tự deploy/promote sau job.

Prepared: `runtime/kaggle/prepared-stage2-paired-20260919/`.
Kernel dự kiến: `trnhongxunlc/stage2-backlog-paired-eval-20260919`.
Output: `runtime/kaggle/stage2-paired-20260919/`.
Decision: `runtime/promotion/stage2-backlog-development/`.

Đã kiểm thử hàm calibration GPU trùng công thức local và loại true OOS khỏi
calibration. Bộ importer kiểm lại tập ID calibration, score và threshold trước
khi chấm gate. Kết quả được gắn vào run training hiện có, champion giữ V0 đến khi
có quyết định triển khai riêng và bằng chứng phục vụ phù hợp.

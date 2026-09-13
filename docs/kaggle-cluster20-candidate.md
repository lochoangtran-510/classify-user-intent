# Candidate từ snapshot cluster 20%

Kaggle job `trnhongxunlc/qwen3-v1-cluster20-live-20260913`, version 1, đã hoàn tất.
Candidate: `candidate-20260913T091311-75b24ac1`, tiếp tục QLoRA từ adapter V0.

- Train: 89 mẫu intent mới + 925 replay; 3 epochs, checkpoint được chọn: step 96.
- Validation: 2.040 mẫu, gồm 90 intent cũ và 12 intent mới.
- Old macro-F1: **0,979972**.
- New macro-F1: **0,966654**.
- Harmonic old/new F1: **0,973267**.
- Trainer báo thời gian 791,84 giây, gồm các lượt evaluation trong train;
  không phải tổng thời gian job hay GPU tính phí.

Đã kiểm tra output contract, hash các file snapshot tải về, hash adapter cha,
training policy và định danh candidate. Adapter và kết quả đã lưu vào MLflow.
Nguồn local: `runtime/kaggle/qwen3-v1-cluster20-live/`; thông tin run nằm trong
`verification.json` của thư mục này.

Đây là **validation dùng chọn checkpoint**, không phải kết quả đánh giá cuối.
Chưa đo OOD, chưa so sánh V0/V1 trên cùng tập đánh giá để kết luận forgetting,
chưa quyết định promote/reject. Champion chưa được thay đổi.

Bước tiếp theo: đánh giá cặp V0/candidate và OOD theo protocol phát triển đã có;
không dùng kết quả đó để tiếp tục chọn checkpoint cho candidate này.

Snapshot nguồn và kết quả review: [phiên cluster 20%](live-cluster20-stage1.md).

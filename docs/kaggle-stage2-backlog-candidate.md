# Candidate từ snapshot tiếp diễn Stage 2

Kaggle `trnhongxunlc/qwen3-stage2-backlog-20260919` hoàn tất; payload submit version 1.
Candidate `candidate-20260918T011955-1e8985b1` khởi tạo từ V0 champion, không phải V1 bị reject.

- Train: 179 mẫu của 17 intent chưa served + 925 replay, tổng 1.104 mẫu.
- Validation: 2.140 mẫu; 90 intent cũ và 17 intent mới so với V0.
- Old macro-F1: **0.968864**.
- New macro-F1: **0.974190**.
- Harmonic old/new F1: **0.971520**.
- Checkpoint được chọn: **step 35** theo tiêu chí đã khóa.
- Thời gian training do job ghi nhận: **849.27 giây**;
  không phải tổng thời gian chờ/chạy trên Kaggle.

Đã kiểm tra output contract, định danh candidate, hash mọi file snapshot tải về
so với payload và snapshot nguồn, hash adapter cha V0, policy và model revision.
MLflow run: `b7480ff47889401495cd659f9218305e`. Champion vẫn version `1`.

Đây là validation dùng chọn checkpoint, chưa phải đánh giá độc lập hoặc kết luận
pass G1–G5. Trường forgetting=0 trong output không phải bằng chứng không quên:
phải có so sánh paired với V0. Chưa xây/calibrate detector mới theo policy 3%,
chưa có OOD/serving mới; không promote hoặc gửi thêm GPU job trong bước nhận kết quả.
17 intent đều có origin Stage 1, tích lũy tiếp trong stream Stage 2; không gọi là
17 intent mới origin Stage 2. Không so trực tiếp new-F1 với candidate 12 intent cũ.

Artifact: `runtime/kaggle/stage2-backlog-20260919/`.
Bước tiếp theo: khóa tập đánh giá phù hợp cho candidate 107 intent, xây prototype,
calibration known 3% trước evaluation rồi chạy paired V0/candidate và G1–G5,
giữ nguyên gate và ghi giới hạn test đã được sử dụng trước đó.

# Kiểm tra câu nhập tay trên web cũ — 2026-09-17

Trong `runtime/app.db` có hai event liên tiếp khác các câu demo:

| Nội dung | Event ID | Thời điểm UTC | Review |
|---|---|---|---|
| does donaltrump win? | 9da9ad3e-c224-4a4e-990b-a63ea2ce9d5b | 2026-09-05 14:47:30 | PENDING, chưa nhãn |
| hello | 9c041bac-86b0-49bb-a13f-087108c0b2b7 | 2026-09-05 14:47:53 | PENDING, chưa nhãn |

Cả hai đi qua `mock-v1`, không phải Qwen thật. Đây là hai event tìm thấy phù hợp
thời điểm web cũ; người dùng chưa xác nhận chính xác nội dung.

Đối chiếu text (strip + casefold) trên tất cả `train.jsonl` và `replay.jsonl`
trong `runtime/kaggle`: không có hai câu này. Các snapshot candidate tải về gồm
V1 r0, r10, cluster20 và bộ train V0 đều không chứa chúng. Kiểm tra mọi file
train/replay trong runtime cho thấy ngoài các fixture `demo`/`dashboard demo`,
tất cả câu thuộc dữ liệu CLINC đã xử lý. Không chỉnh sửa database hoặc nhãn review.

Kết luận theo artifact hiện có: hai lượt nhập trên chưa được dùng để train model.
Gửi predict chỉ ghi nhận sự kiện; muốn thành dữ liệu train cần review xác nhận,
đạt điều kiện policy, được đưa vào snapshot và thực sự chạy training.

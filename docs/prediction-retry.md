# Gửi lại prediction mà không ghi trùng

Client gửi `Idempotency-Key` khi gọi `POST /predict`. Tạo mã mới cho một yêu cầu mới,
giữ nguyên mã và trường `text` khi gửi lại yêu cầu cũ do timeout/mất kết nối.
Mã gồm 1–128 ký tự ASCII hiển thị, không có khoảng trắng. Ví dụ:

```bash
curl http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: prediction-20261023-001' \
  -d '{"text":"Connect a crypto wallet"}'
```

Gửi lại nguyên yêu cầu trên sẽ trả `200` với cùng JSON, bao gồm `event_id`, timestamp,
model/schema và latency ban đầu. Không gọi lại model, không thêm event/review, kể cả
khi API đã restart, model cấu hình đã đổi hoặc nhãn review đã được xác nhận.
Database và biên nhận phải còn được giữ để có thể trả kết quả này.

| Trường hợp | Kết quả |
| --- | --- |
| Mã mới | Chạy inference, lưu prediction và review nếu OOD |
| Cùng mã, cùng `text`, đã hoàn tất | Trả lại kết quả cũ, HTTP 200 |
| Cùng mã, khác `text` | HTTP 409; dùng mã mới nếu đây là yêu cầu mới |
| Cùng mã đang được xử lý | HTTP 409 có `Retry-After: 1`; chờ và gửi lại nguyên mã/nội dung |
| Mã sai định dạng | HTTP 422 trên FastAPI |
| Không gửi mã | Mỗi lần gọi là một prediction mới, tương thích client cũ |

So sánh trên `text` nhận được sau khi giải mã JSON, có phân biệt hoa/thường và khoảng
trắng. Thay cách định dạng JSON nhưng giữ nguyên giá trị `text` không đổi yêu cầu.
Namespace của mã thuộc từng database; biên nhận hoàn tất không tự hết hạn.
API hiện chưa có namespace theo người dùng.

## Đồng thời và phục hồi

SQLite chỉ giữ transaction ngắn để nhận quyền xử lý; inference diễn ra ngoài
transaction. Hai API worker cùng database không chạy inference đồng thời cho cùng
mã còn hiệu lực. Worker khác hoặc mã khác vẫn có thể ghi dữ liệu.

Quyền xử lý hết hạn sau 10 phút. Nếu tiến trình chết trước khi commit, request có
thể được chạy lại sau thời hạn này. Token riêng của mỗi lượt ngăn worker cũ ghi
event/review sau khi quyền đã hết hạn hoặc được cấp lại. Inference dài hơn 10 phút
cũng bị từ chối ghi và trả 409; thời hạn này phù hợp với timeout 300 giây của demo
Modal hiện tại. Không có cơ chế gia hạn tự động.

Prediction, review và biên nhận hoàn tất được commit cùng transaction. Lỗi SQL
rollback cả ba; lỗi được trả về bình thường sẽ giải phóng claim để retry ngay.
Nếu lỗi xảy ra sau commit, bước giải phóng không xóa biên nhận đã hoàn tất.
Điều này bảo đảm không ghi trùng; inference từ xa có thể chạy lại sau sự cố trước
commit, nên không bảo đảm chỉ tính phí GPU đúng một lần.

Schema mới được tạo tự động bởi `SQLiteRepository.initialize()`; dữ liệu cũ được giữ.
Backup SQLite/checkpoint cũng chứa biên nhận. Các worker phải dùng chung một database;
các bản sao database độc lập không phối hợp được với nhau.

## Dashboard và demo Modal

Dashboard giữ mã trong phiên trình duyệt khi prediction báo lỗi. Bấm **Gửi request**
lại với cùng nội dung sẽ dùng mã cũ. Sau khi nhận thành công, lần bấm tiếp theo là
yêu cầu mới. Đổi nội dung cũng tạo yêu cầu mới. Đóng/reset phiên trình duyệt sẽ mất
mã đang chờ; client tự viết cần lưu mã nếu muốn retry sau khi chính client restart.

Demo Modal vẫn dùng mutex/checkpoint và biên nhận HTTP riêng. Mã prediction được
chuyển tiếp vào FastAPI. Lớp biên nhận ngoài của demo so sánh nguyên body HTTP, nên
client dùng demo nên giữ nguyên cả body khi retry. Thay đổi mã nguồn này không tự
triển khai lại demo đang chạy trên cloud.

# Review trên Streamlit

Mở dashboard và chọn **Review**. Giao diện dùng dữ liệu từ FastAPI, với hàng đợi
chờ được lấy từ toàn bộ database thay vì chỉ lọc 1.000 bản ghi gần nhất.

## Quy trình gán nhãn

1. Dùng **Tìm nội dung hoặc intent** để lọc theo một đoạn câu hoặc intent dự đoán,
   rồi bấm **Tìm kiếm**. Bỏ trống ô tìm kiếm để xem lại toàn bộ hàng đợi chờ.
2. Mỗi trang có tối đa 25 mẫu, ưu tiên mẫu chờ lâu nhất. Dùng **Trang trước/sau**
   để chuyển trang. Bộ đếm **Mẫu chờ review** luôn là tổng pending, kể cả khi tìm kiếm.
3. Chọn mẫu bằng nội dung câu trong **Mẫu cần review**. Nội dung đầy đủ, intent dự đoán
   và model hiện ở bên dưới; **Thông tin mẫu** chứa event ID, schema và thời điểm vào queue.
4. Nhập nhãn, chọn `EXISTING_INTENT` hoặc `NEW_INTENT`. Với `TRUE_OOS`, hệ thống lưu
   nhãn `oos` và không cần điền ô nhãn.
5. Bấm **Lưu và sang mẫu tiếp theo**. Chỉ sau khi API xác nhận đã lưu, mẫu được lấy
   khỏi hàng đợi chờ và giao diện chọn mẫu kế tiếp. Ô nhãn và loại nhãn được tách theo
   mẫu để không mang nhãn của câu trước sang câu sau.

Nếu nhãn trống hoặc API báo lỗi, giao diện không tự chuyển mẫu; nhãn đang nhập vẫn
được giữ để sửa hoặc gửi lại. Không tự làm mới form trong lúc review. **Làm mới review**
chủ động lấy dữ liệu mới. Đây chưa phải chức năng lưu nháp lâu dài: đổi mẫu/đóng phiên
có thể mất nhãn chưa gửi. **Review gần đây (50 mẫu)** vẫn cho xem các bản ghi gần nhất.

Trong chế độ batch/managed stream, review do pipeline quản lý; màn hình chỉ cho
tìm kiếm và xem mẫu, không hiện form lưu nhãn thủ công.

## API và tương thích

`GET /reviews/queue?limit=25&offset=0&search=wallet` trả về:

```json
{
  "items": [],
  "total": 0,
  "pending_total": 0,
  "offset": 0,
  "limit": 25
}
```

`items` chứa các bản ghi `PENDING` cùng nội dung, intent dự đoán, model và schema.
`total` là số mẫu khớp tìm kiếm; `pending_total` là tổng số mẫu đang chờ.
Giới hạn trang 1–100, offset không âm, chuỗi tìm kiếm tối đa 200 ký tự. Tìm kiếm dùng
chuỗi con theo nghĩa đen, nên `%` và `_` không trở thành wildcard SQL.
Các bộ đếm và items được đọc trong cùng một snapshot SQLite. Sắp xếp bằng
`created_at, id` để có thứ tự ổn định cả khi nhiều mẫu có cùng timestamp.

`GET /reviews` vẫn trả list như trước để giữ tương thích cho các client khác.
Endpoint mới dùng cùng database được chọn bởi dashboard/stream controller và được
cho phép ở proxy demo có Bearer token; không bỏ qua xác thực.

Cần cập nhật API và dashboard cùng phiên bản. Thay đổi mã nguồn không tự triển khai
lại demo Modal đang chạy. Phân quyền theo người dùng, nhận quyền sở hữu review và
lưu nháp lâu dài thuộc các phần nâng cấp tiếp theo.

## Kiểm chứng

- Test API/database: phân trang, tìm kiếm literal, tham số sai, thứ tự khi timestamp
  trùng và mẫu chờ cũ phía ngoài 1.000 bản ghi mới nhất; có đọc thử database read-only.
- Streamlit AppTest: lưu rồi chuyển mẫu, xóa nhãn cũ, giữ form khi lỗi, TRUE_OOS,
  tìm kiếm không có kết quả, chuyển trang và thu trang cuối sau khi đã lưu hết mẫu.
- Proxy demo: endpoint queue yêu cầu token, chuyển tiếp query và chỉ cho phép GET.
- Kiểm tra trực tiếp bằng trình duyệt trên dữ liệu mock riêng, không dùng GPU.

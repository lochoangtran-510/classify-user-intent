# 01 — Đặc tả sản phẩm

## 1. Bài toán và người dùng

Luma là một cổng trợ lý cá nhân đa dịch vụ dùng dữ liệu demo: một người có thể xem lịch làm việc, tạo nhắc việc, gửi đơn nghỉ phép, tra chuyến bay, đặt bàn và theo dõi phiếu hỗ trợ trong cùng giao diện. Giá trị cần thể hiện là **yêu cầu trở thành một công việc có kết quả và lịch sử**, thay vì chỉ hiển thị nhãn intent.

| Vai trò | Nhu cầu | Ranh giới |
|---|---|---|
| Người dùng | Chọn/gửi yêu cầu, bổ sung thông tin, xác nhận, xem và hủy hoạt động phù hợp | Chỉ dữ liệu của mình |
| Nhân viên hỗ trợ | Nhận phiếu, xử lý, đề xuất sửa phân loại | Theo phạm vi được cấp; không mặc định được promote model |
| Người review nhãn | Xem ngữ cảnh và ví dụ, xác nhận hoặc trả lại đề xuất nhãn | Review không thực thi lại nghiệp vụ |
| Người vận hành | Theo dõi dịch vụ, phát hành, backup và phục hồi | Quyền vận hành không tự cấp quyền đọc toàn bộ nội dung người dùng |

Hiện code demo có `CUSTOMER` và `AGENT`. Review/operator là phân tách quyền mục tiêu, không phải bốn role đã được triển khai.

## 2. Danh mục 10 domain

Số lượng dưới đây là số intent gắn với handler được khai báo tại thời điểm viết, chưa phải chứng nhận mỗi chức năng đã được nghiệm thu độc lập.

| Domain | Chức năng hiện khai báo | Số | Giới hạn |
|---|---|---:|---|
| `work` | `meeting_schedule`, `pto_balance`, `pto_request`, `pto_request_status` | 4 | Lịch và số ngày phép demo; chưa có quy trình người quản lý phê duyệt |
| `home` | `reminder`, `todo_list`, `todo_list_update`, `shopping_list` | 4 | Nhắc việc được lưu; chưa có worker gửi thông báo |
| `travel` | `flight_status` | 1 | Tra dữ liệu chuyến bay demo, không phải trạng thái trực tiếp |
| `auto_and_commute` | `distance` | 1 | Khoảng cách cố định giữa địa điểm giả lập; không chỉ đường thực tế |
| `kitchen_and_dining` | `restaurant_suggestion`, `restaurant_reservation`, `cancel_reservation` | 3 | Đặt bàn trong dữ liệu demo; không gửi đến nhà hàng |
| `banking` | `balance`, `transactions`, `spending_history` | 3 | Dữ liệu tài chính giả; chưa tích hợp ngân hàng |
| `credit_cards` | `report_lost_card`, `damaged_card`, `card_declined` | 3 | Tạo phiếu hỗ trợ; không khóa thẻ hoặc thực hiện giao dịch thật |
| `utility` | `time`, `date`, `calculator`, `measurement_conversion` | 4 | Tập phép tính/đơn vị được cho phép; không chạy mã do người dùng nhập |
| `small_talk` | `greeting`, `what_can_i_ask_you`, `what_is_your_name`, `are_you_a_bot`, `thank_you`, `goodbye` | 6 | Câu trả lời theo chức năng; không phải chatbot kiến thức tổng quát |
| `meta` | `repeat` | 1 | Đọc kết quả hoạt động của chính mình; không thực thi lại tác vụ |
| **Tổng** | | **30** | **10 domain có handler** |

**PRD-001 — Phạm vi trung thực.** Giao diện phải thể hiện riêng domain, chức năng đã bật, nhãn model nhận diện được và chế độ demo. Domain chưa có handler vẫn có mô tả phạm vi, không được có nút hứa thực hiện tác vụ chưa tồn tại.

## 3. Hành trình chính

### 3.1. Từ yêu cầu đến hoạt động

1. Người dùng nhập một yêu cầu, ví dụ tiếng Anh: “Please remind me to call my dentist.”
2. Giao diện trình bày chức năng được gợi ý và cho phép chọn lại chức năng trong catalog.
3. Người dùng nhập tiêu đề và thời gian qua biểu mẫu. Chưa giả định mô hình trích xuất được các trường này.
4. Giao diện hiển thị bản xem trước, người dùng xác nhận tạo nhắc việc.
5. Backend kiểm tra quyền, dữ liệu và khóa chống tạo trùng; lưu hoạt động và audit.
6. Người dùng xem kết quả trong lịch sử. Màn hình ghi rõ “Đã lưu nhắc việc demo”, không nói đã gửi thông báo.

**PRD-002 — Xác nhận thao tác.** Tạo/sửa/hủy dữ liệu nghiệp vụ phải có màn hình xác nhận chứa đối tượng và dữ liệu sẽ tác động. Dự đoán đúng intent không đủ để thực hiện hành động. Truy vấn đọc có thể trả kết quả sau khi đủ trường đầu vào.

**PRD-003 — Chọn lại chức năng.** Người dùng được chủ động chọn một chức năng đang bật khi gợi ý sai hoặc inference không dùng được. UI phải ghi nhận đây là lựa chọn của người dùng; backend vẫn kiểm tra quyền và dữ liệu. Lựa chọn đó là đề xuất nhãn, chưa phải ground truth được duyệt.

### 3.2. Phân biệt các trường hợp không tự định tuyến

| Trạng thái | Ý nghĩa | Trải nghiệm yêu cầu |
|---|---|---|
| `SUPPORTED` | Prediction được chấp nhận và có handler | Đề xuất chức năng và biểu mẫu phù hợp |
| `UNSUPPORTED` | Prediction được chấp nhận nhưng chưa có handler | Thông báo chức năng chưa tích hợp; cho chọn dịch vụ hoặc tạo phiếu thủ công |
| `REJECTED` | Bộ từ chối đánh dấu OOD | Thông báo chưa xác định được chức năng; cho chọn thủ công hoặc nhờ nhân viên |
| `UNAVAILABLE` | Dịch vụ inference lỗi/không sẵn sàng | Vẫn nhận yêu cầu thủ công khi kho dữ liệu còn hoạt động; không tạo prediction giả |

**PRD-004 — Không bỏ rơi yêu cầu.** Cả ba trạng thái cuối phải có đường xử lý thủ công. Backend lưu trạng thái và lý do riêng để thống kê; không gộp tất cả thành “intent mới”. Nếu kho dữ liệu cũng lỗi, UI phải báo chưa lưu thành công và giữ nội dung để thử lại.

### 3.3. Nhân viên xử lý phiếu

Người dùng xác nhận tạo phiếu → nhân viên nhận phiếu → xử lý hoặc chờ bổ sung → giải quyết → đóng. Nhân viên thấy dự đoán ban đầu và có thể đề xuất sửa nhãn, nhưng việc sửa nhãn không sửa lịch sử prediction và không chạy lại hành động.

**PRD-005 — Phân biệt xử lý và gán nhãn.** “Phiếu đã giải quyết”, “đề xuất nhãn đã gửi”, “review đã xác nhận” và “mẫu đã vào snapshot train” là các sự kiện riêng. UI không dùng một dấu hoàn thành cho cả bốn.

## 4. Các màn hình

| Màn hình | Nội dung tối thiểu |
|---|---|
| Trang chính | Danh mục dịch vụ, ô nhập yêu cầu, nhãn chế độ demo/model, lịch sử gần đây |
| Chi tiết yêu cầu | Nội dung, gợi ý chức năng, trạng thái định tuyến, chọn lại chức năng, biểu mẫu |
| Xác nhận | Đối tượng, trường đã nhập, điều kiện hủy, nút xác nhận một lần |
| Hoạt động của tôi | Danh sách phân trang, trạng thái, thời gian, chi tiết và thao tác được phép |
| Phiếu của tôi | Tình trạng, nhân viên đang xử lý, lịch sử thay đổi được phép xem |
| Workspace nhân viên | Hàng đợi, nhận phiếu, chuyển trạng thái, đề xuất nhãn có lý do |
| Review MLOps | Nhãn đề xuất, prediction gốc, ví dụ đối chiếu, trạng thái review và nguồn dữ liệu |

**PRD-006 — Giữ frontend hiện có.** Bản đầu tiên phát triển trên web tĩnh + FastAPI hiện có. Streamlit tiếp tục phục vụ nhân viên/MLOps. Chỉ đổi framework khi có yêu cầu cụ thể mà kiến trúc hiện tại không đáp ứng được và có so sánh chi phí chuyển đổi.

**PRD-007 — Lỗi và khả năng sử dụng.** UI phải giữ dữ liệu nhập khi lỗi mạng, hiển thị trạng thái đang xử lý, không thông báo thành công trước receipt, dùng được bằng bàn phím và ở chiều rộng 360 px. Nút không khả dụng phải có lý do. Kiểm tra tối thiểu một trình duyệt desktop và một kích thước mobile; không xem việc ẩn nút là phân quyền.

## 5. Ngôn ngữ và độ tin cậy

**PRD-008 — Ngôn ngữ.** Giao diện có thể dùng tiếng Việt. Bộ câu chứng minh classifier thật trong phạm vi hiện tại dùng tiếng Anh, một intent mỗi câu. Một số từ khóa tiếng Việt chạy được ở mock không chứng minh champion hiểu tiếng Việt. Không tự thêm dịch máy vào đường inference của bản đầu tiên.

**PRD-009 — Confidence.** Không trình bày confidence hiện tại như “xác suất chọn đúng chức năng”. Giá trị này phục vụ phát hiện phạm vi known/OOD. UI người dùng ưu tiên hành động rõ ràng và khả năng sửa lựa chọn; các score kỹ thuật chỉ nằm trong màn hình vận hành có chú thích.

## 6. Phạm vi các lần bàn giao

- **Bản ứng dụng đầu tiên:** hoàn thiện và nghiệm thu các luồng đã khai báo; bốn hành trình chính là nhắc việc, nghỉ phép, tra chuyến bay và đặt/hủy bàn. Có thêm kịch bản phiếu thẻ và yêu cầu không định tuyến được.
- **Mở rộng đủ 10 domain có chức năng:** `distance` với địa điểm demo và `repeat` với kết quả đã lưu đã có [bằng chứng local M5](../docs/luma-m5-20261025.md). Đây là thêm handler ứng dụng cho hai intent trong bộ 117 nhãn tham chiếu; không train lại. Chất lượng định tuyến bằng model thật và nghiệm thu staging là phạm vi riêng.
- **Tích hợp thật:** mỗi nhà cung cấp là một phạm vi mới, cần hợp đồng dữ liệu, xác thực, timeout, retry, đối soát và kết quả nghiệm thu riêng.

**PRD-010 — Đánh giá sản phẩm.** Báo cáo tỷ lệ hoàn tất hành trình, tỷ lệ chọn lại chức năng, tỷ lệ cần nhân viên, số thao tác trùng và thời gian xử lý. Báo cáo riêng theo domain/chức năng và chế độ mock/real. Không suy ra khả năng phục vụ thực tế chỉ từ số intent hoặc từ một video demo.

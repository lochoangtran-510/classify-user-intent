# 03 — Hợp đồng API

## 1. Quy ước và hiện trạng

Nguồn hiện tại là [Assistant API](../apps/assistant/main.py). Các endpoint trong mục 2–4 đã có code. Những thay đổi ở mục 5 là yêu cầu tiếp theo, chưa phải endpoint đã dùng được. Ví dụ JSON bên dưới là request minh họa; ID phải lấy từ response thật của cùng phiên người dùng.

**API-001 — Danh tính và dữ liệu.** Server lấy người dùng từ session đã xác thực, không tin `owner_id`/role trong request body. Schema hiện tại cấm trường ngoài khai báo. Cookie session cần `X-CSRF-Token` cho các thao tác ghi; bearer dành cho client được kiểm soát vẫn phải xác thực và phân quyền.

**API-002 — Retry.** Các API tạo intake, activity và ticket yêu cầu `Idempotency-Key`: 1–128 ký tự ASCII hiển thị, không khoảng trắng. Client tạo một khóa cho một thao tác, giữ nguyên khi timeout/retry, chỉ tạo khóa mới cho thao tác mới. Phạm vi khóa gồm chủ thể và thao tác. Không đưa text nhạy cảm vào khóa.

Các cập nhật dùng optimistic version có thể trả 409 sau khi lần đầu đã thành công nhưng response bị mất. Client phải GET lại để xác định trạng thái; không tự thay version rồi lặp hành động vô điều kiện. Feedback hiện chưa có hợp đồng idempotency đầy đủ; xem `API-006`.

## 2. Session, metadata và intake

| Method / path | Quyền hiện tại | Request / ý nghĩa |
|---|---|---|
| `GET /health` | Public trong demo | Process đang phục vụ; backend/model/catalog, chưa phải kiểm tra sẵn sàng đầy đủ |
| `GET /assistant/api/meta` | Public trong demo | Catalog, chế độ demo, model backend, cấu hình UI |
| `GET /assistant/api/demo/profiles` | Chỉ khi demo login bật | Danh sách profile giả |
| `POST /assistant/api/demo/login` | Chỉ khi demo login bật | `profile_id`; tạo session demo |
| `GET /assistant/api/me` | Đã đăng nhập | Danh tính và CSRF token |
| `POST /assistant/api/logout` | Đã đăng nhập | Hủy session |
| `POST /assistant/api/requests` | Customer | `text`, có idempotency key; prediction hoặc fallback thủ công |
| `GET /assistant/api/requests/{request_id}` | Chủ sở hữu | Intake đã lưu, không gọi inference lại |

Các endpoint tương ứng dưới `/support/api/` hiện là alias của nhóm metadata/session/intake. Không mặc định mọi endpoint assistant đều có alias support.

Tạo intake:

```json
{
  "text": "Please remind me to call my dentist."
}
```

`text` phải không rỗng, tối đa 4.096 ký tự. Giới hạn này không thay cho giới hạn token của model. Khi dùng runtime thật phải giữ quy tắc tokenization/truncation của bundle và ghi nhận nếu có cắt input, không âm thầm thay prompt.

Intake lưu được khi inference unavailable phải có routing `UNAVAILABLE` và event không tồn tại. Không trả nhãn giả hoặc dùng confidence mặc định để giả lập một inference thành công. Nếu persistence thất bại, trả lỗi có thể retry với khóa cũ.

## 3. Hoạt động

| Method / path | Quyền hiện tại | Request / ý nghĩa |
|---|---|---|
| `GET /assistant/api/resources` | Customer | Tài nguyên demo công khai trong ứng dụng và dữ liệu riêng của người dùng |
| `GET /assistant/api/activities` | Customer/agent | Danh sách theo quyền; hiện giới hạn 100, chưa có phân trang |
| `GET /assistant/api/activities/{activity_id}` | Chủ sở hữu/agent | Chi tiết và lịch sử phù hợp |
| `POST /assistant/api/activities` | Customer | `request_id`, `kind`, `parameters`, `confirmed`; có idempotency key |
| `POST /assistant/api/activities/{activity_id}/cancel` | Chủ sở hữu | `version`, `confirmed: true` |
| `POST /assistant/api/activities/{activity_id}/feedback` | Agent | `intent`, `reason`; nhãn hiện bị giới hạn trong `CAPABILITIES` |

Tạo nhắc việc sau khi người dùng xác nhận; thời điểm ví dụ phải được thay bằng một thời điểm tương lai khi chạy:

```json
{
  "request_id": "request-id-from-intake-response",
  "kind": "reminder",
  "parameters": {
    "title": "Gọi nha sĩ",
    "due_at": "2026-11-01T09:00:00+07:00"
  },
  "confirmed": true
}
```

`kind` phải là handler đang bật. Nếu khác gợi ý, UI phải có lựa chọn rõ của người dùng và server ghi provenance theo `ARC-005`. `parameters` hiện là object linh hoạt; từng handler phải kiểm tra trường, kiểu, độ dài, quyền đối tượng và trạng thái, không chuyển nguyên object này sang dịch vụ ngoài.

Hủy hoạt động:

```json
{
  "version": 1,
  "confirmed": true
}
```

## 4. Phiếu hỗ trợ

| Method / path | Quyền hiện tại | Request / ý nghĩa |
|---|---|---|
| `GET /support/api/cards` | Customer | Thẻ demo của mình |
| `GET /support/api/transactions` | Customer | Giao dịch demo của mình |
| `POST /support/api/tickets` | Customer | Tạo phiếu cho intake; có idempotency key |
| `GET /support/api/tickets` | Customer/agent | Danh sách theo quyền, lọc `status` |
| `GET /support/api/tickets/{ticket_id}` | Chủ sở hữu/agent | Chi tiết |
| `POST /support/api/tickets/{ticket_id}/claim` | Agent | `version` |
| `POST /support/api/tickets/{ticket_id}/status` | Agent được giao | `version`, `status`, `note` |
| `POST /support/api/tickets/{ticket_id}/classification` | Agent theo điều kiện store | `version`, `intent`, `reason` |

Tạo phiếu thủ công:

```json
{
  "request_id": "request-id-from-intake-response",
  "flow": "manual",
  "note": "Tôi muốn nhân viên hỗ trợ kiểm tra yêu cầu này.",
  "confirmed": true
}
```

Các `flow` hiện có: `lost_card`, `damaged_card`, `declined_card`, `manual`. `card_id`/`transaction_id` được kiểm tra theo flow và chủ sở hữu. `note` tối đa 1.000 ký tự. Classification hiện nhận ba intent thẻ hoặc `oos`; đây không phải endpoint gán tùy ý toàn bộ 117 nhãn.

## 5. Hợp đồng cần hoàn thiện

**API-003 — Mã lỗi có thể xử lý.** Giữ `detail` để tương thích client hiện tại; bổ sung `code` ổn định và `request_id` phục vụ trace. Phân biệt ít nhất `IDEMPOTENCY_CONFLICT`, `REQUEST_IN_PROGRESS`, `VERSION_CONFLICT`, `INVALID_TRANSITION`, `RATE_LIMITED`, `DEPENDENCY_UNAVAILABLE`. Không trả stack trace, token hoặc nội dung của người khác.

| HTTP | Ý nghĩa mục tiêu | Client xử lý |
|---|---|---|
| 401 | Chưa xác thực/phiên hết hạn | Đăng nhập lại, giữ nội dung chưa gửi |
| 403 | Thiếu quyền hoặc CSRF không hợp lệ | Không retry vô hạn |
| 404 | Không tồn tại hoặc không được xem đối tượng đó | Không tiết lộ đối tượng của người khác |
| 409 | Khóa/payload, đang xử lý hoặc version/trạng thái xung đột | Theo `code`; dùng `Retry-After` nếu đang xử lý, hoặc tải lại chi tiết |
| 422 | Input không hợp lệ | Hiển thị lỗi đúng trường |
| 429 | Vượt quota | Tôn trọng `Retry-After`, giữ khóa |
| 503 | Không thể tiếp nhận bền vững/dịch vụ bắt buộc lỗi | Giữ dữ liệu nhập; retry hữu hạn với khóa cũ |

429, mã lỗi máy đọc được và readiness bên dưới là phần cần bổ sung. Hiện `PredictionInProgress` trả 409 với `Retry-After: 1`. Fallback inference unavailable đã lưu được intake là kết quả nghiệp vụ hợp lệ, không bắt buộc chuyển thành 503.

**API-004 — Phân trang.** Bổ sung truy vấn giới hạn 1–100, sắp xếp ổn định theo thời gian và ID, trả vị trí trang tiếp theo cho activities/tickets. Tổng số phải theo đúng quyền và bộ lọc. Không âm thầm thay response list cũ thành object: client hiện tại phải được chuyển cùng release hoặc có phiên bản API rõ ràng.

**API-005 — Readiness.** Đề xuất `GET /ready` trả trạng thái kho dữ liệu, tương thích catalog/config và khả năng hoạt động thủ công. Không gọi GPU chỉ để kiểm tra sức khỏe. Inference có thể `degraded` trong khi chức năng thủ công vẫn `ready`; response phải nói rõ khả năng nào dùng được. Health/metadata public ở staging chỉ công bố thông tin tối thiểu; chi tiết version/artifact dành cho operator.

**API-006 — Feedback có thể retry.** Bổ sung khóa thao tác hoặc unique constraint tương đương cho đề xuất nhãn. Retry sau mất response chỉ có một proposal/review liên kết. Các endpoint sửa nhãn phải trả proposal ID và trạng thái chờ review, không ngụ ý đã thêm vào train.

**API-007 — Tương thích và OpenAPI.** Mỗi release lưu hợp đồng OpenAPI và kiểm tra các field/status/enum client đang dùng. Giữ alias cũ cho đến khi tất cả client đã chuyển. Test hợp đồng chạy bằng mock; không cần gọi model để kiểm tra schema HTTP.

## 6. Core MLOps API

Core hiện có `/predict`, `/events`, `/reviews`, `/reviews/queue`, `/reviews/{event_id}/complete`, `/models/*`, `/monitoring/run` và các endpoint điều khiển stream/demo. Các endpoint này không trở thành public chỉ vì web người dùng được mở.

`/reviews/queue` đã có phân trang/tìm kiếm theo [hợp đồng review hiện tại](../docs/review-interface.md). Trước staging, cần xác thực theo role/scope cho đọc dữ liệu, review, điều khiển stream và vận hành. Nếu cho nhiều client gọi thẳng `/predict`, phải bổ sung namespace idempotency theo danh tính; namespace toàn DB của core hiện tại không đủ để coi đó là API đa người dùng công khai.

# 02 — Kiến trúc và dữ liệu

Bản vẽ đi kèm: [file draw.io gồm 3 trang](diagrams/luma-architecture.drawio) · [mở từng trang trong draw.io](diagrams/open-in-drawio.html). Sơ đồ biểu diễn kiến trúc mục tiêu theo đặc tả; không xác nhận các thành phần đã được triển khai hoặc nghiệm thu. Airflow, GCP và vLLM được đánh dấu là đề xuất/có điều kiện.

![Kiến trúc tổng thể Luma](diagrams/01-system-architecture.png)

## 1. Thành phần và ranh giới

| Thành phần | Trách nhiệm | Không phụ trách |
|---|---|---|
| Web người dùng | Nhập yêu cầu, chọn chức năng, biểu mẫu, xác nhận, lịch sử | Quyết định quyền hoặc tự thực thi nghiệp vụ |
| Assistant API | Danh tính, giới hạn đầu vào, intake, định tuyến, hoạt động/phiếu | Huấn luyện hoặc tự promote model |
| PredictionService / gateway | Gọi runtime đã cấu hình, lưu prediction và lineage | Cấp quyền thao tác dựa trên intent |
| Catalog / router | Ánh xạ intent sang domain và handler phiên bản xác định | Tạo nhãn mới hoặc che lỗi OOD |
| ActivityStore / SupportStore | Kiểm tra sở hữu, giao dịch dữ liệu, receipt, version và audit | Gọi mạng/GPU trong giao dịch DB dài |
| Staff / review | Xử lý nghiệp vụ và xác nhận dữ liệu theo quyền | Viết lại prediction lịch sử |
| Airflow tương lai | Chạy audit, backup, quy trình MLOps nền | Phục vụ request tương tác hoặc thông báo theo giây |

**ARC-001 — Tách đường tương tác và tác vụ nền.** Một request không chờ DAG Airflow hoàn tất. Các chức năng đọc/ghi dữ liệu demo hoạt động độc lập với training. Kết nối inference lỗi phải có fallback theo `PRD-004`.

## 2. Tham chiếu model và catalog

Catalog hiện tại: `personal-assistant-v2` (30 handler sau M5), model tham chiếu `candidate-auto-807e6fe469bb45b3`, 117 intent. Nguồn mapping là [assistant_capabilities_v1.json](../configs/assistant_capabilities_v1.json); tên file được giữ để tương thích cấu hình. Champion được đóng băng bằng manifest và checksum artifact thực tế khi tạo release, không chỉ bằng chuỗi tên này.

Một số prediction lịch sử dùng domain kỹ thuật `discovered`. Đây không phải domain nghiệp vụ thứ 11. Router lấy domain chuẩn từ mapping; prediction gốc vẫn được giữ nguyên.

**ARC-002 — Tính tương thích.** Khi bật runtime thật, startup/readiness phải kiểm tra model/schema và tập label với phiên bản catalog. Label lạ không được tự chuyển sang một handler gần giống. Sai manifest phải chặn chế độ tự gợi ý chức năng và báo nguyên nhân; vẫn có thể cho chọn thủ công nếu kho nghiệp vụ khỏe.

Một release phải truy được: commit ứng dụng, image digest, config hash, catalog version/hash, model version, schema version, manifest hash và tham chiếu runtime. Thay catalog không làm đổi cách giải thích request đã lưu.

## 3. Trình tự xử lý

1. Xác thực và kiểm tra quyền, kích thước, quota trước khi gọi inference.
2. Tra khóa idempotency theo người dùng và thao tác; nếu đã có receipt thì trả lại.
3. Gọi PredictionService ngoài giao dịch ghi nghiệp vụ. Ghi prediction theo cơ chế idempotency của core.
4. Định tuyến bằng catalog cố định của request; lưu intake và liên kết prediction nếu có.
5. Người dùng chọn/xác nhận chức năng. Backend kiểm tra lại ownership, trường bắt buộc và trạng thái đối tượng.
6. Ghi hoạt động hoặc phiếu cùng audit và receipt trong một giao dịch ngắn.
7. Trả receipt; các lần truy vấn chi tiết lấy trạng thái hiện tại.

**ARC-003 — Chống tạo trùng.** Cùng người dùng, thao tác, khóa và payload phải trả cùng receipt; cùng khóa nhưng payload khác trả 409. Một intake chỉ được tạo một activity hoặc một ticket theo thiết kế hiện tại. Muốn làm việc khác, tạo intake mới. Hai người dùng dùng cùng chuỗi khóa không được chia sẻ kết quả.

Receipt là kết quả của thao tác tại thời điểm tạo. Retry create sau khi đối tượng bị hủy vẫn trả receipt tạo ban đầu; UI lấy chi tiết hiện tại nếu cần trạng thái mới nhất. Không đổi ý nghĩa này âm thầm khi nâng API.

**ARC-004 — Tính nhất quán.** Ghi nghiệp vụ, audit và receipt phải cùng commit hoặc cùng rollback. Prediction và intake là hai bước có cơ chế phục hồi, không được mô tả như một giao dịch xuyên GPU và DB. Nếu process chết sau khi GPU xử lý nhưng trước khi lưu kết quả, không cam kết “GPU chỉ chạy đúng một lần”. Đối với dịch vụ ngoài sau này, cần outbox/ledger và đối soát riêng trước khi bật side effect thật.

## 4. Dữ liệu và nguồn gốc

Tên logic dưới đây mô tả hợp đồng mục tiêu; không bắt buộc đổi tên bảng hiện có.

| Đối tượng | Trường/quan hệ cần truy được |
|---|---|
| Principal / session | ID chủ thể, role/scope, thời hạn, session hash; không lưu token thô |
| Intake | ID, owner, text hoặc tham chiếu có kiểm soát, hash payload, khóa, thời gian, event ID có thể rỗng |
| Prediction event | Nhãn gốc, domain gốc, score/OOD, model/schema/runtime, timing; bất biến |
| Routing decision | Event/intake, catalog version, domain chuẩn, `SUPPORTED/UNSUPPORTED/REJECTED/UNAVAILABLE`, handler |
| Activity / ticket | Chủ sở hữu, intake, loại thao tác, tham số đã kiểm tra, trạng thái, version, người phụ trách nếu có |
| Receipt / audit | Khóa theo chủ thể, hash payload, kết quả; actor, hành động, before/after phù hợp, thời gian |
| Label proposal / review | Nhãn đề xuất, lý do, người đề xuất, event ID, reviewer, quyết định và thời gian |
| Dataset snapshot | ID/hash, danh sách nguồn được duyệt, split, phiên bản quy tắc chọn và loại bỏ trùng |
| Release / job ledger | Commit, artifact hashes, model/catalog/config, remote reference, trạng thái và quyết định triển khai |

**ARC-005 — Phân biệt nguồn lựa chọn.** Phải lưu được handler do model gợi ý và handler người dùng thực sự chọn, cùng nguồn `MODEL_SUGGESTION` hoặc `USER_SELECTION`. Đây là trường mục tiêu cần bổ sung nếu dữ liệu hiện tại chỉ suy được từ feedback. Không ghi đè routing gốc để khiến model trông như đã dự đoán đúng.

Mốc thời gian lưu UTC có timezone; giao diện chuyển sang `Asia/Ho_Chi_Minh`. Các ngày nghiệp vụ như ngày bắt đầu nghỉ phép là kiểu ngày riêng, không chuyển múi giờ như timestamp.

## 5. Trạng thái nghiệp vụ

### Phiếu hỗ trợ

| Từ | Được chuyển đến |
|---|---|
| `OPEN` | `IN_PROGRESS` |
| `IN_PROGRESS` | `WAITING_CUSTOMER`, `RESOLVED` |
| `WAITING_CUSTOMER` | `IN_PROGRESS`, `RESOLVED` |
| `RESOLVED` | `CLOSED` |
| `CLOSED` | Không có trong bản đầu |

Nhận phiếu gắn assignee và tăng version; hiện không tự chuyển `OPEN` sang `IN_PROGRESS`. Thay trạng thái cần đúng assignee, version hiện tại và lý do. Hai nhân viên nhận đồng thời: chỉ một người thành công, người còn lại nhận conflict và tải lại.

### Hoạt động

| Loại | Trạng thái tạo hiện tại | Hủy |
|---|---|---|
| Truy vấn đọc/tiện ích/trò chuyện | `DONE` | Không |
| Nhắc việc / thêm việc | `ACTIVE` | Chủ sở hữu xác nhận, nếu hành động cho phép |
| Đơn nghỉ phép | `PENDING` | Theo điều kiện cho phép; không giả định đã có bước duyệt |
| Đặt bàn | `CONFIRMED` | Chủ sở hữu xác nhận → `CANCELLED` |
| Hoạt động hủy đặt bàn | `DONE` | Đồng thời đổi booking đích sang `CANCELLED` |

**ARC-006 — Kiểm tra chuyển trạng thái.** Mọi cập nhật kiểm tra trạng thái nguồn, quyền và version trong cùng giao dịch. Không nhận trạng thái bất kỳ từ client. Hủy bằng intent `cancel_reservation` và hủy từ màn hình lịch sử phải tuân cùng điều kiện và cùng quy tắc audit.

## 6. Dữ liệu đầu vào nghiệp vụ

- Nhắc việc: tiêu đề và thời gian tương lai có timezone. Việc lưu không đồng nghĩa đã có tác vụ gửi thông báo.
- Nghỉ phép: ngày bắt đầu/kết thúc hợp lệ, thứ tự đúng, lý do; hạn mức demo phải có chú thích, không được diễn giải là chính sách HR thật.
- Đặt bàn: nhà hàng tồn tại trong catalog, số khách hợp lệ, ngày/giờ tương lai theo múi giờ nhà hàng. Kiểm tra ngày hiện có cần được mở rộng nếu chưa chặn giờ đã qua trong cùng ngày.
- Thẻ/giao dịch/booking: đối tượng phải thuộc người dùng, dù ID do UI hay mô hình cung cấp.
- Máy tính: chỉ phép toán được cho phép, giới hạn độ dài/độ phức tạp; không thực thi mã tự do.

Các quy tắc này được kiểm tra ở server; frontend chỉ giúp nhập đúng.

## 7. Phản hồi và học lại

**ARC-007 — Vòng đời nhãn.** Feedback mới là đề xuất chờ review. Reviewer xác nhận mới tạo nhãn được duyệt. Nhãn được duyệt vẫn chưa tự động thuộc train: phải qua lựa chọn dữ liệu, loại trùng, split và snapshot. Event không tồn tại do inference unavailable phải được đánh dấu không liên kết, không tự chế event để lấp chỗ trống.

Phải phân biệt sửa nhãn intent đã biết, đề xuất intent mới và xác nhận OOS. Mẫu audit/evaluation có mục đích riêng không được chảy sang train. Hiện đường feedback cho activity và ticket có tập nhãn khác nhau; việc hợp nhất review cần schema có phiên bản, không chỉ mở rộng ô nhập tự do.

**ARC-008 — Giữ chứng cứ.** Mọi nhãn dùng train truy được về review và snapshot; mọi mẫu loại bỏ có lý do. Dashboard phải thể hiện các bước đề xuất → được duyệt → đủ điều kiện dữ liệu → có trong snapshot → candidate đã học → triển khai. Không coi mẫu chưa được train là nhãn vô ích, và không coi nhãn đã train là nhãn model đã học tốt.

Tham chiếu chẩn đoán hiện có: [audit review và backlog](../docs/review-feedback-audit-20261023.md). Đặc tả này yêu cầu truy vết bằng cache; không tự khởi động thí nghiệm cải thiện chất lượng.

## 8. Lưu trữ và mở rộng

SQLite phù hợp với demo trên một host và một nguồn ghi được kiểm soát. Trước khi tăng worker/replica, phải đo xung đột và kiểm chứng backup, khóa, ownership và idempotency. Postgres cho dữ liệu ứng dụng chỉ là bước tiếp theo khi nhu cầu đồng thời hoặc triển khai nhiều host yêu cầu.

Metadata DB của Airflow là kho riêng. Việc chọn Postgres cho Airflow không bắt buộc chuyển toàn bộ ứng dụng cùng lúc. Không trỏ demo mới vào DB của chuỗi nghiên cứu 6.000 request.

## 9. Phân bố GCP và Modal — chạy cloud theo phiên demo

| Nơi chạy | Phạm vi pilot | Dữ liệu/trách nhiệm |
|---|---|---|
| GCP Compute Engine, một VM | Web/API, SQLite, staff, Airflow + metadata Postgres bằng Docker Compose | Nguồn ghi nghiệp vụ trên persistent disk; bật/tắt theo phiên, không phụ thuộc máy phát triển |
| GCP Cloud Storage | Bucket private cho backup/report | Bản sao snapshot và manifest/checksum; không phải DB đang hoạt động |
| Modal | Runtime champion GPU khi cần inference thật | Nạp bundle/cache hiện có, trả prediction; 30 credit/tháng dùng chung với các app khác trong workspace |
| GCP Cloud Run, nếu mở rộng | Endpoint metadata không lưu trạng thái, sau khi có dự toán | Không chuyển nguyên ứng dụng SQLite lên filesystem tạm của container |
| Máy cá nhân / CI | Phát triển, kiểm thử và thao tác quản trị khi cần | Không giữ dịch vụ hoặc dữ liệu duy nhất mà bản demo cloud phụ thuộc |

Đường nghiệp vụ là trình duyệt → HTTPS trên VM → API → gateway → Modal → lưu kết quả trên persistent disk của VM. Đường backup là snapshot nhất quán trên VM → Cloud Storage → tải về vùng restore riêng. Không tải weights từ GCP sang Modal cho từng request; tái sử dụng cache model đã xác minh. Không đặt thêm GCP proxy giữa API và Modal chỉ để thể hiện tích hợp cloud.

Cloud Storage không thay thế SQLite/Postgres bằng cách mount bucket làm file DB. Nếu sau này đưa API có ghi trạng thái lên Cloud Run, cần thiết kế persistence riêng và vượt lại các kiểm tra transaction, idempotency, session và ownership. Ranh giới triển khai và ngân sách được quy định trong [05-orchestration-delivery.md](05-orchestration-delivery.md).

DB ứng dụng vẫn có thể dùng SQLite ở mốc một VM/một nguồn ghi đã kiểm chứng; không buộc chuyển schema chỉ vì đổi host. Metadata Airflow dùng Postgres riêng trên cùng VM, khác DB/volume với ứng dụng. Dữ liệu, log cần giữ, secret/config và image reference phải có vị trí bền vững và cách tái tạo rõ. Data disk không tự xóa khi xóa VM; teardown xóa dữ liệu là bước riêng sau kiểm tra backup. Một VM là điểm lỗi đơn: bản demo không có cam kết HA hoặc luôn online.

`LocalExecutor` của Airflow nghĩa là task chạy trên host của scheduler — trong phương án này là VM GCP — chứ không yêu cầu máy cá nhân. Khi VM tắt, web và scheduler không phục vụ; `catchup=False` và trigger thủ công tránh tự chạy bù một loạt thí nghiệm khi bật lại.

## 9. Bộ sơ đồ kiến trúc

Các trang được tạo qua MCP chính thức của draw.io (`https://mcp.draw.io/mcp`) ngày 2026-10-24. File `.drawio` chứa các khối, nhóm, nhãn và đường nối chỉnh sửa được. PNG/SVG là bản xem trước được dựng từ cùng mô hình bố cục, không phải ảnh chụp giao diện draw.io. Đường nối trong file cục bộ được lưu cố định; liên kết MCP có thể tự điều chỉnh đường nối khi mở.

| Trang | Nội dung | Xem trước |
|---|---|---|
| 01 · Tổng thể | Web/staff/review, Assistant API, core MLOps, prediction/gateway, router, kho dữ liệu và ranh giới tác vụ nền | [PNG](diagrams/01-system-architecture.png) · [SVG](diagrams/01-system-architecture.svg) |
| 02 · Request & nhất quán | Quyền, idempotency, bốn trạng thái routing, fallback thủ công, xác nhận và giao dịch ngắn | [PNG](diagrams/02-request-flow.png) · [SVG](diagrams/02-request-flow.svg) |
| 03 · MLOps & phát hành | Proposal → review → snapshot → candidate → gate; CD ứng dụng độc lập; ba DAG Airflow đề xuất và các mốc tùy chọn | [PNG](diagrams/03-mlops-delivery.png) · [SVG](diagrams/03-mlops-delivery.svg) |

Trong cấu hình demo hiện tại, các bảng nghiệp vụ và prediction dùng cùng `runtime/support-demo/app.db`; sơ đồ không yêu cầu tách thành nhiều cơ sở dữ liệu. Artifact/registry là kho logic riêng. Reviewer/operator là phân tách quyền mục tiêu; quota, scope, bảo vệ core API và CD vẫn phải nghiệm thu theo các mốc tương ứng.

Mở file `.drawio` bằng **File → Open from → Device** trong draw.io; chọn trang ở thanh dưới. Trang HTML đi kèm chứa liên kết mở trực tiếp từng sơ đồ do MCP trả về và không cần điều khiển trình duyệt tự động.

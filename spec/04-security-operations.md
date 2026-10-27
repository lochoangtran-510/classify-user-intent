# 04 — Bảo mật và vận hành

## 1. Môi trường và điều kiện mở truy cập

| Môi trường | Danh tính và dữ liệu | Mạng |
|---|---|---|
| Local demo | Profile giả, dữ liệu giả, mock inference mặc định | Bind localhost như Compose hiện tại |
| CI | Fixture tạm, mock, không credential GPU/cloud | Cô lập; không mount DB/weights cá nhân |
| Staging có người dùng | Danh tính được xác thực, scope rõ, dữ liệu demo hoặc dữ liệu đã được phép | HTTPS; bảo vệ cả API, staff và MLOps |
| Thử runtime thật | Model bundle cố định, tập input được cho phép | Gateway riêng, timeout/quota và budget rõ |
| GCP pilot | Project riêng, bucket backup/report private; credential ngắn hạn cho CI | Truy cập theo IAM; không public raw data hoặc mount bucket làm DB |
| GCP VM demo theo phiên | Web/API, staff, SQLite và Airflow/Postgres trên persistent disk | HTTPS cho ứng dụng; quản trị qua đường được xác thực; DB không mở public |
| Modal GPU | Runtime champion theo nhu cầu, quota và budget theo tháng | Client được xác thực, giới hạn một pool GPU hoạt động trong thử nghiệm |

Demo login hiện cho chọn profile, kể cả profile nhân viên. Nó giúp thử quyền trong ứng dụng, **không chứng minh người truy cập là nhân viên đó**.

**SEC-001 — Xác thực staging.** Tắt và chặn endpoint demo login bên ngoài local/CI. Dùng một nhà cung cấp OIDC hoặc gateway xác thực có kiểm chứng; backend phải kiểm tra danh tính, issuer/audience/thời hạn theo cơ chế được chọn. Không tin header email/role do client tự gửi. Session bị thu hồi hoặc hết hạn phải hết quyền ở API, không chỉ ở giao diện.

## 2. Quyền truy cập

Ma trận dưới đây là mục tiêu trước staging. Các role có thể được cấp kết hợp một cách tường minh, không kế thừa ngầm.

| Tác vụ | Customer | Agent | Reviewer | Operator |
|---|---|---|---|---|
| Xem/tạo/hủy hoạt động cá nhân | Của mình, theo trạng thái | Chỉ đọc theo scope được cấp | Không mặc định | Không mặc định |
| Xem phiếu hỗ trợ | Của mình | Theo hàng đợi/đơn vị được cấp | Theo dữ liệu review được cấp | Chỉ metadata vận hành |
| Nhận/chuyển trạng thái phiếu | Không | Theo assignment và version | Không | Không mặc định |
| Đề xuất nhãn | Qua chọn lại chức năng | Có lý do và provenance | Có | Không mặc định |
| Xác nhận nhãn | Không | Chỉ khi có thêm quyền reviewer | Có | Không mặc định |
| Phát hành/rollback ứng dụng | Không | Không | Không | Theo môi trường được cấp |
| Promote model | Không | Không | Không | Cần quyền riêng và quality gate |

**SEC-002 — Phân quyền tại API.** Kiểm tra role, ownership và scope trên mỗi request, kể cả list, detail, export và đường truy cập trực tiếp. Mặc định từ chối khi thiếu policy. ID ngẫu nhiên hoặc nút bị ẩn không thay cho kiểm tra quyền. Nguyên tắc này phù hợp với [OWASP Authorization](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html).

MVP dùng một tổ chức demo. Muốn phục vụ nhiều doanh nghiệp phải thêm `tenant_id` xuyên danh tính, query, unique key, audit, artifact và backup; chưa được quảng bá là hệ thống multi-tenant chỉ vì có nhiều domain.

**SEC-003 — Session và trình duyệt.** HTTPS và cookie `Secure`, `HttpOnly`, `SameSite` phù hợp là bắt buộc ở staging. Giữ kiểm tra CSRF cho cookie-based writes, Origin được cho phép, CSP và thoát nội dung người dùng trước khi render. Cấu hình reverse proxy phải xác định nguồn tin cậy cho scheme/host; không mở CORS wildcard kèm credential. Bearer token không được nhúng vào HTML, URL hoặc log.

Trên VM GCP, reverse proxy là lối vào ứng dụng; không mở trực tiếp cổng DB, Docker daemon hoặc Airflow UI ra Internet. Staff/Airflow cần xác thực và phạm vi mạng quản trị riêng, có thể dùng IAP/SSH tunnel. Demo login vẫn tắt trên bản cloud. Dùng service account gắn VM với quyền bucket tối thiểu; chỉ cấp quyền start/stop/deploy cho operator/CI tương ứng. DNS và chứng chỉ phải hoạt động lại sau mỗi lần bật VM; nếu dùng IP tạm thời, quy trình start phải cập nhật địa chỉ truy cập.

## 3. Giới hạn truy cập và secret

**SEC-004 — Chặn tải trước inference.** Giới hạn kích thước request, số request theo người dùng và số inference đồng thời trước khi gọi GPU. Giá trị khởi điểm đề xuất: tối đa 2 inference đang chạy/người dùng và 20 intake mới/phút/người dùng, cấu hình được. Retry cùng một request đang chạy không được tạo thêm inference; trả 409, còn vượt quota trả 429. Quota không thay cho giới hạn chi phí ở gateway/provider.

**SEC-005 — Credential và artifact.** Không đưa token vào repository, image, fixture, XCom hoặc log. Tách quyền runtime đọc model, backup ghi kho và operator phát hành. Chỉ nạp artifact từ kho được tin cậy; xác minh checksum và manifest trước khi load. File/prompt người dùng không được trở thành đường dẫn artifact hoặc lệnh hệ thống.

Trên GCP, CI dùng Workload Identity Federation theo `DEL-003`; tài khoản chạy thử chỉ có quyền cần thiết trên bucket/project đích, không cấp Owner/Editor toàn project để tiện triển khai. Bucket bật uniform bucket-level access và public access prevention. Tách quyền ghi backup, đọc để restore và quản trị lifecycle. Trên Modal, giữ credential truy cập gateway ở backend/secret store; không đưa cho trình duyệt. IAM của GCP không thay thế quyền người dùng ứng dụng hoặc cơ chế xác thực riêng của Modal.

CI kiểm tra secret, dependency và image; ngoại lệ phải có lý do, chủ sở hữu và ngày hết hạn. Lỗi bảo mật có thể khai thác trên thành phần đang dùng phải được xử lý hoặc chặn phát hành. Danh sách scanner và phiên bản được khóa trong triển khai CI, không coi báo cáo “0 findings” là bảo đảm an toàn tuyệt đối.

## 4. Dữ liệu và audit

**SEC-006 — Giảm dữ liệu nhạy cảm.** Demo dùng người/thẻ/giao dịch giả, số thẻ chỉ hiển thị dạng che. Log thường chứa ID, thời gian, trạng thái, version và độ trễ; không ghi raw text, cookie hoặc token mặc định. Reviewer chỉ thấy nội dung cần thiết cho tác vụ. Nếu dùng dữ liệu thật phải xác định nguồn, quyền sử dụng và thời gian giữ trước khi thu thập.

Đề xuất ban đầu cho staging demo: log kỹ thuật 14 ngày, nội dung intake 30 ngày, audit metadata 90 ngày; đều là cấu hình kỹ thuật cần chốt, không phải kết luận tuân thủ pháp luật. Dataset nghiên cứu đóng băng có chính sách riêng; không cho tác vụ dọn demo xóa snapshot nghiên cứu. Backup phải có thời hạn tương ứng; xóa nội dung không được để bản sao vô thời hạn.

**SEC-007 — Audit đáng tin.** Ghi actor, đối tượng, hành động, thời gian, version và kết quả. Chỉ tài khoản dịch vụ được ghi; người dùng/agent không sửa hoặc xóa audit. Với thao tác đã commit, audit phải tồn tại trong cùng giao dịch. Với từ chối truy cập, ghi security event không chứa dữ liệu của đối tượng bị từ chối. SQLite local chưa cung cấp khả năng chống sửa log bởi quản trị host; không tuyên bố audit bất biến tuyệt đối.

## 5. Quan sát hệ thống

**OPS-001 — Truy vết.** Mỗi request có correlation ID do server tạo/kiểm tra. Truy được HTTP request → intake → event → activity/ticket → review; nếu không có event phải thấy nguyên nhân. Không dùng raw text hoặc user ID làm nhãn metrics có cardinality cao.

| Nhóm | Chỉ số tối thiểu |
|---|---|
| HTTP | Lưu lượng, p50/p95, 4xx/5xx, 409, 429, timeout |
| Inference | Queue time, runtime time, warm/cold, số lần gọi thật, lỗi, model/runtime version |
| Lưu trữ | Thời gian chờ/ghi DB, conflict, rollback, kích thước, backup age |
| Nghiệp vụ | Số intake, hoạt động hoàn tất/hủy, phiếu tồn, tuổi phiếu, duplicate prevented |
| Định tuyến | Tỷ lệ bốn trạng thái routing, chọn lại chức năng theo domain |
| Review | Pending age, thời gian review, sửa nhãn, bất đồng, tỷ lệ mẫu đi vào snapshot |
| Nền/CD | DAG/task failures, retry, heartbeat, release và rollback outcome |
| Chi phí nền tảng | GCP: chi phí sử dụng và credit đã áp dụng/số dư đủ điều kiện; Modal: GPU/CPU/RAM, số container, chi phí workspace và thời điểm cấp lại credit |

Không gọi OOD rate là error rate. Không suy ra accuracy từ confidence hay tỷ lệ hoàn tất thao tác.

**OPS-002 — SLO thử nghiệm.** Các giá trị dưới đây là mục tiêu đề xuất, chưa phải số đo. Báo cáo luôn ghi CPU/RAM, storage, số worker, backend, lượng dữ liệu và tải. Không công bố SLA 24/7 cho máy demo tắt theo nhu cầu.

| Phép đo | Điều kiện | Mục tiêu ban đầu |
|---|---|---|
| API nghiệp vụ không gọi model | 1.000 request hợp lệ, concurrency 5, sau 50 request warm-up | p95 ≤ 500 ms; không có 5xx ngoài lỗi được chủ động gây ra |
| Chống tạo trùng | 20 request đồng thời cho cùng key/payload, gồm lost-response retry | Một tác động nghiệp vụ, một receipt logic |
| Phân quyền | Toàn bộ kịch bản negative trong ma trận nghiệm thu | Không lộ hoặc sửa dữ liệu ngoài quyền |
| Khôi phục demo | Backup sạch, host/container mới | RTO ≤ 30 phút; phiên đã đóng thành công có backup kết thúc phiên; RPO ≤ 24 giờ chỉ khi lịch hằng ngày thực sự hoạt động |
| Inference thật | Cùng bundle/input/T4, tách warm/cold và concurrency | Ghi baseline trước khi đặt mục tiêu; chưa có cam kết độ trễ |

Nếu máy không đạt mục tiêu, ghi số đo và nguyên nhân trước khi thay ngưỡng; không điều chỉnh ngưỡng sau thử để biến kết quả thành pass.

## 6. Backup, lỗi và rollback

**OPS-003 — Backup phục hồi được.** Dùng cơ chế snapshot nhất quán của DB, không chỉ copy file SQLite đang ghi mà bỏ qua WAL. Backup kèm schema version, checksum và metadata release. Phục hồi vào nơi trống, kiểm tra số bản ghi, liên kết, receipt và quyền; không ghi đè DB đang dùng để thử restore. Backup hoàn tất nhưng chưa restore được không đủ nghiệm thu.

Với GCP, report restore phải ghi object URI, generation và checksum để tải đúng bản đã nghiệm thu; không chọn ngầm object mới nhất. Dọn backup phải xét cả object còn hoạt động, phiên bản cũ và soft-deleted object. Cấu hình pilot cụ thể tại `CLOUD-001`; một bản demo giả có thể tạo lại không được dùng làm lý do tắt bảo vệ dữ liệu thật.

**OPS-004 — Rollback.** Giữ release ứng dụng trước đó và manifest model hiện hành. Rollback code không restore đè DB người dùng về quá khứ. Migration dùng cách thêm trước/xóa sau để tương thích ít nhất với phiên bản trước; migration phá vỡ tương thích cần kế hoạch riêng và dừng triển khai tự động. Sau rollback, kiểm tra lại request đã tồn tại và retry không tạo trùng.

**OPS-005 — Xử lý sự cố.** Runbook phải có cách nhận biết, cô lập, kiểm tra và phục hồi cho: inference unavailable, DB locked/full, session hết hạn, catalog/model lệch, DAG bị treo và release lỗi. Có thể tắt riêng gợi ý bằng model, tác vụ nền hoặc một handler; giữ các chức năng khác khi còn an toàn để hoạt động. Theo dõi sức khỏe không tự kích hoạt GPU hoặc train.

Phiên cloud cần runbook start/stop: kiểm tra credit → bật VM → mount đúng disk → khởi động service → readiness/HTTPS → mở tác vụ thử; khi kết thúc, ngừng nhận tác vụ mới → chờ hoặc ghi trạng thái phục hồi → backup DB nhất quán → dừng container và VM → kiểm tra GPU Modal về 0. Đặt thời hạn phiên và cơ chế tự dừng có kiểm chứng để tránh quên tắt. Không gọi một phiên là đóng sạch nếu backup thất bại; lỗi phải được ghi lại và dữ liệu trên disk vẫn được giữ.

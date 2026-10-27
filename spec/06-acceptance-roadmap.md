# 06 — Lộ trình và tiêu chí nghiệm thu

## 1. Nguyên tắc chứng minh

Mỗi mốc có đầu ra quan sát được. “Có code”, “test chạy local”, “CI chạy GitHub”, “đã triển khai staging” và “đã đo bằng model thật” là năm mức bằng chứng khác nhau. Bộ specification này không đánh dấu các mốc là đã đạt.

Lưu report theo release/run tại vị trí riêng, gồm commit + trạng thái workspace nếu chưa sạch, config/model/catalog hash, fixture/snapshot hash, phần cứng, lệnh hoặc workflow, pass/fail/skipped, thời gian và hạn chế. Không đưa session/token/raw dữ liệu nhạy cảm vào report.

## 2. Thứ tự thực hiện

| Mốc | Phụ thuộc | Việc chính | Điều kiện hoàn thành | GPU/cloud |
|---|---|---|---|---|
| M0 — Mốc tái lập | Không | Chốt snapshot code/config/catalog; CI clean checkout; Compose mock tách DB nghiên cứu | CI CPU + Docker smoke có report; xác định đúng 117 nhãn/10 domain; baseline 28 handler, sau M5 là 30 | Không |
| M1 — Ứng dụng có công việc hoàn chỉnh | M0 | Hoàn thiện web/staff hiện có, form, xác nhận, lịch sử, manual fallback, retry | Bốn hành trình chính và kịch bản hỗ trợ chạy end-to-end, không tạo trùng | Không |
| M2 — Bảo vệ khi mở truy cập | M1 | Xác thực thật, role/scope, CSRF, quota, log/secret, bảo vệ core API | Ma trận quyền pass; demo login bị chặn trên staging; không lộ dữ liệu chéo | Không cần GPU; đích staging được chọn riêng |
| M3 — Vận hành và CD | M2 | Metrics/trace, readiness, backup/restore, image release, rollback | Có số đo baseline, restore report và rollback không mất dữ liệu người dùng | CPU; cloud chưa bắt buộc |
| M4 — Airflow có ích | M0 và phần backup/trace của M3 | Ba DAG audit/backup/lifecycle mock; khóa, retry, recovery | Chạy lại và restart không trùng tác động/job; không có GPU credential | Không |
| M5 — Mở rộng hai domain còn lại | M1–M3 | Handler `distance` demo và `repeat` đọc lịch sử nếu còn phù hợp | Mỗi handler có dữ liệu, quyền, UI, fallback và test riêng | Không mặc định train |
| M6 — Demo hoàn toàn trên GCP + Modal | M2–M4 | VM chạy Web/API, staff, DB và Airflow; persistent disk, Cloud Storage, federation, start/stop và restore | Tắt máy phát triển vẫn dùng được demo; tắt/bật VM giữ dữ liệu và không trùng tác vụ; có chứng cứ budget/restore | Trong khoản 10 credit GCP; đề xuất tối đa 3 cho cả pilot, không chỉ storage |
| M7 — vLLM tùy chọn trên Modal | M3 | Kiểm tra tương đương rồi benchmark giới hạn | Kết luận có/không nên thay runtime bằng số đo; giữ champion | Một T4; phần benchmark có điều kiện trong 30 credit/tháng Modal |

M0–M4 là phần chức năng nền; **M6 là điều kiện bàn giao bản demo không phụ thuộc máy cá nhân** theo lựa chọn mới. M5 và M7 vẫn tùy chọn. Cloud Run không bắt buộc: M6 dùng VM GCP theo phiên demo. Có thể chuẩn bị code DAG mock trong khi hoàn thiện M2–M3, nhưng không gắn lịch chạy vào DB đang sử dụng trước khi có kiểm tra phục hồi. Test phát triển có thể dùng máy cá nhân/CI; dịch vụ của bản demo không dựa vào chúng.

## 3. Kịch bản nghiệm thu

### 3.1. Sản phẩm và dữ liệu

| Mã test | Tình huống | Kết quả phải quan sát được | Yêu cầu |
|---|---|---|---|
| AC-01 | Mở catalog bằng mock và cấu hình tham chiếu | Hiển thị 10 domain, 30 handler sau M5; phân biệt model reference với backend thật đang chạy | PRD-001, PRD-008, PRD-009, ARC-002 |
| AC-02 | Tạo nhắc việc → mất response → retry → xem lịch sử | Một hoạt động, receipt ổn định, trạng thái hiện tại đọc được; chưa gửi thông báo thật | PRD-002, ARC-003, API-002 |
| AC-03 | Tạo nghỉ phép, tra chuyến bay, đặt rồi hủy bàn | Đúng dữ liệu demo; kiểm tra input/quyền; hủy cập nhật đối tượng và audit cùng nhau | PRD-001, PRD-002, ARC-004, ARC-006 |
| AC-04 | Prediction đúng known nhưng chưa có handler; OOD; inference lỗi | Ba trạng thái khác nhau, đều chọn thủ công/tạo phiếu được; không có prediction giả khi unavailable | PRD-003, PRD-004, ARC-001, ARC-005 |
| AC-05 | Hai người dùng truy cập ID của nhau; hai agent nhận cùng phiếu | Không lộ/sửa dữ liệu chéo; một agent nhận thành công, agent còn lại nhận conflict | SEC-002, ARC-006, API-001 |
| AC-06 | Agent sửa đề xuất nhãn, reviewer xác nhận | Prediction và thao tác cũ không đổi; phân biệt proposal/review/snapshot; không tự train | PRD-005, ARC-007, ARC-008 |
| AC-07 | Lỗi mạng/422/409 trong form, thao tác bằng bàn phím và màn hình nhỏ | Nội dung không mất, lỗi dễ hiểu, không báo thành công sớm, có thể tiếp tục | PRD-006, PRD-007, API-003 |
| AC-08 | Danh sách vượt 100 item; filter/search theo quyền | Phân trang không bỏ sót/nhân đôi trong snapshot ổn định; không lộ tổng số của người khác | API-004, SEC-002 |
| AC-09 | Retry feedback sau khi mất response | Một proposal/review logic, ID truy được; không lặp side effect | API-006, ARC-007 |

### 3.2. Bảo mật, vận hành và điều phối

| Mã test | Tình huống | Kết quả phải quan sát được | Yêu cầu |
|---|---|---|---|
| AC-10 | Staging: gọi demo login, session hết hạn, giả role, thiếu CSRF | Từ chối đúng; không chỉ ẩn UI; không lọt sang core API | SEC-001, SEC-002, SEC-003 |
| AC-11 | Payload lớn, vượt quota, nhiều request inference đồng thời | Chặn trước GPU, lỗi có code/Retry-After, không tăng số inference do retry | SEC-004, API-002, API-003 |
| AC-12 | Kiểm tra image/config/log/artifact | Không có secret; checksum sai bị chặn; retention và quyền audit đúng | SEC-005, SEC-006, SEC-007 |
| AC-13 | Model unavailable, DB unavailable, model/catalog lệch | Readiness phân biệt khả năng phục vụ; có trace và cách xử lý; health không gọi GPU | API-005, ARC-002, OPS-001, OPS-005 |
| AC-14 | Benchmark CPU theo workload đã khóa | Báo p50/p95/5xx/conflict và cấu hình; so mục tiêu trước thử | OPS-002, PRD-010 |
| AC-15 | Backup và restore sang kho trống | Checksum, record/relationship/receipt đúng; có RPO/RTO; DB nguồn không bị thay | OPS-003, SEC-006 |
| AC-16 | Release lỗi sau khi đã có dữ liệu người dùng mới | Rollback code được; giữ dữ liệu mới và receipt; model bundle không đổi | OPS-004, DEL-003, DEL-004 |
| AC-17 | CI trên checkout mới, không runtime/weights/secret | Tests/smoke chạy được; image đúng digest; skip được báo; hợp đồng API không vỡ | DEL-001, DEL-002, API-007 |
| AC-18 | Retry DAG với snapshot cố định; task chết rồi restart | Cùng input/artifact, không tạo bản ghi/job trùng; metadata DB tách biệt | ORC-001, ORC-002, ORC-003 |
| AC-19 | Mất response submit giả; scheduler cũ và mới cùng muốn xử lý | Reconcile cùng reference hoặc NEEDS_ATTENTION; một chủ điều phối; không có job GPU thật | ORC-003, ORC-004, ORC-005 |
| AC-20 | GCP upload/restore/teardown và ngân sách | WIF đúng repository/ref; bucket private; generation/checksum khớp; restore được; giới hạn 1 GiB/10 snapshot; kiểm tra lifecycle/soft delete; theo dõi credit và chi phí trước promotional credit, dừng đúng kế hoạch | CLOUD-001, CLOUD-002 |
| AC-21 | Probe runtime mới trên Modal với input và budget khóa trước | Đủ raw output và detector score, không đổi quyết định ngoài gate; một pool GPU; giới hạn toàn phiên; theo dõi tổng chi phí workspace và scale về 0; chỉ benchmark sau parity | PERF-001, PERF-002, PERF-003, CLOUD-002, CLOUD-003 |
| AC-22 | Demo từ trình duyệt khác khi máy phát triển tắt; stop/start VM; hết thời hạn phiên | Web/API/staff/Airflow trên GCP dùng được; DB/receipt và metadata DAG còn nguyên; không chạy bù/job trùng; HTTPS/quyền đúng; timer và ngưỡng budget chặn phiên mới; kiểm tra cả chi phí khi VM tắt | CLOUD-004, CLOUD-002, OPS-003, OPS-005, SEC-003 |

AC-20/22 thuộc mốc M6; AC-21 chỉ chạy khi mở M7. Các phép thử cloud cần điều kiện credit còn hiệu lực. Trước đó kiểm tra bằng mock rằng hết budget/credit không hợp lệ sẽ chặn dispatch mới; không đốt credit để thử chạm ngưỡng tiền. Kiểm thử hiệu năng thật và fault injection không chạy trên dữ liệu đang phục vụ người dùng.

## 4. Tận dụng test hiện có

Các file dưới đây đã có trong workspace, là điểm xuất phát để đối chiếu hoặc bổ sung. Đợt viết specification không chạy suite và không xác nhận các test này đang pass.

| Khu vực | Test hiện có |
|---|---|
| Hoạt động, domain, ownership, retry | [test_assistant.py](../tests/test_assistant.py) |
| Phiếu, CSRF, agent, audit | [test_support_portal.py](../tests/test_support_portal.py) |
| Workspace nhân viên | [test_assistant_workspace.py](../tests/test_assistant_workspace.py) |
| Prediction idempotency và recovery | [test_prediction_idempotency.py](../tests/test_prediction_idempotency.py) |
| Review queue | [test_review_queue.py](../tests/test_review_queue.py) |
| HTTP core smoke | [smoke_api.py](../pipelines/smoke_api.py) |

Không viết lại test chỉ để khớp cấu trúc code. Ưu tiên kiểm tra invariant có tác động thật: quyền sở hữu, một side effect khi retry, rollback giao dịch, lost-response recovery và giữ lineage.

## 5. Dùng dữ liệu cũ để đánh giá điều gì?

| Câu hỏi | Dữ liệu/cách thử phù hợp | Giới hạn kết luận |
|---|---|---|
| API/UI/quyền/retry hoạt động không? | Fixture và mock HTTP | Không chứng minh chất lượng classifier |
| Routing mới có đổi hành vi không? | Prediction cache + catalog cố định | Không đo latency inference hoặc score của runtime mới |
| Runtime mới có giữ phép tính không? | Cùng input cũ chạy qua hai runtime thật | Kiểm tra tương đương, chưa chứng minh tổng quát hóa |
| Hệ thống nhanh/chịu tải hơn không? | Workload đã khóa, cùng phần cứng, có tải đồng thời | Kết luận trong điều kiện đo, tách warm/cold |
| Model có chính xác hơn không? | Đánh giá tách biệt chưa dùng chọn phương án | Audit đã xem nhiều lần không còn bằng chứng xác nhận độc lập |
| Toàn vòng continual có đổi quyết định không? | Replay snapshot cô lập từ mốc thích hợp, chỉ khi logic vòng đời thay đổi | Không bắt buộc chạy lại V0 cho mọi thay đổi UI/hạ tầng |

## 6. Kịch bản demo bàn giao

1. Người dùng A tạo nhắc việc, xem lịch sử và retry để thấy không bị tạo trùng.
2. A gửi đơn nghỉ phép, tra một chuyến bay demo và đặt/hủy bàn; cả bốn dùng chung hệ thống tài khoản và lịch sử.
3. Một yêu cầu chưa có handler và một lỗi inference đi vào xử lý thủ công với lý do khác nhau.
4. Người dùng B không xem được hoạt động/phiếu của A. Agent nhận phiếu, cập nhật trạng thái và đề xuất sửa nhãn.
5. Reviewer thấy đề xuất chờ duyệt; màn hình phân biệt nhãn được duyệt với mẫu đã vào train.
6. Operator xem trace, chạy DAG audit CPU, mô phỏng lỗi/retry, restore dữ liệu demo và chỉ ra release/model đang phục vụ.
7. Xác nhận máy phát triển không chạy service phụ trợ; đóng phiên, bật lại VM và xem hoạt động/phiếu vẫn còn. Airflow không chạy lịch trong thời gian VM tắt và không tự phát sinh job GPU khi bật lại.

Video demo phải ghi backend mock hay real. Demo mock có giá trị chứng minh luồng hệ thống nhưng không được trình bày thành bằng chứng champion phân loại đúng tiếng Việt hoặc xử lý tốt cả 117 intent.

## 7. Điểm dừng và quyết định còn mở

- Giữ model và runtime hiện tại nếu một thay đổi hệ thống không vượt kiểm tra tính đúng đắn; không đổi detector để làm đẹp benchmark.
- Không tăng số công nghệ trước khi M0–M3 có bằng chứng. Nếu Airflow chỉ thêm chi phí vận hành mà chưa có DAG hữu ích, dừng ở các job CPU tái lập được và ghi rõ phần chưa đạt M4.
- GCP đã có khoản 10 credit theo người dùng; nếu chưa xác minh được giá trị, dịch vụ áp dụng, hạn dùng và project đích, dừng ở IaC/plan. Khi chạy, áp dụng phần pilot và dự phòng theo `CLOUD-002`.
- Modal có 30 credit/tháng theo người dùng; hết phần phân bổ hoặc số dư dưới phần dự phòng thì dừng run mới và giảm tải. Không tự chuyển sang GCP GPU, training hoặc khoản trả phí ngoài credit.
- Thiếu khả năng lấy đúng detector output trong vLLM: ghi kết luận kỹ thuật và kết thúc thử trong budget đã đặt.
- Chức năng mới chưa có dữ liệu/nghiệp vụ rõ: hiển thị chưa hỗ trợ; không thêm nhãn chỉ để lấp đủ 10 domain.

Những đầu vào chỉ cần chốt khi tới mốc liên quan: nhà cung cấp danh tính và scope nhân viên (M2), máy đo/tần suất backup/thời hạn giữ (M3), GCP project/billing account, đơn vị/phạm vi/hạn credit, region, cấu hình VM/disk và địa chỉ HTTPS (M6), số dư/kỳ cấp credit Modal, thời lượng GPU và tolerance đã khóa (M7). Người dùng đã chọn bật cloud khi demo/thử nghiệm, không chạy 24/7. Hai khoản credit đã được ghi nhận nhưng chưa được kiểm tra qua tài khoản; có thể tiếp tục chuẩn bị fixture/IaC trên CI trước khi tạo tài nguyên.

# Luma — trạng thái bàn giao 01/11/2026

Phiên bản bàn giao local: **`luma-handover-2026-11-01`** (Git tag). Trang này là
điểm tra cứu hiện trạng; các báo cáo theo ngày bên dưới giữ nguyên bằng chứng và
những giới hạn tại thời điểm chạy. Bản sửa ngày 01/11 đã kiểm thử local, **chưa
push, chưa chạy GitHub CI mới và chưa triển khai lên VM**.

## Trạng thái các mốc

| Hạng mục | Kết luận hiện tại | Bằng chứng |
| --- | --- | --- |
| M3 — phát hành và phục hồi | Đã nghiệm thu ngày 30/10 cho demo theo phiên: CD do người vận hành chọn image đã kiểm thử, rollback, khôi phục dữ liệu và kiểm thử CI. | [Kết luận M3/M6](luma-gcp-pilot.md#completion-of-m3-and-m6-pilot-acceptance--2026-10-30), [bằng chứng](evidence/luma-m3-m6-completion-20261030/) |
| M5 — chức năng | 30 handler trong 10 domain; có tra khoảng cách demo và nhắc lại kết quả đã lưu. | [Báo cáo M5](luma-m5-20261025.md) |
| M6 — GCP pilot | Đã nghiệm thu ngày 30/10: OIDC/HTTPS, Airflow/Postgres, GCS, stop/start và sử dụng điện thoại khi máy phát triển đã tắt. Khôi phục 7 dịch vụ trong 78,385 giây trên VM với image có sẵn. | [Nghiệm thu GCP](luma-gcp-pilot.md#completion-of-m3-and-m6-pilot-acceptance--2026-10-30) |
| M7 — thử vLLM | Đã đóng ngày 31/10, **không thay runtime**. Chỉ có 29/48 phản hồi candidate trước khi dừng; 19/29 không đạt tiêu chí score/decision, có 1 thay đổi reject/routing. Không đạt gate và không có nghiệm thu hiệu năng. | [Kết luận M7](luma-m7.md#final-repair-result-and-shutdown--october-31), [repair conclusion](evidence/luma-m7-20261030/repair-conclusion.json) |
| Bản sửa website 01/11 | Đã kiểm thử local: bỏ phản hồi lỗi thời, lựa chọn thủ công không gọi model, giữ xác nhận/gửi lại/lịch sử và bổ sung kiểm thử trình duyệt vào CI. | [Bằng chứng bàn giao](evidence/luma-handover-20261101/) |

Runtime được giữ là Modal champion `candidate-auto-807e6fe469bb45b3`, schema
`schema-auto-807e6fe469bb45b3`, 117 nhãn, ngưỡng prototype
`0.12085819244384767`. Không đổi model hay ngưỡng trong bản sửa này.
Bằng chứng kết thúc phiên GCP ghi `TERMINATED` lúc 09:43:19 ngày 30/10;
thử nghiệm M7 dừng lúc 16:16:07 ngày 31/10, giờ Việt Nam. Đây là trạng thái
được ghi nhận theo ngày, không phải kiểm tra cloud trực tiếp vào 01/11.

## Các vấn đề đã sửa

- Mỗi yêu cầu trên giao diện có định danh thao tác và bản chụp lựa chọn riêng.
  Đổi chức năng hủy chờ ở trình duyệt; phản hồi cũ, kể cả lỗi đến muộn hoặc
  trường hợp hủy không kịp, không được ghi đè yêu cầu mới hay xóa trạng thái chờ
  của yêu cầu mới. Hủy chờ không cam kết dừng GPU ở phía máy chủ.
- Nhấn chức năng mở thẳng form qua intake có `selected_flow`. Máy chủ chỉ nhận
  chức năng trong catalog, bỏ qua inference và giới hạn số inference đồng thời,
  vẫn áp dụng hạn mức yêu cầu theo phút, xác thực và CSRF. Yêu cầu được lưu với
  `USER_SELECTION`, không tạo dự đoán giả. Mã gửi lại gắn cả nội dung và chức năng.
- Thao tác ghi dữ liệu vẫn có màn hình kiểm tra/xác nhận. Tra cứu như máy tính
  giữ luồng xem kết quả hiện có. Quyền sở hữu, lịch sử, nguồn lựa chọn và gửi lại
  không tạo bản ghi trùng được giữ nguyên.
- Trong lúc chờ phân loại, giao diện thông báo người dùng có thể chọn chức năng
  trực tiếp. Lỗi mạng/HTTP giữ nội dung và mã gửi lại; lỗi inference vẫn cho phép
  chọn cách xử lý thủ công.

## Kiểm chứng ngày 01/11

Lint đạt; Gitleaks v8.24.3 quét 620 tệp mã/bằng chứng chuẩn bị bàn giao
(khoảng 14,95 MB), không phát hiện bí mật.
[Kết quả quét](evidence/luma-handover-20261101/secret-scan.json).

- **464 kiểm thử Python đạt**, thêm **2 subtest đạt**, không lỗi, không skip;
  [JUnit](evidence/luma-handover-20261101/handover-cpu-tests.xml). Bao gồm mã M7,
  baseline và các thay đổi đã có trong workspace trước lần sửa này.
- **5 kiểm thử JavaScript đạt**: phản hồi thành công/lỗi đến muộn, reset khi đang
  chờ, đổi chức năng liên tiếp, giữ nội dung và mã gửi lại khi lỗi.
  [Kết quả](evidence/luma-handover-20261101/browser-state-tests.txt).
- **4 tài khoản riêng trong 4 phiên trình duyệt**, 3 lượt đồng thời, **12/12 phép
  tính đúng**. Đường đi thực gồm trình duyệt → HTTP website → SQLite. Backend là
  CPU mock với một slot inference và độ trễ chủ động, không gọi GPU/cloud.
  [Báo cáo thô và SHA-256 của mã kiểm thử](evidence/luma-handover-20261101/browser-acceptance.json).

| Phép đo local, 12 yêu cầu | p50 | p95 |
| --- | ---: | ---: |
| Từ bắt đầu thao tác nhập/gửi đến form hiện ra | 1.068 ms | 1.783 ms |
| Từ bắt đầu thao tác đến kết quả đã lưu hiện ra | 1.511 ms | 2.223 ms |
| Chờ tại hàng đợi mô phỏng, đo riêng ở server | 198 ms | 650 ms |
| Xử lý mock sau khi vào slot | 236 ms | 277 ms |

Dấu chấm trong bảng là dấu phân cách hàng nghìn; các số được làm tròn tới ms.
Quantile theo nearest rank; với 12 mẫu, p95 là mẫu lớn nhất. Đo thao tác ở trình
duyệt có cả thời gian tự động nhập/click và render, không phải thời gian model.
Form nhắc việc mở trong **204 ms** ở lần chạy bằng chứng cuối khi bốn yêu cầu
phân loại còn đang chờ (một quan sát, không phải phân vị hay SLA).

Các kiểm thử lỗi đạt: đổi sang nhắc việc lúc đang phân loại, xác nhận trước khi
lưu, mất phản hồi sau khi server đã ghi thành công rồi gửi lại, lịch sử sau khi
reload, inference lỗi rồi xử lý thủ công, HTTP 503 rồi thử lại. Không có lỗi
JavaScript không được xử lý. Các phép đo này bổ sung bằng chứng phục hồi giao
diện; **không kết luận hệ thống chịu tải production**, không đo hàng đợi thật
của Modal hay đường truyền/OIDC/GCP của người dùng thật.

Baseline cũ [72 câu tuần tự](luma-modal-integration.md#current-runtime-measurement)
vẫn chỉ đo runtime inference. Trước khi mở rộng người dùng, cần một phiên cloud
có ngân sách được duyệt: nhiều tài khoản qua OIDC/HTTPS, các mức đồng thời tăng
dần, đo riêng thời gian chờ thật nếu nền tảng cung cấp, tỷ lệ lỗi/429/timeout và
khả năng phục hồi. Không suy ra thời gian hàng đợi bằng cách lấy round trip trừ
inference. Không có SLA 24/7 hoặc giới hạn người dùng production được nghiệm thu.

## Chạy lại và phát hành

```bash
.venv/bin/ruff check --config pyproject.toml src apps pipelines tests deploy
.venv/bin/pytest -q -ra --junitxml=reports/handover-cpu-tests.xml
node tests/browser/intake.test.cjs
npm install --prefix /tmp/luma-browser-tools --no-save --package-lock=false playwright@1.62.1
node /tmp/luma-browser-tools/node_modules/playwright/cli.js install --with-deps chromium
NODE_PATH=/tmp/luma-browser-tools/node_modules node tests/browser/acceptance.cjs
```

Browser runner dùng `.venv/bin/python` mặc định; có thể đặt `LUMA_TEST_PYTHON`,
`LUMA_BROWSER_EXECUTABLE`, `LUMA_BROWSER_PORT` và `LUMA_BROWSER_REPORT`.
Nó tạo database tạm, bốn hồ sơ thử riêng, chỉ mở server ở loopback, rồi đóng
trình duyệt/server và xóa dữ liệu tạm. Không trỏ runner này vào production.
CI đã có các bước tương ứng và lưu báo cáo trong artifact `cpu-evidence`.

Tag bàn giao chứa mã và bằng chứng baseline/M7 trước đó cùng bản sửa mới.
Muốn phát hành lên VM: push phiên bản này, đợi CI và các gate bảo mật/container
đạt, chọn image của đúng CI run để triển khai theo quy trình CD hiện có, rồi
smoke test đăng nhập, lựa chọn thủ công, xác nhận và lịch sử trên website thật.
Nghiệm thu M3/M6 lịch sử không tự động nghiệm thu image mới.

# Specification — Luma và hệ thống MLOps

**Phiên bản:** 0.3 · **Cập nhật:** 2026-10-25 · **Trạng thái:** đặc tả đề xuất để triển khai và nghiệm thu.

**Thay đổi v0.2:** dùng GCP cho phần cloud lưu trữ/phát hành có điều kiện, Modal cho inference GPU. Ngân sách do người dùng cung cấp: GCP có **10 credit hiện có**, Modal có **30 credit mỗi tháng**. Chưa kiểm tra số dư, đơn vị, điều kiện sử dụng hoặc ngày hết hạn trong tài khoản; không mặc định GCP được cấp lại hằng tháng. Phân bổ và điểm dừng tại [05-orchestration-delivery.md](05-orchestration-delivery.md).

**Thay đổi v0.3:** theo lựa chọn của người dùng, bản demo chạy hoàn toàn trên cloud và **chỉ bật khi demo/thử nghiệm**. Một VM GCP chạy Web/API, staff, DB và Airflow; dữ liệu trên persistent disk, backup trên Cloud Storage, GPU trên Modal. Máy cá nhân chỉ dùng phát triển hoặc mở trình duyệt, không phải host bắt buộc của hệ thống. Đây là thiết kế triển khai, chưa phải tài nguyên đã được tạo.

## 1. Mục tiêu

Phát triển dự án thành **trợ lý đa dịch vụ**: người dùng gửi yêu cầu hoặc chọn chức năng, hệ thống gợi ý luồng xử lý, thu thập thông tin bằng biểu mẫu, thực hiện thao tác đã xác nhận và lưu lịch sử. Nhân viên tiếp nhận các trường hợp cần hỗ trợ; phản hồi sửa nhãn đi qua quy trình review riêng.

Mục tiêu MLOps trong giai đoạn này là độ tin cậy, bảo mật, khả năng quan sát, phục hồi và phát hành có kiểm soát. Champion hiện tại được giữ làm mốc. Tài liệu này không yêu cầu thêm loss, detector, dữ liệu huấn luyện hoặc job GPU.

## 2. Cách đọc

| Tài liệu | Nội dung |
|---|---|
| [01-product.md](01-product.md) | Người dùng, 10 domain, chức năng, hành trình và ranh giới sản phẩm |
| [02-architecture.md](02-architecture.md) | Thành phần, định tuyến, dữ liệu, trạng thái và tính nhất quán |
| [Bản vẽ draw.io](diagrams/luma-architecture.drawio) | 3 trang: kiến trúc tổng thể, luồng request, review/MLOps và phát hành; [mở từng trang](diagrams/open-in-drawio.html) |
| [03-api.md](03-api.md) | API đang có, hợp đồng mục tiêu, retry và lỗi |
| [04-security-operations.md](04-security-operations.md) | Xác thực, phân quyền, bảo vệ dữ liệu, quan sát và phục hồi |
| [05-orchestration-delivery.md](05-orchestration-delivery.md) | Airflow, CI/CD, GCP + Modal, ngân sách và điều kiện thử vLLM |
| [06-acceptance-roadmap.md](06-acceptance-roadmap.md) | Thứ tự triển khai, kịch bản nghiệm thu và điểm dừng |

Các mã yêu cầu như `PRD-001`, `ARC-001` dùng để liên kết công việc và bằng chứng nghiệm thu. “Phải” là điều kiện của mốc được nêu; “đề xuất” là lựa chọn chưa được triển khai hoặc đo lường. Mục chưa có bằng chứng chạy không được đánh dấu hoàn thành chỉ vì đã có code.

## 3. Ba khái niệm cần tách biệt

| Khái niệm | Phạm vi |
|---|---|
| Bộ nhãn CLINC | 150 intent trong 10 domain của benchmark |
| Champion tham chiếu | 117 intent; không đồng nghĩa mọi câu thuộc các intent đó đều phân loại đúng |
| Chức năng ứng dụng | Sau M5 có 30 intent có luồng xử lý, thuộc đủ 10 domain; bằng chứng local tại [báo cáo M5](../docs/luma-m5-20261025.md) |

`auto_and_commute` và `meta` chưa có chức năng ứng dụng được bật. Những intent còn lại có thể được mô hình nhận diện nhưng chưa có handler nghiệp vụ. Trạng thái này phải khác với OOD và lỗi dịch vụ inference.

Chuỗi thí nghiệm trước đây gồm **6.000 request**, không phải một lần huấn luyện trên 6.000 mẫu. Nâng cấp giao diện, quyền truy cập, retry hoặc điều phối không mặc định yêu cầu chạy lại từ V0. Xem [kết quả 6.000 request](../docs/results-analysis-6000.md).

## 4. Hiện trạng đã đối chiếu trong workspace

Đây là kiểm tra mã nguồn ngày 2026-10-24. Workspace có thay đổi chưa commit; bảng này **không xác nhận các thành phần đã được triển khai, kiểm thử thành công hoặc chạy trên GitHub**.

| Thành phần | Bằng chứng hiện có | Khoảng trống chính |
|---|---|---|
| Web người dùng | [FastAPI](../apps/assistant/main.py), [frontend HTML/JS/CSS](../apps/assistant/static/index.html) | Nghiệm thu hành trình, độ rõ của chế độ demo và các trường hợp lỗi |
| Workspace nhân viên | [Streamlit staff](../apps/assistant/agent_app.py) | Phân quyền theo phạm vi và xác thực ngoài demo |
| Định tuyến đa domain | [Catalog](../src/intent_mlops/assistant/catalog.py), [mapping](../configs/assistant_capabilities_v1.json) | Kiểm tra tương thích với model đang phục vụ; mở rộng chức năng có chọn lọc |
| Hoạt động và phiếu hỗ trợ | [ActivityStore](../src/intent_mlops/assistant/activities.py), [SupportStore](../src/intent_mlops/support/store.py) | Phân trang, vận hành nhiều người dùng, kết nối dịch vụ thật nếu cần |
| Bảo vệ cơ bản | Session, CSRF, kiểm tra chủ sở hữu, version và audit trong code ứng dụng | Demo login chưa phải xác thực dùng được trên Internet |
| Core MLOps | [API](../apps/api/main.py), [orchestration](../src/intent_mlops/orchestration/continual_cycle.py) | Bảo vệ các API vận hành; thêm điều phối theo mốc |
| Review queue | [Mô tả review](../docs/review-interface.md) | Đo công review và truy vết phản hồi vào snapshot dữ liệu |
| Retry inference | [Thiết kế hiện tại](../docs/prediction-retry.md) | Nghiệm thu lỗi đồng thời và phục hồi trên môi trường đích |
| CI | [Workflow CPU](../.github/workflows/ci.yaml), [hướng dẫn](../docs/ci.md) | Bằng chứng clean checkout/GitHub, mở rộng smoke cho ứng dụng mới, CD |
| Demo cục bộ | [Compose assistant](../compose.assistant.yaml), [cấu hình mock](../configs/support_mock.yaml) | Không chứng minh chất lượng hoặc tốc độ của champion thật |
| Airflow, GCP, vLLM | Hạng mục đề xuất trong đặc tả | Chưa được coi là đã tích hợp trong snapshot kiểm tra ngày 2026-10-24 |

`apps/support/main.py` hiện là lớp tương thích trỏ sang ứng dụng assistant. Không xây thêm một backend hỗ trợ trùng chức năng.

## 5. Quyết định nền

1. Giữ web HTML/JS/CSS hiện có cho người dùng, Streamlit cho nhân viên và MLOps. Chưa có yêu cầu chuyển sang React/Next.js.
2. Bản đầu tiên hoàn thiện các luồng đang có, ưu tiên công việc, đời sống, du lịch và ăn uống. Banking/thẻ là một nhóm dịch vụ trong ứng dụng.
3. Mô hình gợi ý chức năng; quyền thao tác do backend kiểm tra. Mọi thao tác tạo hoặc thay đổi dữ liệu nghiệp vụ cần xác nhận rõ ràng.
4. Mock dùng cho demo hệ thống và CI. Champion dùng khi cần kiểm chứng inference thật; không trộn kết quả hai chế độ.
5. Airflow chạy các quy trình nền có thể retry; không đặt vào đường đi của request tương tác.
6. Phát hành ứng dụng và promote model là hai thao tác độc lập. CD ứng dụng không tự train hoặc đổi champion.
7. GCP Compute Engine chạy phần CPU và DB theo phiên demo, Cloud Storage giữ backup/report; Modal phục vụ inference theo nhu cầu. Bản bàn giao cloud phải truy cập được khi máy phát triển đã tắt. Cloud Run và vLLM là các bước mở rộng, không phải điều kiện để đưa ứng dụng ra khỏi local.

Định hướng sản phẩm trong bộ đặc tả này mở rộng phạm vi lịch sử ở [tech-stack.md](../docs/tech-stack.md); các báo cáo thí nghiệm cũ tiếp tục phản ánh thí nghiệm của thời điểm đó.

## 6. Ngoài phạm vi

- Trợ lý tự lập kế hoạch nhiều bước, tự thực hiện giao dịch hoặc giải quyết mọi intent.
- Cam kết mô hình hiểu tiếng Việt, câu nhiều intent hoặc hội thoại nhiều lượt.
- Giao dịch ngân hàng, đặt vé/đặt bàn thật, phê duyệt nghỉ phép thật hoặc thông báo nhắc việc thật khi chưa có tích hợp tương ứng.
- Tự chấp nhận nhãn chỉ từ confidence; tự đưa mọi feedback vào train.
- Chạy lại nghiên cứu từ V0, gửi job GPU, deploy cloud hoặc thay champion trong công việc viết specification này.

## 7. Cách đóng một hạng mục

Mỗi hạng mục cần: mã yêu cầu, thay đổi liên quan, môi trường, phiên bản code/config, dữ liệu thử, kết quả và hạn chế. Thất bại phải có trạng thái nhìn thấy được và đường phục hồi. Mốc bàn giao và điểm dừng nằm trong [06-acceptance-roadmap.md](06-acceptance-roadmap.md).

# Phạm vi luận văn và bảng kết quả thực nghiệm

> Cập nhật 28/09/2026: stream đã hoàn tất 6.000 request. Xem [kết quả cuối và xử lý review pending](full-stream-completion.md). Các số liệu bên dưới là lịch sử tại thời điểm ghi.

Cập nhật ngày 21/09/2026. Phạm vi bảng này là **chuỗi live cluster 20%**:
V0 → candidate cluster20 bị reject → candidate backlog version 5 được promote →
stream tiếp diễn với champion mới. Không coi số version MLflow là số lần retrain;
không gộp các thí nghiệm lựa chọn mô hình hoặc nhánh OOD 40% vào chuỗi này.

## Phạm vi nên chốt với giảng viên

Đề cương `TranHoangXuanLoc_DeCuong.pdf`, mục 4.1 (trang PDF 11–13) và 6.2
(trang PDF 23–25), yêu cầu cập nhật intent theo nhiều vòng, so sánh old/new/OOD,
quản lý vòng đời và monitoring sau triển khai. Văn bản này không chốt số ba stage
hoặc lịch 90→110→130→150. Lịch ba stage là thiết kế benchmark tại
[clinc-staged-replay.md](clinc-staged-replay.md), cần phân biệt thiết kế với kết quả.

Đề cương **không sai hướng**, nhưng bốn RQ bao trùm lựa chọn LLM, detector, continual
learning và toàn bộ MLOps khá rộng. Điểm mạnh đang có bằng chứng là **cập nhật có
kiểm soát, truy vết dữ liệu và vận hành sau promotion**, không phải phát minh thuật
toán mới hay chứng minh QLoRA luôn tốt hơn mọi baseline.

Đề xuất trao đổi với giảng viên, chưa sửa bản đề cương gốc:

- Tên phù hợp hơn nếu “đa nhiệm” chưa được định nghĩa/đánh giá thành các tác vụ riêng:
  **“Xây dựng và đánh giá hệ thống MLOps cho phân loại ý định người dùng trong môi
  trường open-world sử dụng mô hình ngôn ngữ lớn tinh chỉnh bằng QLoRA.”**
  Nhiều intent hoặc nhiều domain tự nó chưa chứng minh học đa nhiệm.
- Thu gọn câu hỏi chính: (1) mỗi vòng cập nhật đánh đổi old/new/OOD như thế nào;
  (2) review theo ngân sách và trễ nhãn tạo dữ liệu đủ điều kiện ra sao;
  (3) hệ thống có giữ đúng lineage, policy, quyết định promote/reject và monitoring
  qua chuyển model/khôi phục một phiên bị ngắt đã kiểm thử hay không.
- Chốt CLINC150 và một cấu hình Qwen3-4B QLoRA cho thí nghiệm tiếp diễn. Đưa khảo
  sát mô hình/detector vào phần lựa chọn thiết kế, dùng kết quả đã có và tách rõ tập
  đánh giá. Nếu giữ RQ so sánh baseline, phải có bảng cùng split và cùng chỉ số;
  tài liệu hướng dẫn chạy endpoint không phải bằng chứng benchmark baseline.
- Giữ cả candidate bị reject trong kết quả: gate từ chối là một kết quả hợp lệ của
  hệ thống kiểm soát cập nhật. Không bắt buộc mọi candidate được promote hoặc mọi
  intent đã xuất hiện phải được phục vụ ngay.
- Không gọi review oracle là người gán nhãn thật; không gọi replay phát triển là
  production hay kiểm chứng độc lập. Test đã dùng trong phát triển; Stage 3 không
  tự trở thành holdout độc lập chỉ vì chưa chạy live đến đó.
- Tách “đã chuẩn bị rollback” và “đã thử rollback thành công”. Phần khôi phục hiện
  chỉ kiểm chứng điểm ngắt sau cửa sổ trộn, trước cửa sổ hoàn toàn champion đầu tiên;
  không khẳng định chịu lỗi ở mọi điểm ngắt.

Nếu sửa phạm vi theo hướng tập trung vào hệ thống, có thể trình bày Stage 1–2 là
thực nghiệm phát triển có giới hạn và Stage 3 là phần mở rộng chưa thực hiện, với
sự thống nhất của giảng viên. **Không đổi cách gọi sau khi xem kết quả để biến phần
chưa làm thành đã hoàn tất.** Nếu giữ tuyên bố đánh giá đủ ba stage thì vẫn phải
hoàn thành tới request 6.000 theo policy, xử lý/đánh giá các candidate phát sinh;
không bắt buộc promote. Phiên hiện tại chỉ được phép tới 4.000 hoặc retrain trigger.
Không tự mở rộng horizon, tune policy hay gửi training từ báo cáo này.

## Chất lượng mô hình đã đo

Các giá trị F1 tính bằng %. Đây là paired development evaluation đã hoàn tất,
không phải evaluation mới từ stream sau promotion. “Old” là 90 intent V0;
“new” là các intent được thêm vào candidate tương ứng.

| Vòng cập nhật | Old F1 V0 → candidate | New F1 | OOD F1 V0 → candidate | FPR95 V0 → candidate | Kết quả |
|---|---:|---:|---:|---:|---|
| Cluster20, candidate 13/09, 12 intent | 98,378 → 98,441 | 96,351 | 87,152 → 85,335 | 8,451 → 9,637 | Reject: cận dưới delta OOD F1 −2,618 điểm %, dưới −2 |
| Backlog, candidate 18/09, 17 intent; registry v5 | 98,378 → 97,148 | 95,554 | 78,143 → 85,999 | 16,901 → 18,384 | Pass G1–G5; đã promote Modal |

Nguồn: [cluster20 paired](cluster20-paired-evaluation.md),
[backlog paired](stage2-backlog-paired-evaluation.md),
[triển khai version 5](candidate5-modal-deployment.md), và `decision.json` tại
`runtime/promotion/{cluster20-development,stage2-backlog-development}/`.
OOD hai hàng khác phạm vi (Stage 1 và đến Stage 2); **không so trực tiếp hai con số
candidate OOD để suy ra cải thiện giữa hai vòng**. New F1 12 intent và 17 intent
cũng không phải cùng tập lớp. Cận dưới delta old-F1 v5 là −1,971 điểm %, sát giới
hạn −2; không kết luận không quên kiến thức cũ.

## Dữ liệu review, số lần cập nhật và intent học thêm

| Mốc | Request tích lũy | Review đã trả tích lũy | Mẫu mới / replay trong snapshot | Intent trong snapshot | Trạng thái cập nhật |
|---|---:|---:|---:|---:|---|
| Trigger cluster20 đầu tiên | 1.800 | 350 | 89 / 925 | 12 | Train 1 lần, reject |
| Trigger backlog | 2.542 | 500 | 179 / 925 | 17 | Train 1 lần, promote v5 |
| Phiên sau promotion bị ngắt | 2.866 | 550 | Chưa có snapshot mới | Chưa đủ readiness | Khôi phục từ SQLite, không train |
| Phiên nối từ 2.867 | **3.046** | **600** | **28 / 1.078** | **5** | Tự dừng: retrain requested; chỉ tạo snapshot |

Hai snapshot dùng dữ liệu tích lũy, không cộng 89+179 thành số mẫu mới độc lập.
Tổng **2 lần retrain đã thực hiện, 1 candidate reject, 1 candidate promote** trong
chuỗi này, chưa tính V0 ban đầu. Có **3 trigger retrain**, trong đó trigger tại
3.046 mới tạo snapshot, chưa có lần train thứ ba. Sau promotion, champion phục vụ **107 intent**:
90 ban đầu + **17 intent origin Stage 1**. Không cộng 12+17 thành 29 intent học thêm.
Snapshot tại 3.046 có 4 intent origin Stage 2 (application_status, carry_on,
current_location, insurance) và user_name origin Stage 1; chưa train.
“Đã review/đủ readiness” không phải “đã học”.

## Thời gian và độ trễ

| Phép đo | Kết quả | Phạm vi |
|---|---:|---|
| Train candidate cluster20 | 792,61 giây; Trainer `train_runtime` 791,84 giây | Job wall time của thao tác train / đồng hồ Trainer |
| Train candidate backlog | 849,27 giây; Trainer `train_runtime` 848,42 giây | Cùng định nghĩa hai đồng hồ |
| Tổng hai thao tác train | 1.641,87 giây ≈ 27,36 phút | Không gồm train V0, evaluation, chờ job hoặc GPU tính phí |
| Live V0 đến 1.800 | 1.827,33 giây; warm p50/p95 911/1.315 ms | API–Modal–API, 1.799 warm, 1 cold 62,48 giây |
| Live V0 1.801–2.542 | 786,54 giây; warm p50/p95 925,08/1.325,75 ms | 741 warm, 1 cold 36,29 giây |
| Paired API trên Kaggle: cluster20 | p95 V0 553,56 → candidate 660,48 ms | In-process FastAPI, không phải Modal |
| Paired API trên Kaggle: backlog | p95 V0 564,86 → candidate 679,11 ms | In-process FastAPI |
| Modal parity trước promote | p95 V0 1.126,88 → v5 1.140,58 ms; tỷ lệ 1,0122 | 49 cặp warm; 50/50 nhãn khớp Kaggle |
| Stream v5 sau promotion, hai đoạn | 504 request; warm p50/p95 **1.034,68/1.507,32 ms** | 502 warm; cold 34,97 và 35,85 giây |
| Riêng đoạn nối 2.867–3.046 | **231,90 giây**; warm p50/p95 **926,42/1.326,46 ms** | 180 request, 179 warm |
| Inference sau promotion, tổng thời gian server ghi | **337,45 giây** | Tổng server latency của 504 request; không phải GPU-hours tính phí |

Thời gian training lấy từ `metrics.json` (`training_time_sec`) và `train_metrics.json`
(`train_runtime`) của hai bundle Kaggle. Đây không phải tổng GPU-hours hay chi phí
hóa đơn. Chưa đủ số liệu để điền tổng GPU tính phí cho toàn bộ dự án; ghi **chưa đo**,
không suy diễn từ elapsed time. Latency các môi trường khác nhau không gộp thành
một p95. Không gọi các phép đo tuần tự này là benchmark tải đồng thời.

## Phạm vi Stage 2/3

| Stage | Khoảng request | Mức kết luận hiện có |
|---|---|---|
| Stage 1 | 1–2.000 | Đã đi hết prefix trong chuỗi; hai candidate học backlog origin Stage 1; v5 thêm 17/20 intent |
| Stage 2 | 2.001–4.000 | Đã xử lý **1.046/2.000** request; policy dừng tại 3.046, snapshot có 4 intent origin Stage 2; chưa train |
| Stage 3 | 4.001–6.000 | Chưa chạy live trong chuỗi này; chưa có candidate/evaluation riêng từ review Stage 3 |

“Known after retraining 110/130/150” trong thiết kế dataset nên hiểu là tập intent
mục tiêu của kịch bản; schema phục vụ thực tế phụ thuộc readiness và promotion gate.
Nên báo cáo riêng **intent đã xuất hiện / đã được review / đủ readiness / đã học trong
candidate / đã được champion phục vụ**. Bảng tổng kết này không xác nhận mọi mục tiêu
trong đề cương đã hoàn thành.

Kết quả vận hành sau promotion và bằng chứng kiểm tra: [live-champion5-continuation.md](live-champion5-continuation.md).

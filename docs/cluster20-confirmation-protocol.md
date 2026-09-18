# Rà soát dữ liệu và protocol xác nhận detector cluster 20%

Ngày khóa: 17/09/2026. Trạng thái: **detector đã khóa, chưa có tập xác nhận độc lập
đầy đủ**. Không gửi GPU job, không train, không thay champion. Đây không phải quyết
định promote hoặc tuyên bố toàn bộ policy MLOps đã được freeze bằng thực nghiệm.

## 1. Rà soát dữ liệu có bằng chứng

Đối chiếu ID và văn bản chuẩn hóa (strip + casefold) với prediction Parquet hiện có
trong `runtime/kaggle`, dữ liệu train V0, các snapshot continual train/replay/validation
đã tải về. Với prediction chỉ chứa ID, ánh xạ lại văn bản từ các pool trước khi kiểm
tra trùng. Mỗi nguồn có đường dẫn, số dòng và SHA-256 trong audit.

| Pool | Tổng | Khớp lịch sử quan sát | Chưa khớp |
|---|---:|---:|---:|
| Validation | 3.100 | 2.180 | 920 |
| Test | 5.500 | 5.500 | 0 |

920 câu chưa khớp gồm 120 câu của intent Stage 1, 400 Stage 2, 400 Stage 3.
**Không có câu thuộc 102 intent candidate đang hỗ trợ; không có true OOS.**
Chưa khớp artifact không chứng minh chưa từng được đọc ở nơi khác: audit chỉ bao phủ
lịch sử local đang có, không có nhật ký toàn bộ truy cập Kaggle/người dùng.
Không đưa những câu này vào calibration trong lần rà soát.

Phát hiện cần sửa cách diễn giải trước đây: các artifact
`qwen3-v0-90/qwen3_v0_90_bundle/predictions.parquet`,
`qwen3-v0-ood-calibration/qwen3_v0_ood_calibration_bundle/test_predictions.parquet`
và `qwen3-v0-prototype-ood/qwen3_v0_ood_calibration_bundle/test_predictions.parquet`
đã chứa **5.500 prediction**, phủ toàn bộ test, kể cả intent Stage 2/3.
Các job paired gần đây chỉ dùng Stage 1 vẫn là nhận định đúng về các job đó, nhưng
không đủ để khẳng định test Stage 2/3 chưa từng được đánh giá trong lịch sử dự án.
Chưa kết luận từng mẫu hoặc từng metric đã được người dùng dùng để tuning; vì không
có provenance sạch đầy đủ, không chứng nhận chúng là holdout hoàn toàn chưa đụng tới.

## 2. Detector được khóa

- Adapter: `candidate-20260913T091311-75b24ac1`, không train lại.
- Bộ 102 prototype V1 giữ nguyên, thứ tự nhãn giữ nguyên.
- Score: `1 − max cosine(embedding, prototype)`; báo OOD khi score ≥ threshold.
- Calibration: **1.020 câu known** của nửa calibration đã chốt ở thí nghiệm
  pseudo-unknown; không bổ sung audit, test, true OOS hoặc intent chưa học.
- Alpha **0,03**; lấy rank `ceil((n+1)*(1-alpha))`, ngưỡng ngay trên order statistic.
- Threshold cố định: **0,10637080669403078**.
- Không chọn lại ngưỡng sau khi thấy kết quả xác nhận. Phương án thất bại thì lưu
  reject; muốn sửa phải tạo phiên bản protocol mới và ghi rõ vòng phát triển tiếp.

Artifact `runtime/protocols/cluster20-confirmation-v1/detector_lock.json` chứa
calibration IDs và hash adapter, prototype, nhãn, score validation, plan gốc và policy.
`lock_manifest.json` khóa hash của detector lock và exposure audit. Script từ chối
ghi đè protocol đã có. Lock này là artifact nghiên cứu, chưa được nối vào serving.

Alpha 3% không đồng nghĩa gate FPR đạt: G4 xét **cận trên** known-FPR ≤3%, trong khi
quantile chỉ đặt mục tiêu calibration. Không đổi các giới hạn hiện tại:
old F1 margin 0,02; new F1 floor 0,70; OOD F1 margin 0,02;
FPR95 increase 0,02; known-FPR upper budget 0,03; p95 ratio 1,30.

## 3. Protocol xác nhận nếu có dữ liệu phù hợp

Trước bất kỳ inference nào, lưu manifest/hash và khóa danh sách ID, nhãn, mục đích
sử dụng của từng phần dữ liệu. Tập mới phải có đủ old, 12 new, known negatives,
true OOS và intent ngoài schema; disjoint theo ID và văn bản với train, calibration,
checkpoint validation và dữ liệu đã dùng để chẩn đoán. Không dùng paraphrase tự động
của test cũ để tuyên bố có dữ liệu độc lập. Nhãn cần được kiểm tra theo cùng schema.

Khóa số mẫu và kế hoạch độ chính xác/khoảng tin cậy trước inference, không chạy
đến khi đạt rồi dừng. Vì hiện chưa có nguồn mới được kiểm chứng, **chưa có danh sách
mẫu xác nhận hoặc cỡ mẫu cuối được phê duyệt**; không có job sẵn sàng để submit.

1. Kiểm tra hash model/detector/protocol và tính hợp lệ dữ liệu G1.
2. Chạy V0 và candidate trên cùng mẫu; detector V0 giữ nguyên, candidate dùng lock
   trên. Các slice old/new/OOD không trùng mẫu để phù hợp evidence contract hiện có.
3. Tính old/new F1, paired delta và khoảng tin cậy; OOD F1, AUROC/AUPRC,
   FPR95 và Wilson upper của known-FPR. Không bỏ mẫu lỗi sau khi biết prediction.
4. Kiểm tra serving bằng detector thật: load, output hợp lệ, API smoke, VRAM,
   p95 theo cùng phần cứng và phạm vi đo. Không chép số serving của detector cũ
   sang detector mới. Không đánh đồng test trong Kaggle với latency qua Modal.
5. Áp G1–G5 không đổi; lưu pass/reject và mọi artifact vào MLflow. Chỉ xem xét
   triển khai sau khi evidence hợp lệ và quy trình promote được thực hiện riêng.

## 4. Nếu không thu được dữ liệu mới

Không cần tiếp tục chạy GPU trên Stage 1 để cố đạt gate. Giữ V0 và ghi rõ candidate
cũ bị reject; phương án calibration mới là kết quả development có triển vọng.
Có thể tiếp tục stream Stage 2 sau khi ghi trước policy cho giai đoạn tiếp theo,
nhưng gọi đây là **thí nghiệm phát triển theo trình tự**, không phải phép xác nhận
trên test chưa từng được đánh giá. Không dùng riêng 920 câu còn lại để tuyên bố
toàn bộ model đã đạt: tập đó thiếu old/new supported và true OOS cần thiết.

Điều này không làm mất giá trị vòng MLOps: hệ thống đã phát hiện, review, tạo snapshot,
train, đánh giá và reject có lý do. Nó giới hạn mức độ khẳng định về tổng quát hóa.
Để có kết luận xác nhận mạnh hơn, cần một nguồn dữ liệu mới được kiểm soát provenance
hoặc thiết kế lại một thí nghiệm độc lập từ đầu; chưa tự thực hiện hai việc đó.

## Tái lập và truy vết

`python -m pipelines.audit_confirmation_readiness` tạo audit và lock; chỉ chạy khi
thư mục protocol chưa có. Kết quả hiện tại không được ghi đè. Không đọc metric mới
của Stage 2/3, không tính prediction mới; chỉ đối chiếu metadata, ID và hash văn bản.
Tham chiếu: [thí nghiệm pseudo-unknown](pseudo-unknown-detector-protocol.md),
[phân tích threshold](cluster20-detector-shift.md).

# Protocol boundary CPU trên adapter CE đóng băng

Ngày thiết kế: **18/10/2026, giờ Việt Nam**. Protocol và mã được hash trước khi tính score ứng viên. Đây là một thử nghiệm development với một cấu hình, không phải tái hiện EliDecide.

## Câu hỏi và đối chứng

Thay score cosine bằng một biên xét phương sai theo từng hướng có cải thiện phát hiện pseudo unknown mà vẫn giữ cận known FPR dưới 3% và F1 sau reject hay không?

Nguồn là **masked_ce** của `runtime/experiments/contrastive-stage1-development-v1`, đủ năm cold fold. Giữ nguyên adapter, reference bank, evaluation IDs, calibration/audit, prompt và nhãn sinh thực. Đối chứng là prototype cosine với tolerance 95% của chính nhánh này: **661/1.020** pseudo unknown. Không dùng mốc 641 của adapter cũ làm comparator chính; không dùng 747 của quantile để quy ảnh hưởng riêng cho score.

## Cấu hình khóa trước

- PCA **32 chiều**, centered, không whitening, fit trên toàn bộ reference known train của từng fold với tần suất câu gốc. Tính float64; randomized SVD seed 42, 7 power iterations, 10 oversamples; giới hạn 2 CPU threads. 32 là lựa chọn thăm dò cố định, chưa được tối ưu trên audit.
- Centroid là trung bình các embedding đã chiếu của từng intent. Không chuẩn hóa lại centroid hoặc embedding sau PCA.
- Gọi `SS[c,j]` là tổng bình phương residual của lớp c theo chiều j; `n[c]` là số câu lớp đó. Phương sai chung **trong lớp** là `pool[j] = sum_c SS[c,j] / sum_c(n[c]-1)`, không phải phương sai tổng có cả khác biệt giữa các tâm.
- Phương sai regularize: `v[c,j] = max((SS[c,j] + 32*pool[j]) / (n[c]-1+32), 1e-8)`. Prior có 32 bậc tự do, nên lớp 5–13 câu dựa nhiều hơn vào thống kê chung; mọi lớp cùng công thức, không chọn hệ số theo audit.
- Với query, chọn centroid gần nhất theo **Euclidean trong không gian PCA**; tie chọn nhãn đầu tiên theo thứ tự nguồn đã khóa. Score là trung bình `(z[j]-center[c,j])^2 / v[c,j]` của **chỉ centroid đã chọn**. Score càng lớn càng nghi unknown.
- Đây không phải min Mahalanobis trên mọi lớp, cũng không kiểm tra biên của nhãn sinh. Centroid được chọn chỉ phục vụ score; nhãn của câu được chấp nhận vẫn là nhãn Qwen đã sinh.
- Không thêm pseudo-open hoặc loss học biên ở lượt này. PCA, centroid và phương sai chỉ dùng retained known train; intent bị giấu, OOS, calibration và audit không được đưa vào fitting.

So sánh này thay cả phép chiếu và hình học score, nên không cô lập riêng lợi ích của PCA hoặc phương sai. Một kết quả âm không phủ định mọi biên ellipsoid hay toàn phương pháp EliDecide.

## Calibration và điều kiện screening

Primary dùng **tolerance một phía 95%** với budget 3%, fit trên retained known calibration riêng cho từng score. Giữ phép reject `score >= threshold` và phép tính order statistic hiện có. Quantile 3% chỉ là diagnostic đã khai báo, không được đổi sang primary sau khi xem kết quả.

Ứng viên vượt screening khi đồng thời:

1. Cận Wilson known FPR một phía 95% **dưới 3% ở từng fold**.
2. Tổng pseudo phát hiện **cao hơn CE cosine cùng tolerance**.
3. OOD F1 ở từng fold ít nhất bằng đối chứng.
4. Generated macro F1 **sau reject**, cả old và new ở từng fold, ít nhất bằng đối chứng.

So giá trị đầy đủ, không dùng số đã làm tròn để quyết định. Báo thêm true OOS recall, AUROC, raw generated F1, thời gian fit/score, gained/lost theo ID và từng pseudo intent, known mới bị từ chối và known được giữ lại. Raw generated F1 phải giống nhau vì giữ nguyên prediction. Old/new macro F1 dùng cùng cách tính trên các hàng audit có nhãn thật thuộc nhóm như thử nghiệm CE nguồn.

## Tách fitting và audit, khả năng tái lập

`prepare` xác minh nguồn CE, corpus/ID, hash adapter/cache, tính nhất quán prototype/khoảng cách, hoàn tất các kiểm tra rò rỉ cũ rồi khóa config, mã, phiên bản thư viện và hash input. Không fit ứng viên trong bước này.

`score` fit đủ năm boundary chỉ từ known train rồi lưu model, score, ID, nhãn sinh và nhãn centroid; khóa hash mọi đầu ra trước khi đọc nhãn audit. `analyze` mới mở nhãn audit, đặt ngưỡng trên known calibration và tính metric. Metric cosine phải tái hiện **chính xác** kết quả CE nguồn ở cả hai calibration; sai parity thì dừng. Mọi lệnh từ chối ghi đè lock, scoring hoặc kết quả đã có.

```bash
.venv/bin/python -m pipelines.run_frozen_boundary prepare
.venv/bin/python -m pipelines.run_frozen_boundary score
.venv/bin/python -m pipelines.run_frozen_boundary analyze
.venv/bin/python -m pipelines.run_frozen_boundary verify
```

Thư mục mặc định: `runtime/experiments/frozen-boundary-development-v1`. Không train lại Qwen, không gửi job GPU, không thêm nhãn, không mở test. Cấu hình khác, nếu có sau này, phải là thử nghiệm development mới được khai báo rõ.

Audit này đã được tái sử dụng, nên kết quả chỉ mang tính development. Known và true OOS lặp giữa các fold; không gộp thành mẫu độc lập để tính CI. Cận dưới 3% từng fold không phải bảo đảm đồng thời hay bảo đảm traffic thật. Vượt screening cần xác nhận độc lập trước khi thay champion hoặc detector phục vụ; không đạt thì báo kết quả cố định, không quét lại trên cùng audit.

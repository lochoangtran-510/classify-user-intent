# Kết quả boundary CPU trên năm adapter CE đóng băng

Hoàn tất ngày **18/10/2026, giờ Việt Nam**. **Ứng viên không đạt cả bốn điều kiện screening đã khóa.** Với cùng tolerance 95%, prototype cosine phát hiện **661/1.020 câu pseudo unknown (64,80%)**, còn PCA + Mahalanobis đường chéo regularize phát hiện **597 câu (58,53%)**: giảm **64 câu, tương đương 6,27 điểm phần trăm**. Cận known FPR dưới 3% đạt **2/5 fold**, so với **5/5** của cosine. Giữ detector phục vụ, champion, replay và gate hiện tại.

Đã chạy đủ năm fold trên CPU, không train lại Qwen, không dùng GPU, không thêm nhãn hoặc mở test. Đây là kết quả development của **một cấu hình thống kê lấy cảm hứng từ biên anisotropic**, không phải tái hiện hay phủ định phương pháp EliDecide đầy đủ.

## Phép so đã thực hiện

Nguồn là nhánh **masked_ce** của [thử nghiệm stage1](contrastive-stage1-development.md). Giữ nguyên adapter, ngân hàng reference, evaluation/calibration/audit IDs và generated predictions. Nhãn của câu được chấp nhận vẫn là nhãn Qwen sinh. Chỉ thay rejection score.

[Protocol đã khóa](frozen-boundary-protocol.md) dùng PCA chung 32 chiều, không whitening, sau đó fit centroid và phương sai đường chéo mỗi intent. Phương sai được kéo về pooled within-class variance với prior 32 bậc tự do, sàn `1e-8`. PCA dùng randomized SVD seed 42, 7 power iterations, 10 oversamples, float64 và 2 CPU threads. Fitting chỉ dùng retained known train của từng cold fold; không sử dụng hidden intents, OOS, calibration hoặc audit.

Query được gán vào centroid Euclidean gần nhất trong không gian PCA, rồi score bằng trung bình bình phương residual đã chia phương sai của centroid đó. Không chọn min Mahalanobis trên tất cả lớp và không đổi nhãn sinh sang nhãn centroid. Mỗi score có threshold riêng từ cùng retained known calibration, với cùng phép tolerance 95% và budget 3%.

## Kết quả tổng hợp

| Score | Calibration | Pseudo phát hiện | Recall pseudo (%) | Fold có cận known FPR dưới 3% |
|---|---|---:|---:|---:|
| Prototype cosine | Tolerance 95% — primary | 661/1.020 | 64,80 | 5/5 |
| PCA + diagonal Mahalanobis regularize | Tolerance 95% — primary | 597/1.020 | 58,53 | 2/5 |
| Prototype cosine | Quantile 3% — diagnostic | 747/1.020 | 73,24 | 4/5 |
| PCA + diagonal Mahalanobis regularize | Quantile 3% — diagnostic | 708/1.020 | 69,41 | 0/5 |

Đối chứng được tái hiện **chính xác toàn bộ metric** từ kết quả CE nguồn, ở cả hai calibration, gồm threshold và F1 nhãn sinh. Không so ứng viên với 641 của adapter cũ hoặc đổi primary sang quantile sau khi xem audit.

## Primary theo từng fold

Mọi cặp trong bảng là **cosine → boundary**, cùng tolerance 95%. Cận known FPR là Wilson upper một phía 95%; pseudo audit có 210 câu ở folds 1–2 và 200 câu ở folds 3–5.

| Fold | Pseudo phát hiện | Known bị báo nhầm | Cận known FPR (%) | OOD F1 (%) | True OOS phát hiện |
|---|---:|---:|---:|---:|---:|
| 1 | 141 → 142 | 9 → 15 / 810 | 1,90 → 2,81 | 82,28 → 79,91 | 47 → 41 / 50 |
| 2 | 150 → 133 | 7 → 21 / 810 | 1,59 → **3,68** | 84,67 → 75,94 | 46 → 39 / 50 |
| 3 | 115 → 110 | 8 → 11 / 820 | 1,72 → 2,18 | 76,56 → 72,99 | 45 → 40 / 50 |
| 4 | 127 → 136 | 14 → 24 / 820 | 2,63 → **4,06** | 79,73 → 79,30 | 48 → 44 / 50 |
| 5 | 128 → 76 | 12 → 18 / 820 | 2,33 → **3,21** | 80,37 → 60,78 | 48 → 41 / 50 |

Known FPR quan sát của boundary vẫn dưới 3% ở cả năm fold, nhưng **cận trên vượt 3% ở folds 2, 4, 5**, nên không đạt tiêu chí dự án. Số known bị từ chối nhầm tăng ở mọi fold. OOD F1 và true OOS recall giảm ở cả năm fold, kể cả folds 1 và 4 có pseudo recall tăng.

## Generated F1 sau reject

Giữ nguyên toàn bộ nhãn sinh trước reject. **Raw generated old/new macro F1 giống nhau ở cả năm fold**; khác biệt dưới đây đến từ các quyết định từ chối trên cùng prediction. Đơn vị phần trăm, hiển thị ba chữ số thập phân; screening dùng giá trị đầy đủ.

| Fold | Old F1 cosine → boundary (%) | New F1 cosine → boundary (%) |
|---|---:|---:|
| 1 | 97,745 → 97,536 | 94,653 → 94,653 |
| 2 | 98,424 → 97,667 | 98,246 → 98,246 |
| 3 | 97,205 → 97,125 | 95,395 → 95,395 |
| 4 | 97,473 → 97,025 | 96,199 → 96,199 |
| 5 | 98,777 → 98,379 | 93,977 → 94,561 |

Old F1 giảm ở cả năm fold. New F1 giữ nguyên ở bốn fold và tăng 0,585 điểm phần trăm ở fold 5; điều này không bù điều kiện old F1 không được giảm.

## Đối chiếu từng câu và khả năng xếp hạng

Boundary phát hiện thêm **112** pseudo unknown cosine bỏ sót, nhưng bỏ sót **176** câu cosine đã phát hiện: giảm ròng **64**. Cả hai cùng phát hiện 485 câu và cùng bỏ sót 247 câu. Từng pseudo audit ID chỉ xuất hiện ở một fold.

| Fold | Gained | Lost | Chênh lệch ròng |
|---|---:|---:|---:|
| 1 | 29 | 28 | +1 |
| 2 | 21 | 38 | −17 |
| 3 | 24 | 29 | −5 |
| 4 | 27 | 18 | +9 |
| 5 | 11 | 63 | −52 |

Fold 5 đóng góp phần lớn mức giảm ròng. Các intent `share_location`, `spelling`, `sync_device` ở fold này đều mất 10/10 câu cosine phát hiện. Trên toàn bộ năm fold, `yes` và `tire_pressure` cũng mất 10 câu. Ngược lại, `pto_balance` và `oil_change_how` mỗi intent được phát hiện thêm 8 câu. Đây là mô tả lỗi, không dùng để chỉnh lại cấu hình trên audit.

| Fold | AUROC pseudo vs known cosine → boundary (%) |
|---|---:|
| 1 | 97,57 → 97,67 |
| 2 | 97,56 → 97,19 |
| 3 | 97,97 → 97,02 |
| 4 | 96,96 → 97,23 |
| 5 | 96,40 → 94,39 |

AUROC tăng nhẹ ở folds 1 và 4, giảm ở ba fold còn lại. Vì score và thứ tự xếp hạng thay đổi, kết quả không chỉ là dịch một threshold trên cùng score. PCA giữ khoảng **65,41–67,81%** phương sai train; tỷ lệ này không chứng minh các hướng bị bỏ là nguyên nhân thất bại. Thử nghiệm đồng thời đổi phép chiếu, cách chọn centroid và hình học khoảng cách, nên không xác định riêng tác dụng của từng phần.

Các record gained/lost theo ID và theo intent, known mới bị reject và known được giữ lại nằm trong `results.json`. Không gộp known hoặc true OOS lặp qua các fold thành CI của một mẫu độc lập.

## Xác minh và artifact

- **22 kiểm thử đạt**, gồm phép tính đối chiếu eigendecomposition độc lập, phương sai regularize, tie/assignment, trường hợp ít mẫu, query không đổi fitting, calibration không dùng audit/unknown, tiêu chí screening và pipeline với score giả lập bằng baseline. Test giả lập chỉ lưu trong thư mục tạm, không ghi vào thử nghiệm thật.
- Lint ba file Python mới đạt. Nguồn cold V0, adapter CE, embedding, generated predictions, prototype parity và ID/corpus được xác minh bằng kiểm tra hiện có.
- Năm boundary thực được fit và mọi score được lưu/hash trước khi đọc nhãn audit để tính metric. Không quét cấu hình sau kết quả.
- Đã tải lại năm model từ artifact và tái tính score: khớp score đã lưu, nhãn centroid và quyết định reject ở cả hai calibration. Raw generated F1 giữ nguyên.
- Tổng fit PCA/boundary: **8,01 giây**; tính score cho toàn bộ evaluation của năm fold: **1,03 giây**. Pha scoring đo được **11,70 giây**, gồm kiểm tra fold và ghi artifact bên trong pha này; không bao gồm toàn bộ thời gian chuẩn bị, kiểm thử và phân tích. Không suy ra latency phục vụ từ các batch này.
- Mười file model/score có tổng **6.498.678 byte**. Lưu cả tham số PCA, centroid, phương sai, counts, score và thứ tự ID.

Thư mục: `runtime/experiments/frozen-boundary-development-v1`.

| Artifact | SHA256 |
|---|---|
| `lock.json` | `cc78e6f83d96fb91d1e3e55e13bb5d04610999cf37015581206a2b33bdbc9d6c` |
| `scores_manifest.json` | `0dc2c55197ba7f1b29e062645619e0e61cf97757fd105536749f118e9d92161c` |
| `results.json` | `cc93ce32990b19a628102cbe5e97d7be7f2bcd6f321d279c9629e5b4c0b83c5f` |

Kiểm tra lại bằng `.venv/bin/python -m pipelines.run_frozen_boundary verify`. Các lệnh prepare, score và analyze từ chối ghi đè thử nghiệm đã hoàn tất. Cấu hình nằm ở `configs/frozen_boundary_development.yaml`, pipeline ở `pipelines/run_frozen_boundary.py`.

## Quyết định sau thử nghiệm

Không thay detector hiện tại bằng boundary này. Cả bốn điều kiện đã khóa đều không đạt: cận known FPR, tổng pseudo recall, OOD F1 từng fold và generated old/new F1 từng fold. Không diễn giải kết quả thành bằng chứng embedding không còn thông tin hoặc mọi biên ellipsoid đều thất bại.

Hướng tiếp theo theo kế hoạch là một đối chứng **học unknown theo tập nhãn ứng viên của UnLLM**, với cùng ngân sách exposure/update và completion-only masking. Cần khóa cả cách suy luận vì decoder hiện chỉ cho phép nhãn known. Bước huấn luyện đó **chưa được thực hiện** trong thử nghiệm CPU này.

Audit hiện tại đã dùng nhiều lần; kết quả là development, không phải xác nhận độc lập hay bảo đảm FPR trên traffic thực. Giữ nguyên mô hình phục vụ và chính sách promotion.

# Masked CE và supervised contrastive trên năm cold fold

Job riêng tư [Contrastive Stage1 Dev 20261009](https://www.kaggle.com/code/trnhongxunlc/contrastive-stage1-dev-20261009), **version 1, COMPLETE**, kiểm tra ngày **09/10/2026, giờ Việt Nam**. Đã tải đủ 10 nhánh, xác minh lineage/hash/ID và phân tích theo protocol đã khóa. **Thêm SupCon ở stage1 chưa đạt screening**: với cùng tolerance 95%, pseudo recall tăng **64,80% → 65,29%**, thêm **5/1.020 câu**, nhưng cận known FPR fold 5 lên **3,49%**, OOD F1 giảm ở folds 2 và 5, và F1 sinh nhãn intent mới sau reject giảm ở folds 1, 3, 5. Giữ replay R10, champion, detector phục vụ và gate.

Thực nghiệm giữ **completion-only masking** hiện có: prompt và padding có target `-100`, cross entropy chỉ tính trên phần trả lời. So **masked CE** với **masked CE + 0,1 × SupCon**, chỉ train lại V1 từ cùng cold V0 của mỗi fold. Đây là development, một seed, không thêm nhãn hoặc mở test; không kết luận mọi cấu hình contrastive đều thất bại.

## Kết quả tổng hợp

Mỗi câu pseudo audit chỉ xuất hiện trong một fold, tổng 1.020 câu. Số fold đạt cận báo nhầm known dùng Wilson upper một phía 95% **dưới** 3% từng fold, không gộp known lặp giữa các fold thành một CI.

| Nhánh | Calibration | Pseudo phát hiện | Recall pseudo (%) | Số fold có cận known FPR dưới 3% |
|---|---|---:|---:|---:|
| Masked CE chạy lại | Quantile 3% | 747/1.020 | 73,24 | 4/5 |
| Masked CE + SupCon | Quantile 3% | 760/1.020 | 74,51 | 0/5 |
| Masked CE chạy lại | Tolerance 95% | 661/1.020 | 64,80 | 5/5 |
| Masked CE + SupCon | Tolerance 95% | 666/1.020 | 65,29 | 4/5 |

Primary tolerance tăng **0,49 điểm phần trăm**, phát hiện thêm 50 câu CE bỏ sót nhưng mất 45 câu CE phát hiện, ròng +5. Primary vượt mốc tolerance lịch sử 641 thêm 25 câu, trong đó CE mới đã cao hơn lịch sử 20 câu. Không quy toàn bộ 25 câu cho SupCon: CE mới đổi sampler/microbatch/các forward phụ so với V1 lịch sử; đối chứng xác định ảnh hưởng loss là **661 → 666**.

Diagnostic quantile tăng 13 câu (+1,27 điểm phần trăm), gồm 46 gained và 33 lost, nhưng cận known FPR của SupCon không đạt ở cả năm fold. Không chuyển sang quantile hoặc thay tiêu chí sau khi thấy recall cao hơn. Stretch target đã khóa là primary tolerance vượt 745 câu, nên **không đạt**; 760 của diagnostic không thay thế primary.

## Primary theo từng fold

Các cột so CE → SupCon, cùng tolerance 95%. Pseudo audit có 210 câu ở folds 1–2, 200 câu ở folds 3–5; known audit có 810 và 820 câu tương ứng. True OOS có 50 câu mỗi fold.

| Fold | Pseudo phát hiện CE → SupCon | Known bị báo nhầm CE → SupCon | Cận known FPR CE → SupCon (%) | OOD F1 CE → SupCon (%) | Pseudo gained / lost |
|---|---:|---:|---:|---:|---:|
| 1 | 141 → 147 | 9 → 13 | 1,90 → 2,51 | 82,28 → 83,08 | 14 / 8 |
| 2 | 150 → 141 | 7 → 8 | 1,59 → 1,74 | 84,67 → 82,20 | 3 / 12 |
| 3 | 115 → 123 | 8 → 13 | 1,72 → 2,48 | 76,56 → 78,52 | 21 / 13 |
| 4 | 127 → 130 | 14 → 15 | 2,63 → 2,77 | 79,73 → 80,36 | 7 / 4 |
| 5 | 128 → 125 | 12 → 20 | 2,33 → 3,49 | 80,37 → 78,10 | 5 / 8 |

SupCon làm số known bị báo nhầm tăng ở cả năm fold. Fold 5 có empirical FPR **20/820 = 2,44%**, nhưng Wilson upper **3,49%**, nên không đạt tiêu chí cận trên dưới 3%. Không đồng nhất tỷ lệ quan sát với cận trên. True OOS phát hiện CE → SupCon lần lượt 47→47, 46→46, 45→47, 48→48 và 48→48.

## F1 nhãn sinh thực

Macro F1 tính trên các hàng audit có nhãn thật thuộc retained old hoặc retained new của từng fold. Không dùng nearest-prototype label để thay nhãn do mô hình sinh. Bảng sau áp dụng reject bằng primary tolerance, đơn vị phần trăm; screening so giá trị đầy đủ trước khi làm tròn.

| Fold | Generated old F1 CE → SupCon (%) | Generated new F1 CE → SupCon (%) |
|---|---:|---:|
| 1 | 97,745 → 97,740 | 94,653 → 92,834 |
| 2 | 98,424 → 98,432 | 98,246 → 98,246 |
| 3 | 97,205 → 96,767 | 95,395 → 94,561 |
| 4 | 97,473 → 97,556 | 96,199 → 96,199 |
| 5 | 98,777 → 98,100 | 93,977 → 91,844 |

Old F1 giảm ở folds 1, 3, 5; giảm fold 1 rất nhỏ (0,0045 điểm phần trăm), nhưng điều kiện đã khóa không cho phép giảm. New F1 giảm ở cùng ba fold, lớn nhất **2,13 điểm phần trăm** tại fold 5. Hai nhóm không giảm ở folds 2 và 4.

Raw generated F1 trước reject cho thấy ảnh hưởng không chỉ nằm ở threshold:

| Fold | Raw old F1 CE → SupCon (%) | Raw new F1 CE → SupCon (%) |
|---|---:|---:|
| 1 | 97,910 → 98,185 | 94,653 → 94,004 |
| 2 | 98,459 → 98,673 | 98,830 → 98,830 |
| 3 | 97,470 → 97,296 | 95,921 → 94,145 |
| 4 | 97,849 → 97,846 | 97,310 → 96,784 |
| 5 | 98,952 → 98,674 | 95,614 → 94,135 |

Raw new F1 giảm ở bốn fold và bằng CE ở fold 2; chỉ số này được báo mô tả, không thêm vào tiêu chí sau khi xem audit. Pseudo-versus-known AUROC tăng nhẹ ở folds 2–4, giảm ở folds 1 và 5; không cho thấy lợi ích xếp hạng đồng đều. Không suy ra cơ chế hình học nhân quả chỉ từ các thay đổi metric này.

Primary đạt điều kiện về zero skipped update, vượt CE mới và vượt 641 lịch sử; **không đạt** điều kiện known FPR, OOD F1 từng fold và old/new generated F1 từng fold. Bộ thử hợp lệ về thực thi nhưng ứng viên không đạt screening, không phải inconclusive do lỗi train.

## Đối chứng và dữ liệu

Mỗi fold dùng đúng checkpoint V0 cold của [thực nghiệm loại intent từ đầu](intent-exclusion-development.md), rồi chạy lại V1 ở cả hai nhánh. Tổng cộng **10 pha train V1**, không train lại V0. Intent giấu đã bị loại khỏi V0, V1, replay và prototype; không bổ sung nhãn hoặc dùng test. Giữ nguyên corpus, nội dung evaluation, năm nhóm intent và ID calibration/audit của bộ trước. Worker chỉ nhận ID và văn bản evaluation, không nhận nhãn evaluation.

Hai nhánh cùng seed 42, ba epoch, learning rate 0,0001, effective batch 32, microbatch 4, gradient accumulation 8 và checkpoint cuối cố định. Giữ Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`, max length 256, NF4 double quantization, float16, LoRA r8/alpha16/dropout0,05/all-linear, weight decay 0,01, warmup 0,05 và grad norm 1. Mỗi nhánh chạy trên một GPU độc lập.

Sampler ghép hai câu cùng intent, rồi xáo trộn các cặp; các câu lẻ nằm cuối. **Mỗi ID xuất hiện đúng một lần mỗi epoch**, gồm cả các câu OOS đã có. Không oversample hoặc tăng tỷ lệ replay. Cả hai nhánh có cùng thứ tự ID được khóa và đối chiếu với thứ tự thực sự đi qua train. Với corpus hiện có, hơn 99% known anchor có positive là một câu khác cùng intent; báo thêm tỷ lệ anchor có negative khác intent. Batch cuối và batch chỉ chứa OOS được xử lý mà không tạo loss NaN.

Đối chứng CE mới dùng sampler ghép cặp, microbatch và hai forward phụ giống nhánh SupCon. Vì vậy, chỉ **cặp train mới** cô lập thay đổi hệ số loss. Không coi CE mới là bản tái hiện bitwise của V1 lịch sử. CE vẫn là trung bình token trả lời sau causal shift, được tích lũy theo microbatch.

## Embedding được huấn luyện

CE dùng prompt stage1 lịch sử. SupCon dùng **prompt stage0 của detector**, không kèm câu trả lời, lấy last attended prompt token và chuẩn hóa L2. Hai forward với LoRA dropout tạo hai view cho mỗi câu; temperature cố định 0,1. Positive là các view cùng intent, loại chính anchor. **OOS bị loại khỏi cả anchor và mẫu so sánh SupCon**, nhưng vẫn tham gia CE như trước.

Cả hai nhánh đều chạy hai view và backward của graph phụ; đối chứng nhân SupCon với 0. Việc này giữ cùng số forward và cách tiêu thụ randomness. Transformer-only forward tránh lưu logits vocabulary không cần thiết; đường train này dùng float16 autocast tường minh và gradient checkpointing không reentrant. Kiểm thử CPU xác nhận gradient nối tới embedding, masking, loại OOS và loss đối chứng khi hệ số bằng 0.

GradScaler có initial scale 1.024 ở cả hai nhánh. Ghi số optimizer attempts, updates thực hiện, updates bị bỏ qua và scale từng attempt. **Một cặp chỉ hợp lệ cho screening khi cả hai nhánh không bỏ qua update nào**. Nếu có skip, vẫn có thể báo metric mô tả nhưng kết luận là inconclusive; không tự chỉnh cấu hình hoặc chọn checkpoint theo audit.

## Đánh giá khóa trước khi chạy

Mỗi adapter mới trích lại toàn bộ embedding train tham chiếu và evaluation, dựng lại prototype từ retained known train của chính fold. Lưu ngân hàng tham chiếu float32 để thử detector sau này không cần trích lại trên GPU. Prototype lưu float16 như lịch sử. Đối chiếu ID, hash adapter, nguồn checkpoint, prompt, corpus và phép tính prototype/khoảng cách trước khi chấp nhận metric.

Sai lệch tuyệt đối tối đa cho kiểm tra prototype bằng NumPy so với worker Torch là **0,00025**, khoảng cách **0,000003**, và parity transformer-only với full forward **0,000001**. Giới hạn prototype cho phép khác biệt rounding float16 giữa phép cộng CPU: kiểm tra read-only trên bank lịch sử fold 3 cho thấy sai lệch trước rounding chỉ 1,49e-7 nhưng sau rounding là 0,00012207. Các giới hạn này chỉ kiểm tra artifact, không sửa prototype, score hay quyết định reject.

Detector primary vẫn là khoảng cách cosine tới prototype gần nhất, với **tolerance một phía 95%**. Quantile 3% hiện có là diagnostic. Mỗi nhánh fit ngưỡng trên retained known calibration của chính fold; không dùng pseudo, OOS hoặc audit để đặt ngưỡng.

Nhãn phân loại được đo bằng **greedy constrained generation thực**, dùng prompt stage0 và chỉ tập nhãn known còn lại, tối đa 32 token. Không đưa target evaluation vào prompt hoặc decoder; OOS được quyết định ở bước reject. Báo cả raw generated macro F1 và generated macro F1 sau reject trên các hàng audit retained old/new. F1 nhãn prototype không thay cho F1 sinh nhãn.

Primary vượt screening development khi đồng thời:

1. Cả năm cặp không có optimizer update bị bỏ qua.
2. Wilson upper known FPR một phía 95% **dưới 3% ở từng fold**.
3. Tổng pseudo phát hiện cao hơn **đối chứng CE mới**, đồng thời cao hơn baseline prototype tolerance lịch sử **641/1.020**.
4. OOD F1 ở từng fold ít nhất bằng CE mới tương ứng.
5. Generated macro F1 **sau reject** cho cả old và new ở từng fold ít nhất bằng CE mới tương ứng.

Mốc **745/1.020** của prototype quantile lịch sử được báo riêng như stretch target, không lẫn với tiêu chí primary. Raw generated F1 được báo để phân biệt ảnh hưởng phân loại và reject, nhưng không thêm thành điều kiện screening sau khi xem kết quả. Đối chiếu lost/gained từng câu pseudo cho cả hai calibration.

## Giới hạn

Đây là development tái sử dụng calibration/audit, một seed và một hệ số/temperature cố định. Intent bị loại khỏi fine tune không có nghĩa đã vắng trong pretraining của foundation model. Known và true OOS lặp giữa các fold; không gộp chúng thành mẫu độc lập để tính CI. Cận dưới 3% từng fold không phải bảo đảm đồng thời cho năm fold hoặc traffic thật. Vượt screening cũng cần xác nhận độc lập trước promotion; bộ này không đủ căn cứ đổi replay hoặc champion.

## Tái lập và trạng thái

Thư mục: `runtime/experiments/contrastive-stage1-development-v1`. Source, config, corpora, sampler, lineage cold V0 và baseline 641 được khóa trước khi gửi job; pipeline từ chối ghi đè lock/kết quả. Lock SHA256 `71a13a51aeaba64cf6910705fbe784fd17b03bd1b5e2389be45def86e02cae5f`; worker gửi Kaggle SHA256 `e5186c00bea8b521237647aadb5927121c9f3fbc330576f96ac25958323ef812`, **325.326 byte**. `results.json` ghi sau khi xác minh cả 10 nhánh, SHA256 `c333f71f250157394e66c35270179f635fe53ec03ed849edcbd0a37929b27ea7`. 49 kiểm thử liên quan đã đạt trước khi gửi, lint các file Python mới đạt. Lock bộ cold và frozen detector lịch sử vẫn xác minh đạt.

Đã tải **223 artifact và log**, tổng 1.652.305.551 byte, cùng bản log lưu riêng để đối chiếu. Một kết nối tải bank bị treo đã được thử lại; mọi artifact được dùng phân tích đều qua kiểm tra hash cuối, không dùng file tải dở. Hai GPU thực là Tesla T4; mỗi nhánh world size 1. Cả 10 nhánh hoàn tất ba epoch và **78 updates thực/nhánh**, tổng **780 updates, 0 skips**. Checkpoint V0, seed, corpus, thứ tự ID ba epoch và diagnostics khớp giữa hai nhánh từng fold. Mỗi ID stage1 đi qua train đúng ba lần, không oversample.

Sai lệch artifact thực lớn nhất: prototype **0,0001220703**, khoảng cách **7,1526e-7**, transformer-only/full forward **0**; đều đạt giới hạn khóa trước. Gradient connected được xác nhận ở batch đầu, và tất cả loss sums hữu hạn. SupCon loại đúng 25 OOS mỗi epoch (75 lượt/nhánh) khỏi anchor/denominator. Known anchor có positive từ câu khác cùng intent đạt 99,12–99,37%; có negative khác intent đạt 95,81–96,71%.

Log toàn job ghi tới **14.075,82 giây**, khoảng **3 giờ 54 phút 36 giây**, gồm train, trích embedding, sinh nhãn và đóng gói đầu ra. Tổng thời gian manifest của 10 pha train là **18.573,93 giây**, extraction gồm generation **8.519,02 giây**, trong đó generation **2.938,05 giây**; các nhánh chạy song song nên không cộng các số này thành wall time. Không dùng chúng để suy ra GPU giờ tính phí. VRAM allocation cao nhất ghi nhận khoảng **5,05 GiB/nhánh**.

```bash
.venv/bin/python -m pipelines.run_contrastive_stage1 prepare
.venv/bin/python -m pipelines.run_contrastive_stage1 verify
.venv/bin/kaggle kernels push -p runtime/experiments/contrastive-stage1-development-v1/job
.venv/bin/kaggle kernels status trnhongxunlc/contrastive-stage1-dev-20261009
.venv/bin/kaggle kernels output trnhongxunlc/contrastive-stage1-dev-20261009 \
  -p runtime/experiments/contrastive-stage1-development-v1/download
.venv/bin/python -m pipelines.run_contrastive_stage1 analyze
```

Phân tích đã lưu scores theo ID, metric từng fold cho cả hai calibration, gained/lost và F1 nhãn sinh raw/sau reject. Bộ thử hoàn tất; không quét thêm hệ số, sửa ngưỡng, đổi checkpoint hoặc chọn nhánh theo audit này. Kết quả chỉ giới hạn việc thêm SupCon với cấu hình hiện tại **ở stage1**, không kiểm tra SupCon từ stage0 hoặc chứng minh phải đổi replay.

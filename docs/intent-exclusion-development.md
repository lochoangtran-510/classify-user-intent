# Thử nghiệm loại intent khỏi toàn bộ fine tune

Bộ thử đã **COMPLETE**, tải về đủ 6 episode và xác minh lineage của 12 pha train trên **2 GPU**. Với quantile 3%, recall pseudo của đối chứng chỉ giấu prototype là **811/1.020 (79,51%)**, còn episode loại intent khỏi fine tune từ đầu đạt **745/1.020 (73,04%)**: phát hiện ít hơn **66 câu ròng**, giảm **6,47 điểm %**. OOD F1 và AUROC pseudo so với known giảm ở cả 5 fold. Trong bộ development này, chỉ giấu prototype cho kết quả lạc quan hơn so với loại intent khỏi toàn bộ chuỗi fine tune. Chưa đủ để quy nguyên nhân riêng cho replay; champion, detector phục vụ và gate hiện tại giữ nguyên.

Job riêng tư: [Intent Exclusion Dev 20261007](https://www.kaggle.com/code/trnhongxunlc/intent-exclusion-dev-20261007), kernel version 1. Lock nằm ở `runtime/experiments/intent-exclusion-development-v4/lock.json`, SHA256 `3fc39ab4ca1ca62d403029a83ddd8b8b379c4d8153d407967cff2f8d15e794c8`. Kết quả nằm ở `results.json`, SHA256 `4184c4df5cb1452a8796847939354a5b9f3f3c7d16139b038a03290fda7760f4` trong cùng thư mục.

## Thiết kế đối chứng

Dùng lại đúng 102 intent đã mở khóa, 5 nhóm intent và các ID calibration/audit của [thử nghiệm trước](tolerance-calibration-results.md). Một adapter đối chứng học đủ 102 intent; năm adapter còn lại loại nhóm intent tương ứng khỏi **cả train V0, train V1, replay và fitting prototype**. Mỗi adapter V0 khởi tạo LoRA mới từ `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Adapter V1 chỉ tiếp tục từ V0 của chính episode đó. Job không gắn kernel hoặc adapter lịch sử làm đầu vào.

Mỗi giai đoạn train 3 epoch, giữ checkpoint cuối, không chọn checkpoint hay early stopping bằng validation. Các intent bị giấu cũng không được đổi nhãn thành `oos` để đưa vào train. OOS train lịch sử vẫn giữ 25 câu ở mỗi giai đoạn. Giữ QLoRA rank 8, alpha 16, dropout 0,05, learning rate 0,0001 và effective batch 32; giữ nguyên các câu replay R10 đã có. Prompt của từng giai đoạn giữ theo worker lịch sử tương ứng.

Sau khi train xong, adapter được đóng băng. Prototype dùng các câu known train V0 và các câu new đã xác nhận của V1 còn lại trong episode. Embedding lấy last prompt token theo prompt detector lịch sử, chuẩn hóa L2; trung bình theo intent rồi chuẩn hóa prototype, lưu float16 như detector cũ. Không dùng validation để fitting prototype.

| Episode | Intent giữ lại | Intent giấu | Train V0 | Train V1 gồm replay | Câu fitting prototype | Pseudo audit |
|---|---:|---:|---:|---:|---:|---:|
| Đối chứng đủ intent | 102 | 0 | 7.224 | 1.014 | 7.288 | Theo nhóm đối chiếu |
| Fold 1 | 81 | 21 | 5.784 | 816 | 5.830 | 210 |
| Fold 2 | 81 | 21 | 5.784 | 812 | 5.826 | 210 |
| Fold 3 | 82 | 20 | 5.784 | 820 | 5.834 | 200 |
| Fold 4 | 82 | 20 | 5.784 | 820 | 5.834 | 200 |
| Fold 5 | 82 | 20 | 5.785 | 813 | 5.828 | 200 |

Kiểm tra theo nội dung phát hiện `clinc_train_07424` của `todo_list` trùng một câu validation (`clinc_val_01011`) dù ID khác. Loại câu train đó khỏi mọi corpus mới trước khi tạo các episode; không bỏ câu audit. Các số trong bảng đã trừ câu này. Kiểm tra rò rỉ tiếp tục từ chối trùng ID hoặc nội dung sau chuẩn hóa khoảng trắng và chữ hoa/thường.

## Hai phép so sánh

**Ảnh hưởng của prototype:** giữ cùng adapter đối chứng đủ intent, so bank đầy đủ với bank loại prototype của nhóm bị giấu. Hai nhánh dùng cùng ma trận khoảng cách; thay đổi chỉ ở các cột được giữ lại và ngưỡng tính lại theo bank đó.

**Ảnh hưởng của việc loại intent khỏi fine tune:** so adapter đối chứng với bank bị giấu, và adapter của episode tương ứng với bank các intent còn lại. Hai bank có cùng danh sách nhãn và cùng câu fitting cho mỗi nhãn; embedding/prototype được tính riêng theo từng adapter. Phép so sánh này loại ảnh hưởng của số cột prototype nhưng còn bao gồm thay đổi số câu train, số optimizer step và representation của các intent khác.

Trong cả hai phép so sánh, dùng quantile 3% hiện có và tolerance một phía 95% đã thử, giữ adapter cố định giữa hai cách calibration. Chỉ **known calibration còn lại** được tính threshold. Pseudo và true OOS không tham gia calibration; audit giữ nguyên nửa validation đã khai báo trước, tổng 1.070 câu mỗi fold: 810 hoặc 820 known, 210 hoặc 200 pseudo, 50 true OOS.

Đầu ra ghi recall pseudo, recall true OOS, known FPR và Wilson upper, OOD F1, AUROC pseudo so với known và true OOS so với known, cùng delta từng cặp theo fold. Old/new macro F1 lấy nhãn prototype gần nhất sau threshold; đây là chỉ số của detector prototype, **không phải F1 của nhãn sinh trong serving**. Bộ thử chỉ báo các đối chiếu mô tả, không đặt tiêu chí chọn thắng mới hay promotion.

## Kết quả loại intent khỏi fine tune

Các cặp dưới đây dùng **quantile 3%**. “Giấu prototype” dùng adapter đối chứng đã học đủ intent; “loại từ đầu” dùng adapter không học nhóm intent tương ứng trong cả V0 và V1. Hai bank đều chỉ giữ cùng danh sách 81 hoặc 82 intent.

| Fold | Recall pseudo giấu prototype → loại từ đầu (%) | OOD F1 (%) | AUROC pseudo so với known (%) | Wilson upper known FPR loại từ đầu (%) |
|---|---:|---:|---:|---:|
| 1 | 84,29 → 79,52 | 89,78 → 87,27 | 98,35 → 97,27 | 3,39 |
| 2 | 79,05 → 76,19 | 87,30 → 85,89 | 98,08 → 97,28 | 2,81 |
| 3 | 84,00 → 63,00 | 90,23 → 79,82 | 98,84 → 97,70 | 2,33 |
| 4 | 78,50 → 76,00 | 87,18 → 85,90 | 98,30 → 97,29 | 3,06 |
| 5 | 71,50 → 70,00 | 84,03 → 82,82 | 97,08 → 96,09 | 2,92 |

Số pseudo phát hiện giảm ròng lần lượt **10, 6, 42, 5 và 3 câu**. Đối chiếu từng câu cho thấy nhánh loại intent từ đầu bỏ sót **99 câu** mà đối chứng phát hiện, đồng thời phát hiện **33 câu** mà đối chứng bỏ sót; 712 câu được cả hai phát hiện và 176 câu bị cả hai bỏ sót. Chênh lệch ròng là 99 − 33 = 66; lưu đối chiếu ở `paired_pseudo_audit.json`. Fold 3 đóng góp 42/66 câu giảm ròng; không diễn giải mức giảm tổng như hiệu ứng đồng đều giữa intent. AUROC giảm ở cả năm fold cho thấy khác biệt không chỉ nằm ở việc dịch một threshold trên cùng score; recall tại budget 3% còn phụ thuộc phân phối known calibration của từng adapter.

Với adapter loại intent từ đầu, known FPR thực nghiệm lần lượt là **19/810, 15/810, 12/820, 17/820, 16/820**. Cận Wilson vượt 3% ở folds 1 và 4. True OOS phát hiện **49, 47, 48, 49, 48/50** theo fold. Đây là cùng 50 câu OOS được đánh giá nhiều lần, không cộng thành 250 câu độc lập.

Kiểm tra ảnh hưởng của bank trên **cùng adapter đối chứng**: bank đủ prototype phát hiện 19/1.020 câu mang nhãn pseudo trong phép thử; bỏ các prototype tương ứng tăng lên 811/1.020. Bank đầy đủ vẫn biết các intent đó, nên nhánh này chỉ là đối chiếu cơ chế loại prototype, không phải benchmark unknown độc lập. Mỗi câu pseudo xuất hiện đúng một fold khi cộng 1.020 câu.

## Calibration tolerance trên adapter loại intent

Tolerance tiếp tục đánh đổi recall để giảm báo nhầm known trên cùng ma trận score của từng episode.

| Fold | Recall pseudo quantile → tolerance (%) | Wilson upper known FPR tolerance (%) | OOD F1 quantile → tolerance (%) |
|---|---:|---:|---:|
| 1 | 79,52 → 65,24 | 1,90 | 87,27 → 81,50 |
| 2 | 76,19 → 67,14 | 1,90 | 85,89 → 82,02 |
| 3 | 63,00 → 54,00 | 1,88 | 79,82 → 73,66 |
| 4 | 76,00 → 69,50 | 2,63 | 85,90 → 82,93 |
| 5 | 70,00 → 58,00 | 2,03 | 82,82 → 77,36 |

Cận known FPR xuống dưới 3% ở cả năm fold, nhưng recall pseudo giảm **745/1.020 (73,04%) → 641/1.020 (62,84%)**, mất thêm **104 câu**, giảm **10,20 điểm %**; OOD F1 giảm ở cả năm fold. Kết quả không hỗ trợ đổi sang tolerance như một cải tiến về khả năng phát hiện unknown. Đây là cận và score trên benchmark development đã phân tầng, không phải bảo đảm known FPR cho traffic thực dưới giả định IID.

Khi giữ tolerance cho cả hai nhánh adapter, đối chứng giấu prototype đạt **702/1.020 (68,82%)**, còn loại intent từ đầu đạt **641/1.020 (62,84%)**. Recall loại từ đầu cao hơn ở folds 2 và 4, thấp hơn ở ba fold còn lại. Vì vậy, kết luận “thấp hơn ở cả năm fold” áp dụng cho phép so sánh adapter bằng **quantile 3%** trong bảng trước; không mở rộng nhận định đó sang mọi cách calibration.

## Kiểm tra và tái lập

**12 kiểm thử đạt**, gồm các kiểm thử calibration cũ và 8 kiểm thử mới. Kiểm thử mới kiểm tra chuỗi loại intent, rò rỉ theo nội dung, prototype chỉ lấy câu fine tune, payload thực, worker được render, calibration chỉ dùng known, bảo vệ lock, đối chiếu kết quả tổng hợp và từ chối parent sai. Kết quả giả lập trong kiểm thử chỉ dùng kiểm tra pipeline, không phải số đo GPU. Kiểm tra lint của bốn file Python mới đạt.

Lock ghi hash dữ liệu nguồn, code, policy hiện có, payload và plan. Job ghi hash script thực thi, adapter của từng giai đoạn, parent của V1, cấu hình adapter, số step, epoch cuối, prototype và thứ tự ID feature. Phân tích từ chối bộ chưa hoàn tất, sai lineage, sai hash hoặc ma trận sai thứ tự/kích thước. Không mở test và không thêm nhãn.

Đầu ra thực đã qua toàn bộ kiểm tra này: đủ 12 manifest train, đủ 6 manifest feature, mỗi pha kết thúc epoch 3. V0 đối chứng có 678 optimizer step, V0 mỗi fold có 543; V1 đối chứng có 96, V1 mỗi fold có 78. Kiểm tra CPU bổ sung dựng lại khoảng cách từ embedding/prototype đã lưu có sai lệch tối đa **nhỏ hơn 8,35 × 10⁻⁷**, dưới tolerance kiểm tra 3 × 10⁻⁶. Kiểm tra này chỉ xác minh nhất quán số học, không thay score, threshold hay tiêu chí chọn kết quả; lưu ở `feature_consistency_audit.json`.

Các bản chuẩn bị v1–v3 chưa chạy GPU: v1 là bản preflight, v2 bị Kaggle từ chối tên không khớp, v3 bị từ chối vì source vượt 1 MB. Bản v4 gom corpus dùng chung rồi áp dụng lại từng danh sách intent đã khóa, source còn 296.463 byte; thiết kế và các số mẫu không đổi. Chỉ v4 được Kaggle nhận chạy.

Lệnh đã dùng để kiểm tra, tải đầu ra và phân tích:

```bash
.venv/bin/kaggle kernels status trnhongxunlc/intent-exclusion-dev-20261007
.venv/bin/kaggle kernels logs trnhongxunlc/intent-exclusion-dev-20261007
.venv/bin/kaggle kernels output trnhongxunlc/intent-exclusion-dev-20261007 \
  -p runtime/experiments/intent-exclusion-development-v4/download
.venv/bin/python -m pipelines.run_intent_exclusion verify
.venv/bin/python -m pipelines.run_intent_exclusion analyze
```

Phân tích đã ghi `runtime/experiments/intent-exclusion-development-v4/results.json` và từ chối ghi đè; chạy lại `analyze` trên thư mục này sẽ dừng để giữ kết quả. Trên checkout có đầy đủ artifact lịch sử, lệnh `prepare --experiment-dir <thư-mục-mới>` tái lập payload; không cần gửi lại job đã hoàn tất.

Đã thực hiện 6 episode, tổng 12 pha train GPU và 6 lượt trích feature. Tổng thời gian các pha train theo manifest là **17.573,30 giây**, trích feature **3.871,29 giây**, cộng khoảng **5 giờ 57 phút**. Log toàn job ghi tới **22.171,96 giây**, khoảng **6 giờ 10 phút**, gồm các bước khởi tạo và tải model. Không suy ra chi phí USD hoặc GPU giờ tính phí từ các thời gian này.

## Phạm vi kết luận

“Chưa học intent” chỉ có nghĩa intent đó không xuất hiện trong fine tune của chính episode, checkpoint selection hoặc fitting prototype. Không chứng minh intent vắng trong pretraining của base model. Dữ liệu audit đã được dùng ở nghiên cứu trước, nên đây vẫn là development; cần nguồn đánh giá mới có provenance cho xác nhận độc lập.

Đối chứng mới giữ checkpoint cuối theo công thức đã khóa, khác checkpoint V1 lịch sử được chọn bằng validation. So với kết quả 81,37% → 74,71% trước đây chỉ có ý nghĩa mô tả bối cảnh; đối chiếu adapter chính phải dùng đối chứng được train lại trong bộ này. Chỉ một seed train; known, true OOS và adapter đối chứng lặp giữa các fold, không gộp thành CI độc lập. Bộ này chưa đủ để quy nguyên nhân riêng cho chiến lược replay và không thay quyết định reject trong stream.

Kết quả ưu tiên các episode loại intent khỏi toàn bộ fine tune cho nghiên cứu unknown tiếp theo. Chưa có so sánh chiến lược replay, đánh giá nhãn sinh hoặc full gate mới. Nếu thử đổi replay, cần đối chứng giữ cùng episode, số bước/ngân sách và tiêu chí checkpoint; xác nhận cuối vẫn cần dữ liệu mới có provenance.

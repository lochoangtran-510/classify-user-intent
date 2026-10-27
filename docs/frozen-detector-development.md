# So sánh detector trên năm adapter đã đóng băng

Job riêng tư [Frozen Detector Dev 20261008](https://www.kaggle.com/code/trnhongxunlc/frozen-detector-dev-20261008), version 1, đã **COMPLETE**, kiểm tra ngày **09/10/2026, giờ Việt Nam**. Đã tải đủ năm fold và xác minh hash, lineage, ID cùng sự nhất quán với baseline. **Hai score mới chưa tốt hơn prototype theo tiêu chí đã khóa**: với cùng tolerance 95%, prototype phát hiện **641/1.020 câu (62,84%)**, kNN mean cosine **632 câu (61,96%)**, density ratio **368 câu (36,08%)**. Density ratio là primary đã khai báo và thất bại cả bốn điều kiện screening; cận trên known FPR vượt 3% ở bốn fold. Giữ replay R10, champion, detector phục vụ và gate hiện tại.

Thử nghiệm dùng đúng năm adapter của [bộ loại intent khỏi fine tune](intent-exclusion-development.md), chỉ chạy inference để trích embedding train rồi so score trên CPU. Không cập nhật trọng số, không thêm nhãn và không mở test. Các kết quả dưới đây vẫn là development trên audit đã dùng trước đó.

## Kết quả tổng hợp

Tổng pseudo audit gồm 1.020 câu; mỗi câu pseudo chỉ xuất hiện một fold. Cột cận known FPR đếm số fold có Wilson upper một phía 95% **dưới** 3%, không gộp các hàng known lặp giữa các fold thành CI chung.

| Score | Calibration | Pseudo phát hiện | Recall pseudo (%) | Số fold có cận known FPR dưới 3% |
|---|---|---:|---:|---:|
| Prototype cosine | Quantile 3% | 745/1.020 | 73,04 | 3/5 |
| kNN mean cosine | Quantile 3% | 713/1.020 | 69,90 | 4/5 |
| kNN density ratio | Quantile 3% | 466/1.020 | 45,69 | 0/5 |
| Prototype cosine | Tolerance 95% | 641/1.020 | 62,84 | 5/5 |
| kNN mean cosine | Tolerance 95% | 632/1.020 | 61,96 | 5/5 |
| kNN density ratio | Tolerance 95% | 368/1.020 | 36,08 | 1/5 |

Ở cùng calibration, kNN mean cosine phát hiện ít hơn prototype **32 câu** với quantile và **9 câu** với tolerance. Density ratio phát hiện ít hơn **279 câu** với quantile và **273 câu** với tolerance. Không chuyển primary sang kNN thô sau khi xem audit.

## Primary theo từng fold

Bảng này so **cùng tolerance 95%** để tách thay đổi score khỏi thay đổi công thức calibration.

| Fold | Recall pseudo prototype → density ratio (%) | Known bị báo nhầm của density ratio | Cận known FPR density ratio (%) | OOD F1 prototype → density ratio (%) | True OOS density ratio |
|---|---:|---:|---:|---:|---:|
| 1 | 65,24 → 47,14 | 18/810 | 3,25 | 81,50 → 58,52 | 16/50 |
| 2 | 67,14 → 33,81 | 25/810 | 4,25 | 82,02 → 46,36 | 15/50 |
| 3 | 54,00 → 25,50 | 21/820 | 3,64 | 73,66 → 41,06 | 19/50 |
| 4 | 69,50 → 46,50 | 19/820 | 3,35 | 82,93 → 63,45 | 32/50 |
| 5 | 58,00 → 27,00 | 16/820 | 2,92 | 77,36 → 40,72 | 14/50 |

Primary không đạt cả bốn điều kiện đã khóa: cận known FPR dưới 3% ở tất cả fold, tổng pseudo vượt 745 câu, OOD F1 từng fold ít nhất bằng baseline quantile và old/new macro F1 từng fold ít nhất bằng baseline quantile. Old macro F1 prototype của primary thấp hơn baseline quantile ở cả năm fold; new macro F1 giữ hoặc tăng. Đây vẫn là F1 của nhãn prototype, không phải nhãn sinh trong serving.

Đối chiếu từng câu với **baseline quantile**, đúng comparator screening, primary bỏ sót **460 câu** baseline phát hiện và phát hiện thêm **83 câu** baseline bỏ sót, giảm ròng **377 câu** (745 → 368). Cặp này đổi cả score lẫn cách calibration; phép so cùng tolerance ở bảng tổng hợp giảm ròng 273 câu. Không diễn giải 377 câu như ảnh hưởng riêng của score.

## Khả năng xếp hạng của score

AUROC pseudo so với known không phụ thuộc threshold và được tính riêng trên audit của từng fold.

| Fold | Prototype (%) | kNN mean cosine (%) | kNN density ratio (%) |
|---|---:|---:|---:|
| 1 | 97,27 | 97,34 | 94,60 |
| 2 | 97,28 | 97,59 | 91,83 |
| 3 | 97,70 | 97,43 | 90,98 |
| 4 | 97,29 | 97,35 | 94,13 |
| 5 | 96,09 | 97,13 | 90,61 |

kNN mean cosine có AUROC cao hơn ở bốn fold nhưng tổng recall tại các ngưỡng đã khóa vẫn thấp hơn. OOD F1 của kNN thô không giảm đồng đều: với quantile, fold 3 tăng và bốn fold còn lại giảm; với tolerance, folds 2, 3, 5 tăng và folds 1, 4 giảm. Density ratio có AUROC và OOD F1 thấp hơn prototype ở cả năm fold, với cả hai cách calibration đối với F1. Kết quả không hỗ trợ chọn density ratio hoặc thay detector phục vụ bằng kNN thô trong bộ này.

## Dữ liệu và embedding

Mỗi fold chỉ dùng các câu retained known từng fitting prototype của chính episode: lần lượt 5.830, 5.826, 5.834, 5.834 và 5.828 câu. Intent giấu và OOS không vào ngân hàng tham chiếu. Những câu này đã được kiểm tra không trùng ID hoặc nội dung chuẩn hóa với calibration/audit. Giữ nguyên số câu theo intent, gồm sự khác biệt giữa old và new, để đối chiếu với baseline prototype trên cùng corpus.

Job gắn đầu ra Kaggle của bộ train đã hoàn tất và kiểm tra hash adapter, tokenizer, cached embedding và prototype trước khi chạy. Chỉ trích lại embedding các câu tham chiếu bằng adapter stage1 tương ứng, với cùng base revision, NF4, float16, prompt stage0, left padding, max length 256 và batch 8. Lấy last prompt token rồi chuẩn hóa L2. Ngân hàng tham chiếu lưu float32.

Embedding evaluation dùng cache của bộ trước, không chạy lại inference. Job không nhận văn bản hoặc nhãn evaluation trong payload mới; chỉ đọc cache không kèm nhãn từ nguồn đã khóa. Job thực chạy trên **2 GPU**, các fold độc lập. Worker không có pha train và khóa gradient của mọi tham số.

Từ embedding train mới, dựng lại prototype bằng đúng mean theo nhãn, chuẩn hóa và làm tròn float16 như trước. Điều kiện tiếp tục là sai lệch tuyệt đối tối đa prototype ≤ 0,0005 và khoảng cách evaluation tái dựng ≤ 0,0003. Các giới hạn này khóa trước khi xem đầu ra; job dừng nếu không đạt. **Đầu ra thực có sai lệch bằng 0 cho cả prototype và khoảng cách ở cả năm fold.** Đây là kiểm tra nhất quán của phép trích embedding, không phải chọn detector theo audit.

## Score khóa trước khi chạy

Khoảng cách cosine giữa hai embedding chuẩn hóa là `1 − clip(dot, −1, 1)`. Mọi score càng lớn càng nghi unknown. Giữ `k = 5` cho cả hai score, không quét k hoặc công thức sau khi xem kết quả.

| Nhánh | Cách tính | Vai trò |
|---|---|---|
| Prototype cosine | Khoảng cách tới prototype gần nhất từ cache cũ | Baseline |
| kNN mean cosine | Trung bình khoảng cách tới 5 câu known train gần nhất | Đối chứng phụ |
| kNN density ratio | kNN mean cosine chia trung bình bán kính train của 5 hàng xóm | Ứng viên chính |

Bán kính của mỗi câu train là trung bình khoảng cách tới 5 câu train khác gần nhất; loại chính hàng đó khỏi phép tính. Khi có tie, ưu tiên thứ tự index tham chiếu. Mẫu query không tham gia fitting bán kính và không thay đổi ngân hàng. Mẫu số density ratio có sàn cố định `1e-6` để xử lý các embedding trùng nhau. Đây là tỷ số mật độ tự định nghĩa, không phải LOF.

Chỉ thay score reject. Nhãn của câu được chấp nhận vẫn là prototype gần nhất hiện có. Vì vậy, thay đổi old/new macro F1 phản ánh ảnh hưởng của reject trên cùng bộ dự đoán prototype, không bao gồm việc đổi bộ phân loại sang nhãn kNN.

## Calibration và screening

Giữ nguyên năm nhóm intent và ID calibration/audit của bộ trước. Mỗi score có quantile 3% hiện có và tolerance một phía 95%. Chỉ retained known calibration được đặt ngưỡng; pseudo, true OOS và các hàng audit không dùng để fit detector hoặc threshold. Primary đã khóa là **kNN density ratio với tolerance 95%**. kNN thô và quantile được báo như đối chứng; không tự chuyển primary sang nhánh có audit đẹp hơn.

Primary vượt screening development khi đồng thời đạt bốn điều kiện:

1. Wilson upper known FPR dưới 3% ở từng fold.
2. Tổng pseudo phát hiện hơn 745/1.020 câu, tức vượt baseline prototype quantile 73,04%.
3. OOD F1 ở từng fold ít nhất bằng baseline prototype quantile tương ứng.
4. Cả old và new macro F1 prototype ở từng fold ít nhất bằng baseline prototype quantile tương ứng.

Đồng thời so các score ở cùng cách calibration, đặc biệt với baseline prototype tolerance 641/1.020 câu. Cận trên từng fold không phải bảo đảm đồng thời cho cả năm fold hoặc traffic thực. Known và true OOS lặp giữa các fold, nên không gộp thành mẫu độc lập để tính CI.

Full gate vẫn cần F1 nhãn sinh trong serving; bộ này chưa đo chỉ số đó. Vượt screening cũng không tự đổi champion, detector phục vụ hoặc replay. Công thức được chọn sau khi xem audit development trước, nên mọi kết quả của bộ mới vẫn là development.

## Kiểm tra và tái lập

17 kiểm thử đạt, gồm 7 kiểm thử mới cho score và 10 kiểm thử exclusion/calibration liên quan. Các kiểm thử mới kiểm tra khoảng cách và density bằng phép tính nhỏ độc lập, self exclusion, tie, query không thay mật độ train, threshold chỉ dùng known calibration, khớp metric baseline, payload thực, worker đóng băng, bảo vệ lock và từ chối lineage/parity/ID sai. Kiểm thử tổng hợp dùng score giả lập bằng score prototype cũ, tái hiện đúng 745/641 câu và từ chối coi đó là cải thiện; đầu ra kiểm thử nằm riêng trong thư mục tạm. Lint các file Python mới đạt.

Thư mục thử nghiệm: `runtime/experiments/frozen-detector-development-v1`. `lock.json` khóa source và payload/plan, SHA256 `a9fbf69e0a64f06fbb5e3ac234d283efa2caefecfd577063cf34ca69c9a57288`; `job_manifest.json` khóa source đã render và metadata gửi Kaggle. `plan.json` khóa hash nguồn adapter/cache, công thức và tiêu chí. Source gửi Kaggle có 233.058 byte. `results.json` đã được ghi sau khi đủ năm fold hoàn tất và xác minh đầu ra, SHA256 `b1033bea8536d39d02da9f8e9fd3ca17afa2cfb723f236dec1cb62b5b2015405`; pipeline từ chối ghi đè kết quả này.

Đã tải 22 artifact đầu ra và log. Năm pha trích embedding có tổng thời gian theo manifest **2.411,50 giây**; các fold chạy song song trên hai GPU. Log toàn job ghi tới **1.675,58 giây**, khoảng **27 phút 56 giây**, gồm khởi tạo và các bước đóng gói kết quả. Không dùng thời gian này để suy ra GPU giờ tính phí hoặc thời điểm bắt đầu sau hàng đợi.

```bash
.venv/bin/python -m pipelines.run_frozen_detector verify
.venv/bin/kaggle kernels status trnhongxunlc/frozen-detector-dev-20261008
.venv/bin/kaggle kernels logs trnhongxunlc/frozen-detector-dev-20261008
.venv/bin/kaggle kernels output trnhongxunlc/frozen-detector-dev-20261008 \
  -p runtime/experiments/frozen-detector-development-v1/download
.venv/bin/python -m pipelines.run_frozen_detector analyze
```

Phân tích đã ghi metric từng fold cho cả ba score và hai cách calibration, đối chiếu lost/gained theo từng pseudo intent, cùng score và thứ tự ID để kiểm tra lại. Bank kNN khoảng 60 MB mỗi fold ở float32 và cần nhiều phép tính hơn prototype; screening chưa đánh giá latency phục vụ. Không sửa ngưỡng, k hoặc công thức theo audit này. Bộ thử hoàn tất với kết quả primary không đạt; cải thiện representation hoặc mục tiêu huấn luyện vẫn cần một đối chứng mới giữ nguyên thiết kế loại intent từ đầu, trước khi kết luận về replay.

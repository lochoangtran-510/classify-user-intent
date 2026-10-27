# Kết quả unknown-aware Stage1 trên năm cold fold

Kiểm tra ngày **21/10/2026, giờ Việt Nam**. [Job Kaggle](https://www.kaggle.com/code/trnhongxunlc/unknown-stage1-dev-20261021), version 1, **COMPLETE**. Đã tải các artifact cần đánh giá, xác minh cả 10 adapter, hash mã chạy, corpus, thứ tự ID/token, prediction và phép tính score theo [protocol khóa trước](unknown-stage1-protocol.md). Kết luận: **ứng viên chính không đạt screening; chưa có căn cứ thay mô hình đang dùng hoặc chạy thêm hai seed xác nhận**.

Đây là thử thành phần unknown theo tập nhãn ứng viên, không tái hiện toàn bộ UnLLM. Hai nhánh cùng cold V0 của từng fold, dữ liệu, ba epoch, seed 42 và effective batch 32. Khác biệt cần đo là thay target bằng `oos` khi loại nhãn đúng khỏi subset ứng viên. Đối chứng mới cũng dùng prompt ứng viên và loss trung bình theo câu; không lấy CE 661/1.020 của job SupCon làm đối chứng chính.

## Bảng 2 × 2 đã khóa trước

Tất cả các hàng dưới dùng **tolerance một phía 95%**, đặt ngưỡng chỉ từ known calibration. Pseudo unknown là câu thuộc intent bị giấu khỏi fine-tune của fold. Tổng 1.020 câu pseudo audit; known và true OOS lặp qua các fold, không coi chúng là mẫu độc lập để gộp CI.

| Mục tiêu train | Score từ chối | Pseudo phát hiện | Recall | Fold có cận known FPR dưới 3% |
|---|---|---:|---:|---:|
| Candidate CE — đối chứng | Prototype cosine | 643/1.020 | 63,04% | 5/5 |
| Candidate CE | Unknown margin | 543/1.020 | 53,24% | 0/5 |
| Candidate unknown | Prototype cosine | 654/1.020 | 64,12% | 4/5 |
| Candidate unknown — ứng viên chính | Unknown margin | 605/1.020 | 59,31% | 1/5 |

Primary giảm **38 câu, tương đương 3,73 điểm phần trăm** so với đối chứng CE/cosine; gồm 155 câu gained và 193 câu lost. Giữ cùng margin, unknown supervision tăng **62 câu (+6,08 điểm phần trăm)**, gồm 128 gained và 66 lost. Giữ cùng cosine, tăng **11 câu (+1,08 điểm phần trăm)** nhưng không đạt cận FPR ở fold 5. Chỉ đổi score trên đối chứng CE từ cosine sang margin làm mất ròng 100 câu. Có tín hiệu lợi ích của supervision unknown với cùng score, nhưng chưa có cấu hình đạt toàn bộ yêu cầu.

## Primary theo fold

Các cặp dưới là **CE/cosine → candidate unknown/margin**. Cận báo nhầm là Wilson upper một phía 95%, không phải tỷ lệ báo nhầm quan sát.

| Fold | Pseudo phát hiện | Known báo nhầm | Cận known FPR (%) | OOD F1 (%) | True OOS phát hiện / 50 |
|---|---:|---:|---:|---:|---:|
| 1 | 145 → 109 | 9/810 → 19/810 | 1,900 → 3,392 | 83,297 → 69,930 | 47 → 41 |
| 2 | 151 → 132 | 7/810 → 21/810 | 1,586 → 3,681 | 84,665 → 77,826 | 45 → 47 |
| 3 | 113 → 126 | 7/820 → 17/820 | 1,567 → 3,063 | 76,739 → 77,803 | 47 → 44 |
| 4 | 118 → 147 | 12/820 → 24/820 | 2,330 → 4,061 | 77,570 → 82,655 | 48 → 46 |
| 5 | 116 → 91 | 9/820 → 15/820 | 1,877 → 2,772 | 77,251 → 67,168 | 47 → 43 |

Primary có empirical FPR dưới 3% ở mọi fold, nhưng **cận trên** vượt 3% ở bốn fold. OOD F1 giảm ở folds 1, 2, 5. Không đổi sang tiêu chí empirical FPR sau khi thấy kết quả.

| Fold | Generated old macro F1 sau reject (%) | Generated new macro F1 sau reject (%) |
|---|---:|---:|
| 1 | 97,127 → 96,175 | 95,712 → 94,653 |
| 2 | 97,608 → 97,284 | 96,417 → 97,596 |
| 3 | 97,035 → 96,685 | 98,471 → 96,013 |
| 4 | 97,510 → 96,660 | 97,310 → 96,249 |
| 5 | 98,652 → 98,257 | 95,079 → 92,619 |

Old F1 sau reject giảm ở cả năm fold; new F1 giảm ở bốn fold. Raw new F1 trước reject cũng giảm ở folds 1, 3, 4, 5, nên suy giảm không chỉ xuất hiện do bước reject. Với cùng margin, pseudo-versus-known AUROC tăng ở bốn fold nhưng true-OOS-versus-known AUROC giảm ở cả năm fold; các nhóm unknown không cải thiện đồng đều.

## Screening và diễn giải

| Điều kiện primary | Kết quả |
|---|---|
| Cả năm cặp không bỏ qua optimizer update | Đạt |
| Cận known FPR dưới 3% từng fold | Không đạt |
| Tổng pseudo phát hiện cao hơn CE/cosine | Không đạt |
| OOD F1 từng fold ít nhất bằng CE/cosine | Không đạt |
| Generated old/new F1 từng fold ít nhất bằng CE/cosine | Không đạt |

Bộ chạy hợp lệ về thực thi, không phải inconclusive do lỗi train. Diagnostic quantile 3% cho CE/cosine 722, CE/margin 585, unknown/cosine 725 và unknown/margin 633 câu; cả bốn đều không đạt cận FPR ở toàn bộ năm fold. Không dùng diagnostic thay primary hoặc chọn lại phương pháp theo audit.

**Không đề nghị chạy thêm 20 lượt cho hai seed với cấu hình này.** Bước hữu ích hơn, nếu tiếp tục hướng này, là chẩn đoán trên cache vì sao margin làm tăng báo nhầm và giảm phát hiện OOS thật. Dữ liệu hiện tại gợi ý cần xem lại score và sự khác nhau giữa subset khi train với full-set khi suy luận, nhưng chưa chứng minh cơ chế gây suy giảm hoặc một sửa đổi cụ thể sẽ có lợi. Mọi cấu hình mới cần được chốt trước và kiểm tra trên dữ liệu xác nhận độc lập; không tối ưu ngưỡng trực tiếp trên audit đã xem nhiều lần.

## Thực thi và lưu kết quả

- Hai GPU Tesla T4, mỗi nhánh world size 1; **10/10 lượt hoàn tất**, 78 updates thực/lượt, tổng **780 updates, 0 skips**.
- Toàn bộ log dài **29.072,33 giây**, khoảng **8 giờ 4 phút 32 giây**, bao gồm cài đặt, train, trích embedding, sinh nhãn, chấm likelihood và đóng gói; không đồng nhất số này với thời gian train thuần hay GPU giờ tính phí.
- Các artifact được sử dụng phân tích đều qua kiểm tra hash; prototype, khoảng cách, margin và ID khớp các phép kiểm tra đã khóa. Một file đang tải được cô lập khi chuyển sang tải song song; không được dùng làm dữ liệu phân tích.
- [Kết quả đầy đủ](../runtime/experiments/unknown-stage1-development-v1/results.json), [biên nhận submission](../runtime/experiments/unknown-stage1-development-v1/submission.json), [log Kaggle](../runtime/experiments/unknown-stage1-development-v1/kaggle-version1.log).
- Development một seed, tái sử dụng audit, không bổ sung nhãn, không mở test, không đủ điều kiện promotion. Kết luận giới hạn ở cấu hình và thành phần đã thử, không phủ định toàn bộ UnLLM.

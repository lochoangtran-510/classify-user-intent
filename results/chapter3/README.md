# Kết quả Thực nghiệm Chương 3 — Phân loại Ý định Mở trên CLINC150 OOS+

Thư mục này lưu trữ đầy đủ các tệp kết quả gốc (`JSON`, `CSV`, biểu đồ 300 DPI) và báo cáo kiểm định thống kê Bootstrap ghép cặp cho toàn bộ **Chương 3** của Khóa luận tốt nghiệp (*Phân loại ý định người dùng trong môi trường mở*) và **Thí nghiệm A** của Bài báo SSRC 2026.

- **Tệp tổng hợp máy đọc được (Bảng 3.1–3.7):** [`summary_tables.json`](summary_tables.json)
- **Kiểm định Bootstrap phân tầng ghép cặp 95% CI (B = 2.000, seed = 42):** [`paired_bootstrap_95ci.json`](paired_bootstrap_95ci.json) — tái lập bằng `.venv/bin/python -m pipelines.analyze_exp_a_bootstrap`
- **Notebooks thực thi tương ứng:** [`notebooks/README.md`](../../notebooks/README.md)

---

## 1. Bảng 3.2 — Đối chiếu 5 mô hình LLM (Giải mã Tự do vs Cây tiền tố)

Đánh giá trên trọn **5.500 mẫu kiểm tra CLINC150 OOS+** (4.500 IND + 1.000 OOS, 151 lớp, `seed = 42`):

| Mô hình nền | Giải mã | Acc (%) | F1-151 (%) | K-Acc (%) | K-F1 (%) | OOS P (%) | OOS R (%) | OOS F1 (%) | Lỗi cú pháp | Tệp kết quả gốc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Qwen2.5-3B | Tự do | 91,93 | 95,55 | 96,98 | 97,25 | 99,00 | 69,20 | 81,46 | 162 (2,95%) | [`metrics_summary.json`](backbones/qwen25_3b_qlora/metrics_summary.json) |
| Qwen2.5-3B | Ràng buộc | 93,04 | 94,65 | 97,09 | 97,16 | 99,07 | 74,80 | 85,24 | **0 (0,00%)** | [`metrics_summary.json`](backbones/qwen25_3b_qlora/metrics_summary.json) |
| Phi-4-mini | Tự do | 93,33 | 95,73 | 97,40 | 97,63 | 98,68 | 75,00 | 85,23 | 76 (1,38%) | [`metrics_free.json`](backbones/phi4_mini_qlora/metrics_free.json) |
| Phi-4-mini | Ràng buộc | 93,71 | 95,28 | 97,51 | 97,62 | 98,58 | 76,60 | 86,21 | **0 (0,00%)** | [`metrics_constrained.json`](backbones/phi4_mini_qlora/metrics_constrained.json) |
| SmolLM3-3B | Tự do | 92,67 | 95,74 | 97,38 | 97,55 | 99,03 | 71,50 | 83,04 | 120 (2,18%) | [`metrics_free.json`](backbones/smollm3_3b_qlora/metrics_free.json) |
| SmolLM3-3B | Ràng buộc | 93,40 | 95,02 | 97,44 | 97,52 | **99,08** | 75,20 | 85,50 | **0 (0,00%)** | [`metrics_constrained.json`](backbones/smollm3_3b_qlora/metrics_constrained.json) |
| Llama-3.2-3B | Tự do | 92,85 | 95,82 | 97,47 | 97,72 | 99,04 | 72,10 | 83,45 | 112 (2,04%) | [`metrics_free.json`](backbones/llama32_3b_qlora/metrics_free.json) |
| Llama-3.2-3B | Ràng buộc | 93,45 | 95,13 | **97,60** | **97,66** | 99,07 | 74,80 | 85,24 | **0 (0,00%)** | [`metrics_constrained.json`](backbones/llama32_3b_qlora/metrics_constrained.json) |
| Qwen3-4B | Tự do | 93,36 | 96,20 | 97,67 | 97,92 | 98,80 | 74,00 | 84,62 | 109 (1,98%) | [`metrics_summary.json`](backbones/qwen3_4b_qlora/metrics_summary.json) |
| **Qwen3-4B (Đề xuất)** | **Ràng buộc** | **94,15** | **95,51** | 97,51 | 97,65 | 98,26 | **79,00** | **87,58** | **0 (0,00%)** | [`metrics_summary.json`](backbones/qwen3_4b_qlora/metrics_summary.json) |

---

## 2. Bảng 3.3 — Phân tách OOS liên tục trên 5 mô hình LLM

Điểm hợp lý OOS liên tục $s_{\text{OOS}}(x) = \frac{1}{T_{\text{oos}}} \sum_t \log P_\theta(y_t^{\text{oos}} \mid x, y_{<t}^{\text{oos}})$, khóa ngưỡng $\tau^*$ hoàn toàn trên 3.100 mẫu Validation rồi đánh giá một lần trên 5.500 mẫu Test:

| Mô hình nền | AUROC (%) ↑ | AUPRC (%) ↑ | FPR@95TPR (%) ↓ | Ngưỡng $\tau^*$ | Val. OOS F1 (%) ↑ | Test OOS F1 @ $\tau^*$ (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-3B | 98,62 | 96,42 | 5,16 | −0,222111 | 86,91 | 80,81 |
| Phi-4-mini | 98,38 | 96,23 | 5,33 | −0,132299 | 85,56 | 81,44 |
| SmolLM3-3B | 98,71 | 96,52 | 4,73 | −0,261682 | 88,21 | 83,71 |
| Llama-3.2-3B | **99,07** | **97,24** | **3,22** | −0,290359 | 89,13 | 82,46 |
| **Qwen3-4B (Đề xuất)** | 99,04 | 97,00 | 3,71 | −0,320347 | **91,37** | **87,28** |

---

## 3. Bảng 3.4 & 3.5 — Đối chứng PEFT, Zero-shot NF4, ModernBERT & Tài nguyên phần cứng

| Phương pháp / Cấu hình | Acc (%) | F1-151 (%) | OOS F1 (%) | AUROC (%) | AUPRC (%) | FPR@95 ↓ | Thông lượng (mẫu/s) ↑ | VRAM đỉnh (GB) ↓ | Độ trễ lô đơn (ms) ↓ | Tệp kết quả |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| ModernBERT Full FT (3 epoch) | 88,02 | 90,96 | 71,09 | 97,49 | 92,17 | 12,07 | 1.110,54 | **0,30** | 25,18 | [`metrics_5500.json`](peft_and_baselines/modernbert_3epoch/metrics_5500.json) |
| ModernBERT Full FT (10 epoch) | 89,49 | 92,25 | 73,89 / 80,12* | 98,43 | 94,96 | 6,09 | **1.249,59** | **0,30** | **22,26** | [`metrics_5500.json`](peft_and_baselines/modernbert_10epoch/metrics_5500.json) |
| Zero-shot NF4 (Qwen3-4B) | 33,35 | 34,24 | 23,83 | 54,93 | 19,72 | 87,18 | 24,36 | 2,86 | 241,31 | [`metrics_constrained_and_oos.json`](peft_and_baselines/qwen3_4b_zeroshot_nf4/metrics_constrained_and_oos.json) |
| LoRA FP16 (Qwen3-4B) | **94,65** | **95,89** | **88,62** | 98,93 | 96,90 | 3,53 | 19,39 | 8,04 | 347,20 | [`metrics_constrained.json`](peft_and_baselines/qwen3_4b_lora_fp16/metrics_constrained.json) |
| QDoRA NF4 (Qwen3-4B) | 94,24 | 95,67 | 87,24 | **99,07** | 97,14 | 2,96 | 5,54 | 3,67 | 2.175,32 | [`metrics_constrained.json`](peft_and_baselines/qwen3_4b_qdora_nf4/metrics_constrained.json) |
| QPiSSA NF4 (Qwen3-4B) | 94,05 | 95,45 | 87,34 | 98,92 | **97,26** | **2,38** | 19,61 | 3,02 | 352,99 | [`metrics_constrained.json`](peft_and_baselines/qwen3_4b_qpissa_nf4/metrics_constrained.json) |
| **QLoRA NF4 (Đề xuất)** | 94,15 | 95,51 | 87,58 | 99,04 | 97,00 | 3,71 | 19,45 | 3,02 | 554,32 | [`metrics_summary.json`](backbones/qwen3_4b_qlora/metrics_summary.json) |

*\*ModernBERT 10 epoch: 73,89% theo argmax 151 lớp và 80,12% sau hiệu chuẩn ngưỡng nhị phân $\tau_{\text{MB}} = 0{,}106731$. Đường cong hội tụ 4.770 bước nằm tại [`training_log.csv`](peft_and_baselines/modernbert_10epoch/training_log.csv).*

---

## 4. Bảng 3.6 — Nghiên cứu loại trừ hàm mất mát (Loss Ablation)

| Chiến lược hàm mất mát | Overall Acc (%) ↑ | Macro-F1 151 (%) ↑ | OOS F1 (%) ↑ | AUROC (%) ↑ | AUPRC (%) ↑ | FPR@95TPR (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full-sequence Loss ([`metrics_constrained.json`](ablations/loss_full_sequence/metrics_constrained.json)) | 93,62 | 95,15 | 86,10 | 98,32 | 95,70 | 8,98 |
| **Completion-only Loss (Đề xuất, run1 lưu cấp mẫu)** | **94,15** | **95,62** | **87,14** | **98,95** | **96,99** | **3,69** |
| **Mức cải thiện ($\Delta$)** | **+0,53 đ%** | **+0,47 đ%** | **+1,04 đ%** | **+0,63 đ%** | **+1,29 đ%** | **−5,29 đ% (−58,9%)** |

---

## 5. Quét độ nhạy ngưỡng $\tau^*$ (Mục 3.4.4.5)

- Bảng 6 mốc độ lệch quanh $\tau^*$: [`ablations/threshold_sensitivity/threshold_ablation_val_to_test.csv`](ablations/threshold_sensitivity/threshold_ablation_val_to_test.csv)
- Bảng quét đầy đủ 1.001 mốc ngưỡng: [`ablations/threshold_sensitivity/threshold_sensitivity_full.csv`](ablations/threshold_sensitivity/threshold_sensitivity_full.csv)
- Biểu đồ gốc: [`validation_threshold_sensitivity.png`](ablations/threshold_sensitivity/validation_threshold_sensitivity.png), [`test_threshold_sensitivity.png`](ablations/threshold_sensitivity/test_threshold_sensitivity.png), [`test_oos_recall_vs_ind_false_rejection.png`](ablations/threshold_sensitivity/test_oos_recall_vs_ind_false_rejection.png)

---

## 6. Bảng 3.7 — Đối chứng cơ chế OOD bàn giao sang Chương 4 (Champion V0, 90 → 150 lớp)

Đánh giá trên cùng adapter Champion V0 đông cứng (hiệu chuẩn trên 1.800 mẫu đã biết + 100 mẫu OOS thực, kiểm tra mở trên 5.500 mẫu gồm 2.700 mẫu đã biết, 1.800 mẫu thuộc 60 ý định tương lai và 1.000 mẫu OOS thực):

| Chỉ số đánh giá | Xác suất OOS tường minh ([`explicit_oos/`](v0_ood_handover/explicit_oos/test_metrics.json)) | Khoảng cách Cosine tâm cụm ([`prototype_cosine/`](v0_ood_handover/prototype_cosine/test_metrics.json)) | Mức cải thiện ($\Delta$) |
| :--- | :---: | :---: | :---: |
| Thẩm định — Ngưỡng khóa ($\tau$) | 0,092255 | 0,114209 | — |
| Thẩm định — OOD F1 / Known FPR (%) | 82,18 / 1,06 | **88,12 / 0,72** | **+5,94 / −0,34 đ%** |
| Kiểm tra mở — OOD AUROC (%) ↑ | 94,43 | **97,05** | **+2,62 đ%** |
| Kiểm tra mở — OOD F1 (%) ↑ | 70,50 | **75,78** | **+5,28 đ%** |
| Kiểm tra mở — FPR@95TPR (%) ↓ | 30,22 | **13,85** | **−16,37 đ% (−54,2%)** |
| Kiểm tra mở — Thu hồi OOS thực (%) ↑ | 85,40 | **88,10** | **+2,70 đ%** |
| Kiểm tra mở — Thu hồi 60 ý định tương lai (%) ↑ | 38,00 | **46,94** | **+8,94 đ%** |
| Kiểm tra mở — Known Macro-F1 (90 lớp) (%) ↑ | **98,10** | 98,09 | −0,01 đ% |
| Kiểm tra mở — Known FPR / Lỗi cú pháp (%) ↓ | 0,93 / **0,00** | 1,07 / **0,00** | An toàn quanh 1% / 0% lỗi |

---

## 7. Kiểm định Bootstrap ghép cặp 95% CI & Tính minh bạch dữ liệu

Chạy `.venv/bin/python -m pipelines.analyze_exp_a_bootstrap` để tái tạo [`paired_bootstrap_95ci.json`](paired_bootstrap_95ci.json) trực tiếp từ 10 tệp `test_predictions_5500*.csv` đã lưu (B = 2.000, `seed = 42`, chuẩn so sánh `Qwen3-4B QLoRA (run1)`):

- **Qwen3-4B QLoRA** vượt có ý nghĩa thống kê (mức 95%) so với `Llama-3.2-3B` (ΔAcc = +0,69 đ%, ΔOOS F1 = +1,89 đ%), `SmolLM3-3B` (ΔAcc = +0,75 đ%, ΔOOS F1 = +1,63 đ%), `Full-sequence ablation` (ΔAcc = +0,53 đ%), `ModernBERT 3-epoch` (ΔAcc = +6,13 đ%) và `ModernBERT 10-epoch` (ΔAcc = +4,65 đ%).
- **LoRA FP16** vượt `QLoRA NF4` (+0,51 đ% Acc, +1,48 đ% OOS F1) nhưng tiêu thụ VRAM gấp 2,66 lần (8,04 GB so với 3,02 GB).
- **QDoRA NF4** và **QPiSSA NF4** không khác biệt có ý nghĩa thống kê so với `QLoRA NF4` ở mức 95%.
- **Minh bạch lưu trữ:** Tệp dự đoán cấp mẫu `test_predictions_5500_constrained.csv` của `Qwen3-4B QLoRA` thuộc lần chạy tham chiếu `run1` (Acc 94,15%, Macro-F1 95,62%, OOS F1 87,14% — trùng khớp với Bảng 3.6); `Qwen2.5-3B` chỉ còn lưu bản tóm tắt đầy đủ từ nhật ký Kaggle nên không nằm trong phép bắt cặp cấp mẫu.

## 8. Biểu đồ thực nghiệm Chương 3 (`figures/`)

- [`fig_3_2_modernbert_10epoch_analysis.png`](figures/fig_3_2_modernbert_10epoch_analysis.png) — Hội tụ 10 epoch và Top-10 lớp hấp thụ OOS của ModernBERT-base
- [`fig_3_3_resource_tradeoff.png`](figures/fig_3_3_resource_tradeoff.png) — Mặt biên Pareto chất lượng OOS vs VRAM đỉnh và độ trễ lô đơn
- [`fig_3_4_threshold_sensitivity.png`](figures/fig_3_4_threshold_sensitivity.png) — Phân tích độ nhạy ngưỡng quyết định OOS quanh $\tau^*$

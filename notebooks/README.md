# Notebooks & Kaggle GPU Scripts (Chương 3 & Chương 4)

Thư mục này tập hợp đầy đủ các **Jupyter Notebook** huấn luyện và đánh giá mô hình cho **Chương 3** (đối chứng tĩnh trên bộ dữ liệu chuẩn **CLINC150 OOS+**: 15.250 train / 3.100 validation / 5.500 test, 151 lớp) cùng bảng ánh xạ trực tiếp sang các notebook/script Kaggle GPU của **ModernBERT 10 epoch** và **Chương 4** (học liên tục 4 giai đoạn 90 → 110 → 130 → 150 ý định).

## 1. Môi trường thực nghiệm chuẩn

- **Phần cứng:** Kaggle `2 × NVIDIA Tesla T4` (16 GB VRAM/GPU), huấn luyện song song dữ liệu (`accelerate` DDP, batch hiệu dụng = 32), giải mã tham lam tiền định (`do_sample=False`), hạt giống cố định `seed = 42`.
- **Thư viện cố định:** `transformers==4.57.1`, `peft==0.18.1`, `accelerate==1.10.1`, `bitsandbytes==0.48.2`.
- **Cấu hình PEFT chung cho nhóm LLM:** hạng thấp `r = 8`, `alpha = 16`, `dropout = 0.05` trên cả 7 nhóm lớp chiếu tuyến tính (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), bộ tối ưu `paged_adamw_8bit`, tốc độ học `1e-4`, lịch giảm Cosine, 3 epoch, hàm mất mát tập trung nhãn (*Completion-only Cross-Entropy Loss*).
- **Bảo mật khóa:** Không có API key hay Hugging Face token nào được ghi cứng trong notebook; các mô hình có cổng kiểm duyệt (như Llama-3.2-3B) đọc token thông qua `kaggle_secrets.UserSecretsClient()` tại thời điểm chạy.

## 2. Danh mục Notebook Chương 3 (`notebooks/chapter3_static_benchmark/`)

| STT | File Notebook | Mô hình / Phương pháp | Phạm vi | Đối chiếu trong Khóa luận & Bài báo |
| :---: | :--- | :--- | :--- | :--- |
| 01 | [`01_qwen3_4b_qlora_nf4_train.ipynb`](chapter3_static_benchmark/01_qwen3_4b_qlora_nf4_train.ipynb) | **Qwen3-4B-Instruct-2507 + QLoRA NF4** *(Đề xuất)* | Huấn luyện 2×T4 DDP (Completion-only Loss) | Bảng 3.2, 3.3, 3.4, 3.5, 3.6 |
| 02 | [`02_llama32_3b_qlora_nf4_train.ipynb`](chapter3_static_benchmark/02_llama32_3b_qlora_nf4_train.ipynb) | **Llama-3.2-3B-Instruct + QLoRA NF4** | Huấn luyện 2×T4 DDP (Completion-only Loss) | Bảng 3.2, 3.3 |
| 03 | [`03_phi4_mini_qlora_nf4_train.ipynb`](chapter3_static_benchmark/03_phi4_mini_qlora_nf4_train.ipynb) | **Phi-4-mini-instruct + QLoRA NF4** | Huấn luyện 2×T4 DDP + tải adapter lên Hub | Bảng 3.2, 3.3 |
| 04 | [`04_phi4_mini_qlora_nf4_eval_5500.ipynb`](chapter3_static_benchmark/04_phi4_mini_qlora_nf4_eval_5500.ipynb) | **Phi-4-mini-instruct + QLoRA NF4 (Eval)** | Đánh giá trọn 5.500 mẫu: Giải mã tự do vs Cây tiền tố (Prefix Trie) + Chấm điểm OOS liên tục + Độ trễ lô đơn *(kèm đầy đủ log chạy thực tế)* | Bảng 3.2, 3.3 (cùng khung đánh giá chuẩn áp dụng cho cả 5 LLM) |
| 05 | [`05_smollm3_3b_qlora_nf4_train.ipynb`](chapter3_static_benchmark/05_smollm3_3b_qlora_nf4_train.ipynb) | **SmolLM3-3B (non-thinking) + QLoRA NF4** | Huấn luyện 2×T4 DDP (Completion-only Loss) | Bảng 3.2, 3.3 |
| 06 | [`06_qwen3_4b_zeroshot_nf4_eval.ipynb`](chapter3_static_benchmark/06_qwen3_4b_zeroshot_nf4_eval.ipynb) | **Qwen3-4B-Instruct-2507 Zero-shot NF4** | Đánh giá không tinh chỉnh: Giải mã ràng buộc 5.500 + Chấm điểm OOS liên tục + Độ trễ lô đơn *(kèm đầy đủ log chạy thực tế)* | Bảng 3.4, 3.5 |
| 07 | [`07_qwen3_4b_lora_fp16_train.ipynb`](chapter3_static_benchmark/07_qwen3_4b_lora_fp16_train.ipynb) | **Qwen3-4B-Instruct-2507 + Standard LoRA FP16** | Huấn luyện đối chứng nền FP16 (Completion-only Loss) | Bảng 3.4, 3.5 |
| 08 | [`08_qwen3_4b_qdora_nf4_train.ipynb`](chapter3_static_benchmark/08_qwen3_4b_qdora_nf4_train.ipynb) | **Qwen3-4B-Instruct-2507 + QDoRA NF4** | Huấn luyện đối chứng DoRA 4-bit NF4 | Bảng 3.4, 3.5 |
| 09 | [`09_qwen3_4b_qpissa_nf4_train_and_eval.ipynb`](chapter3_static_benchmark/09_qwen3_4b_qpissa_nf4_train_and_eval.ipynb) | **Qwen3-4B-Instruct-2507 + QPiSSA NF4** | Huấn luyện SVD PiSSA + Đánh giá ràng buộc 5.500 + Chấm điểm OOS liên tục *(kèm đầy đủ log chạy thực tế)* | Bảng 3.4, 3.5 |

## 3. Notebook ModernBERT 10 Epoch & Script Kaggle Chương 4 (`kaggle/`)

Các notebook kiểm chứng mở rộng **ModernBERT 10 epoch** và toàn bộ pipeline huấn luyện/đánh giá tự động hóa của **Chương 4** (chạy qua Kaggle API CLI) được quản lý có kiểm soát phiên bản tại thư mục [`kaggle/`](../kaggle/):

| Thành phần | Đường dẫn | Vai trò |
| :--- | :--- | :--- |
| **ModernBERT 10-epoch (Train)** | [`kaggle/modernbert_10epoch/modernbert_10epoch.ipynb`](../kaggle/modernbert_10epoch/modernbert_10epoch.ipynb) | Tinh chỉnh toàn phần 10 epoch (4.770 bước, tối ưu bước 3.600) — Bảng 3.4, 3.5 & Hình 3.2 |
| **ModernBERT 10-epoch (Eval)** | [`kaggle/modernbert_10epoch_eval/modernbert_eval.ipynb`](../kaggle/modernbert_10epoch_eval/modernbert_eval.ipynb) | Đánh giá trọn 5.500 mẫu test + hiệu chuẩn ngưỡng nhị phân + độ trễ lô đơn |
| **Champion V0 (90 lớp gốc)** | [`kaggle/qwen3_4b_v0/qwen3_v0.py`](../kaggle/qwen3_4b_v0/qwen3_v0.py) | Huấn luyện độc lập Champion V0 trên 90 ý định Giai đoạn 0 (chống rò rỉ 60 lớp tương lai) |
| **V0 OOD Calibration & Handover** | [`kaggle/qwen3_4b_v0_eval/qwen3_v0_eval.py`](../kaggle/qwen3_4b_v0_eval/qwen3_v0_eval.py) | Đối chứng Xác suất OOS tường minh vs Khoảng cách Cosine tâm cụm — Bảng 3.7 |
| **Continual QLoRA (R0 / R10)** | [`kaggle/qwen3_4b_continual/qwen3_continual.py`](../kaggle/qwen3_4b_continual/qwen3_continual.py) | Khởi tạo ấm từ adapter Champion + Replay R10 + chọn checkpoint theo `H_old_new` |
| **Multi-Seed Continual (Seeds 43, 44)** | [`kaggle/qwen3_4b_multiseed_continual/qwen3_multiseed_continual.py`](../kaggle/qwen3_4b_multiseed_continual/qwen3_multiseed_continual.py) | Chạy trọn luồng 6.000 request nhiều hạt giống độc lập — Bảng VI Bài báo & Chương 4 |
| **Chẩn đoán nút thắt G4 (Stage 1)** | [`kaggle/contrastive_stage1/run.py`](../kaggle/contrastive_stage1/run.py), [`kaggle/frozen_detector/run.py`](../kaggle/frozen_detector/run.py), [`kaggle/intent_exclusion/run.py`](../kaggle/intent_exclusion/run.py), [`kaggle/unknown_stage1/run.py`](../kaggle/unknown_stage1/run.py) | Các thí nghiệm chẩn đoán và thử nghiệm cải thiện biên OOD (5-fold Stage 1) |

## 4. Kết quả đối chiếu

Toàn bộ tệp chỉ số JSON, dự đoán cấp mẫu 5.500 dòng, điểm OOS liên tục 3.100/5.500 dòng, kiểm định Bootstrap ghép cặp 95% CI và biểu đồ kết quả của Chương 3 được lưu đầy đủ tại [`results/chapter3/`](../results/chapter3/README.md).

# Kết quả Thực nghiệm (Experimental Results Archive)

Thư mục `results/` lưu trữ có cấu trúc toàn bộ tệp kết quả gốc dạng máy đọc được (`JSON`, `CSV`) và biểu đồ chất lượng cao phục vụ kiểm chứng độc lập cho **Khóa luận tốt nghiệp** (Chương 3 & Chương 4) và **Bài báo hội nghị FIT.IUH SSRC 2026**.

## Cấu trúc thư mục

| Thư mục | Nội dung chính | Tài liệu chi tiết |
| :--- | :--- | :--- |
| [`results/chapter3/`](chapter3/README.md) | Toàn bộ kết quả đối chứng tĩnh **Chương 3 (Bảng 3.1–3.7 & Hình 3.2–3.4)** trên CLINC150 OOS+: 5 LLM nền (Tự do vs Cây tiền tố), 4 kỹ thuật PEFT (LoRA FP16, QLoRA NF4, QDoRA NF4, QPiSSA NF4), Zero-shot NF4, ModernBERT (3 & 10 epoch), loại trừ hàm mất mát, quét độ nhạy ngưỡng `τ*`, đối chứng OOD tâm cụm trên Champion V0, dự đoán cấp mẫu 5.500 dòng và kiểm định Bootstrap ghép cặp 95% CI. | [`results/chapter3/README.md`](chapter3/README.md) |
| [`results/chapter4_continual/`](chapter4_continual/) | Tệp tổng hợp máy đọc được của **Chương 4 & Bài báo**: tổng kết đa hạt giống 6.000 request (`Qwen3-4B` seeds 42–44 & `all-MiniLM-L6-v2` seeds 42–46), 6 ví dụ truy vấn thực tế (Bảng V Bài báo), thống kê độ trễ 6.000 request trên Modal GPU T4 (warm/cold) và bằng chứng nghiệm thu triển khai trực tuyến GCP `e2-medium`. | Xem danh sách tệp bên dưới |

### Chi tiết các tệp trong `results/chapter4_continual/`

- [`multiseed_summary.json`](chapter4_continual/multiseed_summary.json): Tổng hợp đa hạt giống (Qwen3-4B QLoRA seeds 42–44 và đối chứng bộ mã hóa câu `all-MiniLM-L6-v2` seeds 42–46 theo cả hai chính sách ngưỡng `(b)` cố định và `(a) → (b)`).
- [`query_walkthrough_examples.json`](chapter4_continual/query_walkthrough_examples.json): 6 truy vấn thực tế trích xuất trực tiếp từ nhật ký 6.000 request của hạt giống 42 (Bảng V Bài báo).
- [`modal_6000_latency_performance.json`](chapter4_continual/modal_6000_latency_performance.json): Phân rã độ trễ phía gọi (`latency_ms`) và phía GPU (`server_latency_ms`) cho 6.000 request (5.972 warm / 28 cold start) trên Modal NVIDIA T4.
- [`gcp_e2_medium_verification.json`](chapter4_continual/gcp_e2_medium_verification.json): Bằng chứng nghiệm thu trực tuyến trên GCP `e2-medium` (TLS Let's Encrypt, diễn tập Hot Backup/Restore WAL có chữ ký SHA-256, phục hồi restart 3 container trong 30,73 s, hoàn tác 1-click 0,31 s, tiêu thụ RAM nhàn rỗi 695 MiB).

## Tái lập kiểm định thống kê Bootstrap ghép cặp 95% CI (Chương 3)

Phản biện có thể tự kiểm chứng trực tiếp các khoảng tin cậy 95% (2.000 lần lấy mẫu phân tầng theo lớp, `seed = 42`) ngay từ các tệp dự đoán 5.500 mẫu đã lưu trong repo chỉ bằng một lệnh CPU (~5 giây):

```bash
.venv/bin/python -m pipelines.analyze_exp_a_bootstrap
```

Lệnh đọc trực tiếp 10 tệp `test_predictions_5500*.csv` trong [`results/chapter3/`](chapter3/), kiểm tra khớp 100% thứ tự `(text, gold)` trên toàn bộ 5.500 mẫu và xuất lại tệp [`results/chapter3/paired_bootstrap_95ci.json`](chapter3/paired_bootstrap_95ci.json).

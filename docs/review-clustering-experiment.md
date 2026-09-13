# Thí nghiệm chọn câu review theo cụm — Stage 1

## Kết quả ngày 13/09/2026

**Cluster ở ngân sách 20% là cấu hình nên thử tiếp:** tìm được trung bình 19,67/20
intent mới, dùng 350 nhãn đã trả ở mốc 2.000 câu. Đây là giảm 50% số nhãn so với
OOD 40% ở cùng mốc, đổi lại retrain muộn hơn và ít intent đủ mẫu hơn.
Chưa có bằng chứng rằng clustering làm retrain sớm hơn hoặc cải thiện chất lượng V1.

Các giá trị trung bình lấy trên ba seed; khoảng trong ngoặc là min–max.

| Cách chọn | Ngân sách | Nhãn đã trả | Intent tìm thấy /20 | Intent đủ ≥5 mẫu | Request tại retrain đầu, TB | Nhãn tại retrain đầu, TB |
|---|---:|---:|---:|---:|---:|---:|
| OOD | 10% | 175 | 13,67 (13–14) | 6,33 | 1.787,67 | 175 |
| Cluster | 10% | 175 | 17,33 (17–18) | 5,33 | 1.790,33 | 175 |
| OOD | 20% | 350 | 17,67 (17–19) | 12,33 | 1.796,33 | 350 |
| Cluster | 20% | 350 | 19,67 (19–20) | 12,33 | 1.798,67 | 350 |
| OOD | 40% | 700 | 20 (20–20) | 19 | 1.133,33 | 433,33 |
| Cluster | 40% | 700 | 20 (20–20) | 16,67 | 1.132,67 | 433,33 |

Mỗi cấu hình đều kích hoạt retrain và tạo snapshot ở cả ba seed. Ở ngân sách 20%,
cluster tạo snapshot đầu chứa 12/13/12 intent mới; OOD chứa 12/12/13.
Ở 40%, snapshot đầu của cluster chỉ có trung bình 5,33 intent, OOD 6,33:
không được nhầm với số intent đủ mẫu tại cuối phiên trong bảng.

Trong từng seed, so với OOD 40%, cluster 20% giảm nhãn tại retrain đầu từ
500/400/400 xuống 350/350/350, tương ứng 30%/12,5%/12,5%; **không phải 50% tại
mốc retrain**. Mức giảm 50% chỉ đúng ở mốc cố định 2.000 câu.

Các phát hiện chính:

- Cùng ngân sách 20%, cluster mở rộng độ bao phủ nhưng thu được ít câu intent mới
  hơn OOD (115,33 so với 133,67). Lợi ích nằm ở đa dạng intent, không ở tổng nhãn mới.
- Ngân sách 10% tìm thấy nhiều intent với cluster nhưng dữ liệu mỗi intent còn mỏng.
- Ngân sách 40% không tăng độ bao phủ bằng cluster và giảm số intent đủ mẫu;
  chưa có lý do thay OOD 40% bằng cluster 40%.
- Cluster không tự giảm số review trong cùng ngân sách. Nó cho phép thử ngân sách
  thấp hơn với độ bao phủ tốt hơn cách OOD cùng ngân sách.

Đã kiểm tra: audit giữa hai nhánh trùng nhau; không chọn câu chưa đến, không trả nhãn
oracle sớm, không review ngoài tập đã chọn hoặc lặp review. 90 bài kiểm thử đạt,
Ruff đạt, dependency không xung đột. Embedding CPU mất khoảng 22,6 giây gồm tải model;
mỗi replay mất khoảng 9–12 giây trung bình theo cấu hình, gồm cả ghi dữ liệu và snapshot.
Không đo latency inference trực tuyến trong thí nghiệm này.

MLflow run: `278d2ecebd3a47cab8630d376b21ed6f` trong experiment
`clinc150-continual-qwen3`. Số liệu đầy đủ 18 lượt và hash đầu vào được lưu trong
[`review-clustering-stage1-results.json`](review-clustering-stage1-results.json).
Artifact chi tiết nằm tại `runtime/experiments/review-comparison-stage1-v1/`.

Đây là kết quả phát triển trên một thứ tự stream và ba seed chọn mẫu, chưa đủ để
khẳng định tổng quát hay đóng băng policy. Bước kế tiếp phù hợp là xác nhận cấu hình
cluster 20% trên luồng trực tuyến rồi đánh giá candidate, trước khi chốt Stage 2/3.

## Phạm vi

Đây là thí nghiệm phát lại prediction V0 đã tính trên Kaggle, không phải một phiên GPU
trực tuyến mới. So sánh OOD hiện tại với chọn đại diện theo cụm ở ngân sách
10%, 20%, 40% trên cùng 2.000 câu Stage 1; mỗi cấu hình dùng seed 42, 43, 44.
Không train V1, không đổi champion, không áp dụng selector mới vào API đang phục vụ.

Mỗi cửa sổ có 250 câu, ngân sách tương ứng 25/50/100 câu. Nhánh audit ngẫu nhiên
chiếm 25% ngân sách (làm tròn thành 6/12/25 câu). Hai phương pháp dùng chính xác
cùng mẫu audit và xác suất chọn ở từng cửa sổ, seed và ngân sách.

## Cách chọn theo cụm

1. Tính embedding bằng `sentence-transformers/all-MiniLM-L6-v2`, FastEmbed trên CPU.
   Encoder có sẵn, không được huấn luyện bằng stream hay nhãn oracle.
2. Loại những câu đã thuộc audit. Lấy tối đa ba lần ngân sách discovery từ những
   câu có OOD score cao nhất trong cửa sổ hiện tại.
3. Chuẩn hóa embedding và chạy KMeans với số cụm bằng ngân sách discovery chia ba,
   làm tròn lên, giới hạn theo số vector phân biệt; `n_init=10`.
4. Lần lượt chọn câu gần tâm mỗi cụm, sau đó các câu có OOD cao trong cụm,
   luân phiên giữa các cụm đến đủ ngân sách.

Số cụm không lấy từ số intent thật. Chỉ các câu đã đến mới được đưa vào KMeans.
Cache embedding toàn bộ 2.000 câu là kết quả của encoder độc lập từng câu,
không phải fit cụm trên dữ liệu tương lai.

**Mỗi câu được chọn vẫn cần một nhãn review riêng.** Không gán nhãn cả cụm từ
một câu đại diện; không dùng LLM gán nhãn. Oracle CLINC mô phỏng người review
và chỉ trả nhãn sau độ trễ quy định. Vì thế chi phí báo cáo là số nhãn mô phỏng,
chưa phải thời gian người thật bỏ ra.

## Cách đọc kết quả

- Cố định mốc kết thúc ở 2.000 request để so sánh độ bao phủ công bằng.
- Ghi lần đầu policy yêu cầu retrain và tạo snapshot chỉ từ nhãn đã được trả lúc đó.
- Sau mốc đó vẫn dùng V0 cố định để đo hết 2.000 câu. Đây là phần giả định phục vụ
  so sánh selector, không mô phỏng hiệu quả V1 sau retrain.
- Không ép trả các nhãn còn trễ ở cuối phiên. Tách số câu được chọn, đã trả nhãn
  và còn chờ; so sánh chi phí tại lần retrain đầu và tại mốc cuối riêng biệt.
- Intent “đã tìm thấy” có ít nhất một nhãn mới; intent “đủ mẫu” có ít nhất năm nhãn.
  Số intent này không đồng nghĩa với số intent trong snapshot đầu tiên.
- Giữ nguyên các ngưỡng retrain khác. Audit thấp ảnh hưởng khả năng kiểm tra traffic;
  policy vẫn có thể kích hoạt theo nhánh chờ đủ lâu. Đây là so sánh cấu hình đầy đủ,
  không phải chỉ riêng tác động của clustering khi thay đổi ngân sách.

## Chạy lại

### Xác nhận bằng GPU trực tuyến

Dashboard có lựa chọn **Cluster — ngân sách 20%** khi tạo phiên mới. CLI tương đương:

```bash
python -m pipelines.run_stream_demo --mode live --rate 2 --limit 2000 \
  --review-strategy cluster20
```

API tính embedding mới trên CPU khi đủ mỗi cửa sổ 250 request, chỉ dùng văn bản
đã đến; không đọc `embeddings.npy`. Cache trọng số encoder cần có sẵn và được kiểm tra
hash trước request GPU đầu tiên. Docker cài các phiên bản trong `requirements/review.txt`
để khớp thí nghiệm offline. Lựa chọn này áp dụng riêng cho phiên mới: ngân sách 50,
38 discovery + 12 random audit, seed 42, các ngưỡng policy khác giữ nguyên.
Mặc định phiên mới vẫn là OOD 40%. Không dùng tùy chọn tiếp tục sau retrain trên GPU.

Sau khi hoàn tất, kiểm tra thư mục session bằng:

```bash
python -m pipelines.verify_stream_session runtime/modal/live/sessions/SESSION_ID
```

### So sánh offline

Cần bộ dữ liệu CLINC đã chuẩn bị và bundle prediction V0 trong runtime. Chúng không
được tải hoặc tính lại tự động. Chạy từ thư mục gốc dự án:

```bash
pip install -e '.[review]'
python -m pipelines.prepare_review_embeddings
python -m pipelines.compare_review_strategies \
  --output runtime/experiments/review-comparison-stage1-v1
python -m pipelines.report_review_comparison \
  runtime/experiments/review-comparison-stage1-v1 --log-mlflow
```

Nếu đã có embedding, bỏ qua lệnh chuẩn bị. Mỗi thí nghiệm cần một thư mục output
trống; báo cáo và ghi MLflow có thể chạy lại trên kết quả cũ mà không replay lại.
Extra MLflow của dự án cần được cài để dùng tùy chọn `--log-mlflow`.

Manifest embedding lưu hash dữ liệu công khai, model cache, thư viện và kết quả.
Mỗi lần chạy lưu selection, review trễ, evidence, decision và snapshot nếu có.
`comparison.json`, `aggregate.json`, `report.md` tổng hợp kết quả; runtime, model cache
và dữ liệu không đưa vào Git. Không dùng Stage 2/3 để chọn cấu hình ở đây.

Nguồn encoder/runtime: [FastEmbed](https://github.com/qdrant/fastembed),
[danh sách model](https://qdrant.github.io/fastembed/examples/Supported_Models/).

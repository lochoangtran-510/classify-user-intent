# Protocol Kaggle: học unknown theo tập nhãn ứng viên

Thiết kế ngày **21/10/2026, giờ Việt Nam**. Một job riêng tư, **10 lượt train V1**: hai nhánh trên năm cold fold, một seed 42. Đây là thử thành phần subset-conditioned unknown của UnLLM, không tái hiện toàn phương pháp. Không SupCon, không sửa head theo recall, không verifier.

## Nguồn và ngân sách

Dùng cold V0 tương ứng của `intent-exclusion-development-v4`, kernel `trnhongxunlc/intent-exclusion-dev-20261007`. Dùng cùng corpus stage1/replay R10, reference bank và evaluation IDs như bộ CE/SupCon. Intent bị giấu không xuất hiện trong V0/V1, prompt ứng viên hoặc fitting prototype của fold tương ứng. Worker chỉ nhận ID và text evaluation, không nhận nhãn evaluation.

Hai nhánh `candidate_ce` và `candidate_unknown` cùng Qwen3-4B-Instruct-2507 revision cố định, QLoRA r8/alpha16/dropout0,05, learning rate 0,0001, ba epoch, microbatch 2, accumulation 16, effective batch 32. Mỗi câu xuất hiện đúng một lần mỗi epoch, tổng ba lượt; mỗi nhánh dự kiến 78 update. Không train lại V0, không chọn checkpoint bằng validation. Cặp có skipped update được báo inconclusive.

## Mục tiêu huấn luyện

Trong từng lớp, sắp thứ tự câu bằng hash seed/ID rồi dùng phase `(rank + epoch) mod 4`:

- Phase 0–1: toàn bộ retained known labels, target nhãn thật ở cả hai nhánh.
- Phase 2: một nửa retained known labels có chứa nhãn thật, target nhãn thật ở cả hai nhánh.
- Phase 3: control vẫn có nhãn thật. Treatment thay đúng nhãn đó bằng một distractor chưa có trong subset, cùng số nhãn, rồi target `oos`.
- 25 câu OOS lịch sử mỗi epoch vẫn target `oos` trong cả hai nhánh; không bổ sung OOS hoặc nhãn mới.

Tỷ lệ gần 50% full / 25% subset-present / 25% subset-excluded ở treatment; số thực được khóa theo từng lớp và epoch. Mọi câu known đều có ít nhất một lượt full-set với target đúng trong ba epoch. Thứ tự câu giống nhau giữa hai nhánh; thứ tự nhãn ứng viên được xáo trộn xác định theo seed/ID/epoch.

Prompt và padding target `-100`. Loss là **trung bình theo câu của mean CE trên token trả lời và EOS**, để mỗi câu có cùng trọng số dù target `oos` ngắn hơn nhãn intent. Hai nhánh có cùng số câu, update và cách tính loss; số token không bằng nhau và được ghi riêng. Đây là thay đổi so với token-mean CE lịch sử, nên không dùng CE 661/1.020 như comparator chính.

Giới hạn prompt ứng viên/completion là 1.024 token; không cắt câu. Preflight CPU kiểm tra toàn bộ token train trước khi gửi; worker đối chiếu hash token bằng tokenizer Hugging Face trước khi load model. Embedding detector giữ prompt stage0 lịch sử và giới hạn 256 token.

## Suy luận và score

Inference dùng **toàn bộ retained known labels** theo thứ tự đã khóa. Nhãn known được sinh greedy bằng constrained decoding thực, tối đa 32 token; không dùng nhãn thật để sinh hoặc chấm điểm. Lấy thêm log likelihood bằng raw vocabulary logits cho hai completion: nhãn known vừa sinh và `oos`, đều gồm EOS, rồi tính:

`unknown_margin = mean_logP(oos | full candidate prompt) − mean_logP(generated known | same prompt)`.

Score lớn hơn nghĩa là nghi unknown hơn. Đây không phải xác suất OOD đã hiệu chỉnh và nhãn greedy không nhất thiết là chuỗi có xác suất toàn cục lớn nhất. Completion scoring dùng chính output của model và sentinel cố định, không dùng target evaluation. Việc này cho phép dùng supervision unknown dù đường sinh known vẫn bị ràng buộc.

Đồng thời trích reference/evaluation embeddings, dựng prototype cosine theo cùng công thức lịch sử. Lưu bank, prediction, known/unknown log probability và margin để đối chiếu.

## So sánh khóa trước

Báo đầy đủ bảng **2 mục tiêu train × 2 score**:

1. **Primary bundle:** `candidate_unknown + unknown_margin` so với `candidate_ce + prototype_cosine`.
2. **Cùng margin:** treatment so control, để đo tác dụng của mục tiêu unknown với cùng cách suy luận.
3. **Cùng cosine:** treatment so control, để xem ảnh hưởng lên biểu diễn.
4. **Chỉ đổi score trên control:** unknown_margin so cosine.

Primary vượt gate chưa đủ để quy lợi ích riêng cho supervision unknown nếu đối chiếu cùng score không hỗ trợ nhận định đó. Không chuyển primary sang nhánh khác sau audit. Khác với CE lịch sử: cả hai nhánh ở đây đổi prompt, microbatch và reduction; control mới là đối chứng để diễn giải.

Threshold primary là tolerance một phía 95%, budget 3%, chỉ đặt bằng retained known calibration. Quantile 3% là diagnostic. Audit hidden intent/true OOS không dùng đặt ngưỡng hoặc chọn cấu hình.

Screening primary yêu cầu: không skipped update ở cả hai nhánh của cả năm fold; Wilson upper known FPR dưới 3% từng fold; tổng pseudo phát hiện cao hơn matched CE cosine; OOD F1 từng fold và generated old/new F1 sau reject từng fold ít nhất bằng matched CE cosine. So giá trị đầy đủ. Báo raw F1, true OOS recall, AUROC, gained/lost theo ID, token/step/timing. Không hạ gate sau khi có kết quả.

## Giới hạn và vận hành

Audit cũ đã dùng nhiều lần; đây là development một seed. Known và OOS lặp qua fold nên không gộp như mẫu độc lập. Pseudo unknown do bỏ nhãn retained known khác với intent chưa từng fine-tune; khả năng chuyển từ subset train sang full-set inference cần được đo. Không thay mô hình phục vụ, replay hoặc promotion gate. Hai seed bổ sung và xác nhận độc lập không thuộc job này.

Nguồn code/config/payload/token preflight được khóa hash trước submission; không ghi đè lock hoặc results. Worker dùng tối đa hai GPU độc lập nếu Kaggle cấp; đủ năm fold và hai nhánh mới ghi `complete.json`. Nhãn audit và calibration chạy local sau khi tải artifact đã xác minh.

```bash
.venv/bin/python -m pipelines.run_unknown_stage1 prepare
.venv/bin/python -m pipelines.run_unknown_stage1 verify
.venv/bin/kaggle kernels push -p runtime/experiments/unknown-stage1-development-v1/job
.venv/bin/kaggle kernels status trnhongxunlc/unknown-stage1-dev-20261021
.venv/bin/kaggle kernels output trnhongxunlc/unknown-stage1-dev-20261021 -p runtime/experiments/unknown-stage1-development-v1/download
.venv/bin/python -m pipelines.run_unknown_stage1 analyze
```

Nguồn ý tưởng: [UnLLM](https://github.com/cx9941/UnLLM), đặc biệt [partition nhãn và target unknown](https://github.com/cx9941/UnLLM/blob/main/utils/utils.py). Không sao chép test vào eval_dataset hoặc retrieval train+eval của mã tác giả.

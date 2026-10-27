# Nghiên cứu cải tiến open intent từ các bài 2024 đến 2026

Ngày đối chiếu: **09/10/2026**. Phạm vi: nhận diện intent chưa biết, biểu diễn của LLM và bảo toàn khả năng phân loại khi cập nhật adapter.

**Ưu tiên thử biên quyết định riêng trên Qwen đóng băng; hướng huấn luyện tiếp theo là học unknown theo tập nhãn ứng viên của UnLLM.** Thêm SupCon đơn thuần là một đối chứng có ích, nhưng kết quả hiện tại chưa ủng hộ tiếp tục tăng trọng số loss hoặc số epoch. Các biến thể áp dụng dưới đây là đề xuất cho dự án, chưa phải kết quả thực nghiệm hoặc tái hiện đầy đủ bài báo.

## Bằng chứng hiện tại của dự án

[Thực nghiệm stage1](contrastive-stage1-development.md) so cùng cold V0, dữ liệu, sampler và masking: masked CE với masked CE + 0,1 SupCon. Primary tolerance phát hiện **661 → 666/1.020** pseudo unknown, nhưng nhánh SupCon không đạt cận known FPR ở fold 5, OOD F1 giảm ở hai fold và raw generated new F1 giảm ở bốn fold. Không có optimizer update bị bỏ qua. Những số này chưa xác định nguyên nhân là thiếu train, quên kiến thức hay xung đột giữa các mục tiêu.

Detector hiện tại dùng khoảng cách cosine tới prototype trung bình của câu train. Embedding lấy token prompt cuối, layer cuối. Nhãn được sinh riêng bằng constrained generation trên known intents. Dự án đã có quantile 3%, tolerance, giấu prototype và cold episode loại intent khỏi fine tune từ đầu; [mean-5 kNN và density ratio](frozen-detector-development.md) cũng đã thử. Các thành phần đó không được tính là hướng mới.

Các nhánh CE và SupCon đã lưu reference embeddings, evaluation embeddings và generated predictions theo ID. Vì vậy có thể thử score hoặc boundary mới trên CPU mà không chạy lại Qwen. Intent mới chỉ có **5–13 câu/lớp**, trong khi embedding có **2.560 chiều**; đây là giới hạn quan trọng khi fit hình học từng lớp.

## Các bài sát bài toán

| Công trình và tình trạng | Phần khác đáng chú ý | Khả năng áp dụng và giới hạn |
|---|---|---|
| [UnLLM — Beyond the Known](https://openreview.net/forum?id=BqLGlQF46f), **ICLR 2026**; [mã tác giả](https://github.com/cx9941/UnLLM) | Nếu nhãn đúng nằm ngoài tập ứng viên trong prompt, target là unknown. Toàn phương pháp còn dùng contrastive, trực giao với virtual OOD, hiệu chỉnh head và tự xác minh. | Hướng train đáng ưu tiên. Mặc định dùng Llama3.1-8B với QLoRA; cần chuyển prompt, token unknown và cách suy luận cho Qwen 4B. |
| [EliDecide — Ellipsoid-Based Decision Boundaries](https://ojs.aaai.org/index.php/AAAI/article/view/40837), **AAAI 2026**, xuất bản 14/03/2026; [toàn văn](https://arxiv.org/html/2511.16685v1), preprint 13/11/2025 | Học biên ellipsoid: mở biên để chứa known và co biên trước pseudo-open embeddings trộn từ các lớp known khác nhau. | Bài vẫn dùng SupCon cho BERT. Phần mới phù hợp để thử là boundary; chuyển sang Qwen cache và giảm chiều là biến thể của dự án. |
| [MOGB — Multi-Granularity Open Intent Classification](https://ojs.aaai.org/index.php/AAAI/article/view/34630), **AAAI 2025**, xuất bản 11/04/2025 | Một intent có nhiều vùng với tâm và bán kính khác nhau; xen kẽ clustering và học biểu diễn. | Gợi ý xử lý intent có nhiều kiểu diễn đạt. Bài dùng BERT, BANKING77/StackOverflow/SNIPS; clustering Qwen cache không tái hiện toàn thuật toán. |
| [Navigating the Unknown](https://aclanthology.org/2025.findings-emnlp.791/), **Findings EMNLP 2025** | Classifier dự đoán known trước, rồi LLM xác minh nhãn hoặc từ chối bằng các câu ví dụ. Không fine tune LLM. | Có thể thử verifier Qwen cục bộ. Bài dùng GPT-4o, Gemini 1.5 Flash và Llama 3.1-70B; chưa có bằng chứng tương đương trên Qwen 4B, và thêm lượt suy luận. |
| [DCPL — Diversity-grounded Channel Prototypical Learning](https://arxiv.org/html/2409.11114v1), **preprint 17/09/2024** | Prototype tạo từ tên intent và soft prompt có thể học; matching loss đi kèm loss phân biệt các prototype. | Khác prototype trung bình hiện tại. Bài dùng LLaMA-7B và near-OOD ít mẫu trong hai domain CLINC; chưa đánh giá continual Qwen. |
| [Intent Detection in the Age of LLMs](https://aclanthology.org/2024.emnlp-industry.114/), **EMNLP Industry 2024** | Sau khi sinh nhãn known, chỉ so embedding với câu train của **nhãn đã dự đoán**; score là trung bình cosine trong lớp đó. | Ablation CPU rẻ trên prediction và bank đã lưu. Khác score tìm prototype gần nhất trên toàn bộ known hiện tại; có thể tăng từ chối cả những câu known bị phân loại sai. |
| [A Multi-cluster Boundary Learning Method via MiniLM](https://arxiv.org/html/2607.07974v1), **preprint 08/07/2026** | Frozen MiniLM, hai cụm mỗi intent, khoảng cách Mahalanobis đường chéo và bán kính cục bộ. | Thống kê cụm dùng known train, nhưng mục 4.5 dùng mẫu OOS validation để chọn độ rộng biên và đề cập overlap với OOS test. Không chuyển nguyên quy trình đó sang dự án. |
| [I-LoRA — Analyzing and Reducing Catastrophic Forgetting](https://ieeexplore.ieee.org/document/10889361/), **ICASSP 2025**; [preprint 29/02/2024](https://arxiv.org/abs/2402.18865) | Hai adapter học nhanh/chậm, EMA và loss bảo toàn embedding replay. | Hướng bảo vệ khả năng phân loại khi đổi mục tiêu. Thêm teacher forward; không phải chỉ trộn adapter sau train và không được đánh giá cho near-OOD intent. |

Ngày hội nghị và ngày preprint được tách riêng. Kết quả trên tỷ lệ known 25/50/75%, AUROC hoặc OOD F1 của các bài không chứng minh đạt **cận known FPR dưới 3% ở cả năm fold** của dự án.

## Thử nghiệm CPU nên làm trước

### Biên theo hướng biến thiên của từng intent

Đề xuất lấy cảm hứng từ EliDecide: giữ adapter CE và nhãn sinh cố định, học một head boundary riêng từ reference bank retained known. So với cosine hiện tại, câu lệch theo một hướng mà lớp thường biến thiên nhiều sẽ được xử lý khác câu lệch theo hướng lớp ít biến thiên.

Head gốc của EliDecide có **768 chiều**, với ma trận ellipsoid đầy đủ; inference chọn centroid Euclidean gần nhất rồi kiểm tra **chỉ ellipsoid đó**. Đó không phải phép kiểm tra ngoài mọi ellipsoid. Bản dành cho dự án nên dùng projection chung cùng covariance/biên được regularize, do số mẫu ít so với 2.560 chiều. Đây là thay đổi kiến trúc, phải gọi là **EliDecide-inspired**, không phải reproduction. [Phương pháp và phụ lục](https://arxiv.org/html/2511.16685v1).

Khóa một cấu hình chính trước khi đọc audit. Fit projection, centroid và boundary chỉ từ known train; pseudo-open chỉ trộn các hàng retained known khác lớp. Không đưa câu, nhãn hay tên intent bị giấu vào quá trình này. Không mặc định một vector trộn luôn mang ngữ nghĩa unknown: đó là giả định cần kiểm tra bằng ablation.

Giữ calibration tolerance hiện có trên retained known để so cùng ngân sách báo nhầm. Boundary tự học hoặc threshold mặc định của bài không thay thế phép hiệu chỉnh này. Số chiều, mức regularization và checkpoint head phải được chọn từ train cùng development riêng, không quét để tối đa recall trên audit đã dùng.

### Score theo intent đã sinh

Một đối chứng nhỏ lấy cảm hứng Arora et al. 2024 là so query với các hàng train của nhãn do Qwen sinh, thay vì lấy mức khớp tốt nhất ở bất kỳ intent nào. Dùng chính generated predictions và reference bank của nhánh CE từng fold, nên không cần GPU. Nếu câu bị hấp thụ bởi một intent khác với nhãn sinh, cách này có thể tăng score từ chối; tác động thực tế lên known phải đo cùng calibration.

Ưu tiên boundary là quyết định về chi phí và khả năng cô lập nguyên nhân: thay rejection score trong khi raw generated F1 giữ nguyên. **F1 sau reject vẫn có thể giảm**, vì boundary có thể loại thêm câu known đúng. Hai thử nghiệm trên chưa được chạy trong đợt nghiên cứu này.

## Hướng train tiếp theo

### Học unknown theo tập nhãn ứng viên

Ý tưởng cần thử từ UnLLM là thay tập nhãn trong prompt khi train. Ví dụ retained known có nhãn `balance`: prompt có `balance` thì trả lời `balance`; prompt bỏ nhãn đó thì trả lời `unknown`. Mẫu thứ hai cung cấp trường hợp từ chối có target xác định, nhưng chưa tương đương intent chưa từng fine tune. Phần mới nằm ở bài toán có điều kiện theo tập ứng viên; toàn UnLLM vẫn có các loss hình học. [Bài ICLR 2026](https://openreview.net/pdf?id=BqLGlQF46f).

Mã mặc định lọc **cả train và eval về nhãn known**, rồi tạo unknown bằng partition nhãn; stage2 chọn hệ số sửa head theo recall của pseudo unknown này. Nó không dùng nhãn cold unknown thực, nhưng cũng không tối ưu cận báo nhầm 3% như dự án. [Tạo dữ liệu](https://github.com/cx9941/UnLLM/blob/main/utils/utils.py), [hiệu chỉnh](https://github.com/cx9941/UnLLM/blob/main/utils/metric.py).

Stage3 truy hồi từ **train cộng eval** và thêm lượt sinh Yes/No; cấu hình train mặc định còn truyền test vào `eval_dataset`. Bản dành cho dự án phải dùng train-only retrieval và validation riêng. Không sao chép hai lựa chọn dữ liệu đó. [Trainer](https://github.com/cx9941/UnLLM/blob/main/trainer.py), [pipeline](https://github.com/cx9941/UnLLM/blob/main/main.py).

Đề xuất cho dự án là **giữ completion-only masking** của loss CE: prompt/padding vẫn có target `-100`. Thay tập nhãn ứng viên và target là một thao tác khác với masking loss hiện có. Chỉ chọn nhãn trong tập retained known của fold, gồm old và các new intents đã được nhận ở stage1; giữ replay R10 và cold V0 để so đối chứng. Không cho intent giấu trở lại prompt, train hoặc bank.

Khóa số prompt mỗi câu, trọng số mỗi câu, lượt exposure và optimizer updates giữa control/treatment; báo thêm số token thực. Nếu nhánh mới chỉ thấy nhiều biến thể hoặc train lâu hơn, không quy toàn bộ chênh lệch cho mục tiêu unknown. Calibration cuối cùng phải đo known với tập nhãn đầy đủ mà hệ thống thực sự hỗ trợ.

Decoder phục vụ hiện buộc chọn nhãn known, nên học target unknown mà vẫn giữ nguyên decoder sẽ không tự tạo khả năng từ chối qua output. Cần một nhánh development cho phép unknown hoặc một score/verifier riêng; khóa cách suy luận cùng lúc với mục tiêu train. Thử riêng thành phần này trước khi ghép thêm loss hình học, calibration và self-reflection của toàn UnLLM, để xác định phần nào tạo lợi ích.

### Tên intent làm điểm neo ngữ nghĩa

DCPL phù hợp giả thuyết rằng ít câu train chưa xác định đủ phạm vi một intent. Phần tên lớp và soft prompt cung cấp điểm neo có thể học, thay vì chỉ trung bình câu. Bài dùng matching/diversity losses; **score OOD tại Eq. 5 là cosine lớn nhất tới các câu validation**, không phải score tới prototype học được. Không nên gắn kết quả của bài trực tiếp cho prototype cosine hiện tại. [Toàn văn DCPL](https://arxiv.org/html/2409.11114v1).

Nếu thử, cần tách head/adapter detector khỏi đường sinh nhãn CE hoặc đo rõ tác động lên generation. Việc tách này là lựa chọn thiết kế của dự án; paper không chứng minh bảo toàn generated F1 cho pipeline hiện tại. Xếp sau unknown-aware training vì đã thấy raw new F1 giảm khi hai mục tiêu cập nhật cùng adapter.

### Bảo toàn khả năng phân loại

Biến thể lấy cảm hứng I-LoRA có thể giữ teacher V0 cố định và thêm loss bảo toàn trên **old R10**, không áp teacher V0 lên intent mới. Teacher cố định có thể cache; khác thuật toán EMA teacher của bài. Chọn một dạng bảo toàn cho lần thử đầu, rồi đo cả học intent mới và OOD. Bảo toàn quá cứng có thể giữ geometry cũ hoặc cản học intent mới. [I-LoRA toàn văn](https://arxiv.org/pdf/2402.18865).

Ghép nhãn CE hiện có với score SupCon là một chẩn đoán tách hai vai trò, nhưng **không sửa lỗi known FPR fold 5** nếu dùng nguyên score và ngưỡng SupCon. Vì vậy không coi thao tác ghép hai adapter là ứng viên đã đủ điều kiện screening.

## Hướng chưa nên ưu tiên

[CICC, Findings NAACL 2024](https://aclanthology.org/2024.findings-naacl.156/) cung cấp prediction set để biểu diễn độ mơ hồ. Bản CICC-OOS chọn tham số trên calibration có nhãn OOS; coverage known cũng không bảo đảm phát hiện unknown. Quantile/conformal calibration tự thân không giải quyết việc known và pseudo unknown chồng lấn, và không phải hướng calibration mới của dự án.

[CE cộng autoencoder, EMNLP Industry 2024](https://aclanthology.org/2024.emnlp-industry.68.pdf) dùng reconstruction loss để hạn chế độ phân tán embedding; CLINC AUPR OOS chỉ tăng **0,916 → 0,918**. Có thể đo độ phân tán trên cache trước, nhưng chưa đủ lý do đặt loss này trước unknown-aware training.

[VI-OOD, LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.1510.pdf) cho thấy một số layer giữa có thể hữu ích hơn layer cuối cho OOD. Đây là lý do cân nhắc probe vài layer Qwen đã định trước, không phải bằng chứng phải đổi layer ngay. Cache hiện chỉ chứa layer cuối, nên probe này vẫn cần thêm GPU forward, dù không cần train lại Qwen; classification head và dữ liệu trong bài khác pipeline sinh intent của dự án.

[CorDA, NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/hash/83f95bb0ac5046338ea2afe3390e9f4b-Abstract-Conference.html) và [InfLoRA, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Liang_InfLoRA_Interference-Free_Low-Rank_Adaptation_for_Continual_Learning_CVPR_2024_paper.html) gợi ý hạn chế update theo subspace để bảo toàn kiến thức. CorDA cần thay cách phân rã trọng số; InfLoRA được đánh giá trên ViT. Chi phí chuyển sang cold QLoRA/NF4 lớn, chưa có bằng chứng trực tiếp cho intent OOD.

[Mixture of LoRA Experts cho continual information extraction, Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.718/) có router và nhiều expert; paper vẫn cập nhật kiến thức trong expert và vẫn có forgetting. Không dùng nó làm bằng chứng rằng đóng băng V0 rồi thêm router old/new sẽ giải quyết OOD.

## Protocol đánh giá đề xuất

1. **Đối chứng:** adapter CE mới từng fold, prototype cosine và tolerance hiện có. Với boundary CPU, giữ nguyên generated predictions. Với objective mới, chạy đối chứng matched từ cùng cold V0 và cùng ngân sách dữ liệu.
2. **Fit:** dùng retained known train; mọi pseudo-open được tạo từ phần này. Chọn cấu hình trong train/development riêng. Calibration ngưỡng chỉ dùng retained known calibration, không dùng OOS hoặc pseudo audit để chọn phương pháp.
3. **Chỉ số:** cận Wilson known FPR một phía 95% **dưới 3% từng fold**, pseudo recall, true OOS recall, OOD F1, raw và sau-reject generated old/new macro F1, cùng thời gian xử lý.
4. **Phân tích:** báo gained/lost theo ID và vị trí câu khó so với boundary; kiểm tra độ dài câu như một yếu tố có thể gây nhiễu. Tránh kết luận cơ chế chỉ từ AUROC hoặc một hình UMAP.
5. **Mức bằng chứng:** năm audit hiện tại đã được tái sử dụng nhiều lần, nên chỉ dùng cho development và báo mô tả. Khóa ứng viên trước một lần xác nhận độc lập với intent bị loại từ đầu; không lấy lựa chọn tốt nhất trên audit làm bằng chứng promotion.

Trình tự đề xuất: **boundary đóng băng trên CPU → unknown theo tập nhãn ứng viên nếu cần train lại → semantic anchors/verifier cho các trường hợp còn nhầm**. Giữ champion, replay và promotion gate đến khi có bằng chứng xác nhận phù hợp. Đợt này chỉ bổ sung nghiên cứu và thiết kế thử nghiệm, chưa gửi job GPU mới.

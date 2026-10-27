# Audit review và chuẩn bị một thay đổi replay

Ngày 23/10/2026. Đã truy vết phản hồi review, phân loại backlog 33 intent, dựng một cặp dữ liệu đối chứng và chuẩn bị đánh giá cùng phiên đo công review. Champion vẫn là registry v6 với 117 intent. Không có job GPU mới hoặc kết quả cải thiện mô hình được tạo trong lần làm này.

## 1 Phản hồi sửa lỗi đã được dùng ở đâu

Trong 1.150 review đã trả, có 468 lượt thuộc intent đã hỗ trợ. Có 38 lượt khác nhãn dự đoán thô, tương ứng 26 nội dung khác nhau: 33 discovery và 5 random audit. Có 14 lượt được chấp nhận với nhãn sai; 24 lượt bị từ chối dù thuộc intent đã hỗ trợ và đồng thời có nhãn thô sai. Vì vậy, không được trình bày cả 38 lượt như 38 câu người dùng đã nhận một intent sai.

Đối chiếu ID sự kiện, ID nguồn CLINC và nội dung chuẩn hóa không tìm thấy bất kỳ câu nào trong số 38 lượt này ở train/replay của bảy snapshot lịch sử. Có 36 lượt trả nhãn trước hoặc tại một lần train tiếp theo; hai lượt còn lại đến sau trigger cuối 5.541. Cả bảy cặp train/replay đã được tái dựng từ nhãn được trả đúng hạn, dùng timestamp thực của phiên live, rồi đối chiếu SHA256 với manifest gốc.

Đây là khoảng trống trong đường phản hồi: nhánh tạo dữ liệu mới chỉ nhận `NEW_INTENT`; kho replay tích lũy dữ liệu ban đầu và mẫu train của các lần promote, chưa tự thêm review sửa lỗi intent cũ. Phát hiện này không chứng minh đây là nguyên nhân duy nhất của giới hạn 117 intent.

Riêng champion cuối có 10 lượt discovery sửa nhãn: bốn lượt chấp nhận sai intent và sáu lượt known bị từ chối với nhãn thô sai. Nội dung, thời điểm, các lần có cơ hội train và ví dụ train gần nhất của đúng model phát sinh lỗi nằm trong [bảng chi tiết](../outputs/review-backlog-audit-20261023/corrections.jsonl).

Một số câu cần diễn giải thận trọng. `my card doesn't work anymore` không nói rõ thẻ hỏng hay giao dịch bị từ chối; `what's your brand` có thể cần quy ước nghiệp vụ; `please get off my phone` thiếu ngữ cảnh. Không tự coi nhãn benchmark của các câu này là bằng chứng rằng doanh nghiệp cũng có thể gán nhãn chắc chắn mà không hỏi thêm.

## 2 Vì sao 33 intent vẫn chưa được phục vụ

| Trạng thái cuối | Số intent | Ý nghĩa và hành động phù hợp |
|---|---:|---|
| Đã train nhưng candidate bị G4 chặn | 18 | Đã có kết quả học trong candidate; cần phân biệt chất lượng từng intent với chất lượng OOD toàn candidate. Không mặc định gán thêm dữ liệu sẽ giải quyết được. |
| Chỉ đủ 5 mẫu sau trigger train cuối | 7 | `account_blocked`, `confirm_reservation`, `exchange_rate`, `international_fees`, `meal_suggestion`, `taxes`, `text`. Chưa có phép đo candidate cho các intent này trong chuỗi đã khóa. |
| Dưới 5 mẫu xác nhận | 8 | `calendar_update`, `calories`, `fun_fact`, `pto_used`, `roll_dice`, `schedule_maintenance`, `transfer`, `whisper_mode`. Chưa đạt điều kiện số mẫu của policy. |

Bảng cho từng intent gồm số review, số ID khác nhau đã thực sự train, các vòng train, nhãn nhầm và recall sau từ chối ở candidate gần nhất nằm trong [báo cáo audit](../outputs/review-backlog-audit-20261023/report.md). Ví dụ `book_hotel` đạt 30/30 và `replacement_card_duration` đạt 25/30 trên classification slice đã có, nhưng cả hai vẫn chưa được phục vụ vì candidate bị chặn ở G4.

Sau trigger cuối 5.541 chỉ còn 459 request tới cutoff 6.000, ít hơn cooldown 500 request. Bảy intent đủ mẫu muộn chưa có một vòng train tiếp theo trong protocol đã khóa; không coi đây là bằng chứng mô hình học chúng kém.

Số liệu này là chẩn đoán trên đánh giá lịch sử đã được xem, không phải xác nhận độc lập. Các vòng có dữ liệu tích lũy; số mẫu khác nhau được đếm theo ID, không cộng số mẫu giữa các vòng. Kiểm tra bổ sung theo nội dung trong [data-diversity.json](../outputs/review-backlog-audit-20261023/data-diversity.json) ghi riêng số câu phân biệt, tránh nhầm số ID với mức đa dạng cách diễn đạt.

## 3 Chỉ chuẩn bị một thay đổi dữ liệu

Nhóm chọn là `share_location` và `tire_change`. Câu `i need the tow truck to be given my gps coordinates` được review xác nhận là `share_location` ở request 4.550; champion sinh `tire_change` và từ chối câu này. Trong 16 ví dụ `share_location` của kho dữ liệu parent, các bên nhận vị trí là người được gọi tên, người thân hoặc người quen; không có ngữ cảnh xe cứu hộ. Đây là một khoảng trống ngữ cảnh quan sát được, chưa chứng minh nguyên nhân hoặc tác dụng của việc thêm một ví dụ.

Đã dựng cặp dữ liệu từ snapshot tại request 5.541, parent là champion 117 intent. Cả hai nhánh giữ 147 câu train mới của 18 intent và 1.143 câu replay, completion-only CE, cosine, quy tắc calibration, checkpoint selection cùng toàn bộ thiết lập train. Cấu hình nghiên cứu này vẫn có 135 intent như candidate lịch sử; không phải một checkpoint champion mới.

Nhánh thử thay đúng một câu `share_location` trong replay bằng câu đã được review ở trên. Câu bị thay là `let dan know where i am`, chọn theo mức trùng lặp từ/ngữ đoạn với các câu cùng intent trong replay, không theo điểm audit. Giữ nguyên số mẫu từng intent, mẫu OOS, thứ tự các hàng còn lại và toàn bộ train mới. Câu thêm đã trả nhãn trước cutoff và không thuộc random audit hoặc trùng nội dung validation/test.

Sáu file đầu vào của nhánh đối chứng khớp hash snapshot gốc. Hai nhánh có metadata nhận diện lịch sử để tái dựng, nên không được gửi trực tiếp vào bộ submit hoặc registry. Trước một job được cấp ngân sách sau này phải cấp ID nghiên cứu riêng và khóa mã chạy cho cả hai nhánh. [Trial và thay đổi từng hàng](../outputs/review-replay-trial-20261023/trial.json) ghi rõ trạng thái chuẩn bị và không cho tự động promote.

Không thay loss, prompt, detector hoặc threshold theo kết quả audit. Không dùng lỗi `travel_notification` của nhánh unknown-aware để khẳng định baseline thiếu dữ liệu.

## 4 Đánh giá độc lập và công review

### Đánh giá mới

[Protocol](../outputs/review-replay-trial-20261023/confirmation/protocol.json) đã khóa một bộ screening 400 câu mới: 50 `share_location`, 50 `tire_change`, 200 known còn lại, 50 true OOS và 50 thuộc intent chưa hỗ trợ. Phạm vi known của cặp candidate là 135 intent. Mỗi intent known và unsupported có ít nhất một câu; phân bố này là bộ đánh giá theo thiết kế, không đại diện tỷ lệ traffic doanh nghiệp.

Nguồn phải được thu sau thời điểm khóa từ request mới hoặc người thu thập độc lập chưa được xem ví dụ lỗi để viết lại. Nhãn được xác nhận trước khi mở prediction; câu mơ hồ phải được giải quyết hoặc thay thế trước khi khóa dữ liệu. Công cụ chặn câu CLINC cũ kể cả đổi ID, thay hoa/thường hoặc khoảng trắng, cùng các bản ghi trùng nguồn/hội thoại. Kiểm tra câu diễn đạt lại và tính độc lập vẫn cần người chịu trách nhiệm nguồn xác nhận; phần mềm không chứng minh được tính trung thực của khai báo.

Tiêu chí chính là accuracy sau từ chối trên 100 câu của cặp mục tiêu tăng ít nhất 5 điểm phần trăm so với nhánh đối chứng và cận dưới bootstrap paired 95% lớn hơn 0. Quy tắc screening còn giữ giới hạn suy giảm old/new macro F1 và OOD F1, cận known FPR, cùng recall riêng cho true OOS và unsupported. Báo cả kết quả raw và sau reject.

Bộ nhỏ này chỉ dùng screening có mục tiêu. Một hoặc vài câu cho intent nền không đủ chứng minh noninferiority từng intent; qua screening vẫn chưa đủ promote. Nếu không đạt, dừng thay đổi này và giữ champion, không quét thêm loss, threshold hay seed trên chính holdout đó. Dự kiến chỉ một cặp train với cùng seed 42; chưa gửi job.

Mẫu nhập nằm trong [intake-template.json](../outputs/review-replay-trial-20261023/confirmation/intake-template.json). Mỗi dòng dữ liệu thực tế là một object theo mẫu, có nội dung, nhãn, nguồn, người gán nhãn, thời điểm và xác nhận độc lập đầy đủ. Không dùng nguyên template rỗng làm dữ liệu.

```bash
.venv/bin/python -m pipelines.review_confirmation validate \
  --protocol outputs/review-replay-trial-20261023/confirmation/protocol.json \
  --data /path/to/fresh-holdout.jsonl \
  --output /path/to/new-intake-validation.json
```

Hiện chưa có 400 câu mới và chưa chạy đánh giá độc lập. `readiness.json` ghi đúng trạng thái chờ dữ liệu và nhãn người thật.

### Phiên đo công review

Đã chuẩn bị 40 câu discovery khác nội dung: 10 câu champion cuối dự đoán sai và 30 câu dự đoán đúng. Có 20 câu được xem gợi ý nhãn cùng ví dụ đã xác nhận, 20 câu không hiện gợi ý; hai nhóm đều chứa năm gợi ý sai. Không cho cùng người xem lại cùng câu ở cả hai điều kiện. Đây là workload chẩn đoán có chủ đích, không dùng để suy ra tỷ lệ lỗi của toàn traffic.

Màn hình có lựa chọn chưa đủ rõ, ghi chú, tạm dừng đồng hồ và lưu quyết định vào một phiên riêng. Không tải nhãn tham chiếu vào UI. Đồng hồ tính khoảng làm việc giữa các thao tác, trừ thời gian bấm tạm dừng; không tự phát hiện việc người review chuyển sang công việc khác.

Mở màn hình tại [localhost 8502](http://127.0.0.1:8502), nhập mã người review rồi làm 40 câu. Nếu cần khởi động lại:

```bash
.venv/bin/python -m streamlit run apps/review_pilot.py \
  --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

Sau khi có người làm thật, tạo báo cáo vào một tên file mới:

```bash
.venv/bin/python -m pipelines.summarize_review_pilot \
  outputs/review-replay-trial-20261023/review-pilot \
  --output /path/to/new-human-review-measurement.json
```

Báo cáo gồm thời gian trung vị/trung bình, số câu chưa rõ, mức đồng thuận với nhãn oracle và khả năng sửa gợi ý sai. Nếu nhiều người cùng làm thì có thêm số câu bất đồng. Đồng thuận với oracle chỉ là kiểm tra trên workload lịch sử, không phải gold mới độc lập. Hiện chưa có phiên người thật; `measurement-status.json` không điền thời gian giả hoặc tuyên bố tiết kiệm chi phí.

## Kiểm tra hoàn tất

19 kiểm thử đạt, gồm bảo toàn ngân sách replay, chặn nhãn tương lai và random audit, chặn trùng đánh giá dù đổi ID/nội dung chuẩn hóa, từ chối khai báo nguồn chưa đủ, lưu kết quả review và thử thao tác trên giao diện Streamlit. Kiểm tra mã đạt. Audit chạy lại tái hiện đúng kết quả; toàn bộ hash nguồn lịch sử giữ nguyên. Bằng chứng tổng hợp nằm trong [verification.json](../outputs/review-backlog-audit-20261023/verification.json).

Phần còn cần đầu vào thật là bộ đánh giá mới có provenance, người thực hiện phiên review và ngân sách cho cặp train đã chuẩn bị. Chưa có bằng chứng thay đổi replay cải thiện mô hình và chưa có bằng chứng tự động gán nhãn đạt chất lượng để thay người review.

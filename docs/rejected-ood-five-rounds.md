# Phân tích 5 vòng reject OOD — 07/10/2026

Đây là phân tích development trên evidence đã dùng ra quyết định; không phải đánh giá cuối độc lập. Không thay detector, champion, ngân sách nhãn hoặc gate. Tái lập bằng `.venv/bin/python -m pipelines.diagnose_rejected_ood`; dữ liệu chi tiết tại `outputs/reject-ood-diagnosis/diagnosis.json`.

## Kết luận

Không có một cơ chế duy nhất giải thích cả 5 vòng. Vòng 1.800 và 3.046 phù hợp với giả thuyết cần xem lại operating point: AUROC gần như giữ nguyên nhưng bỏ sót tăng. Ba vòng cuối có suy giảm khả năng phân biệt của **toàn detector**; chỉnh ngưỡng đơn thuần không thể khôi phục thứ hạng score. Chưa tách adapter, prototype và mở rộng schema nên không quy nguyên nhân cho riêng retrain hoặc thiếu replay.

## Lỗi tại ngưỡng đã triển khai

Mỗi ô là champion → candidate. Supported là các intent old chung trong OOD slice; intent mới của candidate được đánh giá riêng ở new gate, không nằm trong mẫu âm của bảng này. Unsupported là intent còn chưa được candidate hỗ trợ trong scope vòng đó. Không so trực tiếp giữa các vòng vì partition khác nhau.

| Vòng | Known báo nhầm OOD | OOS thật bỏ sót /1.000 | Unsupported bỏ sót | Số mẫu unsupported |
|---|---:|---:|---:|---:|
| 1800 | 17 → 12 | 120 → 138 | 149 → 170 | 239 |
| 3046 | 37 → 33 | 65 → 82 | 293 → 337 | 540 |
| 4295 | 36 → 32 | 49 → 69 | 260 → 322 | 690 |
| 4798 | 36 → 35 | 49 → 75 | 232 → 291 | 660 |
| 5541 | 36 → 42 | 49 → 66 | 181 → 222 | 450 |

## Phân biệt score với lựa chọn ngưỡng

AUROC càng cao càng tốt. CI là percentile 95% của 1.000 paired bootstrap, phân tầng nhị phân known/OOD, seed 20261007. Đây là độ bất định theo mẫu trên một lần train; không bao gồm biến thiên seed training hay điều chỉnh nhiều phép so sánh, không thay CI/gate gốc.

| Vòng | AUROC chung (%) | CI delta (điểm %) | AUROC unsupported vs known (%) | Recall unsupported tối đa tại FPR thực nghiệm ≤3% (%) |
|---|---:|---:|---:|---:|
| 1800 | 98.023 → 97.948 | [-0.199, 0.049] | 93.421 → 93.270 | 62.76 → 62.76 |
| 3046 | 96.303 → 96.461 | [-0.015, 0.333] | 91.252 → 91.698 | 51.11 → 50.19 |
| 4295 | 97.250 → 96.836 | [-0.555, -0.279] | 94.550 → 93.671 | 66.81 → 64.06 |
| 4798 | 97.309 → 97.040 | [-0.402, -0.140] | 94.575 → 94.081 | 68.79 → 63.48 |
| 5541 | 97.160 → 96.576 | [-0.755, -0.421] | 92.818 → 91.206 | 63.78 → 55.78 |

Cột cuối là ROC oracle trên test đã xem, chỉ dùng chẩn đoán trần thực nghiệm; **không phải threshold được phép chọn**, không có bảo đảm cận trên known-FPR ≤3% và không đồng nghĩa qua G4. Ngay cả AUROC tổng ổn ở 3.046, recall vùng FPR thấp vẫn giảm nhẹ. True OOS AUROC quanh 99% ở tất cả vòng, cao hơn rõ so với unsupported.

Ngưỡng 1.800 được lưu chính xác: 0,114209 → 0,136250. Bốn vòng còn lại không có file threshold cạnh evidence trong bản tải local; JSON ghi khoảng tương thích giữa score lớn nhất dự đoán known và score nhỏ nhất dự đoán OOD, không giả làm ngưỡng đã log. Không so sánh trị số ngưỡng giữa các không gian biểu diễn để kết luận ngưỡng cao/thấp là sai. Quantile score 10/50/90 theo ba nhóm có trong JSON.

## Dữ liệu và lỗi từng intent

Snapshot tích lũy, không cộng giữa các vòng. Replay tổng có trong manifest; không suy ra phân bố từng old intent từ tổng replay. Số mẫu mới ít là dấu hiệu cần khảo sát, chưa phải quan hệ nhân quả. Các intent lỗi tăng mạnh bên dưới là **chưa được hỗ trợ**, không phải nhãn đang train mới.

### Vòng 1800

Mẫu mới: 89; replay: 925.

Dữ liệu mỗi intent mới: `accept_reservations`: 6, `card_declined`: 6, `flight_status`: 11, `gas`: 13, `order_status`: 5, `payday`: 9, `restaurant_reviews`: 6, `routing`: 5, `share_location`: 8, `thank_you`: 8, `travel_notification`: 5, `yes`: 7.

Bỏ sót tăng mạnh: `gas_type` 7 → 23/30, `pay_bill` 18 → 22/30, `make_call` 4 → 6/30.

### Vòng 3046

Mẫu mới: 28; replay: 1078.

Dữ liệu mỗi intent mới: `application_status`: 6, `carry_on`: 6, `current_location`: 5, `insurance`: 6, `user_name`: 5.

Bỏ sót tăng mạnh: `change_user_name` 4 → 20/30, `greeting` 1 → 16/30, `change_ai_name` 16 → 25/30.

### Vòng 4295

Mẫu mới: 71; replay: 1143.

Dữ liệu mỗi intent mới: `bill_due`: 8, `calendar`: 5, `change_ai_name`: 6, `change_user_name`: 6, `find_phone`: 13, `replacement_card_duration`: 8, `schedule_meeting`: 5, `shopping_list_update`: 8, `timer`: 6, `timezone`: 6.

Bỏ sót tăng mạnh: `calendar_update` 13 → 29/30, `book_hotel` 7 → 20/30, `roll_dice` 15 → 24/30.

### Vòng 4798

Mẫu mới: 93; replay: 1143.

Dữ liệu mỗi intent mới: `bill_due`: 8, `calendar`: 6, `change_ai_name`: 7, `change_user_name`: 7, `find_phone`: 17, `recipe`: 6, `replacement_card_duration`: 11, `schedule_meeting`: 5, `shopping_list_update`: 10, `timer`: 10, `timezone`: 6.

Bỏ sót tăng mạnh: `calendar_update` 13 → 29/30, `book_hotel` 7 → 22/30, `roll_dice` 15 → 24/30.

### Vòng 5541

Mẫu mới: 147; replay: 1143.

Dữ liệu mỗi intent mới: `bill_due`: 8, `book_hotel`: 7, `calendar`: 6, `change_ai_name`: 7, `change_user_name`: 7, `credit_limit_change`: 7, `directions`: 7, `find_phone`: 19, `income`: 7, `play_music`: 6, `recipe`: 7, `replacement_card_duration`: 13, `reset_settings`: 5, `schedule_meeting`: 8, `shopping_list_update`: 10, `tell_joke`: 5, `timer`: 12, `timezone`: 6.

Bỏ sót tăng mạnh: `calendar_update` 13 → 29/30, `roll_dice` 15 → 25/30, `meal_suggestion` 20 → 28/30.

## Một hướng cải tiến được chọn để kiểm tra tiếp

**Đính chính sau rà soát protocol:** vòng 1.800 dùng tối đa F1 known + true OOS; các vòng tiếp diễn đã dùng `budget_threshold`, alpha 3%, trên nửa known validation. Thí nghiệm giấu prototype cũng đã hoàn tất trước đây (xem `pseudo-unknown-detector-protocol.md`). Vì vậy không coi quantile 3% hoặc phép giấu prototype là cải tiến mới. Thử tiếp một biến thể calibration phải so với quantile hiện tại, giữ nguyên adapter và prototype trong từng episode. Đây là lựa chọn thí nghiệm tiếp theo, chưa phải detector đã được chứng minh tốt hơn. Fusion từng thử ở vòng 1.800 đã thất bại quy tắc chọn validation; không hồi sinh nó vì test tốt hơn.

Cần khóa protocol trước: tách nhóm intent development để giả lập unknown, loại hoàn toàn chúng khỏi fit adapter/prototype trong mỗi episode, tách calibration khỏi đánh giá episode; không chỉ bỏ prototype rồi gọi là intent chưa học. Dùng một quy tắc chọn threshold tối đa OOD F1 trên calibration với ràng buộc known như hiện tại; so với calibration gốc trên cùng adapter, cùng episode và cùng nhãn. Nhãn pseudo-unknown phải thuộc budget phát triển đã khai báo; không dùng nhãn future/test hiện tại làm calibration. Nếu không cải thiện vùng FPR thấp, kết luận giới hạn score và chuyển sang thí nghiệm representation/replay sau, thay vì tiếp tục thử ngưỡng trên test.

## Đối chứng và đánh giá cuối cần khóa

1. Đối chứng offline trước: cùng snapshot, adapter, prototype và validation labels; chỉ đổi calibration. Báo old/new macro-F1, OOD F1/AUROC/AUPRC/FPR95, known-FPR và CI theo gate gốc; tính cả thời gian fit/calibration/evaluation. Một phép tính offline không xác nhận latency hay promotion.
2. Đối chứng stream tiếp theo: cùng dữ liệu đầu, stream/order, seed, 50 review/250 request, delay 50, cutoff 6.000, policy train và G1–G5. Hai nhánh có thể chọn mẫu khác do detector khác; phải giữ số lượng nhãn và quy tắc trả nhãn, ghi rõ đây là hiệu ứng toàn hệ thống. Không cộng các candidate pass offline để dự đoán số intent champion cuối vì promotion làm thay đổi đường đi.
3. Chỉ số chính: số intent mới thực sự được champion tiếp nhận; kèm chất lượng old/new/OOD từng vòng, số reject, số nhãn đã dùng, training/calibration/evaluation/inference time, số job. Chi phí USD ghi chưa đo nếu thiếu hóa đơn. Baseline hiện có: 27 intent mới, 2 promote/5 reject, 1.150 nhãn đã trả, 7 lần train và 6.655,96 giây thao tác train.
4. Thiết lập cuối phải dùng **dữ liệu chưa được dùng chọn phương pháp**, thu thập/kiểm tra trùng lặp và niêm phong ID/hash trước khi chạy; khóa phương pháp, seeds và gate trước khi mở kết quả. Đổi seed/thứ tự trên CLINC test đã xem chỉ là kiểm tra độ bền, không tạo holdout độc lập. Chưa xác minh được nguồn holdout chưa xem trong repository, nên chưa tuyên bố đã dành được đánh giá cuối. Nếu không có nguồn mới, phải báo kết quả là development và nêu giới hạn.

## Kiểm chứng và phần chưa thực hiện

Script kiểm tra ID duy nhất, join nhãn đầy đủ, score hữu hạn, ba nhóm không chồng lấn và tái tính OOD F1 khớp quyết định lưu ở cả 10 bộ prediction. Đã chạy thành công và kiểm tra style. Chưa chạy cải tiến calibration, train lại, đối chứng stream hoặc đánh giá cuối. Không nới gate để tăng số intent.

## Thí nghiệm tiếp nối

Đã thử tolerance calibration trên cùng detector-only folds; giảm false positive nhưng giảm recall pseudo-unknown và OOD F1 cả năm fold. Xem [kết quả và giới hạn](tolerance-calibration-results.md). Chưa có đánh giá intent thực sự chưa học hoặc đối chứng stream mới.

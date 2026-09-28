# Stream sau promotion champion version 5

Hoàn tất ngày 21/09/2026; tự dừng tại **request 3.046** do policy yêu cầu retrain.
Không chạy tới 4.000 vì đã đạt điều kiện dừng sớm. Không tune ngưỡng, train,
evaluate candidate mới hoặc promote. Champion vẫn MLflow **version 5**, 107 intent.

## Kết quả

| Chỉ số | Kết quả |
|---|---:|
| Prefix trước promotion | 2.542 request, 500 review |
| Request mới với champion v5 | **504** (2.543–3.046) |
| Phiên ngày 20/09 trước khi API tắt | 324 request mới; lưu đến 2.866 |
| Phiên khôi phục ngày 21/09 | 180 request mới; bắt đầu đúng 2.867 |
| Tổng review đã trả / được chọn | **600 / 600**; tăng 100 |
| Review đang chờ / request trong cửa sổ dở | 0 / 46 |
| Intent confirmed chưa served | 8, tổng 38 mẫu |
| Intent đủ readiness trong snapshot | **5**, tổng **28 mẫu mới** |
| Replay / validation snapshot | **1.078 / 2.240 mẫu** |
| Training được gửi trong hai đoạn sau promotion | **0** |
| Thời gian đoạn khôi phục, trước ghi MLflow | 231,90 giây |
| Warm p50 / p95 đoạn khôi phục | 926,42 / 1.326,46 ms, 179 request |
| Warm p50 / p95 toàn bộ 504 request sau promotion | 1.034,68 / 1.507,32 ms, 502 warm |
| Hai cold start (tách khỏi warm) | 34,97 và 35,85 giây |
| Tổng latency client / server được ghi, 504 request | 611,14 / 337,45 giây; không phải GPU tính phí |

Trigger tại cửa sổ `window-0012`: `DATA_READY`, `SUFFICIENT_NEW_TRAIN_DATA`,
`READY_INTENT_MAX_WAIT_REACHED`, `RETRAIN_GUARDS_PASSED`.
Có 504 request kể từ promotion, vượt cooldown 500. `user_name` đã chờ 6 cửa sổ,
đủ nhánh max-wait. Random audit chỉ có 12 mẫu, chưa đủ minimum 20 cho bằng chứng
traffic; không diễn giải trigger này thành bằng chứng audit đủ mạnh về traffic mới.

## Snapshot và nguồn dữ liệu

| Intent | Origin | Mẫu mới trong snapshot |
|---|---|---:|
| application_status | Stage 2 | 6 |
| carry_on | Stage 2 | 6 |
| current_location | Stage 2 | 5 |
| insurance | Stage 2 | 6 |
| user_name | Stage 1, backlog | 5 |

Phân tích origin chỉ dùng để báo cáo sau khi dừng, không truyền stage cho controller.
Đây là **snapshot đầu tiên trong chuỗi có 4 intent origin Stage 2 đủ readiness**;
chưa train nên không nói champion đã học 4 intent này. Trong 28 mẫu train có
24 mẫu prediction nguồn v5 và 4 mẫu prediction nguồn V0; model nguồn, thời điểm
review và nhãn xác nhận được giữ nguyên.

Parent là `candidate-20260918T011955-1e8985b1`, registry version 5, adapter hash
`aaf8706c8c574c80674c2d510c2fc26c82557ce5c7782d0622c07886729dd466`.
Replay phủ đủ **107 intent champion**, tối đa 10 mẫu/intent và 25 OOS. Tổng 1.078
thay vì 1.095 vì sáu intent champion mới có dưới 10 mẫu nguồn; không bịa/bù mẫu.
`calendar` 4, `schedule_meeting` 4, `calories` 2 chưa đủ readiness, tiếp tục giữ trong
accumulator. Toàn bộ dữ liệu confirmed được giữ; chưa thực hiện rollover tiếp theo.

## Khôi phục phiên bị ngắt

Phiên `20260920T142943-4b9b9223` có SQLite đã commit đến 2.866 nhưng API tắt trước
khi ghi các JSONL/summary cuối. Không chạy lại từ 2.543. Đã kiểm tra và dựng checkpoint
riêng tại `runtime/modal/champion5/continuation-checkpoint.json`:

- Đối chiếu chính xác prefix ID/text/model và prediction cũ; giữ 2.866 request.
- Lấy selection và nhãn đã review từ SQLite; không chạy lại cluster hoặc hỏi oracle
  để bổ sung nhãn chưa được lưu. Random audit được đối chiếu với seed đã khóa.
- Kiểm tra thời điểm release của 50 review cửa sổ trộn, tái dựng metadata JSONL từ
  dữ liệu đã ghi và đối chiếu accumulator cả provenance lẫn tuổi intent.
- Giữ mốc promotion/cooldown **2.542**, cửa sổ dở **116 request**, không reset mốc
  cooldown thành 2.866. Nhánh khôi phục chỉ áp dụng trước cửa sổ đầy champion đầu tiên.
- Policy lock không sửa; SHA256 vẫn
  `8da1935925706c01eaec9f1f4c3d22f2adfb9ce97788c51e120c8257076f6a34`.

Năng lực khôi phục này có giới hạn: yêu cầu một cửa sổ trộn đã đóng, toàn bộ review
đã lưu đủ, chưa đóng cửa sổ chỉ gồm champion đầu tiên, chưa có decision mới.
Các điểm ngắt khác bị chặn để tránh mất state hoặc phát lại ngầm. 21 kiểm thử liên
quan đạt, gồm kết quả nối phiên khớp chạy liền mạch và dữ liệu sai bị từ chối trước GPU.
Image API dùng lại dependency environment cũ, cập nhật source runner; Dockerfile
của lần cập nhật lưu tại `runtime/modal/champion5/Dockerfile.recovery`.

## Bằng chứng monitoring và kiểm tra cuối

- Cửa sổ 2.501–2.750 gồm 42 prediction V0 + 208 prediction v5 được đánh dấu
  `MODEL_TRANSITION`; vẫn review trễ, không dùng tạo evidence/retrain của v5.
- Cửa sổ 2.751–3.000 chỉ gồm v5: OOD rate 14,8%, low-confidence rate 5,2%;
  policy được đánh giá sau khi cohort review đủ hạn ở 3.046.
- Prefix prediction đã giữ khớp hoàn toàn, không suy luận lại; nhãn trả sớm **0**,
  review ngoài selection **0**, random audit khớp, hash policy/source đạt.
- Snapshot contract, nguồn mẫu train, replay đủ 107 intent và train/validation
  disjoint đạt; parent adapter đúng champion v5.
- Retrain job chỉ ở `SNAPSHOT_READY`, không có external job ID. API/dashboard health
  `ok`, alias champion vẫn 5. Không phát thêm inference để smoke lại.

Phiên hoàn tất: `runtime/modal/champion5/sessions/20260921T015948-09bc12e4/`.
Các artifact: `summary.json`, `verification.json`, `champion-verification.json`,
`recovery-checkpoint.json`, `preflight.json`, `retrain-decision.json`, `snapshot/`.
Kiểm tra phục hồi: `runtime/modal/champion5/transition-recovery-verification.json`.
MLflow run: `c5ecff9c368e4bf4bcd9b480c8e3f0bb`; báo cáo audit được gắn tại
`stream_audit/`, tag `post_promotion_audit=passed`.

Đây là replay phát triển tuần tự, không phải traffic người dùng, benchmark tải hay
kiểm chứng độc lập. Stage 2 chưa hoàn tất (mới 1.046/2.000 request); Stage 3 chưa chạy.
Không bấm chạy lại checkpoint hiện tại: đã có request mới được tiêu thụ nên runner
sẽ chặn. Bước xử lý snapshot hoặc chuẩn bị checkpoint tiếp theo cần yêu cầu riêng;
không tự gửi training từ trigger này.

Xem [bảng kết quả và phạm vi luận văn](thesis-scope-and-results.md).

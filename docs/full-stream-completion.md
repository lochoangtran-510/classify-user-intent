# Kết quả hoàn tất stream 6.000 request

Hoàn tất ngày 28/09/2026. Phạm vi là chuỗi live cluster 20% trên CLINC150, prediction
GPU thật qua Modal, review oracle trễ 50 request và continual QLoRA trên Kaggle.
Đây là **thực nghiệm development**, không phải traffic người dùng hay kiểm chứng độc lập.

## Trạng thái cuối

| Chỉ số | Kết quả |
|---|---:|
| Request đã xử lý | 6.000 / 6.000 |
| Cửa sổ monitoring | 24 × 250 |
| Review được chọn | 1.200 |
| Review đã trả nhãn | 1.150 |
| Review còn pending tại cutoff | 50 |
| Discovery / random audit đã trả | 874 / 276 |
| Retrain trong toàn chuỗi, không gồm V0 | 7 |
| Promote / reject | 2 / 5 |
| Champion cuối | Registry v6, 117 intent |
| Tổng thời gian thao tác train 7 vòng | 6.655,96 giây ≈ 110,93 phút |

Phần mở rộng 4.001–6.000 phát sinh **3 lần retrain**, đều reject. Champion cuối
`candidate-auto-807e6fe469bb45b3` phục vụ 90 intent Stage 0, 18 intent origin Stage 1,
9 intent origin Stage 2 và 0 intent origin Stage 3. Candidate tại 5.541 có 135 intent
nhưng bị reject; không được báo cáo thành champion đã học 135 intent.

Phân bố prediction theo model: V0 **2.542**,
v5 **1.006**,
v6 **2.452**.
Thời gian train không gồm V0, evaluation, chờ tài nguyên hoặc GPU tính phí.

## Độ bao phủ intent sau kết thúc

| Origin | Đã xuất hiện | Đã có review trả nhãn | Champion phục vụ | Chưa served, có ít nhất 5 mẫu confirmed |
|---|---:|---:|---:|---:|
| stage0 | 90 | 88 | 90 | 0 |
| stage1 | 20 | 20 | 18 | 2 |
| stage2 | 20 | 20 | 9 | 9 |
| stage3 | 20 | 20 | 0 | 14 |

Cột cuối chỉ thể hiện số mẫu tối thiểu từng intent, không đồng nghĩa đủ mọi điều kiện
retrain. Không mở thêm vòng sau horizon để cố học hết backlog. Phân tích origin dùng
cho báo cáo sau kết thúc; controller không nhận stage hoặc nhãn tương lai.

## Quyết định từng vòng

Các F1 dưới đây tính bằng %. Old/new là macro-F1; OOD là binary-F1.

| Trigger | Intent old + new | Old F1 champion → candidate | New F1 | OOD F1 champion → candidate | Quyết định |
|---|---:|---:|---:|---:|---|
| 1.800 | 90 + 12 | 98.378 → 98.441 | 96.351 | 87.152 → 85.335 | Reject G4 |
| 2.542 | 90 + 17 | 98.378 → 97.148 | 95.554 | 78.143 → 85.999 | Promote |
| 3.046 | 107 + 5 | 95.843 → 96.602 | 92.042 | 85.683 → 83.222 | Reject G4 |
| 3.548 | 107 + 10 | 95.843 → 96.257 | 97.021 | 85.428 → 85.760 | Promote |
| 4.295 | 117 + 10 | 96.211 → 96.776 | 92.765 | 88.896 → 85.998 | Reject G4 |
| 4.798 | 117 + 11 | 96.211 → 96.508 | 96.298 | 89.691 → 86.584 | Reject G4 |
| 5.541 | 117 + 18 | 96.211 → 96.454 | 97.121 | 90.170 → 87.566 | Reject G4 |

Không so trực tiếp OOD F1 giữa các hàng: scope qua Stage 1 ở 1.800, qua Stage 2
ở 2.542–3.548 và qua Stage 3 từ 4.295; label partition cũng thay đổi theo candidate.
Trong phần mở rộng, ngưỡng review/retrain/training/calibration/promotion giữ nguyên,
không bị tune sau khi xem kết quả.
New F1 cao chưa đủ điều kiện triển khai khi OOD gate thất bại.

- Vòng 4.295: 10 intent mới, 71 mẫu mới; reject cận dưới delta OOD F1 −3,651 điểm %.
- Vòng 4.798: 11 intent mới, 93 mẫu mới; reject cận dưới delta OOD F1 −3,937 điểm %.
- Vòng 5.541: 18 intent mới, 147 mẫu mới; reject G4 ở delta OOD F1, FPR95 và cận trên
  known-FPR. Cận dưới delta OOD F1 −3,398 điểm %, FPR95 tăng 2,680 điểm %,
  known-FPR upper 3,072% vượt budget 3%.
- Dữ liệu snapshot là tích lũy; không cộng số mẫu hoặc intent giữa các vòng thành
  số dữ liệu mới độc lập. Reject giữ champion và giữ dữ liệu đã xác nhận.

## Review ở cuối stream

Protocol mở rộng được khóa trước request 4.001 trong
`configs/full_stream_continuation_lock.json`, giữ lock 4.000 cũ làm bằng chứng. Giới hạn workload được nâng lên tối đa 6 job
training bổ sung từ coordinator 3.046 và 4.000 dispatch inference; thực tế đã dùng
4 job training bổ sung. Đây không phải giới hạn chi phí bằng USD.
Quy tắc cuối stream đã chọn trước kết thúc: **censor review chưa đủ hạn tại cutoff
6.000**, không tiến giả đồng hồ request, không đọc nhãn sớm và không retrain sau cutoff.

Cửa sổ cuối `window-0024` có 50 mẫu được chọn; toàn cohort chỉ đủ hạn tại
request **6.045**, ngoài horizon đã khóa. Các mẫu đã đủ hạn riêng lẻ vẫn chờ cả cohort
để tránh thiên lệch do chỉ dùng nhãn đến sớm. 50 mẫu pending không
được đưa vào chỉ số dựa trên review, accumulator hay training. Đây là giới hạn
quan sát được báo cáo rõ, không phải nhãn đã được đánh giá.

## Sự cố và khôi phục

Tại request 5.876, lần gọi inference không có kết quả lưu và runner tự dừng
NEEDS_ATTENTION với checkpoint đúng 5.875. Đã xác minh coordinator stopped, không còn
writer, đối chiếu checkpoint và journal; lưu bản state/journal cũ rồi cho phép một
lần thử lại đúng request chưa commit. Request 5.876 sau khôi phục nhận prediction
GPU thật từ cùng champion; cold start khoảng 33,30 giây được giữ trong latency.

Kết quả lần gọi gốc chưa xác định; có thể đã tốn GPU dù không lưu được output.
Không khẳng định exactly-once inference hay khả năng phục hồi ở mọi điểm ngắt.
Bằng chứng tại `runtime/modal/full-stream-20260928/recovery/`.

## Kiểm chứng và dữ liệu tái lập

- Đủ prefix 6.000 ID/text; 4.000 prediction cũ và 750 review cũ giữ nguyên.
- Hash checkpoint và provenance/release-time review đã đối chiếu; không có nhãn trả sớm.
- Tất cả candidate phát sinh trong chuỗi đã có quyết định; không còn candidate chờ evaluate.
- Health HTTP 200; route và registry thống nhất champion v6. Không gọi inference GPU
  thêm để kiểm tra health.
- 145 kiểm thử local đạt; kiểm tra style ở các file bổ sung đạt.
- Coordinator COMPLETED / LOCKED_HORIZON_REACHED; kiểm tra lifecycle lưu riêng.

Bằng chứng local: `runtime/modal/full-stream-20260928/`, gồm `remote-state.json`,
`checkpoint/`, `verified-summary.json`, `remote/decisions/`, metadata training/evaluation,
`champion/`, `recovery/` và `service-check.json`.

Protocol SHA256: `c55d2d025f07e3d1538578ca1b556ec13efda4cc827889f32b438d98e2f2fc1b`.
Checkpoint SHA256: `df84c966397de8106dd9edeab441213d405fdc649faee7744213332a541428cf`.

Tái kiểm chứng:

```bash
.venv/bin/python -m pipelines.summarize_full_stream runtime/modal/full-stream-20260928
```

Phần thực nghiệm trong phạm vi này đã khép lại để chuyển sang phân tích kết quả.
Không suy ra QLoRA luôn tốt hơn baseline, không quên kiến thức cũ, đủ 150 intent,
hoặc đạt chất lượng production từ các kết quả development này.

Phân tích chi tiết: [phân tích kết quả và giới hạn](results-analysis-6000.md).
Kiểm tra dịch vụ mới: [audit ngày 02/10/2026](system-audit-20261002.md).

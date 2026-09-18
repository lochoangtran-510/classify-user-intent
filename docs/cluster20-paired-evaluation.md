# Đánh giá cặp V0/V1 và OOD — cluster 20%

Job `trnhongxunlc/qwen3-cluster20-paired-eval-20260914`, version 1, đã hoàn tất.
Candidate `candidate-20260913T091311-75b24ac1` **bị reject trong đánh giá development**:
G1 dữ liệu, G2 intent cũ, G3 intent mới và G5 phục vụ đạt; G4 OOD không đạt.
Champion vẫn là V0. Không đổi checkpoint hay ngưỡng sau khi xem kết quả.

| Chỉ số trên các tập đánh giá riêng | V0 | Candidate |
|---|---:|---:|
| Macro-F1 intent cũ, 1.350 mẫu / 90 intent | 98,378% | 98,441% |
| Macro-F1 intent mới, 360 mẫu / 12 intent | Không thuộc schema V0 | 96,351% |
| OOD F1, 2.588 mẫu | 87,152% | 85,335% |
| OOD AUROC | 0,980234 | 0,979481 |
| OOD AUPRC | 0,977906 | 0,977407 |
| FPR@95TPR | 8,451% | 9,637% |

OOD F1 giảm 1,817 điểm phần trăm. Khoảng tin cậy 95% cho delta candidate − V0 là
[-2,618; -1,039] điểm phần trăm. Policy yêu cầu cận dưới không thấp hơn -2 điểm;
vì vậy không đạt dù mức giảm ước lượng trung tâm nhỏ hơn 2 điểm.
FPR@95TPR và known-FPR vẫn đạt các ngưỡng riêng. Lý do máy đọc:
`G4_ood:paired_f1_delta_lcb`.

Delta old Macro-F1 là +0,063 điểm, khoảng tin cậy [-0,255; +0,389] điểm: đạt giới hạn
quên intent cũ nhưng chưa đủ bằng chứng khẳng định cải thiện. Cận dưới new Macro-F1
là 94,771%, vượt floor development 70%. Bootstrap paired phân tầng theo lớp:
2.000 resample, confidence 95%, seed 42.

## Protocol và kiểm tra

- 4.298 mẫu Stage 1, old/new/OOD slices không trùng ID; loại hai câu trùng dữ liệu
  train trước inference. Không dùng Stage 2/3.
- V0 và candidate được đối chiếu cùng mẫu; hash adapter, payload và plan khớp.
  Snapshot, promotion draft và lựa chọn ngưỡng đã lưu trước khi submit, không thay đổi.
- V0 giữ detector/ngưỡng cũ. Candidate dùng prototype cosine distance, calibrate
  trên validation known + true OOS, khóa threshold trước test; không dùng future
  intent để calibration. Job chỉ inference, không cập nhật trọng số.
- Test ở đây là dữ liệu phục vụ phát triển Stage 1; không trình bày như kết quả
  confirmatory cuối cùng và không dùng lại để chọn checkpoint cho candidate này.

Candidate load và API smoke đạt; output không hợp lệ 0%. p95 trong FastAPI cùng
process trên Kaggle: V0 553,56 ms, candidate 660,48 ms; không phải latency qua
Modal hoặc benchmark tải đồng thời. Peak reserved VRAM 3,54 GiB.

## Kết luận thực nghiệm

Cluster 20% đã giảm số nhãn tại lần retrain đầu từ 500 xuống 350 và thu đủ snapshot
12 intent. Candidate học intent mới tốt và giữ chất lượng intent cũ, nhưng **chưa
đủ điều kiện thay V0 do OOD**. Không suy ra clustering gây ra giảm OOD từ riêng
một candidate này; cần phân tích detector/hiệu chỉnh trên dữ liệu phát triển độc lập.

Kết quả và decision nằm tại `runtime/promotion/cluster20-development/`.
Training run MLflow: `bd7911e24587463bba87f5225d1e6446`; decision được gắn vào run
này. Không chạy thêm GPU, không promote.

Tham chiếu: [train candidate](kaggle-cluster20-candidate.md),
[phiên GPU cluster 20%](live-cluster20-stage1.md).

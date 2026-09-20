# Candidate backlog: pass G1–G5 trong đánh giá phát triển

Candidate `candidate-20260918T011955-1e8985b1`, Kaggle
`trnhongxunlc/stage2-backlog-paired-eval-20260919`, version 1, đã hoàn tất.
Quyết định đã lưu: `accepted=true`, không thay đổi gate hoặc checkpoint sau kết quả.

| Gate | Kết quả | Bằng chứng |
|---|---|---|
| G1 dữ liệu | Pass | Hash, provenance, split và train/eval disjoint đạt |
| G2 intent cũ | Pass, sát giới hạn | Delta F1 −1,230 điểm %, cận dưới 95% −1,971 điểm %; giới hạn −2 |
| G3 intent mới | Pass | F1 95,554%; cận dưới 94,057%, floor 70% |
| G4 OOD | Pass | F1 tăng; FPR95 tăng trong giới hạn; known-FPR upper dưới 3% |
| G5 phục vụ | Pass trên Kaggle | Load/smoke/output/VRAM đạt; p95 tăng khoảng 20,2%, giới hạn 30% |

## Chỉ số paired

- 4.898 mẫu test phát triển, cùng mẫu V0/candidate; 1.350 old, 510 new, 3.038 OOD slice.
- Old macro-F1: V0 **98,378%** → candidate **97,148%**.
- New macro-F1, 17 intent bổ sung: **95,554%**.
- OOD F1: V0 **78,143%** → candidate **85,999%**; delta +7,856 điểm %,
  CI95% [+6,596; +9,113] điểm %.
- FPR95: **16,901%** → **18,384%**, tăng 1,483 điểm %, margin 2 điểm %.
- Known-FPR candidate: **2,150%**, Wilson upper **2,901%**, budget 3%.
- In-process FastAPI p95: V0 **564,86 ms**, candidate **679,11 ms**.
- VRAM peak **3,537 GiB**; invalid output 0; model load/API smoke đạt.

Prototype mới theo adapter candidate, threshold **0,10054290294647218**.
Đã kiểm lại công thức quantile budget 3% trên đúng 1.070 known validation theo
split hash, không có true OOS/future trong calibration. Timestamp xác nhận ngưỡng
được khóa trước test. Prepared hash, input hash và evidence hash đều khớp.

## Trạng thái model và giới hạn

MLflow training/evaluation run: `b7480ff47889401495cd659f9218305e`.
Candidate registry version **5**, trạng thái `development_pass`; champion vẫn
version **1 (V0)**. Không đổi alias champion hoặc triển khai Modal trong bước này.

Policy là prospectively locked development; `policy_frozen=false` phản ánh cơ chế
empirical freeze cũ chưa dùng, không có nghĩa đã thay gate sau khi xem test.
Test đã từng được đánh giá; không gọi đây là xác nhận độc lập hoàn toàn.
17 intent mới so với V0 đều có origin Stage 1. OOD reference dùng phạm vi đến
Stage 2; không so trực tiếp OOD F1 với đánh giá cũ chỉ có phạm vi Stage 1.

Candidate đủ điều kiện gate cho bước thử triển khai. Trước khi đổi model phục vụ,
cần đóng gói adapter + schema 107 intent + đúng detector/threshold mới, kiểm tra
trên Modal và chuẩn bị rollback V0. G5 hiện đo trên Kaggle, không chứng minh latency
Modal hoặc toàn bộ pipeline đã sẵn sàng chuyển champion.

Bằng chứng: `runtime/promotion/stage2-backlog-development/decision.json`,
`verification.json`, `evidence/`; output GPU tại `runtime/kaggle/stage2-paired-20260919/`.
Lịch theo dõi job đã tạm dừng; không gửi thêm GPU job hoặc push GitHub.

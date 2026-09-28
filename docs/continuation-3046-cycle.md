# Vòng retrain tại request 3.046

> Cập nhật 28/09/2026: stream đã hoàn tất 6.000 request. Xem [kết quả cuối và xử lý review pending](full-stream-completion.md). Các số liệu bên dưới là lịch sử tại thời điểm ghi.

> Cập nhật 27/09/2026: hệ thống đã tự promote v6 (117 intent), chạy tới 4.000
> và tự dừng coordinator. Xem [kiểm tra mới nhất](system-audit-20260927.md).
> Các mốc 3.548/EVALUATING bên dưới là lịch sử ngày 26/09.

Cập nhật 26/09/2026, 20:15 giờ Việt Nam. Coordinator đã tự xử lý reject tại 3.046,
nối stream tới 3.548 và gửi một vòng training/evaluation mới. Champion vẫn v5.

## Quyết định tại 3.046 (đã xử lý)

Vòng đầu đã đạt **DECISION_READY**; Kaggle evaluation COMPLETE.
Candidate **bị reject** tại G4 OOD; G1/G2/G3/G5 đều đạt. Champion vẫn v5,
quyết định reject được ghi vào lịch sử và stream đã tiếp tục tự động.

- Old F1: champion 95,843% → candidate 96,602%.
- New F1 (5 intent): 92,042%, cận dưới 95%: 88,310%.
- OOD F1: 85,683% → 83,222%, giảm 2,461 điểm phần trăm.
- Cận dưới delta OOD F1: −3,372 điểm phần trăm, không đạt mức tối thiểu −2.
- Đây là paired development evaluation, không phải xác nhận độc lập.
- Decision SHA256: `500f12ff792b069a8c1f1afcb5ab28b25d75069ff295f1484c3c00a528436b23`.
- API health/state và dashboard health HTTP 200; API thiếu token HTTP 401.
- Toàn bộ suite local: **130 tests passed**. Lần kiểm tra này không gọi inference GPU.
- Bản coordinator hiện tại tiếp tục sau quyết định; tự dừng app khi đạt horizon,
  hết giới hạn job hoặc cần can thiệp. Không đánh thức CPU vô hạn ở trạng thái kết thúc.

## Training đã hoàn tất

Kaggle: `trnhongxunlc/qwen3-stage2-s3046-20260924`, version 1.
Candidate: `candidate-20260921T015948-09bc12e4`.
Parent: champion registry v5, 107 intent, adapter hash khớp snapshot.
Đây là lần retrain thứ ba của chuỗi, chưa phải champion mới.

Snapshot có 28 mẫu mới thuộc 5 intent, 1.078 mẫu replay; candidate có 112 intent.
Protocol, hyperparameter và promotion gates không thay đổi.

| Chỉ số validation của checkpoint training | Giá trị |
|---|---:|
| Old-intent F1 | 97,462% |
| New-intent F1 | 97,326% |
| Harmonic F1 | 97,394% |
| Thời gian training | 959,17 giây |

Đây là validation trong training, không phải paired test và không đủ để promote.
`forgetting=0` trong bundle không chứng minh không quên; phải chờ so cặp với v5.
Artifact đã tải và kiểm tra tại `runtime/kaggle/s3046-20260924/qwen3_continual_bundle`.

## Điều phối online

App Modal `intent-cycle3046`, function `advance`, CPU, min_containers=0,
max_containers=1. Lịch mỗi 30 phút; không yêu cầu máy cá nhân còn bật.
Volume `intent-cycle3046-state` giữ artifact và state. Dict mutex ngăn hai writer;
khóa bỏ lại sau crash phải xử lý khi chắc chắn không còn writer.

1. Theo dõi job training đã gửi; tải bundle và xác minh candidate/parent/policy.
2. Dựng paired evaluation với champion hiện tại, detector champion giữ nguyên và
   candidate calibration 3%; lưu ý định gửi trước khi gửi Kaggle.
3. Nếu mất response khi gửi training/evaluation, chỉ đối chiếu job theo đúng ref;
   không tự push lại. Nếu không xác định được kết quả thì dừng để kiểm tra.
4. Tải bằng chứng, tính gates, xác minh decision thuộc đúng snapshot.
5. Reject: giữ champion, giữ review/accumulator, ghi payload thất bại và mốc cooldown;
   tạo checkpoint tiếp diễn. Không phát lại prefix.
6. Pass: triển khai candidate vào app riêng, kiểm tra parity và độ trễ, rồi cập nhật
   route/registry/pointer trong transaction lưu bền vững. Health lỗi sau chuyển route
   sẽ thử rollback. Lưu replay pool và lineage phục vụ vòng kế tiếp.
7. Replay tối đa 100 request mỗi tick; dừng chunk ngay khi policy yêu cầu retrain.
   Snapshot mới được gửi training một lần rồi quay lại bước 1.
8. Tự dừng **app coordinator** khi tới request 4.000, đạt giới hạn 2 job training
   bổ sung hoặc gặp lỗi cần xử lý. Volume, demo và model inference vẫn được giữ.

Giới hạn bổ sung: tối đa 1.200 lần dispatch inference trong journal chung (gồm
replay và kiểm tra phục vụ); không mở rộng sang Stage 3. Đây là giới hạn workload,
không phải cam kết chi phí 0 USD. Workspace billing limit là lớp kiểm soát riêng.
Lịch hiện tại dùng Modal Period 30 phút, không phải Prefect.

Mỗi request inference ghi DISPATCHING trước khi gọi GPU, COMPLETE sau kết quả.
Khởi động lại dùng lại kết quả COMPLETE; kết quả chưa rõ thì dừng, không gửi lại
mù quáng. Commit chưa chắc chắn giữ writer lock để tránh hai luồng ghi đè nhau.
Những tình huống này vẫn có thể cần người phục hồi, không tuyên bố chịu mọi lỗi.

Kaggle OAuth được giữ trong Modal Secret riêng, không trong source/image/Volume.
Nếu quyền truy cập hết hạn hoặc cần xác nhận tương tác, chuyển `NEEDS_ATTENTION`;
không né bước xác minh. Sau khi người dùng đăng nhập lại, cập nhật secret và phục
hồi phase từ trạng thái job thực tế trước khi tiếp tục.

## Lỗi triển khai đã xử lý

Bản đầu đọc protocol từ đường dẫn máy local ngay khi module được import trong
container, nên scheduler chưa khởi động và chưa tạo checkpoint/job evaluation.
Đã giới hạn dựng mount trong `modal.is_local()`; thêm kiểm thử import remote.
Đồng thời sửa vị trí credentials OAuth theo Kaggle 2.x thay vì legacy config dir.

## Triển khai và dừng lịch

```bash
INTENT_CYCLE_SCHEDULE=1 .venv/bin/modal deploy deploy/modal_cycle3046.py --env main
# Tạm bỏ lịch bằng thao tác vận hành, vẫn giữ Volume:
.venv/bin/modal deploy deploy/modal_cycle3046.py --env main
```

Khi terminal, coordinator commit state và nhả writer lock trước khi gọi stop app.
Đã kiểm thử thật cơ chế này trên app CPU riêng: app chuyển sang stopped.
Đã kiểm thử coordinator có quyền deploy/gọi/dừng app CPU con trên Modal; các app
kiểm thử được dừng sau khi xong. Không dùng credential mới trong source code.

## Bằng chứng tự nối stream ngày 26/09/2026

- Phase online lúc kiểm tra: **EVALUATING**, sequence **3.548**.
- Job `trnhongxunlc/qwen3-auto-807e6fe469bb45b3` training COMPLETE.
- Evaluation `trnhongxunlc/paired-auto-807e6fe469bb45b3` đã gửi; chưa có quyết định
  mới tại thời điểm ghi. Không gọi EVALUATING là hoàn tất.
- 3.548 prediction, 700 resolved review, 14 monitoring window, 0 pending cohort.
- So sánh dữ liệu: 3.046 prediction ban đầu không đổi; 600 review ban đầu không đổi.
  10 event trong phần cửa sổ cũ còn dang dở đã được review sau khi cửa sổ hoàn tất;
  chỉ review_status đổi, prediction/text/timestamp không đổi.
- Có thêm 502 prediction và 100 review; chỉ 1/2 job training bổ sung đã dùng.
- Checkpoint hash:
  `973c69ceddf9e0a7c6fc010a85b30146cdb56d9063d4849ca03af788a4e08cd2`.
- Bản sao kiểm chứng: `runtime/modal/cycle3046-local/online-3548/`, gồm state,
  SQLite, JSONL, accumulator và `verification.json`; sáu hash checkpoint đều khớp.
- Demo health HTTP 200, model `candidate-20260918T011955-1e8985b1` (champion v5).
- Toàn bộ suite **141 tests passed**, gồm health lỗi/response mất/rollback.
  Nhánh reject và nối tiếp đã chạy thật. Nhánh promote/rollback
  được kiểm thử mô phỏng; chưa có candidate mới pass để xác nhận promote thật.

Bộ điều phối online đã hoạt động khi máy cá nhân không chạy worker. Điều này không
có nghĩa mọi thực nghiệm hoặc toàn bộ luận văn đã hoàn tất.

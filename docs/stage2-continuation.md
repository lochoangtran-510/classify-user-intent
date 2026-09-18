# Tiếp diễn Stage 2 sau khi đóng Stage 1

## Policy đã khóa

Candidate `candidate-20260913T091311-75b24ac1` rejected vì
`G4_ood:paired_f1_delta_lcb`; V0 (`qwen3-v0-90`) tiếp tục champion.
Không tune thêm Stage 1. Calibration 3% chỉ áp dụng cho candidate tiếp theo,
không thay threshold của V0 đang phục vụ.

Bản khóa `configs/continual_stage2_lock.json` giữ nguyên nội dung và hash đã đăng ký.
Đây là policy đăng ký trước cho thí nghiệm phát triển tiếp diễn; không phải chứng
nhận freeze theo sensitivity có candidate pass. Các test Stage 2/3 từng được V0
đánh giá nên không gọi đây là kiểm chứng độc lập hoàn toàn.

- Window 250 request, review 50/window; cluster, random audit 25%, seed 42.
- Trả nhãn trễ 50 request; không lan truyền nhãn cluster.
- Readiness 5 mẫu train/intent, tổng 20; validation tối thiểu 10/intent.
- Traffic lower bound 5% hoặc max-wait 4 window; cooldown 1 window và 500 request.
- Replay 10 mẫu/intent champion, 25 OOS; khởi tạo từ champion.
- Candidate calibration dùng known quantile 3%, split hash một nửa/intent.
- G1–G5 không đổi; không tự recalibrate hoặc promote champion trong runner stream.

## Đã triển khai và kiểm tra local

Runner kiểm hash policy và nguồn, đối chiếu manifest V0, dữ liệu, embedding và
phiên bản thư viện của cluster. API nhận `continuation=true`, bắt buộc live GPU
và cluster20; không dùng batch Stage 1 thiếu prediction cho giai đoạn tiếp theo.
Cấu hình controller/training lấy từ bản khóa, không lấy override tùy ý của caller.

Nguồn: `runtime/modal/live/sessions/20260913T091311-75b24ac1`.
Preflight local khôi phục:

- 1.800 request đã xử lý, 350 review đã trả nhãn, 19 intent đang tích lũy.
- 50 request của cửa sổ chưa đầy; phiên thật này không còn cohort review chờ.
- Mốc retrain 1.800, số window liên tục, tuổi intent và payload candidate bị reject.

Phiên mới sao chép SQLite bằng backup và accumulator sang thư mục riêng; không
thay dữ liệu nguồn. DB phải khớp chính xác prefix stream, do đó hai câu nhập tay
trong database demo không được đưa vào. Review pending được tái dựng từ selection
và các review đã trả; không trả nhãn sớm khi chuyển phiên hoặc kết thúc phiên.

Tiếp tục từ **1.801**, đi nốt 200 request còn lại trước ranh giới 2.001. Không nhảy
thẳng đến 2.001 vì sẽ làm sai đồng hồ review/window. Dừng khi retrain trigger bật
hoặc đạt request 4.000. Không mặc định trigger sẽ bật ở một mốc cụ thể.
Controller chỉ nhận evidence, không nhận stage hoặc nhãn chưa đến hạn.

Chặn retry so sánh lại payload thất bại dưới cùng fingerprint policy hiện hành:
việc bỏ metadata sensitivity khỏi cấu hình không bị hiểu nhầm là có dữ liệu mới.
Đồng thời vẫn áp cooldown từ request 1.800. Snapshot lấy mọi intent confirmed,
chưa served, đủ readiness từ cả hai phiên; giữ nguồn review và parent V0.

Đã có regression test cho pending review, cửa sổ dở dang, không sửa nguồn, chống
retry, phát hiện hash/text thay đổi, và tạo snapshot có intent từ cả hai phiên.
Rollover khi promote đã giữ lại intent ngoài schema mới; runner này dừng ở snapshot,
không train hoặc promote.

## Cách chạy

Kiểm tra local, không gọi GPU:

```bash
python -m pipelines.preflight_stage2
```

Báo cáo: `runtime/protocols/stage2-runner-preflight/report.json`.
Trường `execution.ready_to_replay=false` trong bản khóa là trạng thái tại lúc đăng
ký ban đầu; không sửa lock để cập nhật tiến độ. Báo cáo preflight mới ghi trạng
thái tích hợp hiện tại và hash implementation. Local preflight không xác nhận
Modal đang hoạt động hoặc credential hiện tại hợp lệ.

Sau khi API/dashboard đã nạp code mới (Docker cần build/restart) và Modal sẵn sàng:
trên trang stream mở **Tiếp tục sang Stage 2 với policy đã khóa**, đặt tốc độ và
số request mới tối đa (tối đa 2.200), chọn **Chạy phiên tiếp diễn**.

Tương đương API `POST /stream/start`:

```json
{"mode":"live","review_strategy":"cluster20","continuation":true,"rate":1,"limit":2200}
```

Có thể dừng bằng nút hiện có. Mục này luôn xuất phát từ phiên Stage 1 đã khóa;
**chưa tự resume một phiên Stage 2 bị ngắt**. Không bấm chạy lại để nối phần dở dang:
đó sẽ là một thí nghiệm mới từ cùng prefix. Cần kiểm tra phiên bị ngắt trước.

Sau khi phiên hoàn tất, chạy `python -m pipelines.verify_stream_session <session>`
để kiểm tra nguồn, review trễ và snapshot. Runner lưu MLflow theo cơ chế cũ; nếu
MLflow lỗi thì artifact vẫn lưu local. Chưa gửi job train hoặc chạy đánh giá mới.

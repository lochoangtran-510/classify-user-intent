# Tiếp diễn sau promotion version 5

**Cập nhật 21/09/2026:** đã chạy GPU sau promotion đến **3.046**, tự dừng do policy
retrain; tổng **600 review**, snapshot **28 mẫu mới / 5 intent**, không gửi training.
Phiên bị ngắt tại 2.866 đã được xác minh và nối từ 2.867, không phát lại.
Xem [kết quả phiên và khôi phục](live-champion5-continuation.md).

Phần dưới ghi cấu hình và preflight **tại thời điểm chuẩn bị ngày 20/09**, trước
phiên GPU này. Champion vẫn là `candidate-20260918T011955-1e8985b1` (MLflow version 5).

## Điểm tiếp tục và policy

- Nguồn: `runtime/modal/live/sessions/20260918T011955-1e8985b1`.
- Giữ 2.542 request, 500 review đã trả nhãn; request tiếp theo là **2.543**.
- Dừng khi policy yêu cầu retrain hoặc hết mốc 4.000: tối đa 1.458 request mới.
- Giữ nguyên cluster review 20%, random audit, oracle trễ, retrain trigger,
  replay tối đa 10 mẫu/intent, calibration 3% và promotion gates trong protocol trước.
- Chưa phục vụ ba intent: calendar 2 mẫu, schedule_meeting 3, user_name 3.
  Các mẫu này giữ nguyên model nguồn và thời điểm review.
- Lock mới: `configs/champion_continuation_lock.json`; kiểm tra hash dữ liệu,
  bundle, manifest phục vụ và bằng chứng promotion trước mỗi lần chạy.
- Không dùng test hoặc oracle chưa đến hạn để tạo dữ liệu training.

## Cửa sổ đang dở khi đổi model

42 request V0 thuộc cửa sổ chưa đóng được giữ nguyên, không suy luận lại.
Khi cửa sổ đủ 250 câu, vẫn chọn review và trả nhãn đúng độ trễ, nhưng đánh dấu
`MODEL_TRANSITION`; không dùng cửa sổ trộn V0/champion để tính bằng chứng audit
hoặc kích hoạt retrain của champion mới. Các cohort V0 đang chờ cũng chỉ trả nhãn.
Cửa sổ hoàn toàn thuộc champion mới mới được đưa vào policy. Chuỗi cảnh báo và
cooldown được bắt đầu lại tại mốc promotion; tuổi intent dùng thứ tự toàn cục.

## Snapshot tiếp theo

Schema và model cha lấy từ champion version 5, kèm hash adapter. Replay pool
gồm training Stage 0 và 179 mẫu đã review dùng để học 17 intent vừa bổ sung,
phủ đủ 107 intent; không chỉ replay 90 intent V0. Snapshot mới lấy các mẫu
confirmed chưa được champion hỗ trợ, kể cả mẫu có nguồn V0, giữ nguyên provenance.
Không tự gửi Kaggle job, đánh giá hay promote.

## Chạy trên dashboard

Chọn **Tiếp tục stream với champion và policy đã khóa → Chạy phiên tiếp diễn**.
Phiên V0 batch hoặc phiên mới từ đầu bị chặn với champion mới. Nút Stop giữ
bằng chứng; nếu phiên đã tiêu thụ thêm request, cần chuẩn bị checkpoint tiếp
từ phiên đó trước khi chạy lại. Runner chặn việc âm thầm phát lại từ 2.543;
chưa hỗ trợ tự động khôi phục phiên bị ngắt sau promotion.

## Kiểm tra

- Preflight local đạt: `runtime/modal/champion5/continuation-preflight.json`.
- 105 kiểm thử đạt: review trễ qua promotion, cửa sổ trộn, provenance V0/V1,
  model cha trong quyết định, tránh dùng batch V0 cho champion mới.
- Bài kiểm thử dùng gateway giả để kiểm tra logic; không phải kết quả GPU mới.
- Kiểm thử bổ sung chặn phát lại sau khi phiên bị ngắt cũng đạt.
- Preflight trong API Docker đạt, gateway đúng champion và thư viện encoder
  khớp lock. API trả `enabled=true`, `continuation_only=true`, `status=IDLE`;
  dashboard health trả `ok`. Chưa bắt đầu phiên mới nên bộ đếm phiên hiện là 0;
  khi bắt đầu, runner khôi phục 2.542 request từ nguồn đã xác minh.
- Giới hạn: đây vẫn là thí nghiệm phát triển; không phải kiểm chứng độc lập.

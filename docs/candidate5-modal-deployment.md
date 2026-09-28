# Kiểm tra và chuyển candidate 5 sang Modal

Candidate: `candidate-20260918T011955-1e8985b1`, registry version 5.
Bộ model: `runtime/modal/candidate5`; manifest: `configs/modal_candidate5_manifest.json`.
App riêng: `intent-candidate5-inference`. V0 vẫn có bundle/app riêng để rollback.

Trước chuyển champion: `pipelines.check_modal_candidate5` chạy cùng 50 câu validation
cho hai model (40 old, 5 new, 5 true OOS). Đây là smoke/parity, không dùng để tune.
Yêu cầu: đầu ra hợp lệ, known label candidate khớp Kaggle, chênh score <0,005,
có ít nhất 40 cặp warm và p95 roundtrip candidate/V0 <=1,30. Cold start được loại
khỏi cả hai phía của một cặp. Không xem đây là benchmark tải đồng thời.
Plan được ghi trước khi gửi request; kết quả tại `runtime/modal/candidate5-check/`.
Không chạy lại để chọn lần có số liệu đẹp hơn. Nếu fail thì giữ V0.

Sau khi pass cần cấu hình API đúng adapter/schema/threshold, smoke qua API local,
sau đó mới đổi alias champion và lưu deployment pointer + bản cấu hình rollback.
Lịch sử stream/MLflow không bị xóa. Không coi runner Stage 2 đã khóa V0 là runner
cho champion mới; việc tiếp tục stream sau promote cần khôi phục trạng thái riêng.

## Kết quả triển khai ngày 20/09/2026

Đã promote registry version **5**, alias rollback **1**. API Docker và dashboard
đã xác nhận champion mới. App Modal `intent-candidate5-inference` giữ min_containers=0,
scale down sau 60 giây không request; app V0 đã dừng, artifact V0 còn nguyên.

- 50/50 known label khớp Kaggle; chênh score tối đa 0,0006343 <0,005.
- 49 cặp warm: p95 V0 1.126,88 ms; candidate 1.140,58 ms, tỷ lệ 1,0122 <1,30.
- API HTTP smoke trả `gas_type`, model candidate, đúng schema/ngưỡng;
  request cold start 51,64 giây (không gộp vào warm p95).
- MLflow run `b7480ff47889401495cd659f9218305e`, artifact `related/modal_serving`.
- Bằng chứng chuyển: `runtime/modal/candidate5-deployment/promotion.json`.
- Giữ 3 intent chưa served: calendar 2 mẫu, schedule_meeting 3, user_name 3,
  tại `runtime/modal/champion5/accumulator.json`; dữ liệu phiên cũ không sửa/xóa.

Khi vừa promote, replay controller V0 đã bị vô hiệu hóa để tránh chạy nhầm
schema/parent. Sau đó runner đã được nối với checkpoint cho champion mới;
xem [tiếp diễn sau promotion](champion5-continuation.md). Ngày 21/09, stream sau
promotion đã tự dừng ở 3.046 với 600 review; xem [kết quả GPU mới](live-champion5-continuation.md).
Inference nhập tay,
lưu sự kiện và monitoring/dashboard vẫn hoạt động. Chưa tự gửi job train.

## Rollback V0 nếu cần

1. Triển khai lại `deploy/modal_v0.py`, kiểm tra app V0 sẵn sàng.
2. Khôi phục `configs/modal_runtime.yaml` và `configs/docker_runtime.yaml` từ bản
   cùng tên tại `runtime/modal/candidate5-deployment/`.
3. Build/restart Compose với `compose.yaml` và `compose.modal.yaml`, smoke API V0.
4. Dùng `MLflowModelRegistry.promote_version("1")` và `DeploymentManager.rollback()`
   trên `runtime/modal/live/deployment/current.json`; xác nhận dashboard alias1.
5. Dừng app candidate nếu không dùng. Giữ toàn bộ artifact và dữ liệu để điều tra.

Không chỉ đổi alias MLflow: API chọn bundle từ cấu hình, nên phải khôi phục cả cấu
hình serving và restart. Quy trình rollback đã chuẩn bị nhưng chưa thực thi thử
đảo champion về V0. Không push GitHub trong bước triển khai này.

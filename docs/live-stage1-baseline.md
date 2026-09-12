# Kết quả nền: GPU thật → review trễ → policy → snapshot

Phiên `20260912T115811-ff2d88c5` đã hoàn tất ngày 12/09/2026 trong Docker, suy luận V0 + prototype detector trên Modal. Policy development giữ nguyên; giới hạn 2.000 câu Stage 1, tự dừng ở câu 1.300 do `RETRAIN_REQUEST`.

| Chỉ số | Kết quả |
| --- | --- |
| Request GPU thật | 1.300 |
| Review mô phỏng đã trả nhãn | 500: 375 discovery + 125 random audit |
| Kết quả review | 325 intent cũ, 69 OOS, 106 mẫu intent mới |
| Snapshot | 9 intent mới, 80 mẫu mới + 925 replay |
| Validation | 1.980 mẫu; không trùng ID hoặc văn bản với train/replay |
| Warm latency p50 / p95 | 1.011 / 1.375 giây |
| Cold start quan sát | 1 request; 35,73 giây cả lượt |
| Tổng thời gian phiên | 1391.45 giây |
| Throughput gồm cold start | 0.934 request/giây |
| Nhãn trả sớm / review ngoài tập đã chọn | 0 / 0 |

Review do oracle CLINC mô phỏng theo độ trễ arrival sequence, không phải người thật gán nhãn. GPU chỉ nhận văn bản; nhãn chỉ dùng khi review đến hạn. Các nhóm được chọn tại 250/500/750/1.000/1.250 và trả nhãn tại 299/545/800/1.050/1.300. Các mẫu chưa đủ điều kiện không được đưa vào snapshot.

Audit đã xác nhận hash policy không đổi, 1.300 event duy nhất đúng thứ tự Stage 1, nguồn gốc từng mẫu train từ review đã xác nhận, hash snapshot hợp lệ và champion V0 không đổi. Chưa chạy training hoặc promote. Không có lỗi cuối cùng trả về API; chưa kiểm tra riêng toàn bộ log hạ tầng Modal cho phiên này.

Đây là phát lại CLINC với suy luận trực tuyến, không phải traffic người dùng thật hoặc benchmark tải đồng thời. Review chiếm 38,46% tổng request phiên (budget 40% ở mỗi cửa sổ đầy đủ). Thời gian xử lý GPU cộng dồn 846.21 giây không phải thời gian GPU tính tiền; chưa đo chi phí hóa đơn.

MLflow run: `493703aac3eb41baab259a8c0fe76bfb`, tag `live_stage1_audit=passed`. Bằng chứng local: `runtime/modal/live/sessions/20260912T115811-ff2d88c5/verification.json`, `preflight.json`, `observed-progress.jsonl`, `summary.json` và `snapshot/`. MLflow đã lưu audit và manifest snapshot, không upload văn bản/nhãn từng request.

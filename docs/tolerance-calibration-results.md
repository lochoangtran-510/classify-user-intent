# Đối chứng calibration có độ bất định — 07/10/2026

## Kết quả chính

Không thay detector hiện tại. Trên năm fold development đã có, calibration bằng upper tolerance limit giảm báo nhầm known nhưng làm giảm recall pseudo-unknown từ **830/1.020 (81,37%) xuống 762/1.020 (74,71%)**, mất 68 câu, −6,67 điểm %. OOD F1 giảm ở cả năm fold. Không có bằng chứng tăng khả năng tiếp nhận intent.

| Fold | Recall pseudo: quantile → tolerance (%) | Wilson upper known-FPR (%) | OOD F1 (%) |
|---|---:|---:|---:|
| 1 | 80,48 → 75,71 | 2,95 → 2,05 | 87,80 → 86,55 |
| 2 | 86,67 → 82,86 | 3,10 → 2,51 | 90,51 → 89,47 |
| 3 | 78,00 → 68,00 | 2,92 → 1,88 | 87,05 → 83,07 |
| 4 | 86,00 → 77,50 | 3,21 → 2,03 | 90,39 → 87,45 |
| 5 | 75,50 → 69,00 | 3,49 → 2,63 | 84,86 → 82,41 |

Các câu pseudo xuất hiện đúng một fold; known và true OOS lặp giữa folds nên không cộng chúng để làm CI độc lập. Cận trên known-FPR dùng đúng hàm Wilson một phía 95% của code promotion. Qua riêng điều kiện này không đồng nghĩa qua G4 hoặc G1–G5.

Ở full bank, chỉ có known + true OOS: F1 tăng 80,67 → 83,93%, known báo nhầm giảm 21 → 15/1.020, OOS phát hiện giảm 48 → 47/50. Nếu chỉ nhìn F1 trên known + true OOS sẽ bỏ qua suy giảm pseudo-unknown. Đây là một kết quả giải thích được về sự đánh đổi, không phải cải tiến được xác nhận.

## Baseline và thiết kế

Rà soát bổ sung phát hiện quantile 3% đã được dùng trong protocol các vòng sau, và pseudo-unknown masking đã từng chạy. Báo cáo trước chưa ghi đúng điểm này; đã đính chính. Baseline của phép so sánh mới là **quantile 3% hiện có**, không phải tối đa F1 cũ ở vòng 1.800.

Hai nhánh dùng cùng adapter V1, ma trận khoảng cách, nhóm intent, ID calibration/audit và ngân sách nhãn. Mỗi fold cùng loại cột prototype, không sửa embedding, không cập nhật trọng số. Phương án mới chọn order statistic thấp nhất k sao cho `P[Binomial(n, 0.97) <= k-1] >= 0.95`, rồi threshold nằm ngay trên score thứ k để xử lý ties. Alpha 3% và confidence 95% lấy từ policy hiện có; không quét thêm alpha sau kết quả. Thứ hạng là 794/810 hoặc 804/820 ở folds, 999/1.020 ở full bank.

Công thức là upper tolerance limit dưới giả định IID; dữ liệu này phân tầng, đã tham gia chọn checkpoint và nghiên cứu trước, nên **không tuyên bố bảo đảm xác suất trên traffic thực**. Ngưỡng bảo thủ hơn không thể cải thiện AUROC hay tăng recall trên cùng score; phép thử đo mức đánh đổi để giảm vi phạm known-FPR.

Lock đã được lưu trước khi chạy kết quả mới tại `runtime/experiments/tolerance-calibration-v1/lock.json`; kết quả tại `results.json`. Lock/hash và input lineage được kiểm tra khi chạy. Không mở test trong script. Sai lệch parity lớn nhất 0,000467 nằm dưới tolerance cũ 0,005. Sai lệch số học này giải thích ngưỡng full-bank baseline tính từ ma trận khác nhẹ threshold đã lưu từ lần forward cũ; cả hai nhánh ở đây dùng cùng ma trận.

**Giới hạn của quy tắc screening:** lock yêu cầu recall không giảm ở mọi fold và tăng nghiêm ngặt ít nhất một fold. Với threshold bảo thủ hơn trên cùng score, tăng recall là bất khả thi; đây là tiêu chí viết quá chặt, không dùng `selected=false` làm bằng chứng khoa học riêng. Giữ nguyên lock để không sửa tiêu chí sau kết quả. Kết luận thực nghiệm dựa vào mức giảm recall và F1 quan sát được ở cả năm fold; kể cả bỏ yêu cầu tăng nghiêm ngặt, phương án vẫn không giữ được recall. Chưa thiết kế hay chạy lại một quy tắc lựa chọn khác.

## Chi phí, kiểm tra và phạm vi kết luận

Không thêm nhãn, không train, không gọi GPU inference. Tính toán từ đặc trưng có sẵn mất khoảng 0,102 giây CPU wall time trong hàm evaluate; không gồm startup/import và chi phí trích đặc trưng lịch sử. Không suy ra chi phí USD. Bốn kiểm thử đạt, gồm đối chiếu rank bằng phân phối Beta độc lập, kiểm tra ties, thiếu dữ liệu và logic giấu prototype.

Chưa tính old/new macro-F1 hoặc chạy lại toàn gate/latency cho detector mới, vì screening đã cho thấy mất recall ở cả năm fold. Không có promotion hay số intent mới tiếp nhận từ thí nghiệm này. Baseline stream vẫn là 27 intent mới thực sự được phục vụ; không thay quyết định reject lịch sử.

## Bước nghiên cứu tiếp theo

Không tiếp tục chỉnh ngưỡng trên test đã xem. Kết quả năm reject và thử nghiệm này hướng tới đo ảnh hưởng của representation/prototype trước khi quyết định đổi replay: cần episode mà các intent bị giấu chưa từng xuất hiện trong fine-tune/checkpoint selection/prototype fitting. Adapter V1 đang có không đáp ứng điều đó; chỉ giấu cột không tạo ra episode này. “Chưa học” ở đây chỉ nói về fine-tune trong benchmark, không thể chứng minh không xuất hiện trong pretraining nền.

Muốn làm đối chứng đúng cần chuẩn bị các adapter theo split intent development từ đầu, rồi giữ mỗi adapter cố định khi so calibration. Đây là công việc GPU tiếp theo, chưa được thực hiện hay tính vào kết quả hiện tại. Đánh giá cuối vẫn cần nguồn dữ liệu mới có provenance; không đổi seed của test đã xem rồi gọi là holdout độc lập. Không có bằng chứng đủ để quy lỗi riêng cho replay, và chưa thay mục tiêu huấn luyện.

Tái lập trên checkout có artifacts: `.venv/bin/python -m pipelines.compare_tolerance_calibration lock` rồi `evaluate`. Lệnh lock từ chối ghi đè thư mục đã có; evaluate từ chối ghi đè kết quả. Mã nghiên cứu nằm riêng, không sửa hàm calibration đã được hash trong protocol phục vụ.

# Phân tích kết quả hệ thống MLOps phân loại intent

Phân tích ngày 02/10/2026, dựa trên chuỗi thực nghiệm hoàn tất ngày 28/09/2026.
Số liệu được đọc lại từ quyết định và prediction evidence; confusion counts OOD và
F1 được tính lại, checksum bằng chứng của cả 7 vòng được đối chiếu. Đây là phân tích
hậu nghiệm, không thay policy hoặc chạy thêm candidate để cải thiện kết quả.

**Kết luận chính:** hệ thống thực hiện được quy trình cập nhật có kiểm soát, nhưng
khả năng đưa intent mới vào phục vụ còn hạn chế bởi chất lượng detector OOD. Kết quả
học phân loại intent mới khá tốt không đồng nghĩa toàn bộ model đủ điều kiện triển khai.

## 1. Phạm vi và cách đọc số liệu

Thực nghiệm dùng 6.000 request CLINC150 phát lại theo kịch bản, prediction từ Qwen3
QLoRA trên GPU thật, review bằng oracle trễ 50 request. Có 24 cửa sổ không chồng lặp,
250 request/cửa sổ. Đây không phải dữ liệu người dùng ngoài thực tế hoặc đánh giá
độc lập sau khi khóa toàn bộ thiết kế.

Old F1 và New F1 là macro-F1 của hai tập intent trong từng vòng; OOD F1 là binary-F1.
Delta là **candidate trừ champion trên cùng mẫu trong vòng đó**. Một điểm phần trăm
khác một phần trăm thay đổi tương đối. Khoảng tin cậy 95% dùng paired bootstrap 2.000
lần lấy mẫu, seed 42 theo policy đã lưu.

Scope đánh giá lần đầu tới Stage 1; các vòng 2.542–3.548 tới Stage 2; từ 4.295 tới
Stage 3. Tập old/new và tập intent chưa hỗ trợ cũng đổi theo candidate. Do đó không
nối các F1 tuyệt đối thành đường biểu diễn “model tốt dần qua thời gian”. So sánh có
ý nghĩa trực tiếp ở đây là champion–candidate trong cùng hàng, với phạm vi đã ghi.

## 2. Quy trình cập nhật đã vận hành đến đâu?

| Chỉ số | Kết quả và ý nghĩa |
|---|---|
| Stream | 6.000/6.000 request, hoàn tất đúng horizon |
| Retrain | 7 lần, không gồm train V0 và các nhánh development khác |
| Quyết định | 2 promote, 5 reject; không còn vòng đang chờ |
| Champion | 90 → 107 → 117 intent |
| Dữ liệu review | 1.200 được chọn, 1.150 trả nhãn, 50 pending |
| Thời gian train | 6.655,96 giây ≈ 110,93 phút cho 7 thao tác train |

Bằng chứng này hỗ trợ kết luận rằng pipeline đi hết vòng prediction → monitoring →
review → snapshot → train/evaluate → quyết định → tiếp tục stream. Nó không tự chứng
minh pipeline tốt hơn một hệ thống đơn giản hơn hoặc tối ưu về chi phí.

Tỷ lệ promote 2/7 ≈ 28,6% không nên gọi là “tỷ lệ thành công của hệ thống”. Candidate
không đạt gate được reject là hành vi đúng thiết kế. Đồng thời, 5 candidate bị reject
vẫn có chi phí train/evaluation và làm chậm việc hỗ trợ intent mới; không nên trình
bày mọi reject như một lợi ích không có đánh đổi.

## 3. Học intent mới và giữ kiến thức cũ

New F1 của các candidate nằm khoảng **92,04–97,12%**. Cận dưới New F1 thấp nhất khoảng
88,31%, cao hơn floor 70% trong policy. Tất cả 7 vòng đạt G3. Đây là bằng chứng mô hình
có thể phân loại những intent được đưa vào candidate khá tốt trên tập paired evaluation.
Không suy ra khả năng tổng quát hóa cho mọi intent chưa gặp hoặc cho tiếng Việt.

Tất cả vòng đạt G2 về intent cũ, nhưng **đạt gate không có nghĩa không suy giảm**.
Vòng 2.542 có Old F1 giảm 98,378% → 97,148%, delta −1,230 điểm %, khoảng tin cậy
[−1,971; −0,613]. Khoảng này hoàn toàn âm; có suy giảm trên phép đo này. Vòng vẫn
được promote vì cận dưới chưa vượt margin −2 điểm %, đồng thời các gate khác đạt.
Khoảng cách đến margin chỉ khoảng 0,029 điểm %, cần trình bày là sát giới hạn.

Vòng 3.548 có delta Old F1 +0,413 điểm %, CI [−0,408; +1,259]. Ước lượng điểm tăng
nhưng CI chứa 0, nên không kết luận cải thiện chắc chắn trên chỉ số này. Vòng 4.295
có delta Old F1 +0,565, CI [+0,087; +1,099], nhưng vẫn reject vì detector OOD suy giảm.
Các CI là theo từng phép so sánh, không phải bảo đảm thống kê chung cho nhiều vòng
thích nghi hoặc nhiều seed.

![Delta Old và OOD F1 trong từng vòng](figures/paired-deltas-6000.png)

Điểm là ước lượng delta; thanh ngang là CI 95%; đường nâu đứt ở −2 điểm % là margin
của G2/G4. Quyết định dựa trên cận dưới, không chỉ vị trí điểm. Màu thể hiện quyết định
chung G1–G5. Scope giữa các hàng khác nhau như đã nêu ở mục 1.

## 4. Vì sao cả 5 candidate bị reject?

Cả 5 lần reject đều liên quan G4 OOD, trong khi G1/G2/G3/G5 đạt. Như vậy, trong chuỗi
này, rào cản triển khai không phải không học được intent mới hoặc vi phạm gate giữ
kiến thức cũ; đó là chất lượng phân biệt câu trong và ngoài phạm vi.

| Trigger | Delta OOD F1 (điểm %) | CI 95% (điểm %) | Kết quả |
|---|---:|---|---|
| 1.800 | −1,817 | [−2,618; −1,039] | Reject |
| 2.542 | +7,856 | [+6,596; +9,113] | Promote |
| 3.046 | −2,461 | [−3,372; −1,613] | Reject |
| 3.548 | +0,333 | [−0,483; +1,148] | Promote |
| 4.295 | −2,898 | [−3,651; −2,142] | Reject |
| 4.798 | −3,107 | [−3,937; −2,318] | Reject |
| 5.541 | −2,604 | [−3,398; −1,831] | Reject |

Vòng 1.800 minh họa vai trò của độ bất định: mức giảm tại ước lượng điểm chưa tới 2
điểm %, nhưng cận dưới vượt mức suy giảm cho phép. Vòng 3.548 đạt gate OOD vì cận
dưới nằm trong margin, không phải vì đã chứng minh OOD F1 tăng có ý nghĩa thống kê.

### Phân tách lỗi từ prediction gốc

Trong bảng dưới, **bỏ sót OOD (FN)** là mẫu thực sự ngoài phạm vi nhưng detector nhận
là known; **báo OOD nhầm (FP)** là mẫu known nhưng detector từ chối. Số liệu được tính
lại trên cùng OOD slice trong mỗi vòng, không suy rộng thành số lỗi trên 6.000 request.

| Vòng | FN champion → candidate | FP champion → candidate | Nhận xét |
|---|---:|---:|---|
| 4.295 | 309 → 391 | 36 → 32 | Thêm 82 OOD bị bỏ sót dù FP giảm 4 |
| 4.798 | 281 → 366 | 36 → 35 | Thêm 85 OOD bị bỏ sót, FP gần như giữ nguyên |
| 5.541 | 230 → 288 | 36 → 42 | Cả FN và FP đều tăng |

Ở vòng 5.541, 58 FN tăng thêm gồm **17 true OOS** và **41 mẫu thuộc intent chưa hỗ trợ**.
Điều này cho thấy suy giảm không chỉ tập trung vào một trong hai nhóm OOD. Vòng này
còn tăng FPR95 từ 14,025% lên 16,705% (vượt margin tăng 2 điểm %) và có cận trên
known-FPR 3,072% vượt budget 3%.

Cần phân biệt FPR95 là tỷ lệ báo dương giả tại mức recall/TPR 95%, với known-FPR tại
threshold vận hành. Không dùng hai chỉ số này thay thế nhau. Việc mở rộng prototype,
thay đổi biểu diễn sau fine-tuning hoặc calibration có thể liên quan tới suy giảm,
nhưng dữ liệu hiện tại chưa cô lập nguyên nhân. Đây là giả thuyết cần thí nghiệm
riêng, không phải kết luận nhân quả từ confusion counts.

## 5. Vì sao kết thúc ở 117 thay vì 150 intent?

Champion phục vụ **117/150 = 78%** tổng intent; so với 90 intent ban đầu đã thêm 27.
Trong 60 intent mới của kịch bản, **27/60 = 45%** được đưa vào phục vụ. Đây là độ bao
phủ nhãn, không phải accuracy 78% hay 45%.

![Độ bao phủ intent và backlog](figures/intent-coverage-6000.png)

Toàn bộ 60 intent mới đều đã có ít nhất một review trả nhãn. Tuy nhiên, xác nhận được
intent, đủ mẫu để học, được train thành candidate và được champion phục vụ là bốn
trạng thái khác nhau. Champion cuối hỗ trợ thêm 18 intent origin Stage 1 và 9 origin
Stage 2; chưa phục vụ intent origin Stage 3.

Trong 33 intent chưa được phục vụ, 25 có ít nhất 5 mẫu confirmed, 8 còn dưới mức đó.
“Có ít nhất 5 mẫu” chỉ đạt điều kiện theo từng intent, chưa bảo đảm vượt các điều kiện
khác của policy hoặc gate. Candidate cuối đã train 18 intent mới nhưng bị reject,
nên không tính chúng vào 117 intent của champion.

Lần retrain cuối ở 5.541; từ đó đến horizon còn 459 request, ít hơn cooldown tối thiểu
500 request. Vì vậy không tạo thêm vòng chỉ để học hết backlog cuối stream. Kết quả
cho thấy sự đánh đổi: policy bảo vệ chất lượng phục vụ, đồng thời giới hạn tốc độ
mở rộng phạm vi. Chưa có đối chứng đủ để kết luận đây là điểm cân bằng tối ưu.

## 6. Ngân sách review và độ trễ nhãn

Ngân sách chọn review là 50/250 = 20% mỗi cửa sổ, tổng 1.200/6.000. Đây là giảm số
mẫu được chọn so với review tất cả, không phải bằng chứng giảm 80% thời gian hay chi
phí của người gán nhãn, vì oracle thay cho người thật và thời gian lao động chưa đo.

1.150 review đã trả gồm 874 discovery và 276 random audit. Mỗi cohort có 38 discovery
và 12 audit. Discovery ưu tiên tìm dữ liệu hữu ích nên không đại diện ngẫu nhiên cho
traffic. Không lấy tỷ lệ intent mới trong discovery hoặc toàn review làm tỷ lệ thực
trên stream mà không điều chỉnh cách lấy mẫu.

Policy yêu cầu tối thiểu 20 random-audit review cho ước lượng traffic, trong khi một
cửa sổ chỉ có 12. Đây là giới hạn thực sự của cấu hình: bằng chứng traffic từng cửa
sổ không đủ minimum của policy; các quyết định có thể dựa vào data readiness và
nhánh max-wait thay vì chứng minh traffic mới vượt ngưỡng. Muốn cải thiện phải thiết
kế nghiên cứu tiếp theo, không sửa ngưỡng sau khi xem kết quả của lần chạy này.

50 review cuối tương ứng 4,17% số mẫu được chọn. Cohort cuối đủ hạn ở request 6.045,
ngoài cutoff 6.000. Việc giữ pending là nhất quán với protocol, nhưng làm bằng chứng
review chưa bao phủ cohort cuối. Không ép nhãn sớm và không tự xem thời gian thực
trôi qua là tăng số request. Báo cáo phải giữ riêng selected/resolved/pending.

## 7. Chi phí và độ ổn định vận hành

Tổng 7 thao tác train khoảng 110,93 phút, không gồm train V0, tải model, queue,
paired evaluation, inference hay hóa đơn GPU. Chưa đủ dữ liệu tính ROI, tổng chi phí
USD hoặc chi phí trên mỗi intent được promote. Số mẫu snapshot tích lũy và có replay;
không cộng các snapshot như dữ liệu độc lập.

Hệ thống đã có bằng chứng giữ nguyên prefix, lưu lineage và dừng khi inference chưa
rõ kết quả ở 5.876. Sau đối chiếu, một lần retry được thực hiện và có biên bản. Đây
là phục hồi có can thiệp, không phải tự động chịu lỗi hoàn toàn; không chứng minh
exactly-once GPU execution. Lần kiểm tra ngày 02/10 xác nhận dịch vụ còn phục vụ được,
nhưng cold start khoảng 53 giây là điểm cần dự trù khi demo. Chi tiết và giới hạn
phép kiểm tra tại [báo cáo vận hành](system-audit-20261002.md).

## 8. Kết luận có thể bảo vệ và những điều chưa chứng minh

**Có bằng chứng hỗ trợ:** pipeline đi hết stream đã định; dữ liệu và nhãn có truy vết;
candidate được xử lý theo gate đã lưu; phạm vi champion mở rộng 90 → 117; các candidate
học intent mới tốt vẫn có thể bị từ chối khi detector suy giảm. G4 là rào cản quan sát
được trong 5 lần reject. Tuy nhiên, đây là kiểm chứng hành vi đúng policy, không phải
thí nghiệm độc lập chứng minh gate làm tăng lợi ích kinh doanh.

**Chưa có bằng chứng đủ:** QLoRA tốt hơn mọi baseline; replay là nguyên nhân duy nhất
giữ Old F1; clustering tốt hơn trên mọi giai đoạn; detector suy giảm do một cơ chế
cụ thể; production uptime/throughput/SLA; tổng quát hóa sang miền hoặc ngôn ngữ mới.
Một chuỗi thích nghi và bootstrap trên test không thay thế lặp nhiều seed hoặc holdout
độc lập. Theo dõi tỷ lệ OOD/low-confidence cũng không chứng minh mọi loại drift được
phát hiện. Threshold monitoring 8% trong lần chạy là development threshold khai báo,
không phải ngưỡng fit từ 100 stable windows trong cấu hình dự thảo.

Các so sánh review selector và replay/no-replay đã có ở thí nghiệm development khác
có thể trình bày riêng: [review clustering](review-clustering-experiment.md) và
[paired R0/R10](real-stream-experiment.md). Không gộp chúng vào 7 vòng live hoặc coi
là cùng tập so sánh với chuỗi cuối.

## 9. Cách trình bày đóng góp trong luận văn

Đóng góp phù hợp với bằng chứng hiện có là xây dựng và đánh giá một hệ thống MLOps
cho phân loại intent trong bối cảnh xuất hiện intent mới, có ngân sách review, trễ
nhãn và kiểm soát triển khai. Thực nghiệm cho thấy hệ thống có thể mở rộng phạm vi
phục vụ qua các vòng cập nhật, đồng thời từ chối những candidate không đạt yêu cầu
OOD mặc dù học intent mới tốt. Kết quả cũng bộc lộ giới hạn về tốc độ thích nghi,
độ phủ intent mới, độ mạnh của random audit và khả năng vận hành sau gián đoạn.

Hướng tiếp theo có căn cứ là phân tích detector/calibration và cân bằng audit budget,
đánh giá trên holdout/seed độc lập, bổ sung đo chi phí và tải. Đây là đề xuất nghiên
cứu tiếp, không phải công việc đã được thực hiện hoặc điều kiện để gọi lần replay
6.000 request hiện tại là hoàn tất.

Nguồn chính: [bảng kết quả đầy đủ](full-stream-completion.md),
`runtime/modal/audit-20261002/analysis-metrics.json`, các `decision.json` và
`evidence/ood_predictions.jsonl` tương ứng. Hình được dựng từ các ước lượng đã lưu;
không chạy lại bootstrap để chọn kết quả khác.

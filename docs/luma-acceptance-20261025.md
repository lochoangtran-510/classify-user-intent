# Bổ sung nghiệm thu local — 2026-10-25

Phạm vi yêu cầu: truy vết review, chỉ số vận hành và phục hồi Airflow khi task chết giữa lúc xử lý. Môi trường CPU/mock, dữ liệu demo mới, cùng host. Không thay champion đang phục vụ, chạy GPU, mở cloud hay nghiệm thu staging. Workspace có sẵn nhiều thay đổi chưa commit; xem commit nền, hash file và giới hạn bằng chứng trong [manifest](evidence/luma-20261025/manifest.json).

## Kết quả quan sát

| Kiểm tra | Kết quả | Bằng chứng |
|---|---|---|
| Toàn suite trên source cuối | **340 passed**, 2 subtests passed, không skipped/failure; 109,91 giây | [JUnit](evidence/luma-20261025/workspace-tests.xml) |
| Nhóm UI, lineage, metrics và recovery | **27 passed**; gồm đăng nhập operator, màn hình nghiệp vụ và hai process SIGKILL | [JUnit](evidence/luma-20261025/targeted-tests.xml) |
| Ruff, kiểm tra whitespace diff, dependency check | Pass local | Lệnh tái lập bên dưới |
| Review → snapshot → candidate → pointer/rollback | Một proposal dù retry; một review đã xác nhận; một training membership khớp ID/label/checksum; hai candidate; rollback về version 1; prediction và kết quả nghiệp vụ gốc không đổi | [Lineage và vận hành](evidence/luma-20261025/lineage-operations.json) |
| Coverage audit | `TRACKED`: 1 mẫu train nối review; 1 replay + 2 validation là nguồn ngoài, giữ unlinked; không suy ra từ nội dung tương tự | Cùng báo cáo trên |
| Airflow SIGKILL sau submit train | Attempt 1 failed, scheduler phát hiện zombie; attempt 2 success; đúng 2 job giả, 2 registry version và quay về baseline | [Airflow recovery](evidence/luma-20261025/airflow-recovery.json) |
| Airflow SIGKILL sau submit evaluate | Cùng kết quả; hash của job tại thời điểm kill không đổi sau retry; snapshot đầu vào không đổi | Cùng báo cáo Airflow |
| Ba DAG trên Airflow/Postgres riêng | Hai lifecycle run + audit + backup đều success, tổng 4 DagRun; không bật lịch | Cùng báo cáo Airflow |

Airflow 2.11.0, LocalExecutor; image đã thử là `sha256:d42d0297937582d579fbcb969a52dcd2d6c5ae10b018f7ca1290e8714e9faed3`. Task bị SIGKILL ngay sau khi job giả đã lưu, trước reconcile và trong lúc còn giữ khóa cycle. Bằng chứng Airflow gồm marker checkpoint, task-instance history failed, scheduler zombie detection và retry success. Logging mức WARNING không có dòng INFO ghi exit code; không gán exit code giả cho report Airflow. Hai test subprocess riêng xác nhận exit thực tế là `-SIGKILL` và khóa được giải phóng. Không thay các tín hiệu kill bằng exception giả.

Các container riêng của đợt thử đã dừng sau khi xuất evidence; DB metadata, logs và workspace demo được giữ để kiểm tra lại. Metadata DB không phải DB nghiên cứu. Hai manifest train/eval khác nhau được pin riêng; collector xác minh checksum input/job không đổi trong từng chu kỳ.

## Những thay đổi đã bàn giao

**Truy vết:** bảng lineage bền vững trong SQLite, migration thêm bảng khi initialize; kiểm tra checksum và review trước khi đăng ký snapshot, nhập lại cùng manifest không nhân đôi. Snapshot builder, live stream và orchestrator được nối vào cơ chế này; CLI builder có `--lineage-database`. Candidate phân biệt theo run ID; lịch sử promotion/rollback ghi riêng, không suy diễn từ alias champion hiện tại. Màn hình nhân viên và dashboard review hiển thị các bước, người duyệt khi có audit, split, hash, candidate và lịch sử pointer. Quyền xem đối tượng được giữ nguyên; khách hàng không nhận lineage nội bộ. Mẫu validation không được gọi là đã train.

**Vận hành:** endpoint operator và màn hình “Chỉ số vận hành”; inference success/error và histogram được lưu trong DB, không cộng lại cho cached retry. Bổ sung quan sát SQL/commit/rollback/errors/busy, kích thước DB/WAL; số intake, hoàn tất/hủy/pending, tỷ lệ chọn lại/cần nhân viên và thời gian xử lý theo domain; routing, pending review age, turnaround, review 24 giờ, bất đồng proposal và coverage snapshot. Số liệu không chứa raw text, user ID hay request ID làm nhãn. Báo cáo ghi mẫu số, đơn vị và phạm vi thời gian.

**Phục hồi:** checkpoint train/eval và phép thử SIGKILL có kiểm soát trong DAG CPU/mock, test subprocess độc lập, collector kiểm tra dữ liệu bền vững và lịch sử attempt. Lần retry tiếp nhận reference đã có; không sinh lại job để làm DAG success. Các kịch bản lost-response, lock conflict, thiếu artifact và crash sau promotion trước đây tiếp tục pass.

## Trạng thái theo spec và giới hạn

- **M1 / AC-06, AC-09:** đã có luồng lineage và báo cáo nghiệp vụ trên fixture local. Chưa đo hành vi/tỷ lệ hoàn tất trên người dùng thực. `NO_RECORDED_MEMBERSHIP` chỉ nói về snapshot đã đăng ký; không backfill hoặc tuyên bố biết lịch sử toàn bộ snapshot nghiên cứu.
- **M3 / OPS-001:** đã bổ sung số đo local nêu trên. HTTP/SQL vẫn theo từng tiến trình; inference counters chỉ từ khi instrumentation được cài, có thể mất observation nếu tiến trình chết trước lúc ghi. Queue time và backup-age tự động chưa có; exporter tập trung, tracing phân tán, retention, DB-full/host-loss và release/rollback hai image thật vẫn chưa nghiệm thu. Lịch sử pointer không phải bằng chứng container staging đã phục vụ.
- **M4 / AC-18, AC-19, ORC-001–005:** đã đóng phần còn thiếu **task/worker process kill và tự phục hồi trên LocalExecutor local**. Ba DAG manual CPU/mock có lịch sử chạy; scheduler restart đã có bằng chứng ngày 24/10, lần này bổ sung kill giữa submit/reconcile. Không suy ra độ bền khi mất host, Celery/Kubernetes worker hoặc chạy nền dài ngày. `schedule=None` đúng phạm vi spec.
- **M0/M2:** CI GitHub, scan/required checks, nhà cung cấp đăng nhập, HTTPS/cookie/logout và môi trường staging chưa được làm trong đợt này. M5–M7 không thay đổi.

SQLite và file pointer/registry là các kho riêng: nếu tiến trình chết sau khi pointer đã đổi nhưng trước khi lưu lineage DB, phải reconcile theo artifact. Không ghi trạng thái “đã triển khai” khi chưa có bằng chứng. Các thao tác trực tiếp ngoài orchestrator không tự sinh audit lineage.

## Tái lập

```bash
.venv/bin/ruff check --config pyproject.toml src apps pipelines tests deploy
git diff --check
.venv/bin/python -m pip check
.venv/bin/pytest -q -ra --junitxml=docs/evidence/luma-20261025/workspace-tests.xml
.venv/bin/python -m pipelines.luma_local_evidence \
  --workspace runtime/lineage-demo-new --output docs/evidence/lineage-demo-new.json
```

Các test bất đồng bộ cần môi trường cho phép đánh thức event loop giữa các thread. Sandbox của phiên này làm các test chờ ở event loop; chúng được dừng và chạy lại ngoài sandbox với dữ liệu tạm, không sửa test để né lỗi.

Hướng dẫn UI, định nghĩa tỷ lệ, import snapshot và từng lệnh Airflow nằm trong [hướng dẫn hiện thực](luma-implementation.md). Collector Airflow yêu cầu các run `kill-train`, `kill-eval`, audit và backup đều success; không đổi tên run nếu muốn dùng collector này nguyên trạng.

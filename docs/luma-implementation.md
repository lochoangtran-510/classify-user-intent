# Triển khai Luma theo spec 0.1

Bản triển khai giữ HTML/JS/CSS + FastAPI cho người dùng, Streamlit cho nhân viên. Không thay champion, detector hoặc dữ liệu nghiên cứu. Hai handler M5 `distance` và `repeat` đã bật với [bằng chứng local](luma-m5-20261025.md). Phạm vi cloud/vLLM theo [lộ trình hiện hành](../spec/06-acceptance-roadmap.md).

## Chạy local

```bash
mkdir -p runtime/support-demo
docker compose -f compose.assistant.yaml up --build --detach --wait
```

Web ở `http://127.0.0.1:8002`, staff ở `http://127.0.0.1:8502`. Image assistant có dependencies cho giao diện/gateway; image MLOps đầy đủ vẫn dùng Dockerfile cũ. Local có profile giả và classifier mock. Metadata phân biệt backend đang chạy với 117 nhãn champion tham chiếu, 30 handler và 10 domain.

## Hợp đồng đã bổ sung

- Intake: khóa bền vững theo người dùng, giới hạn mặc định 20 yêu cầu mới/phút và 2 inference đồng thời. `LUMA_INTAKES_PER_MINUTE`, `LUMA_CONCURRENT_INFERENCE` cấu hình được. Retry receipt có sẵn không tiêu quota mới. Lease và quota nằm trong SQLite, dùng được qua nhiều process cùng host; hết lease không cam kết GPU chỉ chạy một lần.
- Mọi response lỗi của API có `detail`, `code`, `request_id`; đang xử lý có `Retry-After: 1`, vượt quota có `Retry-After: 60`. Body giới hạn 64 KiB trước inference, kể cả chunked. HTTP 422 bỏ trường input/context nhạy cảm khỏi chi tiết lỗi.
- Activities/tickets: gọi không có tham số vẫn nhận list cũ; `?limit=50&cursor=...&q=...&status=...` nhận `{items,total,next_cursor}`. Giới hạn 1–100, sắp xếp thời gian + ID, cursor gắn với quyền/bộ lọc và mốc trang đầu. Web và staff đã dùng phân trang. Không bảo đảm snapshot xuyên cập nhật/xóa đồng thời; trên snapshot ổn định không bỏ sót hoặc lặp ID.
- Activity feedback và ticket classification nhận `Idempotency-Key`, trả thêm `proposal` gồm ID/review ID/trạng thái. Client cũ không gửi khóa dùng fingerprint của đối tượng + payload làm unique operation tương đương. Staff tạo khóa ổn định. Receipt được lưu cùng proposal/review/audit; retry trả receipt ban đầu.
- `assistant_selections` lưu gợi ý ban đầu, lựa chọn thực, nguồn `MODEL_SUGGESTION`/`USER_SELECTION`, catalog và actor. `selection_source` là trường tùy chọn để giữ tương thích. Không ghi đè prediction.
- Review hoàn tất cập nhật trạng thái proposal; chưa tự đưa vào snapshot/train. Core ghi reviewer audit khi danh tính đã được xác thực. Audit nền đánh dấu membership dataset `NOT_TRACKED`, không suy đoán đã train.
- `GET /ready`: kiểm tra khả năng ghi DB bằng giao dịch rollback, tương thích bundle/catalog và khả năng nhận thủ công; không gọi GPU. DB lỗi trả 503; inference degraded vẫn trả 200 khi nhận thủ công được. Có thể tắt riêng inference bằng `LUMA_INFERENCE_ENABLED=0`.
- `X-Request-ID` được kiểm tra hoặc tạo mới; intake có liên kết tới correlation ID. HTTP metrics theo route mẫu/status, không dùng text hoặc user ID làm nhãn. `GET /assistant/api/operations` chỉ dành cho operator có `operations:read`; metrics hiện trong bộ nhớ theo process, chưa có exporter tập trung.

## Gateway xác thực trước staging

Nhà cung cấp chưa được chọn. Adapter dùng OAuth token introspection qua HTTPS theo [RFC 7662](https://www.rfc-editor.org/rfc/rfc7662.html), kiểm tra `active`, `iss`, `aud`, `exp`, `sub` trên mỗi lần gọi. Role/email do client hoặc provider đưa vào không tự cấp quyền; backend dùng mapping chủ thể/quyền đã được operator duyệt.

Dùng `configs/gateway_policy.example.json` làm mẫu và lưu bản thật ngoài repository/image. Secret lấy từ file mount hoặc biến môi trường được chỉ định. Khai báo `LUMA_GATEWAY_CONFIG` cho cả Assistant và core API. Môi trường ngoài allowlist local/CI thiếu cấu hình sẽ không khởi động; demo login luôn bị chặn khi gateway bật hoặc môi trường là staging.

Với chế độ bearer gateway cũ, gateway phía trước web phải tự thực hiện đăng nhập/logout với provider, quản lý cookie HTTPS `Secure`/`HttpOnly`/`SameSite`, bảo vệ CSRF, loại header danh tính do client tự gửi và chuyển bearer token tới backend qua kênh riêng. Backend kiểm tra Origin theo `public_origin`, CSP và token. Chế độ này không tự thực hiện OIDC login. Staff hỗ trợ bearer token được cấp qua gateway; dashboard MLOps hiện hữu cần truyền credential hoặc đặt sau gateway trước khi mở truy cập.

Assistant/staff nay có thêm [chế độ OIDC trình duyệt và HTTPS](luma-m6-auth.md) qua `LUMA_OIDC_CONFIG`, thay thế bearer gateway cho hai giao diện này. Đã kiểm thử local; chưa cấu hình provider/hostname thật. Hai chế độ không được bật đồng thời. Core API/dashboard tiếp tục dùng cơ chế xác thực riêng.

Agent được giới hạn `owners` cho hoạt động và `departments` cho ticket; `*` là cấp toàn bộ một cách tường minh. Reviewer/operator không tự có quyền đọc hồ sơ. Core bảo vệ events/review/model/stream/predict theo scope; khóa `/predict` được namespace theo danh tính. Không cấp `models:promote` cùng quyền operator đọc chỉ để tiện demo. Đây là một tổ chức demo, chưa có tenant isolation.

Runtime thật cần `LUMA_MODEL_MANIFEST_SHA256`, version/schema/label set khớp catalog và threshold. Lỗi cấu hình runtime vẫn giữ kho nghiệp vụ để nhận thủ công, readiness báo degraded. Gateway Modal tiếp tục kiểm tra manifest và danh tính artifact từ response. Chưa có bằng chứng benchmark hay chất lượng bằng model thật trong đợt này.

## Backup và phát hành

`python -m pipelines.luma_ops backup --source ... --destination ... --release ...` dùng SQLite backup API, gồm WAL. `restore --backup ... --destination ...` chỉ nhận đích trống, xác minh checksum, integrity, foreign key và hash/số lượng từng bảng, bao gồm receipt/audit/session. Backup/report tạo mới, quyền file hạn chế; không dùng restore để rollback code.

`ApplicationReleaseManager` và `python -m pipelines.luma_release` chuẩn bị manifest từ đúng image digest + bằng chứng smoke, khóa các file model/config, ghi ý định trước deploy, kiểm readiness và quay về image trước khi thất bại. `compose.release.yaml` không có build, dùng volume dữ liệu cố định và model mount chỉ đọc. Chuẩn bị manifest bằng:

```bash
python -m pipelines.luma_release prepare --image sha256:<image-id> \
  --evidence reports/image-evidence.json --metadata release-metadata.json \
  --model-file <app-config> --model-file <catalog> --model-file <serving-manifest> \
  --output release.json
```

Operator chọn đích và khai báo các biến `LUMA_DEPLOY_CONFIG`, `LUMA_GATEWAY_POLICY`, `LUMA_GATEWAY_SECRET_FILE`, `LUMA_DEPLOY_DATA`, `LUMA_MODEL_DIRECTORY`, cùng checksum bundle nếu dùng model thật. Duyệt metadata/config/image trước khi chạy `activate --manifest ... --ledger ...`; `rollback --ledger ...` chỉ đổi code, không phục hồi DB về quá khứ. Không có staging được chọn trong đợt này nên chưa chạy CD trên một đích thực. Policy branch protection, environment approval và thông tin release phải cấu hình ở repository/đích triển khai.

CI build một image cho core/assistant, chạy HTTP smoke, xuất OpenAPI, digest và image archive; có scan secret và vulnerability image. Workflow tồn tại chưa chứng minh đã pass GitHub/scanner. Source export và test local báo rõ các test cần artifact nghiên cứu bị skip. Không thêm checkpoint vào image hoặc tải weights để làm CI pass.

## Airflow CPU/mock

```bash
python -m pipelines.luma_ops prepare-demo --workspace runtime/luma-airflow-demo
docker compose --env-file runtime/luma-airflow-demo/airflow.env -f compose.airflow.yaml up --build -d scheduler webserver
```

Airflow 2.11.0/Python 3.12 và Postgres 16.14 được khóa digest. Postgres metadata, logs và workspace demo riêng; mạng nội bộ, không credential GPU/cloud. Webserver chỉ bind localhost:8083. Secret local sinh ngẫu nhiên, lưu trong `airflow.env` quyền 0600, không xuất trong report.

Ba DAG `review_backlog_audit`, `backup_restore_check`, `mlops_lifecycle_mock` không có lịch, `catchup=False`, `max_active_runs=1`, parallelism 2, retry hữu hạn và timeout. Bật DAG rồi trigger thủ công qua UI/CLI. XCom chỉ giữ đường dẫn/hash. Run key lưu manifest lần đầu; retry không đọc input “latest”. Artifact và ledger nằm trong workspace, có khóa theo cycle, dùng lại `advance_cycle`, quality gate và registry local trong vùng mock. Submit giả có reference cố định; mất response thì reconcile, trạng thái không xác định thì `NEEDS_ATTENTION`.

Có thể thử failure/retry bằng conf `{"inject_failure_once":true}` cho lifecycle DAG. Tác vụ thất bại sau khi lưu state và thành công ở lần retry. Đây là fault injection của mock, không gửi job thật. Không gắn lịch audit/backup vào DB nghiên cứu. Chưa có reminder delivery worker.

Dừng môi trường thử bằng `docker compose --env-file ... -f compose.airflow.yaml down`; chỉ thêm `--volumes` khi chắc metadata thử không còn cần. Báo cáo restore ghi tuổi snapshot và thời gian phục hồi; RPO 24 giờ chưa được cam kết vì chưa có lịch backup hằng ngày.

## Khi có sự cố

| Dấu hiệu | Kiểm tra và phục hồi |
|---|---|
| `UNAVAILABLE`/inference degraded | Xem readiness operator, checksum/model/schema/catalog; giữ thủ công, retry với cùng key; không đổi threshold |
| DB locked/full, 503 | Giữ nội dung và key; xem dung lượng/quyền/nguồn ghi; không xóa receipt để “gỡ lỗi”; restore vào kho mới trước |
| 401/403 | Đăng nhập lại qua gateway hoặc refresh CSRF local; kiểm tra scope/mapping; không tin header role tự gửi |
| 409 version/transition | GET trạng thái mới; không tăng version rồi tự lặp ghi |
| DAG chờ/NEEDS_ATTENTION | Đọc run/cycle ledger và remote ref; không submit lần hai nếu chưa xác định được lần trước |
| Release không ready | Dừng release, dùng image trước đã được kiểm thử; giữ volume và bundle; kiểm tra receipt mới sau rollback |

Log nội dung, retention, lịch backup và phạm vi người thật cần chốt trước staging. Metrics HTTP hiện chưa thay thế tracing/monitoring tập trung; chưa tự công bố SLA hay các mốc M2/M3 hoàn tất.

## Bổ sung local 2026-10-25: review lineage và vận hành

Màn hình nhân viên hiển thị chuỗi **đề xuất → quyết định review → snapshot → candidate → lịch sử pointer triển khai** ngay trong hồ sơ được phép xem. Dashboard model có cùng màn hình cho mẫu đang chờ và 50 review gần đây. API `GET /reviews/{event_id}/lineage` dùng quyền `reviews:read` hiện có. Khách hàng không nhận lineage nội bộ trong response hoạt động/phiếu.

`dataset_snapshots` lưu manifest và SHA256; `dataset_membership` lưu split, sample/event/review ID, nhãn và thời điểm review tại lúc nhập snapshot. Chỉ nối bằng ID chính xác. Mẫu đã tồn tại trong DB phải được review và khớp nhãn/nội dung trước khi nhập; sai checksum hoặc sai nhãn làm rollback toàn transaction. Mẫu từ nguồn ngoài có ID không tồn tại được giữ là **unlinked**, không tự suy ra review từ nội dung. Membership validation được tách khỏi train/replay. `NO_RECORDED_MEMBERSHIP` nghĩa là không tìm thấy trong các snapshot đã đăng ký, không khẳng định mẫu chưa từng xuất hiện trong dữ liệu lịch sử.

Snapshot builder nhận `repository=` khi chạy trong ứng dụng; live stream và orchestrator tự đăng ký manifest đã xác minh. CLI `pipelines.build_continual_snapshot` nhận thêm `--lineage-database /path/to/app.db`. Các pipeline nghiên cứu độc lập không truyền repository vẫn tạo artifact như cũ và không tự sửa DB ứng dụng. Không backfill dữ liệu nghiên cứu bằng fuzzy match. Candidate được nối bằng `run_id` (không chỉ version dễ trùng giữa registry); promotion/rollback được ghi sau khi cập nhật pointer thành công. Đây là lịch sử thao tác pointer của cơ chế triển khai hiện tại, chưa xác nhận image đã phục vụ trên staging. Thao tác sửa registry/pointer ngoài orchestrator không tự có lineage; nếu tiến trình chết giữa cập nhật pointer và ghi DB, operator phải reconcile bằng artifact trước khi kết luận.

Trong workspace nhân viên, chọn **Vận hành demo** (`operator-demo`) để xem **Chỉ số vận hành**. Tài khoản này chỉ được seed khi bật demo login local. Gateway thật vẫn yêu cầu role OPERATOR và scope `operations:read`. Endpoint `/assistant/api/operations` trả thêm:

- Inference: histogram thời gian gọi gateway và số success/error được cộng bền vững trong SQLite; cached retry không tăng số lần gọi. Prediction đã lưu được nhóm theo model/schema và warm/cold/unknown, kèm mean gateway/server time và OOD riêng. Queue time ghi rõ chưa đo; admission hiện từ chối quá concurrency thay vì có hàng đợi inference bền vững. Telemetry lỗi không tự retry model hoặc che lỗi inference. Tiến trình bị kill trước khi ghi observation có thể thiếu count.
- DB: thời gian execute theo loại thao tác, errors, busy/locked, commit/rollback, kích thước DB/WAL. Các quan sát SQL và HTTP tính từ lúc tiến trình khởi động; thời gian fetch toàn result không nằm trong SQL execute. Chưa có exporter tập trung hoặc backup-age tự động.
- Nghiệp vụ theo domain: intake, hoàn tất, pending, hủy, chọn lại, cần nhân viên, p50/p95 thời gian xử lý và tuổi phiếu đang mở; tỷ lệ kèm số đếm/mẫu số, mẫu số rỗng trả `null`. Domain dùng chức năng đã thực hiện, rồi luồng thẻ đã chọn, rồi routing; không rõ thì `unassigned`.
- Review: backlog, tuổi chờ, turnaround, số hoàn tất 24 giờ, đề xuất/bất đồng và số event đã review đi vào train/replay. Audit của DAG thay `NOT_TRACKED` bằng trạng thái coverage và membership theo split; DB cũ chưa có schema trả `LEGACY_SCHEMA`.

“Hoàn tất” là hoạt động DONE/ACTIVE/CONFIRMED hoặc phiếu RESOLVED/CLOSED. Đơn nghỉ phép PENDING và hoạt động CANCELLED không tính hoàn tất. Đây là hoàn tất luồng tạo/xử lý trong demo, không có nghĩa reminder đã gửi thông báo. Thời gian xử lý tính từ intake đến tạo hoạt động hoặc lần resolve phiếu đầu tiên, gồm thời gian người dùng nhập/chờ. Tỷ lệ chọn lại dùng số intake có selection đã commit làm mẫu số; tỷ lệ hoàn tất/cần nhân viên dùng toàn bộ intake. Không suy ra accuracy từ các tỷ lệ này.

Chạy lại bằng chứng API/lineage trên thư mục **mới** (chỉ FakeTrainingBackend, registry và pointer nằm trong thư mục đó):

```bash
.venv/bin/python -m pipelines.luma_local_evidence \
  --workspace runtime/lineage-demo-new \
  --output docs/evidence/lineage-demo-new.json
```

## Drill Airflow: task bị SIGKILL giữa submit và reconcile

DAG `mlops_lifecycle_mock` nhận conf `{"kill_after_submit":"train"}` hoặc `{"kill_after_submit":"eval"}`. Chỉ lần thử đầu tiên tự gửi SIGKILL vào chính tiến trình task, ngay sau khi job giả đã được ghi bền vững, trong lúc vẫn đang giữ khóa cycle. Không phải ném exception sau khi hoàn tất lifecycle. Lần retry không inject lỗi nữa và phải tiếp nhận đúng reference đã có. Chỉ dùng với workspace CPU/mock cô lập; ba DAG vẫn `schedule=None`.

Ví dụ tái lập (chờ từng run thành công trước khi sang bước tiếp theo):

```bash
.venv/bin/python -m pipelines.luma_ops prepare-demo --workspace runtime/recovery-new
docker build -f deploy/airflow/Dockerfile -t luma-airflow:local .
docker compose --env-file runtime/recovery-new/airflow.env -p recovery-new -f compose.airflow.yaml up -d scheduler
docker exec recovery-new-scheduler-1 airflow dags unpause mlops_lifecycle_mock
docker exec recovery-new-scheduler-1 airflow dags trigger mlops_lifecycle_mock --run-id kill-train --conf '{"kill_after_submit":"train"}'
```

Sau khi `kill-train` success, thêm trường `"recovery_drill": "eval"` vào `runtime/recovery-new/inputs.json` để tạo manifest mới; không sửa snapshot DB hoặc input đã pin dưới `runs/`. Nếu dùng lại cùng manifest, lifecycle đã hoàn tất sẽ được đọc lại và không chạy checkpoint kill lần nữa.

```bash
docker exec recovery-new-scheduler-1 airflow dags trigger mlops_lifecycle_mock --run-id kill-eval --conf '{"kill_after_submit":"eval"}'
docker exec recovery-new-scheduler-1 airflow dags unpause review_backlog_audit
docker exec recovery-new-scheduler-1 airflow dags trigger review_backlog_audit --run-id updated-audit
docker exec recovery-new-scheduler-1 airflow dags unpause backup_restore_check
docker exec recovery-new-scheduler-1 airflow dags trigger backup_restore_check --run-id updated-backup
```

Sau khi tất cả run success, xuất report có kiểm tra invariant (lần đầu failed, scheduler phát hiện zombie, lần hai success, checksum job giữ nguyên, đúng hai job/train+eval, hai version/baseline+candidate và rollback về baseline):

```bash
.venv/bin/python -m pipelines.luma_airflow_evidence --workspace runtime/recovery-new \
  --project recovery-new --output docs/evidence/recovery-new.json
docker compose --env-file runtime/recovery-new/airflow.env -p recovery-new -f compose.airflow.yaml stop
```

Collector đọc metadata Postgres và chỉ xuất bằng chứng trạng thái từ scheduler log, không xuất cấu hình, token hay toàn bộ log. Với LocalExecutor, “worker” được kiểm thử là tiến trình thực thi task trên cùng host; chưa kiểm thử Celery/Kubernetes worker, mất host hoặc chạy nền dài ngày. Nếu job reference không xác định, phải giữ `NEEDS_ATTENTION` và điều tra, không tạo submit mới để làm run xanh.

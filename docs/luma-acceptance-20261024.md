# Báo cáo hiện thực và nghiệm thu local — 2026-10-24

> Cập nhật: [nghiệm thu bổ sung 2026-10-25](luma-acceptance-20261025.md) có 340 test pass, lineage review/snapshot/candidate, metrics local và hai phép thử Airflow SIGKILL thành công. Báo cáo bên dưới giữ nguyên bằng chứng của ngày 24/10.

Đối chiếu spec 0.1 trong `spec/`. Môi trường là CPU/mock, một host, dữ liệu demo cô lập. Không gửi job GPU, tạo AWS resource, thay champion hay chạy lại chuỗi nghiên cứu. Workspace vốn có nhiều thay đổi chưa commit; commit nền là `d570dbf067455b5bd365af71a9e3a6e19db5bcc0`, không đại diện đầy đủ cho bản làm việc này.

## Kết quả đã quan sát

| Kiểm tra | Kết quả | Bằng chứng |
|---|---|---|
| Toàn suite trong workspace | **333 passed**, 2 subtests passed; không failure | [JUnit](evidence/luma-20261024/workspace-tests.xml) |
| Nguồn xuất sạch, không runtime/weights cá nhân | **308 passed, 24 skipped**, 2 subtests passed | [JUnit](evidence/luma-20261024/clean-source-tests.xml) |
| Nhóm acceptance + regression liên quan | **86 passed** | [JUnit](evidence/luma-20261024/acceptance-tests.xml) |
| Ruff, `git diff --check`, dependency check | Pass local | Các lệnh bên dưới |
| HTTP core và assistant | Cùng image, container read-only, network none; prediction/review, intake/activity, receipt retry, ticket/assignment/status, proposal retry, ownership và readiness pass | [Smoke assistant](evidence/luma-20261024/assistant-smoke.json), [image evidence](evidence/luma-20261024/image-evidence.json) |
| Hợp đồng API | OpenAPI đã xuất từ image chạy smoke | [OpenAPI](evidence/luma-20261024/assistant-openapi.json) |
| UI | Intake bằng bàn phím → form → xem trước → receipt; lỗi 422 giữ dữ liệu, cho sửa và hoàn tất; desktop 1280 × 900 và mobile 360 × 800 không tràn ngang | Ảnh bên dưới |
| Backup/restore | Checksum, integrity, foreign key và hash/số bản ghi mọi bảng khớp; nguồn không đổi; restore vào đích trống | [Restore report](evidence/luma-20261024/restore-report.json) |
| Airflow | Cả ba DAG success; lifecycle task có **2 attempts** do lỗi cố ý sau khi lưu state | [DagRun/task history](evidence/luma-20261024/airflow-runs.json) |
| Restart/reconcile | Scheduler được restart; tiếp tục cùng ledger, vẫn chỉ **2 job giả** train/evaluate, registry có baseline + candidate và quay về baseline | [Ledger](evidence/luma-20261024/job-ledger-summary.json), [registry drill](evidence/luma-20261024/registry-drill.json) |
| Baseline CPU | 50 warm-up + 1.000 GET resources, concurrency 5; p50 **15,39 ms**, p95 **25,74 ms**, 1.000 HTTP 200 | [Baseline](evidence/luma-20261024/cpu-baseline.json) |

Baseline dùng 8 CPU được nhìn thấy, RAM host khoảng 7,55 GiB, cgroup memory không đặt giới hạn riêng, một worker Uvicorn, SQLite trên `/tmp` tmpfs trong container. Dữ liệu là fixture demo nhỏ. Mục tiêu p95 ≤ 500 ms được giữ nguyên trước/sau phép thử. Đây là baseline một endpoint đọc, không phải đo inference, SQLite trên ổ đĩa, tải ghi lâu dài hay SLA production. Restore fixture mất khoảng 0,007 giây; không suy ra RTO cho DB lớn hoặc RPO 24 giờ khi chưa bật lịch backup.

Image được kiểm thử: `sha256:7e690d92d7d3a0529b7b7c780321853952c7b7a7aa83421422ac0727ea1a9fba`. Đây là Docker image ID local, chưa phải registry digest đã phát hành. Backend `ci-mock-v1`, schema `ci-schema-v1`, catalog `personal-assistant-v1`: 117 nhãn tham chiếu, 28 handler, 10 domain. Tập label tham chiếu không được trình bày thành chất lượng model đang chạy.

24 test skipped của nguồn sạch yêu cầu checkpoint, tokenizer hoặc snapshot nghiên cứu không có trong checkout. Chúng được đánh dấu điều kiện artifact cụ thể; các test toán học/contract/CPU vẫn chạy. Không tải hoặc chế checkpoint để làm pass. Toàn suite trong workspace có sẵn các artifact đó đã chạy thành công. Nguồn sạch được kiểm tra trước khi thêm test degraded-runtime cuối; test này nằm trong 86 acceptance và 333 workspace tests.

## Phạm vi theo mốc

| Mốc | Đã hiện thực/kiểm chứng | Còn thiếu để đóng mốc theo spec |
|---|---|---|
| M0 | CPU/mock cô lập, catalog đúng phạm vi, kiểm thử nguồn sạch và Docker smoke có evidence | GitHub Actions/required checks thực tế, scanner và release metadata trên repository |
| M1 | Bốn luồng nghiệp vụ có integration test; preview, retry, manual fallback, ownership, staff, phân trang, provenance và proposal receipt | Chưa có thử nghiệm người dùng hoặc đo tỷ lệ hoàn tất/tỷ lệ chọn lại trên người dùng thực |
| M2 | Adapter introspection HTTPS, mapping role/scope, chặn demo login staging, bảo vệ core, CSRF local, Origin, quota/body limit, lỗi redacted | Chưa chọn provider; chưa nghiệm thu gateway/TLS/cookie/logout thật hoặc dashboard MLOps sau gateway; retention và security scan trước phát hành còn phải hoàn tất |
| M3 | Readiness, correlation, HTTP metrics, backup/restore, release manager/image digest và rollback giữ dữ liệu có test; baseline local | Chưa có staging đích, release/rollback container thật giữa hai release, exporter/trace tập trung, lịch backup/retention và fault injection host mất điện/DB full |
| M4 | Ba DAG chạy thật trong Airflow/Postgres riêng; retry và scheduler restart có bằng chứng; lost-submit, lock, thiếu artifact, crash sau promotion có test CPU | Chưa nghiệm thu worker kill giữa tác vụ dài hoặc chạy nền dài ngày; chưa gắn lịch vào DB đang dùng |
| M5–M7 | Không thực thi | `distance`/`repeat`, AWS và vLLM là mốc tùy chọn; không chặn bàn giao phần local |

Không đánh dấu cả M0–M4 hoàn tất chỉ vì code/test local đã có. Workflow CI bổ sung scan secret/image và xuất artifact, nhưng chưa chạy GitHub trong phiên này; chưa có báo cáo “0 findings”. Công cụ CD được chuẩn bị để operator chọn image/đích, không tự phát hành ứng dụng hoặc promote model.

## Yêu cầu và bằng chứng chính

- PRD-001/002/003/004/006/007/008/009, AC-01–04/07: catalog minh bạch, xác nhận, lựa chọn thủ công và UI mock. Các bài API hỗ trợ đầy đủ 4 trạng thái routing; không có event giả khi unavailable.
- ARC-003/004/005/006, API-002/006: 20 lần retry đồng thời cùng key có một side effect/receipt; receipt tạo giữ nguyên sau hủy; proposal/audit/selection cùng transaction, prediction gốc không đổi.
- API-003/004/005, AC-08/09/11/13: lỗi có code/correlation ID, phân trang vượt 100 item theo quyền, quota/lease bền vững, degraded readiness và input lớn.
- SEC-001/002/003/004, AC-05/10: mock introspection kiểm tra issuer/audience/expiry/revocation, không tin role từ token, role/scope tại list/detail/mutation, alias/core được bảo vệ. Đây là kiểm thử adapter và policy, chưa phải chứng nhận IdP thật.
- OPS-003/004, DEL-003/004, AC-15/16: kiểm tra restore và application rollback với callback triển khai giả, dữ liệu mới và model không bị phục hồi về quá khứ. Chưa chạy rollback staging thực.
- ORC-001–005, AC-18/19: snapshot/hash cố định, khóa một chủ, state machine hiện có, lost-response reconcile/NEEDS_ATTENTION, registry mock và Airflow retry thực. Không credential GPU/cloud.

## Chạy lại

```bash
.venv/bin/ruff check --config pyproject.toml src apps pipelines tests deploy
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q -ra
LUMA_CI_IMAGE=intent-mlops:luma-spec docker compose -p luma-spec-smoke -f compose.ci.yaml up --no-build -d --wait
LUMA_CI_IMAGE=intent-mlops:luma-spec docker compose -p luma-spec-smoke -f compose.ci.yaml exec -T api python -m pipelines.smoke_api
LUMA_CI_IMAGE=intent-mlops:luma-spec docker compose -p luma-spec-smoke -f compose.ci.yaml exec -T assistant python -m pipelines.smoke_assistant
```

Image local phải được build trước bằng `docker build -f Dockerfile.assistant -t intent-mlops:luma-spec .`. Hướng dẫn gateway, Airflow, backup và CD trong [luma-implementation.md](luma-implementation.md). Bản web cuối đang giữ tại `http://127.0.0.1:8138` với container `luma-spec-final-ui`; dữ liệu là fixture tạm và mất khi container bị xóa. Các container phục vụ smoke/Airflow được dừng sau kiểm chứng, dữ liệu và evidence được giữ trong workspace.

![Desktop 1280 px](evidence/luma-20261024/desktop.jpg)

![Mobile 360 px](evidence/luma-20261024/mobile-360.jpg)

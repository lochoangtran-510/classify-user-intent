# M6 — Chuẩn bị cấu hình một VM và diễn tập local

Phạm vi bước đầu: một Compose project chạy Web/API, staff, Postgres metadata và Airflow; dữ liệu nằm ngoài container; diễn tập backup/restore và tạo lại container trên CPU/mock. Chưa tạo VM/bucket, gọi Modal, mở truy cập công khai hoặc nghiệm thu M6 trên GCP.

## Kết quả ngày 26-10-2026

| Kiểm tra | Kết quả |
|---|---|
| Kiểm thử chuẩn bị, giới hạn mock, backup và job recovery liên quan | **21 passed** |
| Luồng HTTP trên image ứng dụng vừa build | Pass: 30 handler/10 domain, nghiệp vụ, quyền và retry |
| DAG `backup_restore_check` trên Airflow/Postgres thật | Một lần chạy thủ công thành công |
| Backup/restore SQLite vào DB mới | Đối chiếu đủ **33 bảng**, dữ liệu nguồn không đổi |
| Dump/restore Postgres vào DB riêng | Đối chiếu đủ **48 bảng**, dữ liệu nguồn không đổi |
| Gỡ container rồi tạo lại bằng cùng thư mục dữ liệu | DB ứng dụng và metadata Airflow giữ nguyên trước khi bật writer |
| Đăng nhập và retry sau khi bật lại | Session còn dùng được, receipt giữ nguyên, không thêm hoạt động hoặc DagRun |
| Kết thúc | Đã dừng và gỡ các container của project thử; giữ dữ liệu và backup |

Bằng chứng: [báo cáo diễn tập](evidence/luma-m6-20261026/vm-rehearsal.json), [HTTP smoke](evidence/luma-m6-20261026/assistant-smoke.json), [kết quả kiểm thử](evidence/luma-m6-20261026/targeted-tests.xml) và [manifest nguồn/image, phạm vi bằng chứng](evidence/luma-m6-20261026/manifest.json). Workspace thử thực tế là `runtime/m6-rehearsal-20261026`; các ví dụ dưới đây dùng tên mới để tránh ghi đè lần đã kiểm chứng.

Ruff trên các file Python mới và `git diff --check` pass. Không chạy lại toàn bộ suite nghiên cứu: thay đổi này không sửa model, handler hoặc logic inference. Chưa đo cấu hình VM GCP, thời gian mất điện/phục hồi hoặc chi phí; không đánh dấu M6/AC-20/AC-22 đã hoàn thành.

## Những gì có trong bộ triển khai

- `compose.vm.yaml`: cấu hình chung, tắt demo login, yêu cầu gateway, cổng chỉ bind loopback. Staff gọi API bằng tên service trong mạng nội bộ; URL phía trình duyệt khai báo riêng. Postgres không mở cổng ra host. Scheduler dùng mạng nội bộ, các DAG hiện có vẫn chỉ chạy thủ công với `catchup=False`.
- `compose.vm-rehearsal.yaml`: bật mock/demo login một cách tường minh cho diễn tập local. Không dùng overlay này để mở demo công khai.
- `pipelines.luma_vm`: tạo workspace mới, fixture riêng, khóa image theo ID/digest và sinh secret local. Từ chối workspace đã tồn tại hoặc cổng trùng nhau. Gateway secret để trống có chủ đích: chạy cấu hình nền mà chưa cấu hình xác thực sẽ thất bại.
- `pipelines.luma_vm_evidence`: kiểm tra luồng HTTP, tạo một reminder, chạy DAG backup, dừng các thành phần ghi dữ liệu, khôi phục SQLite và Postgres sang đích riêng, tạo lại container rồi kiểm tra session/receipt và lịch sử DAG. Cuối phiên dừng toàn bộ project thử và giữ dữ liệu/report.

Không dùng `restart: always`: việc mở lại dịch vụ phải là thao tác rõ ràng. Giới hạn thời gian phiên và kiểm tra ngân sách tự động thuộc bước tiếp theo. Healthcheck và thứ tự khởi động dựa trên [hướng dẫn Compose](https://docs.docker.com/compose/how-tos/startup-order/); các tùy chọn mount, network và logging theo [Compose services](https://docs.docker.com/reference/compose-file/services/).

## Thư mục dữ liệu

Tất cả nằm dưới `LUMA_VM_ROOT`, trên máy thử là một thư mục mới trong `runtime/`. Khi đưa lên VM, cần đặt thư mục này trên data disk đã mount và kiểm tra mount trước khi chạy; bộ này chưa tự tạo hoặc mount disk.

| Đường dẫn | Nội dung |
|---|---|
| `app/` | SQLite ứng dụng, artifact và registry riêng |
| `postgres/` | Metadata Airflow; Postgres quản lý quyền thư mục này |
| `airflow/work/` | Snapshot cố định, ledger, artifact của các DAG CPU/mock |
| `airflow/logs/` | Log task, giữ khi tạo lại container |
| `config/`, `secrets/`, `vm.env` | Cấu hình và secret local; không đưa vào Git hoặc evidence công khai |
| `backups/verified/` | SQLite, manifest, Postgres dump và bản sao dữ liệu DAG của diễn tập |
| `evidence/` | Báo cáo kiểm chứng, không chứa token/password |

Log Docker có giới hạn dung lượng; log task Airflow trong thư mục riêng chưa có chính sách dọn tự động. Thư mục gốc quyền `0700`, env và secret quyền `0600`. Công cụ không sao chép secret sang bản backup dùng để đối chiếu. Khi phục hồi đầy đủ lên máy khác, phải khôi phục riêng Fernet key và cấu hình từ kho bí mật đã được duyệt; chỉ có Postgres dump là chưa đủ.

## Chạy lại diễn tập

Chạy tại root repository. Cần Docker Compose, Python trong `.venv`, ba cổng local còn trống và đủ RAM/disk cho các container. Lệnh đóng gói có thể tải dependency/image; diễn tập không tạo tài nguyên cloud hoặc gọi inference thật.

```bash
docker build -f Dockerfile.assistant -t intent-mlops:luma-vm-prep --iidfile /tmp/luma-vm-app-image.txt .
docker build -f deploy/airflow/Dockerfile -t luma-airflow:vm-prep --iidfile /tmp/luma-vm-airflow-image.txt .

.venv/bin/python -m pipelines.luma_vm \
  --workspace runtime/m6-rehearsal-new \
  --app-image "$(cat /tmp/luma-vm-app-image.txt)" \
  --airflow-image "$(cat /tmp/luma-vm-airflow-image.txt)"

.venv/bin/python -m pipelines.luma_vm_evidence \
  --workspace runtime/m6-rehearsal-new
```

Mỗi lần kiểm chứng dùng workspace mới. Có thể đổi cổng qua `--http-port`, `--staff-port`, `--airflow-port`. Collector cố định project được tạo lúc chuẩn bị, kiểm tra mount nằm trong workspace, port loopback và backend mock; không nhận một cấu hình production để thử dừng/restart.

Report chính: `runtime/m6-rehearsal-new/evidence/vm-rehearsal.json`. Bản dump, DB chứa session demo và log lỗi để trong workspace riêng; chỉ sao chép report đã kiểm tra sang `docs/evidence`. Restore SQLite đối chiếu toàn bộ bảng, checksum và quan hệ; restore Postgres đối chiếu số bản ghi/hash nội dung từng bảng trong schema `public`. Cơ sở dữ liệu phục hồi `vm_restore_verify` tách khỏi `airflow` trong Postgres của project thử.

Collector dừng các writer sau khi DAG thử hoàn tất; đây không phải công cụ drain mọi loại job production. Đối chiếu PostgreSQL diễn ra trước khi bật lại scheduler để heartbeat không làm sai kết quả. Sau khi bật lại, kiểm tra đúng một DagRun của phép thử và retry cùng receipt không thêm hoạt động. Không suy ra từ phép thử này rằng đã kiểm chứng mất điện hoặc stop/start VM thật.

## Bật lại bản thử để xem

Sau diễn tập, có thể bật lại đúng workspace bằng:

```bash
docker compose --env-file runtime/m6-rehearsal-new/vm.env \
  -f compose.vm.yaml -f compose.vm-rehearsal.yaml up -d --wait
```

Mặc định: Web/API `http://127.0.0.1:8180`, staff `http://127.0.0.1:8582`, Airflow `http://127.0.0.1:8183`. Airflow dùng tài khoản `luma-admin`, password trong env riêng. Dashboard model chưa nằm trong bộ này; liên kết mặc định là địa chỉ placeholder, phải cấu hình đích đã bảo vệ khi triển khai thật.

Kết thúc:

```bash
docker compose --env-file runtime/m6-rehearsal-new/vm.env \
  -f compose.vm.yaml -f compose.vm-rehearsal.yaml down --timeout 60
```

Lệnh giữ nguyên bind-mounted data. Không xóa thư mục `LUMA_VM_ROOT` nếu còn cần dữ liệu. Không dùng `docker system prune` hoặc thao tác dọn các project khác.

## Phần cần làm trước demo cloud

1. [Luồng OIDC và HTTPS đã có phần triển khai/kiểm thử local](luma-m6-auth.md). Còn cần provider/client, mapping tài khoản và hostname thật để kích hoạt và kiểm chứng quyền/cookie/logout của M2 trên đích triển khai. Dùng cấu hình staging và secret thật; bỏ overlay rehearsal. Các port backend vẫn ở loopback phía sau proxy.
2. Chốt project/billing/credit, region, disk và địa chỉ HTTPS. Chuẩn bị IaC cho VM, bucket private và federation. Xác minh disk mount và tài nguyên đủ chạy trước khi mở phiên.
3. Kết nối inference Modal với manifest/model đã khóa; cấu hình hiện được diễn tập chỉ dùng mock. Không bật DAG GPU từ scheduler.
4. Bổ sung phiên có thời hạn, kiểm tra budget trước start, backup lên Cloud Storage, retention và quy trình restore toàn bộ workspace cùng secret.
5. Chạy AC-20/AC-22 trên GCP thật: máy phát triển tắt, stop/start VM, upload/download đúng generation, restore và bằng chứng chi phí. Các kết quả local chưa thay thế hai tiêu chí này.

# M6 — Đăng nhập trình duyệt và HTTPS

Bước này bổ sung luồng đăng nhập OIDC cho Luma và reverse proxy HTTPS dùng chung hostname cho web và khu vực nhân viên. Đã kiểm thử local bằng danh tính giả có chữ ký và diễn tập Docker/TLS riêng. Ngày 2026-10-26 đã tạo OAuth client Google thật và kiểm tra chuyển hướng từ bản local; đã xác minh Google callback cho tài khoản đầu tiên, người dùng đã đăng nhập lại và xác nhận vào được ứng dụng; chưa có chứng chỉ công khai hoặc VM GCP; chưa nghiệm thu M6/AC-20/AC-22.

## Google OAuth local — 2026-10-26

Đã tạo client **Luma local web** (Web application) trong project `luma-512807`, callback duy nhất `https://localhost:9443/auth/callback`. Branding Luma, audience External/Testing. Client secret và cấu hình riêng nằm trong thư mục bị Git bỏ qua `runtime/luma-google-oauth` (thư mục 0700, credential/env 0600). Không đưa khóa vào tài liệu này.

Bản local dùng DB mới, backend mock và chỉ khởi động assistant/staff/Caddy. Đang dùng image `sha256:0149af8d8ca69f10cbaf0b58e2d9e76218a0e43089cce6f5246fc88a650410ae`. HTTPS chỉ bind loopback tại `https://localhost:9443`, dùng CA riêng và không cài CA vào hệ thống. Không chạy Airflow, GPU, inference Modal hay VM GCP.

Đã đạt 15 kiểm thử OIDC và 11 kiểm tra local: health/readiness, chặn truy cập ẩn danh, chế độ OIDC, Google redirect, client/callback đúng, scope `openid`, PKCE S256 và cookie Secure/HttpOnly. Kiểm tra HTTP dùng CA cụ thể và xác minh chứng chỉ đầy đủ. Ở lần kiểm tra này chưa có đăng nhập Google end-to-end: trình duyệt trong ứng dụng trả `ERR_CERT_AUTHORITY_INVALID`; người dùng cần tự mở Chrome và xử lý cảnh báo chứng chỉ local trước khi đăng nhập.

Để lấy subject đã xác minh cho tài khoản đầu tiên, cấu hình riêng bật `allow_access_requests: true`, còn `principals` trống. Callback chỉ tạo mã yêu cầu sau khi Authlib xác minh ID token; không tạo user/phiên hay tự cấp quyền. Mã hạn 15 phút, tối đa 100 yêu cầu còn hiệu lực; hàng hết hạn được dọn khi có yêu cầu tiếp theo. Người quản trị đối chiếu mã người dùng gửi với bản ghi chưa hết hạn rồi cấp role/phạm vi rõ ràng theo mapping issuer/sub. Sau onboarding, tắt tùy chọn và restart assistant. Không suy ra subject từ email hoặc cấp quyền quản trị cho người đăng nhập đầu tiên.

Bằng chứng local đã lược bỏ dữ liệu nhạy cảm: `docs/evidence/luma-google-oauth-20261026/local-checks.json` (kiểm tra trước lần đăng nhập thật). Sau đó người dùng đã hoàn tất Google callback và gửi mã yêu cầu còn hiệu lực: đã đối chiếu issuer/subject trong bản ghi do callback xác minh, cấp một tài khoản CUSTOMER riêng, tiêu thụ mã và tắt `allow_access_requests`. Assistant đã khởi động lại và sẵn sàng. Chưa cấp quyền staff/operator, chưa gán dữ liệu demo; người dùng đã đăng nhập lại và xác nhận vào được ứng dụng. Kết quả kiểm tra phiên được ghi ở `docs/evidence/luma-google-oauth-20261026/login-result.json`. Khởi động lại hoặc dừng riêng bản này từ gốc repo:

```bash
docker compose --env-file runtime/luma-google-oauth/vm.env \
  -f compose.vm.yaml -f compose.vm-https.yaml up -d --wait assistant staff https
docker compose --env-file runtime/luma-google-oauth/vm.env \
  -f compose.vm.yaml -f compose.vm-https.yaml down
```

Lệnh dừng giữ nguyên dữ liệu và khóa ngoài container. Không dùng `prepare_demo` để tạo lại DB cho bản này.

## Bản Modal hiện có

Kiểm tra chỉ đọc ngày 2026-10-26 xác nhận app `intent-thesis-demo` đang deployed. API [Modal](https://lochoangtran-510--intent-thesis-demo-api.modal.run) trả `/health` và `/models/current` thành công với credential hiện có; model công bố là `candidate-auto-807e6fe469bb45b3`, registry version 6, artifact `modal://intent-auto-66e5db1930067cbe`. Đây là metadata, không phải kết quả thử inference. Không gọi `/predict`, train hoặc redeploy.

Dashboard/API này thuộc bản MLOps cũ, dùng mật khẩu/token chung. URL `modal.run` đã có HTTPS cho ứng dụng chạy trên Modal, nhưng không cung cấp OAuth client hay danh tính người dùng cho Luma. Không thể trỏ nguyên hostname Modal đó sang VM GCP. Giữ endpoint hiện tại cho hướng nối inference; Luma trên VM cần hostname riêng và cấu hình đăng nhập.

## Phần đã triển khai

- `src/intent_mlops/assistant/oidc.py`: Authorization Code + PKCE S256 qua Authlib; kiểm tra chữ ký RS256, issuer, audience, nonce, expiry và state. Callback cố định ở `/auth/callback`. Flow dùng một lần, hạn 5 phút, tối đa 200 flow đang chờ.
- Cookie `__Host-luma_session` và `__Host-luma_login` là giá trị ngẫu nhiên, `Secure`, `HttpOnly`, `SameSite=Lax`, `Path=/`, không có Domain. Chỉ lưu hash định danh phiên trong SQLite; ID/access token của provider không lưu trong phiên ứng dụng hay đưa cho trình duyệt.
- Quyền lấy từ mapping `issuer`/`sub` do operator quản lý. Không tự cấp quyền theo email, role/header do client gửi hoặc claim role của provider. Policy được đọc lại mỗi request. Không khai báo scope/owner/department thì không có quyền tương ứng.
- Phiên mặc định 15 phút, không quá hạn ID token; không tự refresh. Đăng xuất thu hồi phiên phía server và xóa cookie. Request ghi cần đúng Origin và CSRF. Demo login bị vô hiệu khi bật OIDC, kể cả nếu env demo vô tình là `1`.
- Khu vực nhân viên `/staff/` được kiểm tra quyền AGENT/OPERATOR trước cả HTTP và WebSocket. Mỗi thao tác staff tiếp tục kiểm tra phiên tại API; không chỉ dựa vào lần mở trang. Proxy loại header Upgrade/Connection ở request kiểm tra quyền để không nhầm nó thành handshake WebSocket.
- `compose.vm-https.yaml` + `deploy/https/Caddyfile`: Caddy làm TLS termination; assistant/staff giữ port backend ở loopback. Airflow/dashboard không được công bố qua hostname Luma. Caddy data/config nằm ngoài container; access log tắt để tránh ghi authorization code trong URL callback. Không bật log request/header/body ở proxy khi vận hành.

Giới hạn: đăng xuất chỉ kết thúc phiên Luma, không đăng xuất Google/provider; khóa tài khoản ở provider không tự thu hồi phiên Luma ngay lập tức. Muốn thu hồi ngay, bỏ subject khỏi policy Luma hoặc xóa phiên tương ứng trong DB. Session hết hạn tối đa sau thời gian cấu hình (60–3600 giây, mặc định 900). Không có tự đăng ký, refresh token, back-channel logout hoặc SCIM. OIDC này chỉ bảo vệ assistant/staff; core API/dashboard review vẫn có cơ chế xác thực riêng. Tài khoản mới không tự được gán dữ liệu của profile demo.

## Cấu hình để bật thật

1. Chọn hostname Luma và nhà cung cấp OIDC. File `configs/oidc.example.json` dùng Google làm mẫu; provider khác phải hỗ trợ code + PKCE và ID token RS256. Đăng ký OAuth **web application**, callback chính xác `https://<hostname>/auth/callback`. Không dùng token API Modal làm OAuth client secret.
2. Lưu config thật ngoài image tại `${LUMA_VM_ROOT}/config/oidc.json`; lưu client secret vào `${LUMA_VM_ROOT}/secrets/oidc-client-secret`, quyền 0600, chủ sở hữu là UID chạy assistant. Không đưa secret vào Git hoặc nội dung chat. Đổi `client_id`, `public_origin`, issuer/discovery và mapping subject. Lấy `sub` đã xác minh từ hệ thống quản trị/provider; không đoán từ email hoặc tự giải mã token chưa kiểm tra chữ ký để cấp quyền.
3. Dùng application config `environment: staging`. Mapping mỗi người dùng vào ID nội bộ riêng, role và phạm vi được duyệt. Tài khoản AGENT cần các scope thực sự dùng như `activities:read`, `tickets:read`, `tickets:write`, `labels:propose` cùng owner/department cụ thể; xem policy và kiểm tra quyền hiện có trước khi cấp quyền ghi. Giữ dữ liệu thử tách khỏi dữ liệu thật.
4. Trong env riêng quyền 0600, bổ sung các biến sau vào cấu hình VM đã chuẩn bị. Với deploy GCP, gắn thư mục dữ liệu vào persistent disk trước khi chạy; chuẩn bị `https/data` và `https/config`. Docker Compose cần **2.24.4 trở lên** vì dùng `!override`.

```dotenv
LUMA_PUBLIC_ORIGIN=https://luma.example.invalid
LUMA_SITE=luma.example.invalid
LUMA_CADDY_CONFIG=/absolute/path/to/deploy/https/Caddyfile
LUMA_CADDY_IMAGE=sha256:<tested-and-scanned-https-image>
LUMA_HTTPS_BIND=0.0.0.0
LUMA_HTTPS_PORT=443
LUMA_REDIRECT_PORT=80
```

Đây là mẫu, không phải hostname được cấp. `public_origin` trong JSON và `LUMA_PUBLIC_ORIGIN` phải trùng nhau, không có dấu `/` cuối. Thay `LUMA_APP_IMAGE` bằng digest image chứa OIDC đã kiểm thử. Các biến VM/Airflow khác vẫn lấy từ env VM riêng; chưa cần khởi động Airflow để thử đăng nhập.

5. Trỏ DNS tới VM, mở 80/443, kiểm tra firewall và dùng Caddyfile production (không có `tls internal`). Caddy sẽ xin chứng chỉ công khai. Không mở port backend/staff/Airflow ra Internet. Chạy:

```bash
docker compose --env-file /private/path/vm.env \
  -f compose.vm.yaml -f compose.vm-https.yaml \
  up -d --wait assistant staff https
```

Không ghép `compose.vm-rehearsal.yaml` vào lệnh này. Không dùng workspace chứa fixture session trong diễn tập làm DB triển khai thật. Không in toàn bộ `docker compose config` ra báo cáo chia sẻ vì env VM chứa secret Airflow.

6. Kiểm tra bằng tài khoản thật: customer chỉ thấy dữ liệu của mình; agent chỉ thấy phạm vi được giao; người chưa cấp quyền bị từ chối; CSRF và logout chặn replay; staff WebSocket chạy được; khởi động lại giữ dữ liệu. Sau đó mới tiếp tục nối Modal inference và các phần GCP/backup/giới hạn chi phí của M6. Nếu lỗi, dừng `https` để đóng lối công khai; không hạ về demo login công khai.

## Kiểm chứng local và chạy lại

`tests/test_oidc_login.py` dùng provider giả có RSA/JWKS, chạy Authlib thật và xác minh PKCE. Bao gồm login/logout, sai issuer/audience/nonce/azp/chữ ký, hết hạn, subject chưa cấp quyền, giả header/role, callback replay, CSRF, thay đổi policy, restart và chuyển cookie/CSRF qua staff client.

`pipelines/luma_https_evidence.py` tạo workspace mới, chạy assistant/staff/Caddy bằng image cố định, dùng CA nội bộ riêng và **xác minh chứng chỉ** (không `verify=False`, không cài CA vào máy). Script không gọi provider thật: nó tạo session giả trực tiếp trong DB diễn tập để kiểm tra proxy/TLS, quyền staff, WebSocket, render danh tính, restart và thu hồi cookie. Kiểm thử token có chữ ký nằm ở pytest riêng; không gọi đây là end-to-end đăng nhập Google.

```bash
.venv/bin/pytest -q tests/test_oidc_login.py tests/test_luma_acceptance.py \
  tests/test_assistant.py tests/test_assistant_m5.py tests/test_support_portal.py \
  tests/test_assistant_workspace.py

.venv/bin/python -m pipelines.luma_https_evidence \
  --workspace runtime/m6-https-new-run \
  --app-image sha256:<tested-assistant-image> \
  --airflow-image sha256:<existing-airflow-image> \
  --caddy-image sha256:<tested-and-scanned-https-image>
```

Airflow image là tham số bắt buộc của env VM nhưng không được khởi động trong diễn tập này. Script chỉ bind localhost, dùng port 9443/9080/8280/8682, dọn container trong `finally`, giữ DB/CA và báo cáo riêng để điều tra. Các file đó có dữ liệu phiên và khóa CA giả, không copy vào báo cáo công khai. Bằng chứng chia sẻ đã lược bỏ secret ở `docs/evidence/luma-m6-auth-20261026/`.

Tham khảo: [Google OIDC](https://developers.google.com/identity/openid-connect/openid-connect), [Authlib Starlette](https://docs.authlib.org/en/latest/oauth2/client/web/starlette.html), [Caddy HTTPS](https://caddyserver.com/docs/automatic-https), [Caddy forward_auth](https://caddyserver.com/docs/caddyfile/directives/forward_auth), [Compose merge](https://docs.docker.com/reference/compose-file/merge/), [Modal web URLs](https://modal.com/docs/guide/webhook-urls).

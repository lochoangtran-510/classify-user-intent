# Hướng dẫn triển khai Social Care Hub lên GCP `e2-medium` (HTTPS tự động + Modal T4)

Kiến trúc gọn nhẹ chỉ gồm **3 container** (~480 MiB RAM tổng, dư > 3,4 GB RAM trên `e2-medium`):
- **`caddy`** (`:80`, `:443`): Reverse proxy + tự cấp chứng chỉ **Let's Encrypt HTTPS miễn phí** (dùng `<EXTERNAL_IP>.sslip.io` không cần mua domain).
- **`social-care`** (`:8010` nội bộ): 3 cổng RBAC (`/`, `/staff`, `/mlops`, `/metrics`), kết nối **Modal Serverless GPU T4**.
- **`mlflow`** (`:5000` nội bộ, hiển thị qua `/mlflow/`): MLflow Tracking & Model Registry (đã tắt job runner nền nên chỉ ăn ~150 MiB RAM & ~0% CPU).

**Chi phí ước tính (`e2-medium`, `asia-southeast1` Singapore, ổ đĩa 20 GB `pd-standard`):**
- Bật **theo phiên ~20 giờ** (test + bảo vệ) rồi Stop VM: **~\$1,5 (~38.000 VND)**.
- Bật **24/7 suốt 7 ngày**: **~\$6,5 (~165.000 VND)**.

---

## Bước 1: Tạo máy ảo GCP `e2-medium` (5 phút)

Vào **Google Cloud Console → Compute Engine → VM instances → Create Instance**:
- **Name:** `social-care-demo`
- **Region / Zone:** `asia-southeast1` (Singapore — gần Việt Nam, ping thấp) / `asia-southeast1-a` *(hoặc `us-central1-a` để hưởng Free Tier 30 GB đĩa)*
- **Machine type:** **General-purpose → E2 → `e2-medium` (2 vCPU, 4 GB memory)**
- **Boot disk:** **Ubuntu 24.04 LTS**, **Standard persistent disk**, **20 GB**
- **Firewall:** Tích chọn cả 2 ô:
  - `[x] Allow HTTP traffic` (cổng `80`)
  - `[x] Allow HTTPS traffic` (cổng `443`)
- Bấm **Create** và ghi lại **External IP** (ví dụ: `34.124.198.52`).

*(Hoặc nếu máy đã cài `gcloud` CLI, chạy 1 lệnh:)*
```bash
gcloud compute instances create social-care-demo \
  --zone=asia-southeast1-a \
  --machine-type=e2-medium \
  --image-family=ubuntu-2404-lts-amd64 \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=20GB \
  --boot-disk-type=pd-standard \
  --tags=http-server,https-server
```

---

## Bước 2: Đóng gói bản sạch trên máy cá nhân & tải lên VM

Trên máy cá nhân (`/home/loc/classify-user-intent`):
```bash
bash deploy/gcp/pack_release.sh /tmp/social-care-gcp-bundle.tar.gz
```

Tải file `/tmp/social-care-gcp-bundle.tar.gz` lên VM bằng 1 trong 2 cách:
- **Cách 1 (Không cần cài `gcloud`):** Bấm nút **SSH** trên GCP Console → góc trên bên phải cửa sổ SSH chọn **Upload file** → chọn `/tmp/social-care-gcp-bundle.tar.gz` (file sẽ nằm ở `~/social-care-gcp-bundle.tar.gz`).
- **Cách 2 (Dùng `gcloud` CLI):**
  ```bash
  gcloud compute scp /tmp/social-care-gcp-bundle.tar.gz social-care-demo:~ --zone=asia-southeast1-a
  ```

---

## Bước 3: Cài Docker & giải nén trên VM (chỉ chạy 1 lần đầu)

Trong cửa sổ SSH của VM:
```bash
sudo mkdir -p /opt/social-care && sudo chown -R "$USER:$USER" /opt/social-care
tar -xzf ~/social-care-gcp-bundle.tar.gz -C /opt/social-care
cd /opt/social-care
bash deploy/gcp/bootstrap_vm.sh
newgrp docker
```

---

## Bước 4: Cấu hình `.env.gcp` và khởi chạy HTTPS

Vẫn trong `/opt/social-care` trên VM:
```bash
cp deploy/gcp/.env.gcp.example .env.gcp
nano .env.gcp
```

Chỉnh đúng 4 dòng quan trọng nhất trong `.env.gcp` (thay `34.124.198.52` bằng **External IP thật** của VM):
```env
PUBLIC_HOST=34.124.198.52.sslip.io
PUBLIC_SCHEME=https
PUBLIC_SITE_ADDRESS=34.124.198.52.sslip.io
SOCIAL_CARE_SECURE_COOKIES=1

SOCIAL_CARE_SESSION_SECRET=<chạy `openssl rand -hex 32` dán vào đây>
SOCIAL_CARE_STAFF_PASSWORD=luma-staff
SOCIAL_CARE_ADMIN_PASSWORD=luma-admin

SOCIAL_CARE_ENABLE_MODAL=1
MODAL_TOKEN_ID=<copy từ ~/.modal.toml trên máy cá nhân>
MODAL_TOKEN_SECRET=<copy từ ~/.modal.toml trên máy cá nhân>
GEMINI_API_KEY=<nếu dùng dịch thuật Gemini, hoặc bỏ trống để dùng fallback offline>
LOCAL_UID=1000
LOCAL_GID=1000
```
*(Gợi ý: chạy `id -u` và `id -g` trên VM; nếu khác `1000`, cập nhật `LOCAL_UID` và `LOCAL_GID` trong `.env.gcp` và chạy `sudo chown -R $(id -u):$(id -g) /opt/social-care/runtime`.)*

Khởi chạy cả 3 container (`mlflow`, `social-care`, `caddy`):
```bash
docker compose -f compose.gcp.yaml --env-file .env.gcp up -d --build --wait
```

Kiểm tra nhanh qua link HTTPS công khai (hoặc từ laptop):
```bash
.venv/bin/python -m pipelines.smoke_social_care --base-url https://<PUBLIC_HOST>
```

**Mở trực tiếp trên trình duyệt hoặc điện thoại 4G:**
- **Cổng Khách hàng:** `https://<EXTERNAL_IP>.sslip.io/`
- **Bàn CSKH (RBAC):** `https://<EXTERNAL_IP>.sslip.io/staff` (`staff@luma.vn`)
- **Trung tâm MLOps (RBAC):** `https://<EXTERNAL_IP>.sslip.io/mlops` (`mlops@luma.vn`)
- **MLflow Registry UI:** `https://<EXTERNAL_IP>.sslip.io/mlflow/`
- **Prometheus Metrics:** `https://<EXTERNAL_IP>.sslip.io/metrics`

---

## Bước 5: Chạy Script Kaggle 2×T4 từ laptop đẩy thẳng lên Website GCP

Điểm cực hay là bạn **không cần cài Kaggle trên VM** — cứ chạy script từ laptop của bạn và trỏ `--base-url` thẳng vào link HTTPS của GCP VM:

```bash
# Chạy thật Kaggle 2x Tesla T4 -> tự Promote thẳng lên MLflow & Web GCP đang online!
.venv/bin/python pipelines/demo_live_retrain_kaggle.py \
  --mode kaggle_live \
  --base-url https://<EXTERNAL_IP>.sslip.io \
  --admin-password <SOCIAL_CARE_ADMIN_PASSWORD>
```

*(Lưu ý: ở chế độ chạy từ laptop đẩy sang VM, mọi metrics/decision/tags/alias `@champion` sẽ ghi trực tiếp lên MLflow & Web GCP qua API; sau khi chạy xong muốn reset sạch dữ liệu trên VM chỉ cần bấm nút **Reset Demo** ngay trên giao diện `/mlops`, hoặc SSH vào VM chạy `python -m pipelines.reset_demo_clean`.)*

---

## Quản lý chi phí & Sao lưu an toàn

- **Tắt VM khi không demo (để chỉ tốn ~\$0,80/tháng tiền đĩa):**
  Vào GCP Console → chọn `social-care-demo` → bấm **Stop** (khi bấm **Start** lại trước giờ bảo vệ 5 phút, nhờ `restart: unless-stopped`, cả 3 container tự bật lại; nếu IP ngoài đổi, cập nhật 3 dòng `PUBLIC_*` trong `.env.gcp` và chạy `docker compose -f compose.gcp.yaml --env-file .env.gcp up -d`).
- **Sao lưu nóng SQLite WAL (`demo.db` + `mlflow.db`) trên VM:**
  ```bash
  docker compose -f compose.gcp.yaml --env-file .env.gcp exec -T social-care \
    python -m pipelines.backup_social_care backup --tag pre-defense
  ```

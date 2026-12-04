# Spec 07 — Luma Travel & Dining: Social Care Hub & Continual MLOps Demo

- **Phiên bản:** `1.0`
- **Ngày lập:** `2026-12-01`
- **Mục tiêu thời gian:** **6 ngày** (`Ngày 1` → `Ngày 6` trước buổi demo lại với giảng viên hướng dẫn)
- **Nguyên tắc bất di bất dịch:**
  1. **Không đập phá Luma v1** ([`apps/assistant/`](../apps/assistant/)): giữ nguyên 100% mã nguồn, 464+ unit/integration tests, 5 browser tests, CI/CD và bằng chứng M3/M6 (`luma-handover-2026-11-01`).
  2. **Trung thực tuyệt đối về khoa học & thực nghiệm:** phân biệt rõ trên UI và tài liệu giữa **(a) Bằng chứng GPU thật 6.000 request (7 vòng Kaggle/Modal đã khóa SHA-256)**, **(b) Suy luận live GPU thật (Modal Champion V6)** và **(c) Chu kỳ mô phỏng nhanh 30 giây tại chỗ (fast-backend)** để kiểm chứng toàn bộ cơ chế Trigger → Snapshot → G1–G5 → MLflow → Rollback ngay trong phòng chấm.
  3. **Mọi dữ liệu lịch sử từ 0 → 6.000 phải truy vết được 1-1 trên MLflow UI** thông qua `decision_sha256` khớp với bảng số liệu trong khóa luận và bài báo hội nghị trường.

---

## 1. Bối cảnh & Yêu cầu cốt lõi cần giải quyết

### 1.1. Ba điểm nghẽn từ buổi demo trước
1. **Ứng dụng demo cũ (Luma 30 form cá nhân) bị đánh giá "chỉ để chơi":** nhập 1 câu text để mở form chức năng tĩnh không có nguồn dữ liệu thật và không phản ánh bài toán doanh nghiệp.
2. **MLflow bị đứt mạch từ mốc stream ~3.000:** [`runtime/mlflow.db`](../runtime/mlflow.db) chỉ dừng ở `intent-classifier` v5 (107 intent); 5 vòng từ mốc 3.046 → 5.541 (gồm Promote V6 – 117 intent và 4 lần Auto-Reject tại G4) chỉ nằm trong JSON ở [`runtime/modal/full-stream-20260928/`](../runtime/modal/full-stream-20260928/).
3. **Chưa làm nổi bật giá trị sống còn của MLOps ("giúp mô hình ổn định qua thời gian"):** người xem không thấy trực tiếp sự khác biệt giữa **mô hình tĩnh (V0)** và **mô hình qua vòng lặp MLOps (V6)**, không thấy **5/7 lần cổng G4 chặn bản suy thoái OOD**, và chưa có kịch bản chạy khép kín ghi thẳng lên MLflow UI.

### 1.2. Định vị sản phẩm mới: **Luma Travel & Dining — Social Care & Continual MLOps Hub**
Một **Website Thương mại Dịch vụ Du lịch, Ẩm thực & Thanh toán** (phong cách Traveloka / Klook — bán gói vé máy bay, thuê xe, đặt bàn nhà hàng đối tác & ưu đãi thẻ) đi kèm **Trung tâm Chăm sóc Bình luận Đa kênh (Social Care Hub)** và **Bảng Điều khiển MLOps (Continual MLOps Control Plane)**.

**Trả lời trực diện câu hỏi *"Nếu có 1 comment của khách hàng đổ về thì hệ thống làm được gì?"*:**
1. **Safe Auto-Reply ngay dưới bình luận:** Với yêu cầu quen thuộc, rủi ro thấp (`accept_reservations`, `flight_status`, `carry_on`, `order_status`, `restaurant_reviews`, `balance`, `apr`, `rewards_balance`, `travel_suggestion`...) → tự động trả lời ngay dưới comment khách hàng đúng ngôn ngữ gốc (EN hoặc VI).
2. **Auto-Triage & Ticket KHẨN CẤP (SLA):** Với bình luận khiếu nại/sự cố (`card_declined`, `damaged_card`, `report_lost_card`, `report_fraud`, `lost_luggage`, `cancel_reservation`, `freeze_account`...) → tự động tạo Ticket độ ưu tiên `URGENT`/`HIGH`, phân đúng phòng ban (*Thanh toán & Thẻ*, *Hỗ trợ Bay & Du lịch*, *Đặt bàn Nhà hàng*), đồng thời đăng phản hồi trấn an lịch sự.
3. **OOD Guardrail & Emerging Topic Radar:** Với bình luận spam, ngoài phạm vi hoặc **dịch vụ mới chưa kinh doanh/chưa học** (`book_hotel`, `exchange_rate`, `international_fees`, `transfer`, `account_blocked`, `confirm_reservation`, crypto...) → **khóa cứng không cho auto-reply bậy**, gắn cờ `OOD`, đưa vào hàng đợi kiểm duyệt nhân viên (HITL) và chạy **Semantic Clustering** để báo chủ đề mới đang bùng phát.
4. **Social Listening & Continual MLOps Closed Loop:** Thống kê nhu cầu/khiếu nại theo thời gian → khi tỷ lệ OOD vượt ngưỡng (`DRIFT_ALERT`), nhân viên duyệt nhãn cụm OOD mới → kích hoạt vòng lặp **Snapshot (Replay R10) → Retrain → 5 cổng G1–G5 → MLflow Registry → Auto-Promote / Auto-Reject (G4) → 1-Click Rollback**, và hành vi trả lời bình luận trên chính Website thay đổi ngay lập tức.

---

## 2. Phạm vi Nghiệp vụ & Khớp nối 100% với Model hiện có (Không train lại)

Toàn bộ danh mục dịch vụ của Website được ánh xạ chuẩn từ [`modal_v0_manifest.json`](../configs/modal_v0_manifest.json) (90 intent), [`modal_candidate5_manifest.json`](../configs/modal_candidate5_manifest.json) (107 intent), [`serving_manifest.json`](../runtime/modal/full-stream-20260928/champion/serving_manifest.json) (117 intent) và [`label_registry.json`](../data/processed/clinc_cgid_90_20_20_20_v1/label_registry.json) (150 intent):

| Mảng dịch vụ trên Website | Intent lõi (V0 – 90) | Intent mở rộng qua MLOps (+V5 & +V6) | Intent chưa học (**OOD thật với V6**) | Chính sách hành động mặc định |
|---|---|---|---|---|
| **Vé máy bay & Du lịch** (`travel`) | `book_flight`, `car_rental`, `travel_suggestion`, `international_visa`, `vaccines`, `plug_type`, `travel_alert`, `lost_luggage`, `translate` | **+V5:** `flight_status`, `travel_notification`<br>**+V6:** `carry_on` | `book_hotel`, `exchange_rate`, `timezone` | `lost_luggage`, `travel_alert` → **Ticket URGENT + Trấn an**; còn lại → **Auto-Reply** |
| **Nhà hàng & Ẩm thực** (`kitchen_and_dining`) | `restaurant_reservation`, `cancel_reservation`, `restaurant_suggestion`, `how_busy`, `nutrition_info`, `ingredients_list`, `ingredient_substitution` | **+V5:** `accept_reservations`, `restaurant_reviews` | `confirm_reservation`, `meal_suggestion`, `calories` | `cancel_reservation` → **Ticket HIGH + Xác nhận**; còn lại → **Auto-Reply** |
| **Đơn hàng, Thẻ & Thanh toán** (`credit_cards`, `banking`, `home`) | `order`, `rewards_balance`, `redeem_rewards`, `apr`, `credit_limit`, `bill_balance`, `transactions`, `spending_history`, `report_lost_card`, `report_fraud`, `freeze_account` | **+V5:** `order_status`, `card_declined`, `damaged_card`, `pay_bill`, `routing`<br>**+V6:** `balance`, `application_status` | `international_fees`, `transfer`, `account_blocked`, `bill_due`, `credit_limit_change` | `report_lost_card`, `report_fraud`, `card_declined`, `damaged_card`, `freeze_account` → **Ticket URGENT**; còn lại → **Auto-Reply / Tra cứu chính sách** |
| **Giao tiếp & Ngoài phạm vi** (`small_talk`, `OOS`) | `goodbye`, `are_you_a_bot`, `who_made_you` | **+V5:** `thank_you`, `what_can_i_ask_you`<br>**+V6:** `greeting` | Spam, crypto, hỏi linh tinh, dịch vụ mới | `small_talk` → **Auto-Reply thân thiện**; `OOD/OOS` → **CHẶN AUTO-REPLY + Đẩy Review Queue + Gom cụm** |

> **Lưu ý:** Champion V6 vẫn giữ nguyên toàn bộ không gian 117 nhãn như trong khóa luận. Các nhãn thuộc domain khác của CLINC150 (như `weather`, `time`, `calculator`, `pto_request`...) nếu xuất hiện sẽ được xử lý theo chính sách **"Ngoài phạm vi dịch vụ thương mại (Out-of-Policy)"** — không tạo form đồ chơi, chỉ ghi nhận chẩn đoán và chuyển nhân viên nếu cần.

---

## 3. Kiến trúc Hệ thống & Tách biệt an toàn khỏi Luma v1

### 3.1. Sơ đồ kiến trúc tổng thể

```mermaid
flowchart TB
    subgraph UI["Frontend Web — Luma Travel & Dining (Port 8010)"]
        T1["Tab 1: Trang Sản phẩm & Bài đăng<br/>(Comment trực tiếp EN/VI + Phát lô chiến dịch / CSV)"]
        T2["Tab 2: Bàn CSKH & Social Listening<br/>(Inbox, Ticket SLA, OOD Cluster Radar, Duyệt nhãn HITL)"]
        T3["Tab 3: Trung tâm MLOps<br/>(So sánh V0 vs V6, Biểu đồ 6.000 req + 7 vòng G1-G5,<br/>Chạy Live CT + Reject/Promote + 1-Click Rollback)"]
    end

    subgraph APP["Social Care Backend — FastAPI (apps/social_care/main.py)"]
        LANG["Language Detector + VI->EN Adapter<br/>(Primary: API / Google Translate; Fallback: Offline CPU opus-mt)"]
        ROUTE["Policy Action Engine<br/>(Auto-Reply EN/VI | Ticket SLA | OOD Block)"]
        CLUST["OOD Semantic Clustering<br/>(fastembed + sklearn / fallback TF-IDF)"]
        MON["Window Drift Monitor + Live CT Runner<br/>(G1-G5 Gate Simulator + Atomic Pointer + Rollback)"]
    end

    subgraph CORE["Lõi MLOps dùng chung (Không sửa apps/assistant/)"]
        GW["ModelGateway<br/>Live: Modal GPU V6 (intent-auto-66e5db1930067cbe)<br/>Compare: Static V0 / Fast Local Fallback"]
        DB["SQLite WAL riêng cho Demo<br/>runtime/social_care/demo.db"]
        HIST["Bằng chứng 6.000 req đã khóa<br/>runtime/modal/full-stream-20260928/"]
        MLF["MLflow Server (Port 5001)<br/>runtime/mlflow.db (đủ V0 -> V6 + 5 Reject G4 + Live runs)"]
        AF["Airflow 3 UI (tùy chọn Port 8183)<br/>deploy/airflow/dags/luma.py"]
    end

    T1 --> APP
    T2 --> APP
    T3 --> APP
    LANG --> GW
    GW --> ROUTE
    ROUTE --> DB
    ROUTE --> CLUST
    DB --> MON
    HIST --> T3
    HIST -.->|"Idempotent Backfill (SHA-256)"| MLF
    MON -->|"Live Run + Model Version + Alias"| MLF
    AF -.->|"Scheduled DAG"| MON
```

### 3.2. Cấu trúc thư mục mới (Tách bạch hoàn toàn khỏi Luma v1)

| Đường dẫn mới | Vai trò |
|---|---|
| `pipelines/sync_mlflow_full_stream.py` | Script đồng bộ idempotent 7 vòng thực nghiệm (`0 → 6.000`) từ `runtime/modal/full-stream-20260928/` vào `runtime/mlflow.db` kèm kiểm chứng SHA-256 và gắn tag minh bạch `ingestion_mode=verified_artifact_backfill`. |
| `pipelines/seed_social_care_demo.py` | Script import dữ liệu nền (seed) tái lập từ tập kiểm tra độc lập [`data/processed/clinc_cgid_90_20_20_20_v1/test_pool.jsonl`](../data/processed/clinc_cgid_90_20_20_20_v1/test_pool.jsonl) (không trùng tập train) vào Website: khởi tạo sẵn 4 bài đăng/dịch vụ, ~120 bình luận lịch sử, hàng đợi Ticket CSKH và biểu đồ Social Listening ngay khi mở web. |
| `src/intent_mlops/social_care/__init__.py` | Package nghiệp vụ Social Care & MLOps demo. |
| `src/intent_mlops/social_care/translator.py` | **Cross-Lingual Input Adapter (Cách A, zero-bloat dùng `httpx` sẵn có):** nhận diện ngôn ngữ (`vi`/`en`), dịch VI→EN bằng Primary API (`GEMINI_API_KEY` / `OPENAI_API_KEY` / Google Translate GTX endpoint với timeout 3s) + SQLite Cache + **Offline Fallback** (từ điển chuẩn hóa câu & thuật ngữ Du lịch/Nhà hàng/Thanh toán/OOD — không đòi cài PyTorch/`transformers`). |
| `src/intent_mlops/social_care/catalog.py` | Danh mục sản phẩm/bài đăng mẫu (Vé máy bay Đà Nẵng/Tokyo, Thuê xe, Nhà hàng Fine Dining, Gói Ưu đãi Thẻ), bảng ánh xạ 117 intent → hành động (`AUTO_REPLY` / `URGENT_TICKET` / `OOD_BLOCK`), mẫu phản hồi song ngữ EN/VI theo đúng chính sách từng intent. |
| `src/intent_mlops/social_care/store.py` | SQLite WAL store (`runtime/social_care/demo.db`) cho: `posts`, `comments`, `tickets`, `monitoring_windows`, `review_items`, `ood_clusters`, `mlops_cycles`, `active_serving_state` (hỗ trợ atomic switch & rollback). |
| `src/intent_mlops/social_care/clustering.py` | Gom cụm ngữ nghĩa các comment bị chặn OOD để hiển thị **Emerging Topic Radar** (dùng `fastembed` đã có trong repo hoặc fallback TF-IDF cosine khi chạy nhẹ). |
| `src/intent_mlops/social_care/engine.py` | Bộ điều phối xử lý comment (Single comment, Campaign Burst, CSV Upload, Compare V0 vs V6), bộ tính Monitoring Window + Drift Alert, và bộ chạy **Live Continual Learning Cycle** (Snapshot SHA-256 → Gate G1–G5 kịch bản Reject G4 & Promote → ghi live vào `MLflowModelRegistry` → Atomic Pointer & Rollback). |
| `src/intent_mlops/social_care/evidence_loader.py` | Đọc trực tiếp dữ liệu thật từ `runtime/modal/full-stream-20260928/` (`checkpoint/monitoring.jsonl`, `verified-summary.json`, `remote/decisions/*/promotion/decision.json`) và map 1-1 với `run_id` trên MLflow UI. |
| `apps/social_care/main.py` | FastAPI backend (cổng `8010`), phục vụ REST API + giao diện Web SPA hiện đại. |
| `apps/social_care/static/` | Giao diện Web 3 Tab sạch, sáng, hiện đại (HTML/CSS/JS thuần + Chart.js nội bộ hoặc SVG chart nhẹ — không cần build bước Node phức tạp). |
| `configs/social_care_demo.yaml` | Cấu hình chuẩn nối `registry.backend: mlflow`, `tracking_uri: sqlite:///runtime/mlflow.db`, hỗ trợ switch `modal_prototype` (GPU thật) ↔ `hybrid_calibrated` (dự phòng tức thì khi mạng phòng chấm lag). |
| `compose.demo.yaml` | Docker Compose 1 lệnh dựng trọn bộ demo: `mlflow` (`:5001`) + `social-care` (`:8010`) + (tùy chọn profile `airflow`). |
| `tests/test_social_care.py` & `tests/test_mlflow_full_sync.py` | Bộ kiểm thử tự động cho backfill MLflow, translator fallback, comment triage, OOD clustering, live G1–G5 reject/promote và rollback. |

---

## 4. Đặc tả Chi tiết 4 Khối Kỹ thuật Trọng tâm

### 4.1. Khối 1 — Đồng bộ MLflow đầy đủ 0 → 6.000 Request (Ưu tiên số 1)
Hiện tại [`runtime/mlflow.db`](../runtime/mlflow.db) chỉ có tới `intent-classifier` v5 (mốc 2.542). Cần đồng bộ đủ 5 vòng còn lại từ [`runtime/modal/full-stream-20260928/`](../runtime/modal/full-stream-20260928/):

| Mốc stream | Candidate / Version | Old → New intent | Old F1 (Champ → Cand) | New F1 | OOD F1 (Champ → Cand) | Quyết định | Alias / Tag trên MLflow |
|---:|---|---:|---:|---:|---:|---|---|
| 0 | `qwen3-v0-90` (v1) | 90 | — | — | — | Baseline V0 | Tag `stage=stage0`, `milestone=v0` |
| 1.800 | `candidate-20260913T091311-75b24ac1` (v4) | 90 + 12 | 98,38 → 98,44 | 96,35 | 87,15 → 85,34 | **Reject G4** | Tag `gate_status=REJECTED`, `failed_gates=G4_ood` |
| 2.542 | `candidate-20260918T011955-1e8985b1` (v5) | 90 + 17 | 98,38 → 97,15 | 95,55 | 78,14 → 86,00 | **Promote V5** | Alias **`@rollback`** |
| **3.046** | `candidate-20260921T015948-09bc12e4` (**mới**) | 107 + 5 | 95,84 → 96,60 | 92,04 | 85,68 → 83,22 | **Reject G4** | Tag `gate_status=REJECTED`, `decision_sha256=500f12ff...` |
| **3.548** | `candidate-auto-807e6fe469bb45b3` (**V6 – mới**) | 107 + 10 | 95,84 → 96,26 | 97,02 | 85,43 → 85,76 | **Promote V6** | Alias **`@champion`** (117 intents!) |
| **4.295** | `candidate-auto-87ea3042f6d84482` (**mới**) | 117 + 10 | 96,21 → 96,78 | 92,77 | 88,90 → 86,00 | **Reject G4** | Tag `gate_status=REJECTED`, `decision_sha256=0b464476...` |
| **4.798** | `candidate-auto-00d784fc45974881` (**mới**) | 117 + 11 | 96,21 → 96,51 | 96,30 | 89,69 → 86,58 | **Reject G4** | Tag `gate_status=REJECTED`, `decision_sha256=3b48b721...` |
| **5.541** | `candidate-auto-3b0d05b11361475d` (**mới**) | 117 + 18 | 96,21 → 96,45 | 97,12 | 90,17 → 87,57 | **Reject G4** | Tag `gate_status=REJECTED`, `decision_sha256=96411d7d...` |

**Yêu cầu kỹ thuật bắt buộc cho script `pipelines/sync_mlflow_full_stream.py`:**
- **Idempotent 100%:** Tìm theo tag `decision_sha256` trước khi tạo run/model version mới — chạy lại nhiều lần không bao giờ sinh bản ghi trùng.
- **Bảo toàn backup DB:** Tự động sao lưu `runtime/mlflow.db` sang `runtime/mlflow.db.bak-pre-sync` trước khi ghi.
- **Log đầy đủ 4 nhóm dữ liệu để bật lên chất MLOps trên MLflow UI:**
  1. **Params:** `sequence_trigger`, `old_intent_count`, `new_intent_count`, `total_intent_count`, `base_model`, `ood_threshold`, `replay_policy=R10`, `bootstrap_resamples=2000`, `prompt_template_version`.
  2. **Metrics:** `old_champion_f1`, `old_candidate_f1`, `old_delta_lcb`, `new_candidate_f1`, `new_f1_lcb`, `ood_champion_f1`, `ood_candidate_f1`, `ood_delta_lcb`, `candidate_fpr95`, `candidate_known_fpr_upper`, `candidate_p95_latency_ms`, `peak_vram_gb`, `gates_passed_count`.
  3. **Tags minh bạch nguồn gốc:** `ingestion_mode=verified_artifact_backfill` (phân biệt rạch ròi với `ingestion_mode=live_continual_pipeline` của các vòng chạy live trên website), `decision_sha256`, `protocol_sha256`, `kaggle_training_ref`, `kaggle_evaluation_ref`, `original_run_date`, `gate_status` (`PROMOTED` / `REJECTED`), `failed_gates`.
  4. **Artifacts đính kèm trực tiếp trong MLflow:** `decision.json`, `evaluation_plan.json`, `serving_manifest.json` (với V6), `label_schema.json` và `prompt_template.txt`.
- **Log thêm 1 run tổng hợp 24 cửa sổ monitoring (`stream-6000-monitoring-timeline`)** với metric theo từng `step = 1..24` (`window_ood_rate`, `cumulative_known_intents`, `reviews_resolved`) để **ngay trong tab Charts của MLflow UI vẽ lên được đường ổn định qua 6.000 request!**

---

### 4.2. Khối 2 — Tầng Chuẩn hóa Ngôn ngữ `VI → EN` (Cách A + Fallback an toàn)

```text
Comment đầu vào (EN hoặc VI)
  │
  ▼
[Language Detector] (< 1ms: kiểm tra dấu tiếng Việt + từ khóa chức năng VI)
  ├── EN ──▶ Direct Path (giữ nguyên nguyên bản, 0ms dịch, 0 sai lệch ngưỡng)
  └── VI ──▶ [Translation Cache SQLite (`translation_cache`)]
                ├── Hit ──▶ trả ngay bản EN đã cache (< 2ms)
                └── Miss ─▶ 1. Primary API (dùng `httpx`, timeout 3.0s):
                            - Gemini REST (`GEMINI_MODEL`, mặc định `gemini-2.5-flash-lite`, `temperature=0`) nếu có `GEMINI_API_KEY` (Free Tier trên Google AI Studio — không đụng credit GCP)
                            - OpenAI REST (`OPENAI_MODEL`, mặc định `gpt-4o-mini`) nếu có `OPENAI_API_KEY`
                            - Google Translate GTX endpoint (`translate.googleapis.com/translate_a/single`, 0 đồng, không cần API key) nếu không đặt key hoặc API trên lỗi/404/rate-limit
                            2. Fallback Offline (0 phụ thuộc nặng, chạy ngay khi mất mạng):
                               Bảng chuẩn hóa câu/cụm thuật ngữ Du lịch – Ẩm thực – Thanh toán – OOD
                               + lưu vết `provider="offline_phrasebook"`
  │
  ▼
[Qwen3-4B QLoRA Router + Prototype OOD Detector]
  │
  ▼
[Bilingual Action Engine]
  ├── Nếu gốc là EN ──▶ Auto-Reply & Ticket bằng Tiếng Anh
  └── Nếu gốc là VI ──▶ Auto-Reply & Ticket bằng Tiếng Việt
                        + Gắn badge minh bạch: "VI → EN Adapter" (hiện câu gốc & câu EN chuẩn hóa)
```

- **Đảm bảo không bao giờ sập giữa buổi chấm:** Nếu phòng chấm mất internet hoặc API bị chặn, hệ thống tự rơi về **Fallback Offline** trong < 200ms mà người dùng không thấy lỗi crash.

---

### 4.3. Khối 3 — 3 Chế độ Model Serving & So sánh trực tiếp V0 vs V6
1. **Chế độ Live GPU thật (`modal_prototype`):** Gọi trực tiếp endpoint Modal của Champion V6 (`intent-auto-66e5db1930067cbe`) — hiển thị rõ latency thật, cold-start badge nếu container vừa thức dậy, và `model_version` + `manifest_sha256` thật.
2. **So sánh đối chứng `Static V0 (90)` vs `Continual Champion V6 (117)`:**
   - Cho phép gạt công tắc đổi model đang phục vụ trang web (hoặc bấm nút **"Chạy so sánh song song V0 vs V6"** trên cùng 1 comment hoặc 1 đợt comment chiến dịch!).
   - *Nguyên tắc minh bạch:* Khi so sánh đối chứng V0 và V6 trên dữ liệu test/preset, sử dụng điểm dự đoán thật đã lưu của V0/V6 (nếu nằm trong tập kiểm chứng đã chạy GPU) hoặc gọi trực tiếp endpoint Modal V0/V6; nếu không gọi được Modal V0 (để tiết kiệm cold-start thứ 2), hiển thị rõ quy tắc phạm vi nhãn V0 (90 nhãn) vs V6 (117 nhãn) với badge nguồn suy luận minh bạch.
3. **Chế độ Dự phòng nhanh (`hybrid_local_fallback`):** Chỉ bật thủ công khi Wi-Fi phòng chấm đứt hoàn toàn — dùng bộ phân loại cục bộ phản ánh đúng tập nhãn V0 (90) / V6 (117) / V7-demo (118) để demo vẫn chạy trơn tru 100%, hiển thị rõ nhãn `LOCAL FALLBACK MODE` trên thanh trạng thái (không giả vờ là GPU thật).

---

### 4.4. Khối 4 — Thiết kế Giao diện Website 3 Tab (`apps/social_care/`)

#### Tab 1: **Trang Thương mại Dịch vụ & Bình luận Khách hàng** *(Mặt tiền thực tiễn)*
- Header thương hiệu **Luma Travel & Dining** + thanh trạng thái Model đang phục vụ (hiển thị live: `@champion v6 · 117 intents · OOD threshold 0.1209 · Modal GPU / Fallback` + nút đổi sang `Static V0` để test trực tiếp!).
- **4 thẻ sản phẩm/bài đăng khuyến mãi thực tế:**
  1. *Đường bay TP.HCM ↔ Đà Nẵng / Tokyo (Vé máy bay & Hành lý)*
  2. *Chuỗi Nhà hàng Ẩm thực Biển & Đặt bàn Cao cấp*
  3. *Gói Thuê xe Tự lái & Bảo hiểm Du lịch Quốc tế*
  4. *Cổng Thanh toán Thẻ Quốc tế & Đổi điểm Thưởng*
- **Khu vực Bình luận trực tiếp dưới mỗi bài đăng:**
  - Người dùng/thầy gõ bình luận bất kỳ (**Tiếng Anh hoặc Tiếng Việt**) → bấm Gửi.
  - Có sẵn **6 nút "Thử nhanh tình huống"** (gồm cả EN và VI: hỏi hành lý xách tay `carry_on`, hỏi đặt bàn `accept_reservations`, báo thẻ bị từ chối `card_declined`, tra đơn hàng `order_status`, **đòi đặt khách sạn `book_hotel` [OOD!]**, **spam crypto [OOD!]**).
  - Có nút **"Phát luồng bình luận chiến dịch (20–30 câu)"** và **"Import file CSV bình luận"** để bắn cả đợt comment (mô phỏng làn sóng khách đột ngột hỏi đặt khách sạn `book_hotel` và phí quốc tế `international_fees`).
- **Phản hồi tức thì ngay dưới comment:**
  - Badge phân loại: `Intent` + `OOD Distance / 0.1209` + `Ngôn ngữ (Direct EN / VI→EN)` + `Hành động`.
  - Nếu `AUTO_REPLY`: câu trả lời tự động xuất hiện ngay dưới comment!
  - Nếu `URGENT_TICKET`: hiện thẻ cảnh báo đỏ + mã Ticket (`#TK-0014 · Ban Thanh toán & Thẻ · URGENT`) + phản hồi trấn an.
  - Nếu `OOD_BLOCK`: hiện khung vàng **"Đã khóa Auto-Reply (Phát hiện ngoài phạm vi / Nhu cầu mới) — Đã chuyển nhân viên & gom cụm"**.

#### Tab 2: **Bàn CSKH, Ticket & Social Listening** *(Giá trị vận hành & Khoa học dữ liệu)*
- **4 KPI thực tế:** Tổng bình luận đã xử lý | Tỷ lệ tự động trả lời (`Auto-Resolution %`) | Ticket khẩn cấp đang mở | Tỷ lệ OOD cửa sổ hiện tại (kèm cờ cảnh báo `DRIFT_ALERT` khi vượt ngưỡng).
- **Khu vực 1 — Social Listening Analytics:**
  - Biểu đồ cột: Top chủ đề khách hàng đang hỏi/khiếu nại nhiều nhất.
  - Biểu đồ tròn/thanh ngang: Tỷ lệ phân luồng (`Auto-Reply` vs `Ticket CSKH` vs `Chặn OOD`).
- **Khu vực 2 — Hàng đợi Ticket CSKH:** Lọc theo phòng ban (*Thẻ & Thanh toán*, *Bay & Du lịch*, *Nhà hàng*), cập nhật trạng thái xử lý (`OPEN → IN_PROGRESS → RESOLVED`).
- **Khu vực 3 — Radar Chủ đề Mới nổi (OOD Clustering) & Duyệt nhãn HITL:**
  - Tự động gom các comment bị chặn OOD thành từng cụm ngữ nghĩa (ví dụ: *Cụm #1: 8 bình luận tương đồng — mẫu tiêu biểu: "Can I book a hotel in Da Nang?", "Tôi muốn đặt phòng khách sạn gần biển"*).
  - Nhân viên chỉ cần gán nhãn cho cả cụm (`book_hotel`) hoặc từng mẫu + bấm **Xác nhận đưa vào tập dữ liệu học mới** → tăng bộ đếm dữ liệu sẵn sàng cho chu kỳ Retrain!

#### Tab 3: **Trung tâm MLOps & Governance** *(Trái tim chứng minh "ổn định qua thời gian")*
- **Khu vực 1 — Dòng thời gian Thực nghiệm Thật 6.000 Request (24 cửa sổ):**
  - Biểu đồ đường đọc trực tiếp từ `runtime/modal/full-stream-20260928/checkpoint/monitoring.jsonl`: hiển thị **OOD Rate qua 24 cửa sổ**, đánh dấu rõ 2 mốc **Promote (2.542 → V5, 3.548 → V6)** và 5 mốc **Auto-Reject G4 (1.800, 3.046, 4.295, 4.798, 5.541)**.
  - Bảng tương tác 7 vòng G1–G5: bấm vào từng vòng mở chi tiết 5 cổng (`G1 Data`, `G2 Old`, `G3 New`, `G4 OOD`, `G5 Serving`) + nút **"Mở đúng Run trên MLflow UI"** (`http://127.0.0.1:5001/#/experiments/1/runs/<run_id>`).
  - Hộp tóm tắt **Serving Parity Gate (M7 — vLLM No-Go)**: trình bày ngắn gọn bằng chứng `19/29` mẫu lệch > `1e-4`, `1` mẫu lật quyết định → lý do giữ Transformers/PEFT NF4.
- **Khu vực 2 — Điều khiển Vòng lặp Continual MLOps Live (ghi trực tiếp live vào MLflow với tag `ingestion_mode=live_continual_pipeline`!):**
  - **Chế độ Tự động hoàn toàn (Auto-Scheduler — Zero-Click):** Bật công tắc `Auto-Scheduler (mỗi 10 giây)` để chứng minh tính tự động thật trước mặt thầy — sau khi nhân viên duyệt nhãn cụm OOD ở Tab 2, **không cần bấm thêm bất kỳ nút nào**, scheduler nền tự phát hiện đủ ngưỡng dữ liệu, tự đóng Snapshot, tự chạy đánh giá 5 cổng G1–G5, tự ghi trực tiếp lên MLflow UI và tự Reject/Promote!
  - **Chế độ Từng bước (Step-by-step để giảng giải chậm với thầy):**
    - Nút **Bước 1: Đóng gói Immutable Snapshot (Replay R10)** từ các nhãn vừa duyệt ở Tab 2 → hiển thị `snapshot_sha256`, số mẫu mới + số mẫu replay cũ.
    - Nút **Bước 2A: Chạy Gate G1–G5 — Kịch bản Ứng viên Suy thoái OOD** → G1/G2/G3/G5 xanh, **G4 báo đỏ (`OOD delta LCB = -3.4%`) → `AUTO-REJECT`**, ghi run bị từ chối lên **MLflow UI**, Production giữ nguyên Champion V6!
    - Nút **Bước 2B: Chạy Gate G1–G5 — Kịch bản Ứng viên Đạt chuẩn (thêm `book_hotel`)** → Cả 5 cổng G1–G5 xanh → **`AUTO-PROMOTE`**, đăng ký version mới vào **MLflow Registry**, chuyển alias `@champion`, cập nhật Atomic Pointer! *(Quay lại Tab 1 gửi lại câu đặt khách sạn → thấy bot đã hiểu và trả lời ngay!)*
    - Nút **Bước 3: 1-Click Rollback** → hoàn tác alias `@champion` về lại `V6` trên cả **MLflow Registry** và Website trong 1 giây!
  - *(Hiển thị badge minh bạch: "Chu kỳ kiểm thử nhanh 30 giây dùng fast-backend thay cho bước train GPU 15 phút trên Kaggle; toàn bộ 7 vòng train GPU thật được lưu vết SHA-256 trên MLflow".)*

---

## 5. Đặc tả REST API chính (`apps/social_care/main.py`)

| Method & Path | Chức năng |
|---|---|
| `GET /api/health` | Trạng thái dịch vụ, model đang phục vụ, chế độ suy luận (`modal_prototype` / `hybrid_fallback`), trạng thái MLflow & Translator. |
| `GET /api/posts` | Danh sách bài đăng/dịch vụ kèm toàn bộ bình luận và auto-reply đã lưu. |
| `POST /api/comments` | Nhận 1 bình luận (EN/VI) → Language Detect → VI→EN Adapter → Predict (active model) → Action Engine → lưu DB → cập nhật Monitoring Window. |
| `POST /api/comments/compare` | Chạy so sánh song song `Static V0 (90)` vs `Active Champion (117+)` trên cùng 1 bình luận. |
| `POST /api/comments/burst` | Phát nhanh 1 đợt bình luận chiến dịch (ví dụ: 15 câu hỗn hợp + 10 câu `book_hotel` OOD) để kích nổ `DRIFT_ALERT`. |
| `POST /api/comments/import-csv` | Upload file CSV bình luận (cột `text`, tùy chọn `post_id`, `author`) và xử lý hàng loạt. |
| `GET /api/analytics` | Dữ liệu Social Listening (top intents, tỷ lệ Auto-Reply / Ticket / OOD, biểu đồ cửa sổ drift). |
| `GET /api/tickets` & `PATCH /api/tickets/{id}` | Danh sách & cập nhật trạng thái Ticket CSKH. |
| `GET /api/ood/clusters` | Danh sách cụm ngữ nghĩa OOD đang chờ duyệt. |
| `POST /api/ood/review` | Gán nhãn cho 1 mẫu hoặc 1 cụm OOD (Human-in-the-loop) → cộng vào kho dữ liệu chuẩn bị retrain. |
| `GET /api/mlops/history-6000` | Trả về dữ liệu thật 24 cửa sổ + 7 vòng G1–G5 + link trực tiếp sang MLflow Run ID tương ứng. |
| `POST /api/mlops/switch-model` | Đổi nhanh model đang phục vụ giữa `v0`, `v6` hoặc bản vừa promote để so sánh trực tiếp trên Tab 1. |
| `POST /api/mlops/cycle/snapshot` | Tạo Immutable Snapshot từ nhãn đã duyệt ở Tab 2 (trả `snapshot_sha256`). |
| `POST /api/mlops/cycle/run-gate` | Chạy đánh giá 5 cổng G1–G5 (`scenario=reject_g4` hoặc `scenario=promote_pass`), ghi trực tiếp Run + Model Version + Alias vào **MLflow** và cập nhật Atomic Pointer nếu pass. |
| `POST /api/mlops/rollback` | Hoàn tác về phiên bản `@rollback` (V6) trên cả MLflow Registry và ứng dụng đang chạy. |

---

## 6. Lộ trình Thực thi Chi tiết trong 6 Ngày

### Ngày 1 — Đồng bộ toàn bộ 0 → 6.000 vào MLflow + Kiểm chứng UI *(Rủi ro cao nhất, chốt xong sớm nhất!)*
- **Công việc:**
  1. Sao lưu `runtime/mlflow.db`.
  2. Viết [`pipelines/sync_mlflow_full_stream.py`](../pipelines/sync_mlflow_full_stream.py) đọc toàn bộ bằng chứng từ [`runtime/modal/full-stream-20260928/`](../runtime/modal/full-stream-20260928/) để đồng bộ idempotent các vòng `3.046`, `3.548` (Promote V6), `4.295`, `4.798`, `5.541` + run `stream-6000-monitoring-timeline` (24 cửa sổ).
  3. Chạy đồng bộ, thiết lập alias `@champion` → V6 (117 intents), `@rollback` → V5 (107 intents).
  4. Viết `tests/test_mlflow_full_sync.py` kiểm chứng idempotency, SHA-256 và alias.
  5. Mở MLflow UI (`http://127.0.0.1:5001`) kiểm tra trực quan đủ biểu đồ, bảng so sánh metrics, artifacts (`decision.json`, `label_schema.json`) và Model Registry.
- **Tiêu chí hoàn thành (DoD):** F5 MLflow UI thấy rõ tiến trình V0 → V5 → V6 + 5 bản Reject G4, khớp 100% số liệu trong [`docs/full-stream-completion.md`](../docs/full-stream-completion.md).

### Ngày 2 — Core Backend Social Care + Translator VI→EN (Cách A) + Model Gateway
- **Công việc:**
  1. Xây dựng `src/intent_mlops/social_care/catalog.py` (4 bài đăng Du lịch – Ẩm thực – Thanh toán, quy tắc routing 117 intent, câu trả lời mẫu EN/VI chuyên nghiệp).
  2. Xây dựng `src/intent_mlops/social_care/translator.py`: Language Detector + Primary API (`GEMINI_API_KEY` / `OPENAI_API_KEY` / Google Translate GTX via `httpx`, timeout 3s) + SQLite Cache + Offline Phrasebook Fallback (0 dependency nặng).
  3. Xây dựng `src/intent_mlops/social_care/store.py` (SQLite WAL) và `clustering.py` (OOD Semantic Clustering).
  4. Nối `ModelGateway` (Modal GPU V6 live + chế độ đối chứng V0 + chế độ fallback cục bộ).
- **Tiêu chí hoàn thành (DoD):** Test chạy qua Python cho cả 20 câu tiếng Anh và 20 câu tiếng Việt (kể cả lúc tắt mạng kiểm tra offline fallback) đều phân đúng nhánh `AUTO_REPLY` / `URGENT_TICKET` / `OOD_BLOCK`.

### Ngày 3 — Engine MLOps Live (Drift → Review → Snapshot → G1–G5 → MLflow Live → Rollback) & FastAPI
- **Công việc:**
  1. Xây dựng `src/intent_mlops/social_care/evidence_loader.py` (đọc thật 24 cửa sổ + 7 vòng + nối `mlflow_run_id`).
  2. Xây dựng `src/intent_mlops/social_care/engine.py`: quản lý Monitoring Window, Drift Alert, Campaign Burst, CSV Import, Snapshot Builder, Live Gate Evaluator (nhánh G4 Reject + nhánh Promote ghi trực tiếp lên `MLflowModelRegistry`) và 1-Click Rollback.
  3. Xây dựng đầy đủ REST API trong `apps/social_care/main.py` và cấu hình `configs/social_care_demo.yaml`.
  4. Viết `tests/test_social_care.py` bao phủ toàn bộ luồng API.
- **Tiêu chí hoàn thành (DoD):** Chạy `pytest` xanh 100% (bao gồm toàn bộ 464+ test cũ của Luma v1 không bị ảnh hưởng!).

### Ngày 4 — Giao diện Website 3 Tab (`apps/social_care/static/`)
- **Công việc:**
  1. Thiết kế & code giao diện Web hiện đại, rõ ràng, chuyên nghiệp (tông sáng tin cậy kiểu Traveloka/Klook + bảng điều khiển quản trị sắc nét):
     - **Tab 1:** Trang sản phẩm/bài đăng + luồng bình luận trực tiếp + nút thử nhanh EN/VI + nút Phát luồng chiến dịch / Upload CSV + nút so sánh V0 vs V6.
     - **Tab 2:** KPI + Biểu đồ Social Listening + Bảng Ticket SLA + Radar cụm OOD & duyệt nhãn 1-click.
     - **Tab 3:** Biểu đồ 6.000 request (24 cửa sổ) + Bảng 7 vòng G1–G5 bấm mở thẳng MLflow UI + Tóm tắt M7 vLLM Parity Gate + Bảng chạy Live CT (Snapshot → Reject G4 → Promote → Rollback).
  2. Cài cắm trạng thái loading rõ ràng khi Modal GPU cold start (hiện thông báo *"Đang đánh thức GPU Modal..."* để không tưởng treo trang).
- **Tiêu chí hoàn thành (DoD):** Chạy thử trọn luồng trên trình duyệt Chrome/Edge không lỗi JS, thao tác mượt, biểu đồ sắc nét.

### Ngày 5 — Đóng gói Docker Compose 1 lệnh + Kiểm thử End-to-End (Có Modal GPU thật & Kịch bản Mất mạng)
- **Công việc:**
  1. Viết `compose.demo.yaml` dựng đồng bộ **MLflow (`:5001`) + Social Care Hub (`:8010`)** (và gắn link/profile chạy cùng **Airflow UI** nếu muốn chiếu thêm DAG `luma_continual_lifecycle`).
  2. Chạy diễn tập toàn bộ kịch bản với **Modal GPU V6 thật** (kiểm tra latency ấm, cold start, ghi vết live vào MLflow, Rollback 1 click, reset dữ liệu demo sạch bằng 1 lệnh `reset-demo` để luôn có trạng thái đẹp trước khi vào phòng gặp thầy!).
  3. Diễn tập kịch bản **tắt Wi-Fi** (kiểm tra Translator Offline Fallback + Local Fallback Mode) để đảm bảo 0% nguy cơ "chết đứng" tại phòng chấm.
  4. Chạy lại toàn bộ regression check (`ruff`, `pytest`, kiểm tra Luma v1 vẫn xanh).
- **Tiêu chí hoàn thành (DoD):** `docker compose -f compose.demo.yaml up -d` lên đủ dịch vụ xanh trong < 60 giây, nút `Reset Demo` đưa kịch bản về trạng thái sạch chuẩn bị trình chiếu.

### Ngày 6 — Chốt kịch bản nói chuyện với thầy + Cập nhật ảnh chụp khóa luận & Diễn tập 2 lượt
- **Công việc:**
  1. Chụp bộ ảnh sắc nét từ hệ thống mới (Tab 1 Comment Auto-Reply/Ticket/OOD, Tab 2 Social Listening & OOD Clustering, Tab 3 Timeline 6.000 req + MLflow UI đủ 7 vòng V0→V6 + 5 Reject G4) để cập nhật Chương 4 khóa luận khi cần.
  2. Diễn tập chạy demo trọn gói **7–10 phút** đúng đồng hồ, thử trước toàn bộ câu hỏi phản biện khó của thầy (xem Mục 7 bên dưới).
  3. Chuẩn bị 1 file CSV mẫu (`data/demo/travel_dining_campaign_comments.csv`) gồm 30 bình luận thực tế (pha trộn câu cũ, câu V5/V6 mới và đợt `book_hotel` OOD) để bấm import trực tiếp trong buổi demo.

---

## 7. Kịch bản Demo 8 Phút & Bộ Câu Trả Lời Phản Biện trước mặt Thầy

### 7.1. Trình tự Demo 8 phút (Đánh trúng từng điểm thầy chê lần trước)
1. **Phút 0–2 (Tính thực tiễn — Tab 1):** Mở Web Thương mại Du lịch & Ẩm thực **Luma Travel & Dining**. Mời thầy gõ trực tiếp (hoặc chọn) 3 bình luận (có cả Tiếng Anh & Tiếng Việt):
   - Câu hỏi dịch vụ quen (`carry_on` / `accept_reservations`) → **Bot tự trả lời ngay dưới bình luận**.
   - Câu khiếu nại sự cố (`card_declined` / `lost_luggage`) → **Tự tạo Ticket URGENT phân phòng ban**.
   - Câu dịch vụ mới chưa kinh doanh (`book_hotel`: *"Tôi muốn đặt phòng khách sạn ở Đà Nẵng"*) → **OOD Gate chặn cứng không trả lời bậy**, chuyển hàng đợi gom cụm.
2. **Phút 2–4 (Sự cần thiết của MLOps — Đối chứng V0 tĩnh vs V6 MLOps):**
   - Gạt công tắc về **Static V0 (90 intent)** và chạy lại đúng câu `card_declined` / `order_status` / `carry_on` → cho thầy thấy **mô hình tĩnh không hiểu các nhu cầu mới phát sinh theo thời gian**.
   - Gạt về **Champion V6 (117 intent)** → xử lý mượt ngay lập tức.
3. **Phút 4–6 (Khả năng giữ mô hình ổn định qua thời gian — Tab 3 + MLflow UI):**
   - Mở biểu đồ **6.000 request (24 cửa sổ)** và **MLflow UI (`:5001`)** cho thấy đủ **7 vòng retrain (V0 → V5 → V6 và 5 vòng tự động REJECT tại G4)**.
   - Nhấn mạnh: *"MLOps không chỉ là tự train lại; giá trị lớn nhất để hệ thống ổn định là **cổng G4 đã tự động chặn 5/7 bản candidate bị tụt OOD** — nếu không chặn, bot trực Page sẽ bắt đầu trả lời bậy vào comment spam/lạ!"*
4. **Phút 6–8 (Vòng lặp khép kín Live + Rollback):**
   - Bấm **Phát luồng 25 bình luận chiến dịch** (hoặc Import CSV) chứa đợt khách đòi đặt khách sạn `book_hotel` → OOD Rate nhảy vọt nổ **`DRIFT_ALERT`**.
   - Qua Tab 2 xem **Radar cụm OOD** gom gọn nhóm `book_hotel` → bấm duyệt nhãn cả cụm.
   - Qua Tab 3: tạo **Immutable Snapshot** → chạy thử **Kịch bản G4 Reject** (thấy cổng đỏ bảo vệ production) → chạy **Kịch bản Promote** → **F5 MLflow UI thấy ngay version mới + `@champion` chuyển đổi** → quay về Tab 1 thấy câu đặt khách sạn đã được tự động trả lời → bấm **1-Click Rollback** quay về V6!

### 7.2. Trả lời 5 câu hỏi khó có khả năng thầy sẽ hỏi lại
1. ***"Dữ liệu 6.000 mẫu của em là làm offline hay tự động thật?"***
   - Trả lời thẳng & mở code nếu thầy muốn xem: *"Dữ liệu đầu vào là bộ chuẩn CLINC150 phát lại dạng luồng (Streaming Replay) có trễ nhãn 50 request để đo định lượng khách quan. Còn quy trình vận hành từ mốc 3.046 → 6.000 là **tự động hoàn toàn trên Cloud** ([`deploy/modal_cycle3046.py`](../deploy/modal_cycle3046.py), [`pipelines/advance_3046_cycle.py`](../pipelines/advance_3046_cycle.py), [`pipelines/automatic_promotion.py`](../pipelines/automatic_promotion.py)): tự chạy lịch 30 phút trên Modal, tự gọi GPU, tự đóng snapshot, tự push train & eval lên Kaggle, tự chạy 5 cổng G1–G5, tự chặn 4 vòng G4 và tự gọi `modal deploy` để promote V6 (`intent-auto-66e5db1930067cbe`). Việc chia chặng chỉ là giới hạn bảo vệ ngân sách cloud (Budget Guard)."*
2. ***"Sao các vòng sau 3.000 lại đồng bộ vào MLflow sau?"***
   - *"Trong lúc chạy dài trên cloud, coordinator ghi toàn bộ kết quả dưới dạng immutable JSON ký mã băm SHA-256 để cô lập bảo mật (không mở MLflow local ra public), sau đó đồng bộ idempotent vào MLflow bằng [`pipelines/sync_mlflow_full_stream.py`](../pipelines/sync_mlflow_full_stream.py) kèm đầy đủ `decision_sha256` và `kaggle_kernel_ref` khớp 1-1 với bảng kết quả bài báo. Còn luồng vận hành trên website hiện tại ghi trực tiếp live vào MLflow."*
3. ***"Sao không triển khai bằng vLLM hay TGI cho nhanh?"***
   - *"Em đã chạy thực nghiệm kiểm định tương đương Serving Parity Gate M7 ([`docs/luma-m7.md`](../docs/luma-m7.md)) trên vLLM 0.32.0 + BitsAndBytes với 48 mẫu khóa. Kết quả có 19/29 mẫu lệch sai số hidden-state > `1e-4` và 1 mẫu bị lật quyết định OOD (`clinc_test_02365`). Theo nguyên tắc MLOps, không đạt parity gate thì ra quyết định No-Go để giữ độ ổn định phát hiện OOD bằng Transformers + PEFT 4-bit NF4 (chỉ tốn 3,02 GB VRAM)."*
4. ***"Sao không train tiếng Việt mà lại qua bước dịch VI→EN?"***
   - *"Mô hình lõi và ngưỡng OOD `0.12086` được huấn luyện và hiệu chỉnh trên chuẩn mở quốc tế CLINC150 (tiếng Anh). Đưa trực tiếp tiếng Việt vào tâm cụm tiếng Anh sẽ gây lệch phân phối nhúng (Cross-Lingual Embedding Shift). Tầng VI→EN Adapter giúp web du lịch phục vụ song ngữ (khách quốc tế đi thẳng, khách Việt qua chuẩn hóa minh bạch + trả lời tiếng Việt) mà bảo toàn hoàn toàn độ hiệu chuẩn OOD."*
5. ***"Ứng dụng Luma cũ đâu rồi?"***
   - *"Em vẫn giữ nguyên Luma cũ cùng toàn bộ 464+ bài test CI và bằng chứng Rollback/Recovery M3–M6, đồng thời chứng minh tính tách biệt Model-as-a-Service bằng cách cắm đúng lõi mô hình và hệ thống MLOps đó sang tầng ứng dụng Thương mại Dịch vụ & Social Care thực tiễn hơn theo góp ý của thầy."*


---

## 8. Hợp đồng Triển khai Chi tiết cho Coding Agent (Hydrogen Handoff Contract)

> Phần này dành trực tiếp cho agent/lập trình viên triển khai (**Hydrogen**). Mọi đường dẫn, schema, gói cài đặt và bất biến bên dưới đã được **kiểm chứng trực tiếp trên repository**; tuyệt đối không đoán mò schema và không sửa các vùng cấm.

### 8.1. Ranh giới bảo vệ bắt buộc (HARD GUARDRAILS — KHÔNG ĐƯỢC SỬA)
Tuyệt đối **KHÔNG xóa, KHÔNG đổi tên, KHÔNG sửa đổi** các đường dẫn sau (đang bảo vệ 464+ unit tests, 5 browser tests, CI/CD và bằng chứng khóa luận):
- `apps/assistant/` (toàn bộ Luma v1 & staff UI)
- `src/intent_mlops/assistant/` và `src/intent_mlops/support/`
- `runtime/app.db` (database cũ của Luma/core API)
- `runtime/modal/full-stream-20260928/` (chỉ được **ĐỌC**, tuyệt đối không ghi đè!)
- `data/processed/clinc_cgid_90_20_20_20_v1/` (chỉ được **ĐỌC**)
- `tests/test_assistant*.py`, `tests/test_luma_*.py`, `tests/test_oidc_login.py`, `tests/browser/*`
- `compose.vm*.yaml`, `compose.ci.yaml`, `compose.release.yaml`

Mọi mã nguồn mới phải đặt tách biệt trong:
- `pipelines/sync_mlflow_full_stream.py`
- `pipelines/seed_social_care_demo.py`
- `src/intent_mlops/social_care/`
- `apps/social_care/`
- `configs/social_care_demo.yaml`
- `compose.demo.yaml`
- `tests/test_mlflow_full_sync.py`, `tests/test_social_care.py`

### 8.2. Môi trường Python `.venv` đã kiểm chứng (Không cài thêm gói nặng!)
Các gói **đã có sẵn trong `.venv`**:
- `fastapi==0.162.0`, `uvicorn==0.52.3`, `httpx==0.28.1`, `pydantic`, `PyYAML==6.0.3`
- `mlflow==3.15.1`
- `fastembed==0.9.1`, `scikit-learn==1.9.0`, `pandas==2.3.3`
- `modal==1.5.5`
- `pytest`, `ruff` (cấu hình trong `pyproject.toml`, `line-length = 100`)

Các gói **KHÔNG có trong `.venv`** (không được `import` bắt buộc):
- `transformers`, `sentencepiece`, `torch` → **KHÔNG đòi cài PyTorch/Transformers** cho translator hay fallback! Mọi thứ phải chạy thuần trên các gói đã cài sẵn ở trên.

### 8.3. Schema thật đã kiểm chứng của các tệp nguồn

1. **`runtime/modal/full-stream-20260928/checkpoint/monitoring.jsonl`** (24 dòng, mỗi dòng 1 JSON object):
   ```json
   {
     "champion_version": "qwen3-v0-90",
     "low_conf_rate": 0.052,
     "oos_rate": 0.064,
     "request_count": 250,
     "window_id": "window-0001"
   }
   ```
   > **Lưu ý quan trọng:** Tên trường là **`oos_rate`** (không phải `ood_rate`).

2. **`runtime/modal/full-stream-20260928/verified-summary.json`**:
   - Khóa chính: `events_processed` (`6000`), `monitoring_windows` (`24`), `review_selected` (`1200`), `review_resolved` (`1150`), `review_pending` (`50`), `champion` (`"candidate-auto-807e6fe469bb45b3"`), `checkpoint_sha256`, `protocol_sha256`, `cycles_since_3046` (list 5 phần tử).
   - Mỗi phần tử trong `cycles_since_3046`:
     `sequence`, `accepted`, `decision_sha256`, `training_ref`, `evaluation_ref`, `decision_file` (đường dẫn tương đối dưới `runtime/modal/full-stream-20260928/`), `comparison_id`, `reasons`, `old_intents`, `new_intents`, `old_champion_f1`, `old_candidate_f1`, `new_candidate_f1`, `ood_champion_f1`, `ood_candidate_f1`, `ood_delta_lower`.

3. **Tệp `decision.json`** (được trỏ tới bởi `decision_file`):
   - `accepted` (`bool`), `comparison_id` (`str`), `reasons` (`list[str]`), `policy_id`, `policy_hash`.
   - `estimates.old`: `champion_macro_f1`, `candidate_macro_f1`, `delta_macro_f1.{lower,point,upper}`, `intent_count`, `sample_count`.
   - `estimates.new`: `candidate_macro_f1.{lower,point,upper}`, `intent_count`, `sample_count`.
   - `estimates.ood`: `champion_f1`, `candidate_f1`, `delta_f1.{lower,point,upper}`, `champion_auroc`, `candidate_auroc`, `champion_fpr95`, `candidate_fpr95`, `candidate_known_fpr`, `candidate_known_fpr_upper`.
   - `estimates.serving`: `api_smoke_test_passed`, `candidate_p95_latency_ms`, `champion_p95_latency_ms`, `invalid_output_rate`, `model_load_success`, `peak_vram_gb`.
   - `gates`: 5 khóa cố định `G1_data`, `G2_old`, `G3_new`, `G4_ood`, `G5_serving`, mỗi khóa gồm `accepted` (`bool`), `checks` (`dict[str, bool]`), `reasons` (`list[str]`).

4. **Trạng thái hiện có của `runtime/mlflow.db`** (MLflow `3.15.1`):
   - Experiment đã tồn tại: `experiment_id = 1`, `name = "clinc150-continual-qwen3"`.
   - Registered Model đã tồn tại: `name = "intent-classifier"`, đã có sẵn **versions `1` đến `5`** (v1 = `qwen3-v0-90`, v4 = `1.800` reject, v5 = `2.542` promoted V5).
   - **Quy tắc bắt buộc khi chạy `pipelines/sync_mlflow_full_stream.py`:**
     - **Backup trước:** nếu chưa có `runtime/mlflow.db.bak-pre-sync`, copy `runtime/mlflow.db` sang đó trước khi ghi.
     - **Không xóa `v1..v5`!** Chỉ thêm idempotent 5 vòng trong `cycles_since_3046` (`3046`, `3548`, `4295`, `4798`, `5541`) theo đúng thứ tự sequence tăng dần, kiểm tra trùng bằng `decision_sha256` tag trên MLflow runs & model versions.
     - **Kiểm chứng SHA-256 thực tế trước khi log:** tính `hashlib.sha256(decision_path.read_bytes()).hexdigest()` và `assert == cycle["decision_sha256"]`. Nếu lệch phải raise lỗi, tuyệt đối không ghi dữ liệu lỗi.
     - **Gắn alias chuẩn sau khi sync:**
       - `@champion` → model version của vòng `3548` (`candidate-auto-807e6fe469bb45b3`, 117 intents).
       - `@rollback` → model version `5` (`candidate-20260918T011955-1e8985b1`, 107 intents).
     - **Artifacts log cho từng vòng:** `decision.json`, `evaluation_plan.json` (nếu có trong cùng thư mục), và với vòng `3548` (V6) log thêm `runtime/modal/full-stream-20260928/champion/serving_manifest.json` và `label_schema.json`.
     - **Run timeline 24 cửa sổ:** tạo/cập nhật idempotent 1 run tên `stream-6000-monitoring-timeline` (tag `timeline_sha256` của `monitoring.jsonl`, `ingestion_mode=verified_artifact_backfill`), log metric theo `step = 1..24`: `window_oos_rate`, `window_low_conf_rate`, `cumulative_known_intents` (`90` ở step 1–10, `107` ở step 11–14, `117` ở step 15–24).

5. **`ModalPrototypeGateway` & `PredictionResult`** (`src/intent_mlops/inference/modal_gateway.py`, `src/intent_mlops/domain.py`):
   - Khởi tạo live V6:
     `ModalPrototypeGateway(Path("runtime/modal/full-stream-20260928/champion/serving_manifest.json"), app_name="intent-auto-66e5db1930067cbe", timeout_seconds=120)`
   - `predict(text: str) -> PredictionResult`: trả `predicted_domain`, `predicted_intent`, `confidence`, `detector_score`, `model_version`, `schema_version`, `latency_ms`, `server_latency_ms`, `cold_start`; raise `RemoteInferenceError` khi lỗi/timeout.
   - Ngưỡng OOD của V6: `0.12085819244384767` (lấy trực tiếp từ `serving_manifest.json["threshold"]`).
   - **Quy tắc an toàn:** Nếu Modal gọi lỗi hoặc đang ở chế độ `hybrid_local_fallback`, hệ thống **PHẢI** ghi rõ `inference_source` (`"live_modal_gpu"` vs `"local_fallback_calibrated"`) trong response và UI — tuyệt đối không mạo danh kết quả fallback thành GPU thật.

6. **`data/processed/clinc_cgid_90_20_20_20_v1/test_pool.jsonl`** (5.500 dòng held-out test):
   - Mỗi dòng: `{"domain": "...", "label": "...", "sample_id": "clinc_test_00000", "text": "..."}`.
   - `pipelines/seed_social_care_demo.py` lọc tối đa ~120 dòng từ 4 domain (`travel`, `kitchen_and_dining`, `credit_cards`, `banking`, cộng `order`/`order_status` từ `home` và ~15 dòng `oos`/`book_hotel`/`exchange_rate`/`international_fees`/`transfer`), phân bổ hợp lý vào 4 bài đăng + thêm ~10 bình luận tiếng Việt mẫu gắn tag `seed_source="vietnamese_showcase"`.

### 8.4. Lược đồ SQLite (`runtime/social_care/demo.db`, bật `PRAGMA journal_mode=WAL`)

```sql
CREATE TABLE IF NOT EXISTS posts (
    post_id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    category TEXT NOT NULL,           -- 'travel' | 'dining' | 'mobility' | 'payment'
    title_vi TEXT NOT NULL,
    title_en TEXT NOT NULL,
    price_label TEXT NOT NULL,
    badge TEXT NOT NULL,
    summary_vi TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS comments (
    comment_id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(post_id),
    author_name TEXT NOT NULL,
    source_channel TEXT NOT NULL,     -- 'web_live' | 'seed_test_pool' | 'campaign_burst' | 'csv_import'
    source_sample_id TEXT,            -- e.g. 'clinc_test_01234' (NULL nếu người dùng gõ mới)
    original_text TEXT NOT NULL,
    detected_lang TEXT NOT NULL,      -- 'en' | 'vi'
    normalized_en_text TEXT NOT NULL,
    translation_provider TEXT NOT NULL, -- 'direct_en' | 'gemini' | 'openai' | 'google_gtx' | 'cache' | 'offline_phrasebook'
    model_version TEXT NOT NULL,
    inference_source TEXT NOT NULL,   -- 'live_modal_gpu' | 'local_fallback_calibrated'
    predicted_intent TEXT NOT NULL,
    predicted_domain TEXT NOT NULL,
    ood_score REAL NOT NULL,
    ood_threshold REAL NOT NULL,
    is_ood INTEGER NOT NULL,          -- 0 | 1
    action_type TEXT NOT NULL,        -- 'AUTO_REPLY' | 'URGENT_TICKET' | 'OOD_BLOCK'
    reply_text TEXT,
    ticket_id TEXT,
    latency_ms REAL NOT NULL,
    cold_start INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    comment_id TEXT NOT NULL REFERENCES comments(comment_id),
    department TEXT NOT NULL,         -- 'PAYMENT_CARDS' | 'TRAVEL_FLIGHT' | 'DINING_BOOKING' | 'OOD_TRIAGE'
    priority TEXT NOT NULL,           -- 'URGENT' | 'HIGH' | 'MEDIUM'
    status TEXT NOT NULL,             -- 'OPEN' | 'IN_PROGRESS' | 'RESOLVED'
    predicted_intent TEXT NOT NULL,
    summary TEXT NOT NULL,
    assigned_note TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_items (
    review_id TEXT PRIMARY KEY,
    comment_id TEXT UNIQUE NOT NULL REFERENCES comments(comment_id),
    cluster_id TEXT,
    normalized_en_text TEXT NOT NULL,
    original_text TEXT NOT NULL,
    ood_score REAL NOT NULL,
    review_status TEXT NOT NULL,      -- 'PENDING' | 'CONFIRMED' | 'DISMISSED'
    confirmed_label TEXT,             -- e.g. 'book_hotel'
    reviewer_note TEXT DEFAULT '',
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS monitoring_windows (
    window_id TEXT PRIMARY KEY,
    window_index INTEGER NOT NULL,
    sample_count INTEGER NOT NULL,
    ood_count INTEGER NOT NULL,
    ood_rate REAL NOT NULL,
    auto_reply_rate REAL NOT NULL,
    drift_alert INTEGER NOT NULL,     -- 1 nếu ood_rate >= ood_rate_threshold (mặc định 0.20 ở demo)
    model_version TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mlops_cycles (
    cycle_id TEXT PRIMARY KEY,
    cycle_mode TEXT NOT NULL,         -- 'auto_scheduler' | 'manual_step'
    scenario TEXT NOT NULL,           -- 'snapshot_only' | 'reject_g4' | 'promote_pass'
    snapshot_sha256 TEXT NOT NULL,
    new_intents_json TEXT NOT NULL,
    new_sample_count INTEGER NOT NULL,
    replay_sample_count INTEGER NOT NULL,
    gates_json TEXT NOT NULL,         -- {G1_data..G5_serving}
    accepted INTEGER NOT NULL,        -- 0 | 1
    candidate_version TEXT NOT NULL,
    mlflow_run_id TEXT,
    mlflow_model_version TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS active_serving_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    active_alias TEXT NOT NULL,       -- 'v0' | 'v6' | 'v7_demo'
    model_version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    intent_count INTEGER NOT NULL,
    ood_threshold REAL NOT NULL,
    extra_learned_intents_json TEXT NOT NULL, -- e.g. '["book_hotel"]' sau khi promote live
    inference_mode TEXT NOT NULL,     -- 'modal_with_fallback' | 'local_fallback_only'
    auto_scheduler_enabled INTEGER NOT NULL DEFAULT 0,
    mlflow_champion_version TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS translation_cache (
    source_hash TEXT PRIMARY KEY,
    source_lang TEXT NOT NULL,
    source_text TEXT NOT NULL,
    translated_en TEXT NOT NULL,
    provider TEXT NOT NULL,
    created_at TEXT NOT NULL
);
```

### 8.5. Thứ tự triển khai 5 Milestone cho Hydrogen (Chạy & Kiểm chứng tuần tự!)

Hydrogen nên được giao **từng Milestone một**, chỉ chuyển sang Milestone kế tiếp khi toàn bộ lệnh kiểm chứng của Milestone hiện tại đạt 100%:

#### Milestone 1 — MLflow Full Stream Sync (`0 → 6.000`)
- **Tệp tạo mới:** `pipelines/sync_mlflow_full_stream.py`, `tests/test_mlflow_full_sync.py`.
- **Yêu cầu cốt lõi:**
  - Backup `runtime/mlflow.db` → `runtime/mlflow.db.bak-pre-sync`.
  - Sync idempotent 5 vòng từ `verified-summary.json` (`3046`, `3548` [Promote V6], `4295`, `4798`, `5541`) + run `stream-6000-monitoring-timeline` (24 bước từ `monitoring.jsonl`).
  - Xác minh SHA-256 từng `decision.json`, gắn tag `ingestion_mode=verified_artifact_backfill`, set alias `@champion` → V6 và `@rollback` → `5`.
  - Hỗ trợ `--db` và `--artifacts` tùy chọn để test chạy trên `tmp_path` không làm bẩn DB thật.
- **Lệnh nghiệm thu:**
  ```bash
  .venv/bin/pytest tests/test_mlflow_full_sync.py -q
  .venv/bin/python -m pipelines.sync_mlflow_full_stream
  .venv/bin/python -m pipelines.sync_mlflow_full_stream   # chạy lần 2 phải idempotent (0 tạo mới)
  ```

#### Milestone 2 — Social Care Domain, Translator (Cách A), Store, Clustering & Seed Pipeline
- **Tệp tạo mới:**
  - `src/intent_mlops/social_care/__init__.py`
  - `src/intent_mlops/social_care/catalog.py`
  - `src/intent_mlops/social_care/translator.py`
  - `src/intent_mlops/social_care/store.py`
  - `src/intent_mlops/social_care/clustering.py`
  - `pipelines/seed_social_care_demo.py`
- **Yêu cầu cốt lõi:**
  - Translator chạy chuẩn 3 tầng (`cache` → `Gemini/OpenAI/Google GTX via httpx timeout 3s` → `offline_phrasebook`), không import `transformers`.
  - Clustering dùng `fastembed` nếu sẵn cache local, tự fallback sang `sklearn` `TfidfVectorizer + AgglomerativeClustering` (không download model nặng lúc runtime test).
  - `seed_social_care_demo.py --reset` nạp sạch 4 bài đăng + ~120 dòng thật từ `test_pool.jsonl` + ~10 câu tiếng Việt mẫu vào `runtime/social_care/demo.db`.
- **Lệnh nghiệm thu:**
  ```bash
  .venv/bin/python -m pipelines.seed_social_care_demo --reset
  .venv/bin/pytest tests/test_social_care.py -k "translator or store or seed or cluster" -q
  ```

#### Milestone 3 — Live MLOps Engine, Auto-Scheduler, MLflow Live Write & FastAPI Backend
- **Tệp tạo mới:**
  - `src/intent_mlops/social_care/evidence_loader.py`
  - `src/intent_mlops/social_care/engine.py`
  - `apps/social_care/__init__.py`
  - `apps/social_care/main.py`
  - `configs/social_care_demo.yaml`
  - `tests/test_social_care.py`
- **Yêu cầu cốt lõi:**
  - Đủ 15 endpoints ở Mục 5 + thêm `POST /api/mlops/scheduler` (bật/tắt Auto-Scheduler nền chạy chu kỳ 10 giây tự kiểm tra đủ nhãn mới xác nhận → tự tạo Snapshot → tự chạy Gate → tự ghi live vào MLflow với tag `ingestion_mode=live_continual_pipeline` → tự Promote/Reject) và `POST /api/demo/reset` (reset DB về trạng thái seed sạch + đưa MLflow alias `@champion` về lại V6).
  - Mọi bài test dùng `tmp_path` cho cả SQLite và MLflow test DB, không ghi rác vào `runtime/mlflow.db` thật.
- **Lệnh nghiệm thu:**
  ```bash
  .venv/bin/pytest tests/test_social_care.py tests/test_mlflow_full_sync.py -q
  .venv/bin/ruff check --config pyproject.toml src apps pipelines tests
  ```

#### Milestone 4 — Giao diện Website 3 Tab (`apps/social_care/static/`)
- **Tệp tạo mới:** `apps/social_care/static/index.html`, `styles.css`, `app.js` (+ `data/demo/travel_dining_campaign_comments.csv`).
- **Yêu cầu cốt lõi:**
  - Không yêu cầu bước build npm/webpack; tải sạch trên trình duyệt ngay khi mở `http://127.0.0.1:8010`.
  - Thiết kế 3 Tab đầy đủ đúng Mục 4.4:
    - Tab 1: 4 thẻ dịch vụ Du lịch – Ẩm thực – Thanh toán, khung comment trực tiếp EN/VI, 6 preset thử nhanh, nút **So sánh V0 vs V6**, nút **Phát luồng chiến dịch** & **Upload CSV**, hiển thị rõ Auto-Reply / Ticket URGENT / OOD Block + badge `VI→EN Adapter` + badge `Modal GPU / Local Fallback`.
    - Tab 2: 4 KPI, biểu đồ Social Listening (SVG/Canvas nhẹ tự vẽ, không chết khi mất CDN!), bảng Ticket SLA cập nhật được trạng thái, **Radar cụm OOD** + duyệt nhãn cả cụm 1-click.
    - Tab 3: Biểu đồ 24 cửa sổ (6.000 req thật), bảng 7 vòng G1–G5 có modal/panel chi tiết 5 cổng + link mở thẳng `http://127.0.0.1:5001/#/experiments/1/runs/<run_id>`, hộp tóm tắt M7 vLLM Parity Gate, công tắc **Auto-Scheduler (Zero-Click)**, bộ nút Snapshot → Reject G4 → Promote → **1-Click Rollback** và nút **Reset Demo**.
- **Lệnh nghiệm thu:** Mở `http://127.0.0.1:8010` và `http://127.0.0.1:5001`, không có lỗi Console JS, toàn bộ 3 tab hiển thị dữ liệu thật từ API.

#### Milestone 5 — Docker Compose 1 lệnh & Regression Toàn hệ thống
- **Tệp tạo mới:** `compose.demo.yaml` (2 dịch vụ chính `mlflow` cổng `5001` và `social-care` cổng `8010`, mount `./runtime`, `./data:ro`, `./configs:ro`, dùng chung image `intent-mlops:local`).
- **Lệnh nghiệm thu cuối cùng (bắt buộc 100% xanh!):**
  ```bash
  .venv/bin/ruff check --config pyproject.toml src apps pipelines tests deploy
  .venv/bin/pytest -q          # Toàn bộ test cũ của Luma v1 + test mới đều PASS!
  docker compose -f compose.demo.yaml up -d --build --wait
  curl -sf http://127.0.0.1:5001/health
  curl -sf http://127.0.0.1:8010/api/health
  ```

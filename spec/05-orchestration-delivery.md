# 05 — Airflow, CI/CD và hạ tầng GCP + Modal

## 1. Thứ tự đầu tư

Ưu tiên: chạy lại được bằng CPU/mock → hoàn thiện luồng ứng dụng và bảo mật → đo/khôi phục/phát hành → Airflow cho tác vụ nền → thử cloud hoặc runtime mới khi có câu hỏi cụ thể. Không dùng số lượng công nghệ tích hợp làm thước đo hoàn thành.

## 2. CI

[Workflow CPU hiện tại](../.github/workflows/ci.yaml) đã khai báo lint, pytest, kiểm tra dependency/Compose và Docker smoke cho core API. Chưa lấy việc file workflow tồn tại làm bằng chứng GitHub đã chạy thành công.

**DEL-001 — Clean checkout.** CI phải chạy trên checkout mới, không có `runtime/`, model weights, output nghiên cứu hoặc secret cá nhân. Mọi artifact cần cho test phải được tạo từ fixture hoặc dependency đã khai báo. Mock phải được kiểm tra trước smoke để lỗi cấu hình không gọi nhầm GPU.

**DEL-002 — Các cổng chất lượng.** Bổ sung kiểm tra cho assistant/staff và Compose assistant, hợp đồng API, trạng thái nghiệp vụ, ownership, CSRF, retry/concurrency và phục hồi. Build image một lần, smoke đúng image đó. Test cần checkpoint thật phải được thống kê skipped rõ ràng; skipped không phải đã xác nhận runtime thật.

Workflow mục tiêu:

1. Lint, dependency check, secret/dependency scan và kiểm tra cấu hình.
2. Unit/integration CPU cho phần bị thay đổi và các invariant hệ thống.
3. Build image; kiểm tra image và lưu digest.
4. HTTP smoke: intake → xác nhận hoạt động → retry → đọc lịch sử; manual ticket → agent xử lý → proposal/review.
5. Xuất report, OpenAPI và metadata build; dọn tài nguyên dù pass hay fail.

Pull request không có credential triển khai. Action/image được khóa bằng phiên bản/digest phù hợp, có quy trình cập nhật. Các required checks trên branch cần được cấu hình thật ở repository và có bằng chứng; không phải nội dung YAML tự bật được branch protection.

## 3. CD và model release

**DEL-003 — Phát hành ứng dụng.** CD giai đoạn đầu chạy theo release được operator chọn, lấy đúng image digest đã qua CI, kiểm tra config/migration, triển khai staging, kiểm tra readiness và smoke rồi ghi release record. Không build lại một image khác sau khi đã test. Release lỗi phải dừng và có đường quay về phiên bản trước theo `OPS-004`.

**DEL-004 — Model riêng biệt.** CD không tự train, recalibrate threshold hoặc promote candidate. Một thay đổi model cần bundle có version, schema, adapter, prototype, threshold và manifest tương thích; quality gate/promotion policy hiện có vẫn áp dụng. Trước và sau phát hành ứng dụng, phải chứng minh model bundle đang phục vụ không bị đổi ngoài ý muốn.

Với GCP, GitHub Actions dùng OIDC qua **Workload Identity Federation**, cấp credential ngắn hạn và quyền tối thiểu cho đúng bucket/service. Điều kiện trust giới hạn repository/owner bằng ID và ref hoặc environment được phép; pull request không được nhận quyền deploy. Không lưu service-account JSON key dài hạn trong GitHub. Xem [hướng dẫn deployment pipelines của Google Cloud](https://cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines).

Đích CD của bản demo là một VM Compute Engine chạy Compose bằng image digest đã kiểm thử. Quyền tạo hạ tầng, phát hành image và start/stop phiên tách nhau; không rebuild trên VM sau khi image đã qua CI. Dùng registry được chọn ở bước triển khai và tính cả lưu image/traffic, không tự thêm Artifact Registry hoặc Cloud Build nếu chưa cần. Backup/report xuất bản lên Cloud Storage. Credential GCP và credential deploy/gọi Modal có scope riêng, không dùng chung một secret quản trị.

## 4. Airflow: phạm vi ban đầu

**ORC-001 — Triển khai nhỏ.** Airflow chạy bằng container trên VM GCP cùng bản demo, metadata Postgres riêng, `LocalExecutor` với parallelism nhỏ. “Local” ở đây là trong VM, không phải máy người dùng. Khóa phiên bản Airflow/provider/dependency sau khi test tương thích; không dùng tag `latest`. Bật thủ công ban đầu, `catchup=False`, `max_active_runs=1` cho từng DAG có ghi trạng thái. Scheduler chỉ chạy khi phiên cloud đang bật.

Không chọn máy chỉ dựa trên “free tier”: tài liệu Airflow đề nghị tối thiểu 4 GB RAM và nhu cầu thực phụ thuộc triển khai; SQLite không dành cho metadata production. Đây không phải cam kết 4 GB đủ cho toàn bộ dự án. Xem [Airflow prerequisites](https://airflow.apache.org/docs/apache-airflow/stable/installation/prerequisites.html).

| DAG mục tiêu | Đầu vào cố định | Các bước | Kết quả | GPU |
|---|---|---|---|---|
| `review_backlog_audit` | Snapshot DB/cache, model/schema, phiên bản quy tắc | Kiểm tra snapshot → truy vết feedback → thống kê backlog → xuất report | Báo cáo theo intent và lineage; dữ liệu nguồn không bị sửa | Không |
| `backup_restore_check` | Snapshot DB demo, release manifest | Backup nhất quán → checksum → restore vào DB tạm → kiểm tra → dọn vùng thử | Report restore, vị trí backup, RPO/RTO đo được | Không |
| `mlops_lifecycle_mock` | Dataset/model fixture và policy cố định | Prepare → submit giả → reconcile → evaluate giả → gate → registry giả → rollback drill | Bằng chứng retry/restart không tạo job hoặc promotion trùng | Không |

Airflow không được đặt trong request phân loại, biểu mẫu hoặc thao tác người dùng. Nếu sau này có thông báo nhắc việc, cần worker/lịch nghiệp vụ có delivery semantics riêng; DAG audit không đồng nghĩa đã làm được reminder delivery.

**ORC-002 — Tái lập và retry.** Mỗi run lưu snapshot hash và artifact URI cụ thể, không đọc `latest` ở task retry. XCom chỉ chứa metadata nhỏ/URI/hash, không chứa toàn bộ dataset, weights hoặc secret. Artifact hoàn chỉnh mới được công bố; task lặp lại không tạo record nghiệp vụ trùng. Cách làm này áp dụng các nguyên tắc retry và đầu vào cố định trong [Airflow best practices](https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html).

**ORC-003 — Tận dụng state machine.** DAG gọi lớp nghiệp vụ hiện có, không viết lại promotion policy trong từng task. Dùng [continual_cycle.advance_cycle](../src/intent_mlops/orchestration/continual_cycle.py) làm nền cho cách phục hồi trạng thái; adapter Airflow chịu trách nhiệm khóa theo cycle và lưu bền vững. Không bọc một lệnh toàn chu kỳ có UUID mới trong retry rồi coi đó là chống trùng.

Đối với submit từ xa ở tương lai:

1. Ghi ý định submit và remote reference ổn định trước dispatch.
2. Nếu mất response, query đúng reference để tiếp nhận job đã tồn tại.
3. Nếu không thể xác định đã submit hay chưa, chuyển `NEEDS_ATTENTION`; không tự gửi job thứ hai.
4. Kết quả hoàn thành được đối chiếu checksum/cycle trước khi đánh giá hoặc đổi registry.

**ORC-004 — Một chủ điều phối.** Khi chuyển một quy trình sang Airflow, tắt lịch coordinator cũ của chính quy trình đó. Có khóa/lease theo cycle để hai DAG hoặc hai scheduler không cùng xử lý. Không tự tiếp tục chuỗi 6.000 request đã hoàn tất. GPU pool không đủ bảo đảm khi task defer giải phóng slot; ledger job phải giới hạn số remote job còn hoạt động.

**ORC-005 — Giới hạn và phục hồi.** Task có timeout, retry hữu hạn và đường báo lỗi rõ. DAG ban đầu không có credential GPU; chế độ remote train mặc định tắt. Test phải gồm scheduler/worker restart, task chết sau khi lưu trạng thái, mất phản hồi submit và artifact thiếu. DAG code chỉ từ repository tin cậy; không nhận mã Python từ form hoặc file người dùng.

Mốc Airflow hoàn thành khi ba DAG CPU/mock có lịch sử chạy, failure/retry/restore report và không sửa DB nghiên cứu. Chưa cần chạy một lần train thật để chứng minh điều phối hoạt động.

## 5. GCP + Modal với ngân sách hiện có

### 5.1. Phân công và nguồn ngân sách

Thông tin người dùng cung cấp ngày **2026-10-25**: GCP có **10 credit hiện có**, Modal có **30 credit mỗi tháng**. Đây là hai khoản riêng, không cộng thành ngân sách 40 credit/tháng. Chưa kiểm tra số dư tài khoản, đơn vị quy đổi, sản phẩm được áp dụng, ngày hết hạn/cấp lại hoặc phần đã dùng bởi dự án khác. Đặc biệt, không giả định 10 credit GCP tự gia hạn.

| Nền tảng | Dùng cho | Chưa đưa vào phạm vi pilot |
|---|---|---|
| GCP | Một Compute Engine VM theo phiên cho Web/API, staff, DB và Airflow; Cloud Storage private cho backup/report; IAM/federation và billing | GPU/Vertex AI training, Cloud Composer, GKE, Cloud SQL và VM chạy liên tục |
| Modal | Inference champion trên T4 theo nhu cầu; phép đo runtime có budget riêng khi mở mốc | Training mới, luôn giữ GPU ấm hoặc nhiều runtime chạy song song |
| Máy cá nhân / CI | Phát triển và CPU/mock tests; trình duyệt/quản trị từ xa | Không giữ Web/API, DB hoặc scheduler bắt buộc cho bản demo cloud |
| GitHub Actions | CI CPU và workflow phát hành được chọn | Không gọi GPU hoặc tạo cloud resource trong PR checks |

### 5.2. GCP pilot: lưu trữ bền vững và backup

**CLOUD-001 — Pilot có giới hạn.** Dùng một bucket **Google Cloud Storage Standard regional** để lưu snapshot demo đã kiểm soát, manifest và report; tải đúng object generation về DB tạm để chứng minh restore. Project/bucket riêng cho pilot, IAM tối thiểu, uniform bucket-level access và public access prevention. Không upload model weights hoặc dữ liệu nghiên cứu gốc trong pilot đầu tiên.

Mặc định thiết kế đề xuất `us-central1` cho **dữ liệu giả**, sau khi kiểm tra yêu cầu vị trí dữ liệu. Cloud Storage có Free Tier giới hạn theo tháng và chỉ áp dụng ở một số region US; không suy ra region Singapore cũng miễn phí. Credit có điều kiện và Free Tier là hai cơ chế khác nhau. Xem [Google Cloud Free Tier](https://cloud.google.com/free/docs/free-cloud-features), đối chiếu ngày 2026-10-25.

Giới hạn ứng dụng đề xuất, không phải quota miễn phí do nhà cung cấp cam kết:

- Tối đa **1 GiB tổng dữ liệu lưu trong pilot**, tối đa 10 snapshot; kiểm tra dung lượng trước upload, dọn bản dư trước khi nhận bản mới. Không chọn artifact không thể nằm trong giới hạn này.
- Bắt đầu chạy thủ công, tối đa một backup/ngày; giữ tối đa 7 ngày, lifecycle là lớp dọn bổ sung vì không thực thi tức thời.
- Dùng tên object theo snapshot ID/hash, không ghi đè `latest`; lưu generation và checksum vào report. Versioning tắt cho bucket demo này.
- Đặt `soft delete` rõ trong IaC. Bucket chỉ chứa dữ liệu demo tái tạo được và còn bản trên persistent disk độc lập: đề xuất tắt soft delete để việc dọn kết thúc lưu trữ như dự kiến. Dữ liệu thật cần chính sách riêng. Mặc định dịch vụ có thể giữ bản đã xóa và tiếp tục tính dung lượng; xem [Cloud Storage soft delete](https://cloud.google.com/storage/docs/soft-delete).
- Dự toán gồm dung lượng, operations, data transfer khi restore, log và bất kỳ bản giữ lại nào. Không coi kích thước file là toàn bộ hóa đơn; xem [Cloud Storage pricing](https://cloud.google.com/storage/pricing).

IaC phải khai báo project/region, label dự án, chính sách truy cập, lifecycle và quy trình teardown có kiểm tra bản cần giữ. Kết quả nghiệm thu gồm upload → xác minh manifest → tải đúng generation → restore → đối chiếu → dọn dữ liệu pilot, không chỉ ảnh chụp bucket đã tồn tại.

### 5.3. Compute Engine cho toàn bộ phần CPU

**CLOUD-004 — Demo không phụ thuộc máy cá nhân.** Dùng một VM Linux không GPU, khởi điểm đề xuất `e2-standard-2` (2 vCPU, 8 GiB RAM), region `us-central1` cho dữ liệu giả. Đây là cấu hình đem đo, không phải bảo đảm đủ RAM/CPU; đo lúc web, Airflow và Postgres cùng hoạt động trước khi chốt. Không chọn `e2-micro` chỉ vì có allowance miễn phí: Airflow và DB cần tài nguyên được kiểm chứng.

Tận dụng [compose.release.yaml](../compose.release.yaml), [compose.assistant.yaml](../compose.assistant.yaml) và [compose.airflow.yaml](../compose.airflow.yaml), tạo cấu hình triển khai thống nhất và network/volume rõ ràng. Không dùng nguyên cấu hình demo-login hoặc URL `127.0.0.1` phía trình duyệt khi triển khai cho người dùng từ xa. Phạm vi một VM gồm:

- Reverse proxy HTTPS, web/API, staff và các màn hình vận hành cần demo.
- SQLite ứng dụng trên persistent disk, một nguồn ghi theo hợp đồng hiện có; Postgres metadata Airflow trên volume riêng.
- Airflow scheduler/webserver và các DAG CPU/mock; không gọi GPU chỉ vì scheduler khởi động.
- Backup nhất quán lên Cloud Storage và vùng restore tách khỏi DB đang chạy.

Khởi điểm dự toán tổng boot/data disk tối đa 30 GiB, phải đo đủ chỗ cho image, DB và log; không tải weights GPU về VM. Data disk tách vòng đời khỏi VM, không auto-delete khi xóa VM. Không giả định disk miễn phí hoặc dừng VM là hết mọi chi phí: storage, snapshot và địa chỉ IP còn giữ có thể tiếp tục bị tính phí. Xem [Compute Engine stop/start](https://cloud.google.com/compute/docs/instances/stop-start-instance) và [disk pricing](https://cloud.google.com/compute/disks-image-pricing).

Mỗi phiên có thời hạn đề xuất **2 giờ**, tổng thử ban đầu **không quá 20 giờ VM bật** và vẫn phải nằm trong ngân sách tổng `CLOUD-002`. Trước start phải tính chi phí VM + disk giữ giữa các phiên + IP/network + registry/log + backup; giảm số giờ nếu tổng vượt mức. Giá theo region và cấu hình cần lấy từ [Compute Engine pricing](https://cloud.google.com/products/compute/pricing) hoặc dự toán Console ngay trước triển khai. Không coi 20 giờ là mức chắc chắn mua được bằng 3 credit.

Chỉ dùng IP công khai khi cần, đưa chi phí và thay đổi DNS vào runbook. Không thêm load balancer, Cloud NAT hoặc managed database trong pilot. Kết thúc phiên: dừng nhận công việc, chờ/ghi trạng thái task, backup, tắt VM và kiểm tra Modal không còn pool GPU thí nghiệm chạy. Dữ liệu còn trên disk khi VM tắt; toàn bộ ứng dụng và lịch Airflow tạm ngừng. Bật lại phải có readiness, khôi phục session theo chính sách và kiểm tra retry không trùng thao tác/job.

### 5.4. Cloud Run là phương án mở rộng sau

Sau khi pilot storage đạt, có thể thử **một endpoint metadata không lưu trạng thái** trên Cloud Run: IAM-authenticated, request-based billing, min instances 0, max instances 1, timeout/quota thấp và thời gian thử hữu hạn. Chốt lại CPU/RAM và dự toán trước triển khai, gồm Artifact Registry, build, log và traffic. Giới hạn instance không phải hard cap tiền.

Không triển khai nguyên backend SQLite lên filesystem container Cloud Run: dữ liệu ghi ở đó không tồn tại sau khi instance dừng. Bucket/FUSE cũng không thay thế semantics của DB giao dịch. Muốn chuyển API nghiệp vụ cần thiết kế persistence riêng và nghiệm thu lại; xem [Cloud Run container contract](https://cloud.google.com/run/docs/container-contract). M6 đầu tiên dùng VM để giữ hợp đồng lưu trữ hiện có; không cần thêm Cloud Run/Cloud SQL để đạt mục tiêu chạy ngoài local.

### 5.5. Phân bổ và điểm dừng chi phí

**CLOUD-002 — Hai sổ ngân sách riêng.** Trước run có phí, ghi số dư đủ điều kiện, kỳ tính phí, mức đã dùng bởi các app khác và giá dự kiến của run. Nếu credit chưa được xác định là credit Cloud Billing áp dụng cho dịch vụ chọn, chỉ hoàn thiện IaC/plan. Các mức sau là **phân bổ đề xuất**, không phải chi phí dự báo hay quyền tự tiêu hết credit:

| Khoản | Phân bổ đề xuất | Ngưỡng dừng vận hành |
|---|---|---|
| GCP, khoản 10 credit hiện có | Pilot tối đa 3 credit cho cả VM, disk/IP/traffic, image/log và backup; giữ 7 credit dự phòng | Cảnh báo tại 1/2/3 credit; ngừng mở phiên mới trước khi chi phí phiên tiếp theo cộng chi phí lưu giữ dự kiến vượt 3; không tự nới ngân sách để đủ 20 giờ |
| Modal, 30 credit/tháng | Tối đa 10 cho inference demo, tối đa 10 cho benchmark có điều kiện, giữ 10 dự phòng | Nhắc kiểm tra ở tổng 10/15; dừng run mới ở tổng 20 hoặc khi số dư còn dưới 10; ngân sách benchmark chưa dùng không tự chuyển thành train |

Nếu số dư được xác nhận là USD credit, các ngưỡng trên lần lượt là USD; nếu khác, chuyển sang đơn vị billing thực trước khi cấu hình. Phân bổ Modal tính trên phần thực sự còn lại của workspace trong kỳ, không giả định đủ 30 vào bất kỳ ngày nào.

GCP budget phải theo dõi chi phí **trước khi trừ promotional credit**, đồng thời theo dõi credit đã áp dụng/số dư; nếu chỉ xem tiền phải trả sau credit, cảnh báo có thể không phản ánh credit đang cạn. Cảnh báo budget có độ trễ và không tự chặn chi phí; nếu dùng spend cap phải kiểm tra dịch vụ được hỗ trợ. Xem [Google Cloud budgets](https://cloud.google.com/billing/docs/how-to/budgets). Dừng tải vẫn có thể còn phí lưu trữ, nên checklist dừng gồm snapshot/bucket/image/log còn giữ và khoản phát sinh chưa được ghi nhận.

Không tạo tài nguyên, bật lịch chạy hoặc sửa billing trong công việc cập nhật spec này. Đã chọn GCP làm đích cloud; project, điều kiện credit và region thực tế là đầu vào của bước triển khai M6.

### 5.6. Modal: inference theo nhu cầu

**CLOUD-003 — Dùng GPU có giới hạn.** Giữ champion và cache hiện có trên Modal; chỉ gọi khi demo thật hoặc chạy phép đo đã mở mốc. Cấu hình mục tiêu: `min_containers=0`, `buffer_containers=0`, `max_containers=1` cho pool GPU, thời gian chờ tắt ngắn được đo phù hợp, timeout hữu hạn và không retry mù. Pool của model/version khác có thể scale độc lập: coordinator/ledger phải bảo đảm chỉ một pool GPU thí nghiệm hoạt động tại một thời điểm, không chỉ đặt max bằng 1 trên từng function. Xem [Modal scaling](https://modal.com/docs/guide/scale).

Giới hạn toàn phiên benchmark gồm cold start, load model, số request, retry và tổng thời gian; timeout mỗi request chưa đủ giới hạn cả phiên. Healthcheck/monitoring không được tạo request giữ GPU ấm. Ghi riêng chi phí GPU, CPU/RAM, storage/network khi có và chi phí các app khác trong workspace. Không quy đổi toàn bộ 30 credit thành số giờ GPU bằng cách bỏ các khoản khác; giá tham chiếu tại [Modal pricing](https://modal.com/pricing).

Gateway giữ xác thực, idempotency và manual fallback như cũ. M7 dùng phần benchmark Modal khi đủ ngân sách và đạt điều kiện đo; không dùng credit GCP làm lý do chuyển GPU hoặc train lại.

## 6. vLLM trên một T4: thử có điều kiện

**PERF-001 — Đo nút thắt trước.** Tách thời gian queue, model, DB, khóa và lưu checkpoint. Nếu phần chậm nằm ở orchestration/I/O, ưu tiên sửa phần đó. T4 nằm trong phạm vi phần cứng mà tài liệu vLLM đề cập, nhưng điều đó không chứng minh cấu hình Qwen + adapter + quantization + detector của dự án tương thích. Xem [vLLM GPU requirements](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/).

Runtime hiện tại trong [qwen_runtime.py](../src/intent_mlops/inference/qwen_runtime.py) cần cả nhãn được ràng buộc, xác suất `oos` theo chuỗi token và embedding token cuối prompt để tính khoảng cách cosine tới prototype. Sinh ra đúng chuỗi nhãn chưa đủ để thay runtime.

**PERF-002 — Tương đương trước tốc độ.** Trước thử, khóa model/base revision, adapter, tokenizer, prompt, token limit, decoding, quantization/dtype, prototype và threshold. Lập tập kiểm tra cố định có known, OOD và mẫu gần ngưỡng từ cache; ghi rõ đây là kiểm tra tương đương hệ thống, không phải đánh giá chất lượng độc lập.

Trình tự thử được đề xuất:

1. Kiểm tra khả năng nạp model/adapter và trả đủ các đại lượng detector trong phiên bản vLLM được chọn. Nếu thiếu, ghi nhận không phù hợp và dừng.
2. Chạy baseline và candidate **lần lượt** trên một T4; không giả định đủ VRAM để giữ hai runtime cùng lúc.
3. So từng câu: raw intent, score `oos`, cosine distance, quyết định reject và handler cuối.
4. Khóa tolerance số học trước khi xem candidate; mức khởi điểm đề xuất `1e-4` cho độ lệch tuyệt đối mỗi score, không đổi threshold để che sai khác. Mọi thay đổi nhãn/reject/handler trên tập kiểm tra đều chặn thay thế trực tiếp và cần điều tra.
5. Chỉ khi đạt tương đương mới đo warm/cold, concurrency 1/2/4, p50/p95, throughput, VRAM, OOM, queue và chi phí cho cùng workload.

**PERF-003 — Điểm dừng.** Nguồn GPU dự kiến là phần benchmark trong 30 credit/tháng Modal theo `CLOUD-002` và `CLOUD-003`. Đây là hạn mức đề xuất, chưa mở chạy thử. Khi thực hiện phải chốt chi phí/thời lượng toàn phiên trong số dư còn lại trước. Nếu không giữ được hợp đồng detector, thiếu bộ nhớ hoặc không cải thiện chỉ tiêu đã chọn sau khi tính cả overhead, giữ runtime hiện tại. Không mở chuỗi thử loss/threshold mới để cứu thử nghiệm runtime.

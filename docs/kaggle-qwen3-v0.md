# Train Qwen3-4B QLoRA V0 (90 intent) qua Kaggle API

Luồng này giữ code và lineage ở local nhưng dùng GPU Kaggle để train:

```text
local repository -> Kaggle private kernel -> qwen3_v0_90_bundle -> local runtime
```

Job dùng lại cấu hình thắng của thí nghiệm model selection:

- `Qwen/Qwen3-4B-Instruct-2507`
- 4-bit NF4 + double quant, FP16 compute
- completion-only loss
- LoRA `r=8`, `alpha=16`, `dropout=0.05`, `all-linear`
- LR `1e-4`, cosine, 3 epochs, seed 42

V0 chỉ train 90 intent Stage 0 và 25 mẫu OOS chưa dùng trong stream. Adapter full-150 không
được dùng để khởi tạo V0 vì sẽ làm lộ 60 future intents.

## 1. Xác thực Kaggle

Tạo API token trong Kaggle Settings. Có thể dùng access token mới:

```bash
export KAGGLE_API_TOKEN='token-cua-ban'
```

Hoặc đặt credential file tại `~/.kaggle/access_token`/`~/.kaggle/kaggle.json` theo hướng dẫn
của Kaggle. Không commit hoặc chép token vào repository.

CLI đã được cài trong `.venv`. Nếu cần cài lại:

```bash
.venv/bin/pip install kaggle
```

## 2. Kiểm tra payload mà chưa dùng GPU

Thay `KAGGLE_USERNAME` bằng username trên URL profile:

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_v0 prepare \
  --owner KAGGLE_USERNAME
```

Lệnh này kiểm tra hash của staged dataset, nhúng đúng 90 labels vào script và compile payload.
Nó không gọi Kaggle và không dùng quota GPU.

## 3. Submit V0

Submit rồi để job chạy độc lập:

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_v0 submit \
  --owner KAGGLE_USERNAME
```

Hoặc submit, chờ và tự tải kết quả:

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_v0 submit \
  --owner KAGGLE_USERNAME \
  --wait
```

Kernel được đặt private, bật Internet để tải source/model công khai và yêu cầu T4. Script tự dùng
DDP nếu Kaggle cấp nhiều GPU; nếu chỉ có một GPU, nó tự chuyển sang single-GPU và tăng gradient
accumulation để vẫn giữ effective batch size bằng 32.

## 4. Theo dõi và tải riêng

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_v0 status \
  --owner KAGGLE_USERNAME

.venv/bin/python -m pipelines.run_kaggle_qwen3_v0 download \
  --owner KAGGLE_USERNAME
```

Kết quả mặc định được tải vào `runtime/kaggle/qwen3-v0-90/`. Sau khi tải, local runner tự
kiểm tra output contract.

## Dữ liệu được dùng

Kaggle job tải hai file CLINC150 chính thức, kiểm tra SHA-256 và tái tạo split bằng cùng seed/thuật
toán với local. Job sẽ dừng trước khi train nếu hash của `train.jsonl` không trùng artifact local.

```text
train:       7,225 = 90 × 80 known + 25 OOS
validation:  1,900 = 90 × 20 known + 100 true OOS
test:        5,500 = 2,700 known + 1,800 future-intent + 1,000 true OOS
```

Future intents chỉ xuất hiện ở final evaluation và được kỳ vọng là `oos`; chúng không được dùng
để chọn best checkpoint.

## Output bundle

```text
qwen3_v0_90_bundle/
├── adapter/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer files
├── label_schema.json
├── metrics.json
├── predictions.parquet
├── training_manifest.json
├── resolved_training_config.json
├── train_metrics.json
└── training_log.csv
```

Best checkpoint trong một run vẫn được chọn bằng completion loss. Việc promote model dùng các
metric generated-label trong `metrics.json`, không dùng loss đơn lẻ.

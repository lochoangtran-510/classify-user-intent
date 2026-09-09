# Chạy Qwen3-4B bằng Kaggle API

Kaggle phù hợp để chạy job batch qua API: đẩy một script private, chạy trên GPU, theo dõi
trạng thái và tải output về. Nó không phải HTTP inference endpoint lâu dài; notebook dừng sau
khi chạy xong và không có public ingress ổn định. Vì vậy luồng phù hợp cho project này là:

```text
local MLOps project -> Kaggle API job -> qwen3_smoke_result.json -> local lineage/monitoring
```

Job có sẵn trong `kaggle/qwen3_4b_smoke/` chỉ load base model `Qwen/Qwen3-4B`, sinh một câu
trả lời và ghi GPU thực tế. Nó không dùng adapter hoặc fine-tuning.

## Cài quyền Kaggle một lần

Trong Kaggle: **Settings -> API -> Create New Token**, tải `kaggle.json`, rồi đặt nó tại
`~/.kaggle/kaggle.json` và chỉ chủ sở hữu có quyền đọc file đó. Cài CLI vào môi trường project:

```bash
.venv/bin/pip install kaggle
```

Không đưa file `kaggle.json` vào Git, notebook hoặc chat.

## Submit và chờ kết quả

Thay `KAGGLE_USERNAME` bằng username trên URL hồ sơ Kaggle:

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_smoke \
  --owner KAGGLE_USERNAME \
  --wait
```

Script gọi Kaggle CLI/API để push một kernel private, yêu cầu `NvidiaTeslaT4`, chờ trạng thái
và tải output vào `runtime/kaggle/qwen3-4b-smoke/`. Xem `qwen3_smoke_result.json`:

```json
{
  "status": "ok",
  "adapter_used": false,
  "gpu_count": 1,
  "gpus_reported_by_nvidia_smi": ["Tesla T4, 15360 MiB"]
}
```

`gpu_count` là kết quả thật của phiên. API hiện có thể yêu cầu loại accelerator `NvidiaTeslaT4`,
nhưng không có lựa chọn `2xT4` riêng. Kaggle quyết định số GPU và quyền truy cập theo quota/tài
khoản; nếu tài khoản chỉ được một T4 thì Qwen3-4B ở `float16` vẫn vừa cho smoke inference.

Để đẩy job nhưng không ngồi chờ, bỏ `--wait`, sau đó dùng:

```bash
kaggle kernels status KAGGLE_USERNAME/qwen3-4b-smoke
kaggle kernels output KAGGLE_USERNAME/qwen3-4b-smoke \
  -p runtime/kaggle/qwen3-4b-smoke --force
```

Internet được bật cho job vì lần đầu cần tải Transformers và model public từ Hugging Face. Sau
smoke test, bước MLOps tiếp theo là thay script này bằng job train theo `TrainingInputContract`,
rồi chỉ promote bundle tải về nếu `TrainingOutputContract` và quality gate đều pass.

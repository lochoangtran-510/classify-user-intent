# Hiệu chỉnh OOD cho adapter Qwen3 V0 trên Kaggle

Job này gắn output của kernel train V0 làm input và chỉ chạy inference. Mọi tham số của model
đều bị đóng băng; manifest kết quả bắt buộc ghi `training_performed=false` và
`gradient_updates=0`.

Thứ tự dữ liệu được cưỡng chế trong code:

```text
official validation: 1.800 known + 100 true OOS
        -> chọn và ghi threshold.json
        -> khóa threshold
official test: 2.700 known + 1.800 future intent + 1.000 true OOS
        -> chỉ áp threshold đã khóa
```

Không có future intent trong calibration. Việc này giữ ranh giới thời gian của kịch bản
`90 -> 110 -> 130 -> 150` và tránh chọn ngưỡng dựa trên test.

Ngưỡng tối đa hóa OOD F1 trên validation, với điều kiện macro-F1 của 90 intent đã biết không giảm
quá 0,02 so với nhánh phân loại known-only.

## Chuẩn bị nhưng chưa submit

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_v0_eval prepare \
  --owner trnhongxunlc
```

## Submit, theo dõi và tải kết quả

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_v0_eval submit \
  --owner trnhongxunlc

.venv/bin/python -m pipelines.run_kaggle_qwen3_v0_eval status \
  --owner trnhongxunlc

.venv/bin/python -m pipelines.run_kaggle_qwen3_v0_eval download \
  --owner trnhongxunlc
```

Có thể thêm `--wait` vào lệnh submit để tự chờ và tải. Kết quả mặc định nằm trong
`runtime/kaggle/qwen3-v0-ood-calibration/qwen3_v0_ood_calibration_bundle/`.

Bundle gồm threshold, metrics và prediction riêng cho validation/test, quality gate, manifest
lineage và config đã resolve. Job không tự promote adapter dù quality gate pass.

## Profile semantic prototype, vẫn không dùng future intents

Profile `prototype` so sánh hai detector trên đúng validation ở trên:

- xác suất sinh nhãn `oos` của adapter V0;
- cosine distance tới prototype embedding của 90 intent đã biết.

Mỗi prototype chỉ là trung bình embedding của 80 mẫu Stage-0 known mà adapter đã thấy khi train.
Không dùng 25 OOS-train để tạo prototype và không dùng bất kỳ mẫu nào thuộc 60 future intents.
Detector và threshold được chọn đồng thời trên 1.800 known-validation + 100 true-OOS validation,
sau đó cả hai được khóa trước khi chạy test.

```bash
.venv/bin/python -m pipelines.run_kaggle_qwen3_v0_eval prepare \
  --owner trnhongxunlc \
  --profile prototype

.venv/bin/python -m pipelines.run_kaggle_qwen3_v0_eval submit \
  --owner trnhongxunlc \
  --profile prototype

.venv/bin/python -m pipelines.run_kaggle_qwen3_v0_eval status \
  --owner trnhongxunlc \
  --profile prototype

.venv/bin/python -m pipelines.run_kaggle_qwen3_v0_eval download \
  --owner trnhongxunlc \
  --profile prototype
```

Output của profile này nằm trong
`runtime/kaggle/qwen3-v0-prototype-ood/qwen3_v0_ood_calibration_bundle/`.

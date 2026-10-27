# ModernBERT CLINC150: 10-epoch budget check

Private run: https://www.kaggle.com/code/trnhongxunlc/modernbert-clinc150-10-epoch-20261003

Based on the user's original one-cell Kaggle script (SHA256
`090e5e8c47825b3e81f013b2aa45038977cdeb116f2a4bb73b9aa2ca79c53c72`).

- Fresh `answerdotai/ModernBERT-base`, full fine-tuning, 151 classes.
- Original CLINC150 `plus` training/validation data; no oversampling.
- Seed 42, learning rate 2e-5, effective batch 32, FP16, 2 GPUs.
- 10 epochs, early stopping disabled, checkpoint selected by validation loss.
- Linear schedule and 10% warmup now span the 10-epoch budget. This changes
  the learning-rate trajectory from the original 3-epoch run; it is not a
  continuation or a strictly isolated epoch-only ablation.
- Original validation metrics use 151-way argmax, not calibrated OOS threshold.
- Test split is only counted; test performance is not evaluated or used for selection.
- Output directory is separate from the original run.
- GPU peak measurement uses distributed MAX; process group is closed cleanly.

`modernbert_10epoch.ipynb` contains a single code cell. `one_cell.py` is the same
cell as a Python file. `training_script.py` is its embedded worker, saved separately
for readable review. Both code layers passed Python syntax validation before upload.
Actual training success must be established from Kaggle outputs.

The original 3-epoch run took 465.42 seconds. A simple linear estimate is about
26 minutes for 10 epochs, excluding setup, downloads, allocation and output saving.
This is an estimate, not a runtime guarantee.

## Completed run

Kaggle completed all 10.0 epochs (4770 optimizer steps), taking 1495.40 seconds
(24.92 minutes) on 2 Tesla T4 GPUs. Best checkpoint by validation loss was
step 3600 / epoch 7.5472, with loss 0.368689. Restored-best validation accuracy
was 0.960645, known accuracy 0.967667, and argmax OOS F1 0.815217.

The current environment was Python 3.13.15, PyTorch 2.11.0+cu128. Since the older
run's complete environment is unavailable here, this is not evidence isolating
epoch count from all other factors. The learning-rate schedule also changed.

The user's inference protocol was run separately (see ../modernbert_10epoch_eval).
Verified all 5500 prediction rows, 4500 IND / 1000 OOS, overall accuracy and both
OOS F1 values directly from exported predictions:

- Test overall accuracy (151-way argmax): 89.4909%.
- Test known accuracy: 96.20%.
- Test argmax OOS F1: 73.8941% (TP 593, FP 12, FN 407).
- Validation-selected threshold: 0.1067306.
- Test thresholded binary OOS F1: 80.1170% (TP 685, FP 25, FN 315).
- AUROC: 98.4289%; AUPRC: 94.9561%; FPR@95TPR: 6.0889%.
- Throughput: 1249.59 samples/s on 2 GPUs; batch-1 forward latency 22.26 ms.
- Peak allocated inference VRAM, maximum per GPU: 0.3043 GiB.

Model ZIP is saved under runtime/kaggle/modernbert-10epoch-20261003 and passed
ZIP CRC verification. Evaluation results are under
runtime/kaggle/modernbert-10epoch-eval-20261003.

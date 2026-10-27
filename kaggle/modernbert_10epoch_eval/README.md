# Evaluate the 10-epoch ModernBERT run

Private notebook: https://www.kaggle.com/code/trnhongxunlc/modernbert-10-epoch-eval-20261003

Based on the inference cell supplied by the user. Prediction, scoring, threshold
selection and benchmark calculations are unchanged. Model discovery is restricted
to the completed 10-epoch run and verifies its metadata and selected checkpoint
(step 3600). Outputs use a separate 10-epoch directory.

Interpretation:
- `classification`: direct 151-class argmax metrics.
- `ood_score_metrics`: continuous P(OOS), ranking metrics, and binary OOS metrics
  at the threshold selected by maximum validation OOS F1.
- Thresholded binary OOS metrics do not constitute a complete thresholded
  151-class classifier evaluation; the original cell does not compute its
  overall/known accuracy.
- Batch-1 latency times model forward only, excluding tokenization, transfer
  and decision postprocessing. Throughput includes per-batch input preparation
  and output collection, but excludes model loading and cross-rank gathering.
- Peak inference VRAM is the maximum on either GPU, not their sum.

Do not mix argmax OOS F1 and thresholded OOS F1 within a comparison table without
identifying the decision rules. No claim about matching the LLM evaluation's
measurement scope is made until that evaluation code is also checked.

# ======================================================================
# ONE CELL - KAGGLE 2 x NVIDIA TESLA T4
#
# ModernBERT-base
# CLINC150 OOS+ / "plus"
#
# OFFICIAL FULL 5,500 TEST
#
# Model:
#   answerdotai/ModernBERT-base
#   Full fine-tuned
#   151-class classifier
#
# Test:
#   4,500 IND
# + 1,000 OOS
# = 5,500
#
# Main prediction:
#   argmax over 151 logits
#
# Continuous OOS score:
#   P(OOS | x) = softmax(logits)[OOS_ID]
#
# Threshold:
#   selected ONLY on official validation set
#   by maximum OOS F1
#
# Metrics:
# - Overall Accuracy
# - Macro-F1 151
# - Weighted-F1
# - Known Accuracy
# - Known Macro-F1 150
# - OOS Precision / Recall / F1
# - IND False Rejection Rate
# - OOS False Acceptance Rate
#
# Continuous OOS/OOD:
# - AUROC
# - AUPRC
# - FPR@95TPR
# - Validation-selected threshold
# - Threshold OOS P/R/F1
# - Threshold IND false rejection
#
# Efficiency:
# - 2-GPU throughput
# - inference time
# - peak VRAM
# - batch=1 latency mean / p50 / p95
#
# Same inference batch as Qwen:
#   batch/GPU = 16
#
# ======================================================================


# ======================================================================
# 0. INSTALL
# ======================================================================

import os
import sys
import glob
import json
import subprocess


subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "-q",
    "transformers==4.57.1",
    "accelerate==1.10.1",
    "datasets",
    "scikit-learn",
])


os.environ[
    "TOKENIZERS_PARALLELISM"
] = "false"


# ======================================================================
# 1. FIND MODERNBERT BEST MODEL
# ======================================================================

matches = sorted(glob.glob("/kaggle/input/**/modernbert_base_clinc150_10epoch/best_model/config.json", recursive=True))
if len(matches) != 1:
    raise RuntimeError(f"Expected exactly one 10-epoch best_model, found {len(matches)}")
MODEL_PATH = os.path.dirname(matches[0])
with open(os.path.join(MODEL_PATH, "experiment_config.json")) as f:
    training_metadata = json.load(f)
if training_metadata.get("actual_epochs") != 10.0 or not training_metadata.get("best_checkpoint", "").endswith("checkpoint-3600"):
    raise RuntimeError("Unexpected training artifact")

print(
    "=" * 100
)

print(
    "MODERNBERT MODEL"
)

print(
    "=" * 100
)

print(
    MODEL_PATH
)


# ======================================================================
# 2. OUTPUT PATH
# ======================================================================

OUTPUT_DIR = (
    "/kaggle/working/"
    "modernbert_base_clinc150_10epoch/"
    "evaluation_official_5500"
)


SCRIPT_PATH = (
    "/kaggle/working/"
    "test_modernbert_clinc150_5500.py"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)


os.environ[
    "MODERNBERT_MODEL_PATH"
] = MODEL_PATH


os.environ[
    "MODERNBERT_EVAL_OUTPUT"
] = OUTPUT_DIR


# ======================================================================
# 3. DISTRIBUTED EVALUATION SCRIPT
# ======================================================================

TEST_SCRIPT = r'''

import os
import time
import json
import random

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.distributed as dist

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    roc_curve,
)


# ======================================================================
# 0. DISTRIBUTED
# ======================================================================

LOCAL_RANK = int(
    os.environ.get(
        "LOCAL_RANK",
        "0"
    )
)


RANK = int(
    os.environ.get(
        "RANK",
        "0"
    )
)


WORLD_SIZE = int(
    os.environ.get(
        "WORLD_SIZE",
        "1"
    )
)


IS_MAIN_PROCESS = (
    RANK == 0
)


if WORLD_SIZE != 2:

    raise RuntimeError(
        f"Expected WORLD_SIZE=2, "
        f"got {WORLD_SIZE}."
    )


if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA is required."
    )


if torch.cuda.device_count() < 2:

    raise RuntimeError(
        f"Only {torch.cuda.device_count()} GPU(s) detected."
    )


torch.cuda.set_device(
    LOCAL_RANK
)


DEVICE = torch.device(
    f"cuda:{LOCAL_RANK}"
)


if not dist.is_initialized():

    dist.init_process_group(
        backend="nccl"
    )


def distributed_barrier():

    dist.barrier(
        device_ids=[
            LOCAL_RANK
        ]
    )


# ======================================================================
# 1. CONFIG
# ======================================================================

MODEL_PATH = os.environ[
    "MODERNBERT_MODEL_PATH"
]


OUTPUT_DIR = os.environ[
    "MODERNBERT_EVAL_OUTPUT"
]


SEED = 42


# ----------------------------------------------------------------------
# Same inference batch/GPU used for Qwen evaluation.
# ----------------------------------------------------------------------

BATCH_SIZE = 16


MAX_LENGTH = 128


# ----------------------------------------------------------------------
# Latency benchmark
# ----------------------------------------------------------------------

LATENCY_SAMPLES = 200

LATENCY_WARMUP = 10


PROGRESS_EVERY = 400


if IS_MAIN_PROCESS:

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )


distributed_barrier()


# ======================================================================
# 2. SEED
# ======================================================================

random.seed(
    SEED
)

np.random.seed(
    SEED
)

torch.manual_seed(
    SEED
)

torch.cuda.manual_seed_all(
    SEED
)


# ======================================================================
# 3. DATASET
# ======================================================================

if IS_MAIN_PROCESS:

    print(
        "=" * 100
    )

    print(
        "LOADING CLINC150"
    )

    print(
        "=" * 100
    )


clinc = load_dataset(
    "clinc/clinc_oos",
    "plus",
)


intent_feature = (
    clinc["train"]
    .features["intent"]
)


intent_names = (
    intent_feature.names
)


if (
    len(
        intent_names
    )
    != 151
):

    raise RuntimeError(
        f"Expected 151 labels, "
        f"got {len(intent_names)}."
    )


if "oos" not in intent_names:

    raise RuntimeError(
        "'oos' label was not found."
    )


OOS_LABEL = (
    "oos"
)


OOS_ID = (
    intent_names.index(
        OOS_LABEL
    )
)


KNOWN_IDS = [

    i

    for i
    in range(
        len(
            intent_names
        )
    )

    if i != OOS_ID
]


KNOWN_LABELS = [

    intent_names[
        i
    ]

    for i
    in KNOWN_IDS
]


validation_data = (
    clinc[
        "validation"
    ]
)


test_data = (
    clinc[
        "test"
    ]
)


validation_gold_ids = np.array(

    validation_data[
        "intent"
    ],

    dtype=np.int64,
)


test_gold_ids = np.array(

    test_data[
        "intent"
    ],

    dtype=np.int64,
)


test_gold_names = np.array([

    intent_names[
        int(
            x
        )
    ]

    for x
    in test_gold_ids

], dtype=object)


N_VALIDATION = len(
    validation_data
)


N_TEST = len(
    test_data
)


N_TEST_OOS = int(
    np.sum(
        test_gold_ids
        == OOS_ID
    )
)


N_TEST_IND = (
    N_TEST
    - N_TEST_OOS
)


if IS_MAIN_PROCESS:

    print(
        "Labels               :",
        len(
            intent_names
        )
    )


    print(
        "OOS ID               :",
        OOS_ID
    )


    print(
        "Validation           :",
        N_VALIDATION
    )


    print(
        "Test total           :",
        N_TEST
    )


    print(
        "Test IND             :",
        N_TEST_IND
    )


    print(
        "Test OOS             :",
        N_TEST_OOS
    )


# ======================================================================
# 4. LOAD TOKENIZER
# ======================================================================

tokenizer = (
    AutoTokenizer
    .from_pretrained(
        MODEL_PATH
    )
)


# ======================================================================
# 5. LOAD MODERNBERT
#
# Independent replica on each T4.
#
# No DDP wrapping is needed for inference.
# ======================================================================

if IS_MAIN_PROCESS:

    print(
        "\n"
        + "=" * 100
    )

    print(
        "LOADING MODERNBERT"
    )

    print(
        "=" * 100
    )


model = (
    AutoModelForSequenceClassification
    .from_pretrained(

        MODEL_PATH,

        dtype=(
            torch.float16
        ),

        attn_implementation=(
            "sdpa"
        ),
    )
)


model = model.to(
    DEVICE
)


model.eval()


if (
    model.config.num_labels
    != 151
):

    raise RuntimeError(
        f"Expected model.config.num_labels=151, "
        f"got {model.config.num_labels}."
    )


# ======================================================================
# 6. VERIFY LABEL MAPPING
# ======================================================================

config_id2label = (
    model.config.id2label
)


for idx, expected_label in enumerate(
    intent_names
):

    config_label = (
        config_id2label.get(
            idx,
            config_id2label.get(
                str(
                    idx
                )
            )
        )
    )


    if (
        config_label is not None

        and config_label
        != expected_label
    ):

        raise RuntimeError(
            "Label mapping mismatch:\n"
            f"ID       = {idx}\n"
            f"CLINC    = {expected_label}\n"
            f"Model    = {config_label}"
        )


if IS_MAIN_PROCESS:

    print(
        "Model path           :",
        MODEL_PATH
    )


    print(
        "Num labels           :",
        model.config.num_labels
    )


    print(
        "OOS label            :",
        OOS_LABEL
    )


    print(
        "OOS ID               :",
        OOS_ID
    )


    print(
        "Batch / GPU          :",
        BATCH_SIZE
    )


    print(
        "Max length           :",
        MAX_LENGTH
    )


    print(
        "Precision            :",
        "FP16"
    )


distributed_barrier()


# ======================================================================
# 7. DISTRIBUTED HELPERS
# ======================================================================

def gather_objects(
    local_object
):

    gathered = [

        None

        for _
        in range(
            WORLD_SIZE
        )
    ]


    dist.all_gather_object(

        gathered,

        local_object,
    )


    return (
        gathered
    )


def reduce_max_float(
    value
):

    tensor = torch.tensor(

        float(
            value
        ),

        dtype=torch.float64,

        device=DEVICE,
    )


    dist.all_reduce(

        tensor,

        op=dist.ReduceOp.MAX,
    )


    return float(
        tensor.item()
    )


# ======================================================================
# 8. GENERIC DISTRIBUTED INFERENCE
#
# Returns:
#
#   predicted class
#   confidence of predicted class
#   P(OOS | x)
#
# ======================================================================

def run_distributed_inference(
    dataset,
    title,
    show_progress=False,
):

    n_samples = len(
        dataset
    )


    local_indices = list(

        range(
            RANK,
            n_samples,
            WORLD_SIZE,
        )
    )


    local_records = []


    torch.cuda.empty_cache()


    torch.cuda.reset_peak_memory_stats(
        LOCAL_RANK
    )


    torch.cuda.synchronize(
        LOCAL_RANK
    )


    distributed_barrier()


    start_time = (
        time.time()
    )


    next_progress = (
        PROGRESS_EVERY
    )


    with torch.inference_mode():

        for local_start in range(

            0,

            len(
                local_indices
            ),

            BATCH_SIZE,
        ):

            batch_indices = (
                local_indices[

                    local_start:
                    local_start
                    + BATCH_SIZE
                ]
            )


            texts = [

                dataset[
                    int(
                        idx
                    )
                ][
                    "text"
                ]

                for idx
                in batch_indices
            ]


            encoded = tokenizer(

                texts,

                padding=True,

                truncation=True,

                max_length=(
                    MAX_LENGTH
                ),

                return_tensors="pt",
            )


            encoded = {

                key:
                    value.to(
                        DEVICE
                    )

                for key, value
                in encoded.items()
            }


            outputs = model(
                **encoded
            )


            logits = (
                outputs.logits
                .float()
            )


            probabilities = (
                torch.softmax(

                    logits,

                    dim=-1,
                )
            )


            predictions = (
                torch.argmax(

                    logits,

                    dim=-1,
                )
            )


            prediction_confidence = (

                probabilities
                .gather(

                    1,

                    predictions.unsqueeze(
                        1
                    ),
                )
                .squeeze(
                    1
                )
            )


            oos_scores = (
                probabilities[
                    :,
                    OOS_ID
                ]
            )


            for (
                idx,
                pred,
                confidence,
                oos_score,
            ) in zip(

                batch_indices,

                predictions
                .cpu()
                .tolist(),

                prediction_confidence
                .cpu()
                .tolist(),

                oos_scores
                .cpu()
                .tolist(),
            ):

                local_records.append({

                    "idx":
                        int(
                            idx
                        ),

                    "prediction_id":
                        int(
                            pred
                        ),

                    "prediction_confidence":
                        float(
                            confidence
                        ),

                    "oos_score":
                        float(
                            oos_score
                        ),
                })


            if (
                show_progress

                and IS_MAIN_PROCESS
            ):

                done_local = min(

                    local_start
                    + BATCH_SIZE,

                    len(
                        local_indices
                    ),
                )


                approx_global = min(

                    done_local
                    * WORLD_SIZE,

                    n_samples,
                )


                while (
                    approx_global
                    >= next_progress
                ):

                    print(
                        f"Approx progress: "
                        f"{next_progress}/{n_samples}"
                    )


                    next_progress += (
                        PROGRESS_EVERY
                    )


    torch.cuda.synchronize(
        LOCAL_RANK
    )


    distributed_barrier()


    elapsed = (
        reduce_max_float(

            time.time()
            - start_time
        )
    )


    peak_allocated = (
        reduce_max_float(

            torch.cuda.max_memory_allocated(
                LOCAL_RANK
            )

            / 1024**3
        )
    )


    peak_reserved = (
        reduce_max_float(

            torch.cuda.max_memory_reserved(
                LOCAL_RANK
            )

            / 1024**3
        )
    )


    gathered = (
        gather_objects(
            local_records
        )
    )


    if IS_MAIN_PROCESS:

        all_records = []


        for rank_records in (
            gathered
        ):

            all_records.extend(
                rank_records
            )


        all_records = sorted(

            all_records,

            key=lambda x:
                x[
                    "idx"
                ],
        )


        if (
            len(
                all_records
            )
            != n_samples
        ):

            raise RuntimeError(
                f"{title}: expected {n_samples} predictions, "
                f"got {len(all_records)}."
            )


        if show_progress:

            print(
                f"Approx progress: "
                f"{n_samples}/{n_samples}"
            )


        return (
            all_records,
            elapsed,
            peak_allocated,
            peak_reserved,
        )


    return (
        None,
        elapsed,
        peak_allocated,
        peak_reserved,
    )


# ======================================================================
# 9. VALIDATION INFERENCE
#
# Threshold selection happens ONLY here.
# ======================================================================

if IS_MAIN_PROCESS:

    print(
        "\n"
        + "=" * 100
    )

    print(
        "CONTINUOUS OOS SCORING"
    )

    print(
        "=" * 100
    )


    print(
        "Scoring validation set for threshold selection..."
    )


(
    validation_records,
    validation_seconds,
    validation_peak_allocated,
    validation_peak_reserved,
) = run_distributed_inference(

    validation_data,

    title=(
        "validation"
    ),

    show_progress=False,
)


selected_threshold = None

validation_best_oos_f1 = None


if IS_MAIN_PROCESS:

    validation_oos_scores = np.array([

        row[
            "oos_score"
        ]

        for row
        in validation_records

    ], dtype=np.float64)


    validation_true_oos = (

        validation_gold_ids
        == OOS_ID

    ).astype(
        np.int32
    )


    (
        precision_curve,
        recall_curve,
        thresholds,
    ) = (
        precision_recall_curve(

            validation_true_oos,

            validation_oos_scores,
        )
    )


    if len(
        thresholds
    ) == 0:

        raise RuntimeError(
            "Could not determine an OOS threshold."
        )


    f1_curve = (

        2

        * precision_curve[
            :-1
        ]

        * recall_curve[
            :-1
        ]

        / (

            precision_curve[
                :-1
            ]

            + recall_curve[
                :-1
            ]

            + 1e-12
        )
    )


    best_idx = int(
        np.nanargmax(
            f1_curve
        )
    )


    selected_threshold = float(
        thresholds[
            best_idx
        ]
    )


    validation_best_oos_f1 = float(
        f1_curve[
            best_idx
        ]
    )


    print(
        "Selected threshold (VALIDATION only):",
        selected_threshold
    )


    print(
        "Validation OOS F1 at threshold:",
        validation_best_oos_f1
    )


distributed_barrier()


# ======================================================================
# 10. OFFICIAL 5,500 TEST
# ======================================================================

if IS_MAIN_PROCESS:

    print(
        "\n"
        + "=" * 100
    )

    print(
        "MODERNBERT - OFFICIAL CLINC150 5,500 TEST"
    )

    print(
        "=" * 100
    )


(
    test_records,
    test_seconds,
    test_peak_allocated,
    test_peak_reserved,
) = run_distributed_inference(

    test_data,

    title=(
        "test"
    ),

    show_progress=True,
)


# ======================================================================
# 11. MAIN METRICS
# ======================================================================

if IS_MAIN_PROCESS:

    prediction_ids = np.array([

        row[
            "prediction_id"
        ]

        for row
        in test_records

    ], dtype=np.int64)


    prediction_names = np.array([

        intent_names[
            int(
                pred
            )
        ]

        for pred
        in prediction_ids

    ], dtype=object)


    prediction_confidences = np.array([

        row[
            "prediction_confidence"
        ]

        for row
        in test_records

    ], dtype=np.float64)


    test_oos_scores = np.array([

        row[
            "oos_score"
        ]

        for row
        in test_records

    ], dtype=np.float64)


    # ------------------------------------------------------------------
    # Main 151-class classification
    # ------------------------------------------------------------------

    overall_accuracy = (
        accuracy_score(

            test_gold_ids,

            prediction_ids,
        )
    )


    macro_f1_151 = (
        f1_score(

            test_gold_ids,

            prediction_ids,

            labels=list(
                range(
                    151
                )
            ),

            average="macro",

            zero_division=0,
        )
    )


    weighted_f1_151 = (
        f1_score(

            test_gold_ids,

            prediction_ids,

            labels=list(
                range(
                    151
                )
            ),

            average="weighted",

            zero_division=0,
        )
    )


    # ------------------------------------------------------------------
    # Known intent
    # ------------------------------------------------------------------

    known_mask = (
        test_gold_ids
        != OOS_ID
    )


    oos_mask = (
        test_gold_ids
        == OOS_ID
    )


    known_accuracy = (
        accuracy_score(

            test_gold_ids[
                known_mask
            ],

            prediction_ids[
                known_mask
            ],
        )
    )


    known_macro_f1 = (
        f1_score(

            test_gold_ids[
                known_mask
            ],

            prediction_ids[
                known_mask
            ],

            labels=(
                KNOWN_IDS
            ),

            average="macro",

            zero_division=0,
        )
    )


    # ------------------------------------------------------------------
    # Explicit argmax OOS classification
    # ------------------------------------------------------------------

    true_oos_binary = (
        oos_mask.astype(
            np.int32
        )
    )


    pred_oos_binary = (

        prediction_ids
        == OOS_ID

    ).astype(
        np.int32
    )


    (
        oos_precision,
        oos_recall,
        oos_f1,
        _,
    ) = (
        precision_recall_fscore_support(

            true_oos_binary,

            pred_oos_binary,

            average="binary",

            zero_division=0,
        )
    )


    ind_false_rejection = float(
        np.mean(

            prediction_ids[
                known_mask
            ]

            == OOS_ID
        )
    )


    oos_false_acceptance = float(
        np.mean(

            prediction_ids[
                oos_mask
            ]

            != OOS_ID
        )
    )


    # ==================================================================
    # 12. CONTINUOUS OOS/OOD METRICS
    # ==================================================================

    auroc = float(
        roc_auc_score(

            true_oos_binary,

            test_oos_scores,
        )
    )


    auprc = float(
        average_precision_score(

            true_oos_binary,

            test_oos_scores,
        )
    )


    (
        fpr,
        tpr,
        roc_thresholds,
    ) = (
        roc_curve(

            true_oos_binary,

            test_oos_scores,
        )
    )


    indices_95 = np.where(
        tpr >= 0.95
    )[0]


    if len(
        indices_95
    ) > 0:

        fpr_at_95 = float(
            np.min(
                fpr[
                    indices_95
                ]
            )
        )


    else:

        fpr_at_95 = float(
            "nan"
        )


    # ------------------------------------------------------------------
    # Validation-selected threshold
    # ------------------------------------------------------------------

    threshold_oos_pred = (

        test_oos_scores

        >= selected_threshold

    ).astype(
        np.int32
    )


    (
        threshold_precision,
        threshold_recall,
        threshold_f1,
        _,
    ) = (
        precision_recall_fscore_support(

            true_oos_binary,

            threshold_oos_pred,

            average="binary",

            zero_division=0,
        )
    )


    threshold_ind_false_rejection = float(
        np.mean(

            threshold_oos_pred[
                known_mask
            ]

            == 1
        )
    )


# ======================================================================
# 13. BATCH=1 LATENCY
#
# rank 0 / GPU0 only.
#
# rank1 waits.
# ======================================================================

latency_mean_ms = None

latency_p50_ms = None

latency_p95_ms = None


if IS_MAIN_PROCESS:

    print(
        "\n"
        + "=" * 100
    )

    print(
        "SINGLE-REQUEST LATENCY BENCHMARK"
    )

    print(
        "=" * 100
    )


    latency_indices = (

        np.linspace(

            0,

            N_TEST - 1,

            LATENCY_SAMPLES,
        )

        .astype(
            int
        )

        .tolist()
    )


    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    with torch.inference_mode():

        for idx in latency_indices[
            :LATENCY_WARMUP
        ]:

            encoded = tokenizer(

                [
                    test_data[
                        idx
                    ][
                        "text"
                    ]
                ],

                padding=True,

                truncation=True,

                max_length=(
                    MAX_LENGTH
                ),

                return_tensors="pt",
            )


            encoded = {

                key:
                    value.to(
                        DEVICE
                    )

                for key, value
                in encoded.items()
            }


            _ = model(
                **encoded
            )


    torch.cuda.synchronize(
        LOCAL_RANK
    )


    # ------------------------------------------------------------------
    # Benchmark
    # ------------------------------------------------------------------

    latencies = []


    with torch.inference_mode():

        for idx in (
            latency_indices
        ):

            encoded = tokenizer(

                [
                    test_data[
                        idx
                    ][
                        "text"
                    ]
                ],

                padding=True,

                truncation=True,

                max_length=(
                    MAX_LENGTH
                ),

                return_tensors="pt",
            )


            encoded = {

                key:
                    value.to(
                        DEVICE
                    )

                for key, value
                in encoded.items()
            }


            torch.cuda.synchronize(
                LOCAL_RANK
            )


            t0 = (
                time.perf_counter()
            )


            _ = model(
                **encoded
            )


            torch.cuda.synchronize(
                LOCAL_RANK
            )


            latency_ms = (

                time.perf_counter()
                - t0

            ) * 1000


            latencies.append(
                latency_ms
            )


    latency_mean_ms = float(
        np.mean(
            latencies
        )
    )


    latency_p50_ms = float(
        np.percentile(

            latencies,

            50,
        )
    )


    latency_p95_ms = float(
        np.percentile(

            latencies,

            95,
        )
    )


distributed_barrier()


# ======================================================================
# 14. SAVE RESULTS
# ======================================================================

if IS_MAIN_PROCESS:

    # ------------------------------------------------------------------
    # Prediction CSV
    # ------------------------------------------------------------------

    prediction_df = pd.DataFrame({

        "text":
            list(
                test_data[
                    "text"
                ]
            ),

        "gold_id":
            test_gold_ids,

        "gold":
            test_gold_names,

        "prediction_id":
            prediction_ids,

        "prediction":
            prediction_names,

        "prediction_confidence":
            prediction_confidences,

        "gold_is_oos":
            oos_mask,

        "pred_is_oos_argmax":
            (
                prediction_ids
                == OOS_ID
            ),

        "oos_probability":
            test_oos_scores,

        "threshold_oos_prediction":
            (
                threshold_oos_pred
                == 1
            ),
    })


    predictions_path = os.path.join(

        OUTPUT_DIR,

        "test_predictions_5500_modernbert.csv",
    )


    prediction_df.to_csv(

        predictions_path,

        index=False,
    )


    # ------------------------------------------------------------------
    # Per-class metrics
    # ------------------------------------------------------------------

    (
        class_precision,
        class_recall,
        class_f1,
        class_support,
    ) = (
        precision_recall_fscore_support(

            test_gold_ids,

            prediction_ids,

            labels=list(
                range(
                    151
                )
            ),

            zero_division=0,
        )
    )


    per_class_df = pd.DataFrame({

        "label_id":
            list(
                range(
                    151
                )
            ),

        "label":
            intent_names,

        "precision":
            class_precision,

        "recall":
            class_recall,

        "f1":
            class_f1,

        "support":
            class_support,
    })


    per_class_path = os.path.join(

        OUTPUT_DIR,

        "per_class_metrics_151_modernbert.csv",
    )


    per_class_df.to_csv(

        per_class_path,

        index=False,
    )


    # ------------------------------------------------------------------
    # Confusions
    # ------------------------------------------------------------------

    error_df = prediction_df[

        prediction_df[
            "gold"
        ]

        != prediction_df[
            "prediction"
        ]

    ]


    confusion_df = (

        error_df

        .groupby(
            [
                "gold",
                "prediction",
            ]
        )

        .size()

        .reset_index(
            name="count"
        )

        .sort_values(
            "count",
            ascending=False,
        )
    )


    confusion_path = os.path.join(

        OUTPUT_DIR,

        "top_confusions_modernbert.csv",
    )


    confusion_df.to_csv(

        confusion_path,

        index=False,
    )


    # ------------------------------------------------------------------
    # Model size
    # ------------------------------------------------------------------

    model_size_bytes = 0


    for file in Path(
        MODEL_PATH
    ).rglob(
        "*"
    ):

        if file.is_file():

            model_size_bytes += (
                file.stat().st_size
            )


    model_size_mb = (

        model_size_bytes

        / 1024**2
    )


    # ==================================================================
    # 15. METRICS JSON
    # ==================================================================

    metrics = {

        "experiment": {

            "model":
                MODEL_PATH,

            "base_model":
                "answerdotai/ModernBERT-base",

            "architecture":
                "encoder_sequence_classifier",

            "training":
                "full_finetuning",

            "dataset":
                "clinc/clinc_oos",

            "dataset_config":
                "plus",

            "test_protocol":
                "full_5500_IND_plus_OOS",

            "test_total":
                N_TEST,

            "test_ind":
                N_TEST_IND,

            "test_oos":
                N_TEST_OOS,

            "num_known_classes":
                150,

            "num_total_classes":
                151,

            "inference_mode":
                "151_class_argmax",

            "oos_score":
                "softmax_probability_of_oos_class",

            "num_gpus":
                WORLD_SIZE,

            "batch_size_per_gpu":
                BATCH_SIZE,

            "max_length":
                MAX_LENGTH,

            "seed":
                SEED,
        },


        "classification": {

            "overall_accuracy":
                float(
                    overall_accuracy
                ),

            "macro_f1_151":
                float(
                    macro_f1_151
                ),

            "weighted_f1_151":
                float(
                    weighted_f1_151
                ),

            "known_accuracy":
                float(
                    known_accuracy
                ),

            "known_macro_f1_150":
                float(
                    known_macro_f1
                ),

            "oos_precision":
                float(
                    oos_precision
                ),

            "oos_recall":
                float(
                    oos_recall
                ),

            "oos_f1":
                float(
                    oos_f1
                ),

            "ind_false_rejection_rate":
                float(
                    ind_false_rejection
                ),

            "oos_false_acceptance_rate":
                float(
                    oos_false_acceptance
                ),
        },


        # --------------------------------------------------------------
        # Encoder always outputs one valid class.
        # --------------------------------------------------------------

        "output_behavior": {

            "valid_label_rate":
                1.0,

            "invalid_output_rate":
                0.0,

            "invalid_output_count":
                0,
        },


        "ood_score_metrics": {

            "score_definition":
                "P(OOS | x)",

            "auroc":
                auroc,

            "auprc":
                auprc,

            "fpr_at_95_tpr":
                fpr_at_95,

            "validation_selected_threshold":
                selected_threshold,

            "validation_threshold_oos_f1":
                validation_best_oos_f1,

            "test_threshold_oos_precision":
                float(
                    threshold_precision
                ),

            "test_threshold_oos_recall":
                float(
                    threshold_recall
                ),

            "test_threshold_oos_f1":
                float(
                    threshold_f1
                ),

            "test_threshold_ind_false_rejection_rate":
                threshold_ind_false_rejection,

            "validation_scoring_seconds_2gpu":
                validation_seconds,

            "test_scoring_seconds_2gpu":
                test_seconds,
        },


        "efficiency": {

            "inference_seconds_2gpu":
                test_seconds,

            "inference_minutes_2gpu":
                test_seconds / 60,

            "samples_per_second_2gpu":
                N_TEST / test_seconds,

            "peak_inference_vram_allocated_gb_max_gpu":
                test_peak_allocated,

            "peak_inference_vram_reserved_gb_max_gpu":
                test_peak_reserved,

            "latency_device":
                "single T4 GPU 0",

            "latency_mean_ms_batch1":
                latency_mean_ms,

            "latency_p50_ms_batch1":
                latency_p50_ms,

            "latency_p95_ms_batch1":
                latency_p95_ms,

            "latency_sample_count":
                LATENCY_SAMPLES,

            "model_directory_size_mb":
                model_size_mb,
        },
    }


    metrics_path = os.path.join(

        OUTPUT_DIR,

        "test_metrics_5500_modernbert.json",
    )


    with open(

        metrics_path,

        "w",

        encoding="utf-8",

    ) as f:

        json.dump(

            metrics,

            f,

            indent=2,

            ensure_ascii=False,
        )


    # ==================================================================
    # 16. FINAL PRINT
    # ==================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "MODERNBERT-BASE - CLINC150 FULL 5,500 TEST"
    )

    print(
        "=" * 100
    )


    print(
        f"Test instances         : {N_TEST}"
    )


    print(
        f"IND                    : {N_TEST_IND}"
    )


    print(
        f"OOS                    : {N_TEST_OOS}"
    )


    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    print(
        "\n"
        + "-" * 100
    )

    print(
        "MAIN CLASSIFICATION METRICS"
    )

    print(
        "-" * 100
    )


    print(
        f"Overall Accuracy       : "
        f"{overall_accuracy:.4f} "
        f"({overall_accuracy * 100:.2f}%)"
    )


    print(
        f"Macro-F1 (151 classes): "
        f"{macro_f1_151:.4f} "
        f"({macro_f1_151 * 100:.2f}%)"
    )


    print(
        f"Weighted-F1           : "
        f"{weighted_f1_151:.4f} "
        f"({weighted_f1_151 * 100:.2f}%)"
    )


    print(
        f"Known Accuracy        : "
        f"{known_accuracy:.4f} "
        f"({known_accuracy * 100:.2f}%)"
    )


    print(
        f"Known Macro-F1 (150)  : "
        f"{known_macro_f1:.4f} "
        f"({known_macro_f1 * 100:.2f}%)"
    )


    # ------------------------------------------------------------------
    # OOS argmax
    # ------------------------------------------------------------------

    print(
        "\n"
        + "-" * 100
    )

    print(
        "OOS METRICS - DIRECT 151-CLASS ARGMAX"
    )

    print(
        "-" * 100
    )


    print(
        f"OOS Precision         : "
        f"{oos_precision:.4f}"
    )


    print(
        f"OOS Recall            : "
        f"{oos_recall:.4f}"
    )


    print(
        f"OOS F1                : "
        f"{oos_f1:.4f}"
    )


    print(
        f"IND False Reject Rate : "
        f"{ind_false_rejection:.4f}"
    )


    print(
        f"OOS False Accept Rate : "
        f"{oos_false_acceptance:.4f}"
    )


    # ------------------------------------------------------------------
    # Output behavior
    # ------------------------------------------------------------------

    print(
        "\n"
        + "-" * 100
    )

    print(
        "OUTPUT BEHAVIOR"
    )

    print(
        "-" * 100
    )


    print(
        "Valid label rate      : 1.0000 (100.00%)"
    )


    print(
        "Invalid outputs       : 0/5500"
    )


    # ------------------------------------------------------------------
    # Continuous OOS
    # ------------------------------------------------------------------

    print(
        "\n"
        + "-" * 100
    )

    print(
        "CONTINUOUS OOS / OOD METRICS"
    )

    print(
        "-" * 100
    )


    print(
        "Score                  : P(OOS | x)"
    )


    print(
        f"AUROC                  : "
        f"{auroc:.4f}"
    )


    print(
        f"AUPRC                  : "
        f"{auprc:.4f}"
    )


    print(
        f"FPR@95TPR              : "
        f"{fpr_at_95:.4f}"
    )


    print(
        f"Validation threshold   : "
        f"{selected_threshold:.6f}"
    )


    print(
        f"Validation threshold F1: "
        f"{validation_best_oos_f1:.4f}"
    )


    print(
        f"Threshold OOS Precision: "
        f"{threshold_precision:.4f}"
    )


    print(
        f"Threshold OOS Recall   : "
        f"{threshold_recall:.4f}"
    )


    print(
        f"Threshold OOS F1       : "
        f"{threshold_f1:.4f}"
    )


    print(
        f"Threshold IND FReject  : "
        f"{threshold_ind_false_rejection:.4f}"
    )


    # ------------------------------------------------------------------
    # Efficiency
    # ------------------------------------------------------------------

    print(
        "\n"
        + "-" * 100
    )

    print(
        "EFFICIENCY"
    )

    print(
        "-" * 100
    )


    print(
        f"Inference time         : "
        f"{test_seconds:.2f} sec "
        f"({test_seconds / 60:.2f} min)"
    )


    print(
        f"Samples / second       : "
        f"{N_TEST / test_seconds:.2f}"
    )


    print(
        f"Peak allocated VRAM    : "
        f"{test_peak_allocated:.2f} GB"
    )


    print(
        f"Peak reserved VRAM     : "
        f"{test_peak_reserved:.2f} GB"
    )


    print(
        f"Batch=1 latency mean   : "
        f"{latency_mean_ms:.2f} ms"
    )


    print(
        f"Batch=1 latency p50    : "
        f"{latency_p50_ms:.2f} ms"
    )


    print(
        f"Batch=1 latency p95    : "
        f"{latency_p95_ms:.2f} ms"
    )


    print(
        f"Model directory size   : "
        f"{model_size_mb:.2f} MB"
    )


    # ------------------------------------------------------------------
    # Confusions
    # ------------------------------------------------------------------

    print(
        "\n"
        + "-" * 100
    )

    print(
        "TOP 20 ERROR PAIRS"
    )

    print(
        "-" * 100
    )


    print(
        confusion_df
        .head(
            20
        )
        .to_string(
            index=False
        )
    )


    print(
        "\nSaved:"
    )


    print(
        metrics_path
    )


    print(
        predictions_path
    )


    print(
        per_class_path
    )


    print(
        confusion_path
    )


# ======================================================================
# 17. CLEAN SHUTDOWN
# ======================================================================

distributed_barrier()

dist.destroy_process_group()

'''


# ======================================================================
# 4. WRITE SCRIPT
# ======================================================================

with open(
    SCRIPT_PATH,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        TEST_SCRIPT
    )


print(
    "\nEvaluation script:"
)

print(
    SCRIPT_PATH
)


# ======================================================================
# 5. GPU CHECK
# ======================================================================

import torch


print(
    "\n"
    + "=" * 100
)

print(
    "KAGGLE GPU CHECK"
)

print(
    "=" * 100
)


print(
    "CUDA available:",
    torch.cuda.is_available()
)


print(
    "GPU count:",
    torch.cuda.device_count()
)


for i in range(
    torch.cuda.device_count()
):

    props = (
        torch.cuda.get_device_properties(
            i
        )
    )


    print(
        f"GPU {i}: "
        f"{torch.cuda.get_device_name(i)} | "
        f"{props.total_memory / 1024**3:.2f} GB"
    )


if (
    torch.cuda.device_count()
    != 2
):

    raise RuntimeError(
        "This evaluation requires Kaggle T4 x2."
    )


# ======================================================================
# 6. LAUNCH 2-GPU INFERENCE
# ======================================================================

print(
    "\n"
    + "=" * 100
)

print(
    "LAUNCHING MODERNBERT OFFICIAL 5,500 EVALUATION"
)

print(
    "=" * 100
)


LAUNCH_COMMAND = [

    "accelerate",
    "launch",

    "--multi_gpu",

    "--num_processes",
    "2",

    "--num_machines",
    "1",

    "--mixed_precision",
    "fp16",

    "--dynamo_backend",
    "no",

    "--main_process_port",
    "29510",

    SCRIPT_PATH,
]


print(
    "Command:"
)

print(
    " ".join(
        LAUNCH_COMMAND
    )
)


env = os.environ.copy()


env[
    "MODERNBERT_MODEL_PATH"
] = MODEL_PATH


env[
    "MODERNBERT_EVAL_OUTPUT"
] = OUTPUT_DIR


subprocess.check_call(
    LAUNCH_COMMAND,
    env=env,
)


# ======================================================================
# 7. COMPLETE
# ======================================================================

print(
    "\n"
    + "=" * 100
)

print(
    "KAGGLE CELL COMPLETE"
)

print(
    "=" * 100
)


print(
    "Results directory:"
)

print(
    OUTPUT_DIR
)


print(
    "\nMetrics:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "test_metrics_5500_modernbert.json"
    )
)


print(
    "\nPredictions:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "test_predictions_5500_modernbert.csv"
    )
)
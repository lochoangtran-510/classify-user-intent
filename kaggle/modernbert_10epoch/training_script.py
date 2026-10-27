

# ======================================================================
# MODERNBERT-BASE
# CLINC150 PLUS
# FULL FINE-TUNING
# KAGGLE 2 x T4 DDP
# ======================================================================

import os
import time
import json
import random
import platform
import shutil

import numpy as np
import pandas as pd

import torch

from datasets import load_dataset

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed,
)


# ======================================================================
# 1. DISTRIBUTED ENVIRONMENT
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
        f"This experiment requires exactly 2 GPUs, "
        f"but WORLD_SIZE={WORLD_SIZE}."
    )


if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA is not available."
    )


if torch.cuda.device_count() < 2:

    raise RuntimeError(
        f"Only {torch.cuda.device_count()} CUDA GPU(s) detected."
    )


torch.cuda.set_device(
    LOCAL_RANK
)


DEVICE = torch.device(
    f"cuda:{LOCAL_RANK}"
)


# ======================================================================
# 2. CONFIG
# ======================================================================

MODEL_ID = (
    "answerdotai/ModernBERT-base"
)


OUTPUT_DIR = (
    "/kaggle/working/"
    "modernbert_base_clinc150_10epoch"
)


BEST_DIR = os.path.join(
    OUTPUT_DIR,
    "best_model"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)


# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------

SEED = 42


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------

NUM_LABELS = 151


# ----------------------------------------------------------------------
# CLINC utterances are short.
#
# 128 is sufficient for the encoder baseline.
# ----------------------------------------------------------------------

MAX_LENGTH = 128


# ----------------------------------------------------------------------
# Training
#
# 16 x 2 GPUs x 1 accumulation = 32
# ----------------------------------------------------------------------

PER_DEVICE_BATCH = 16

PER_DEVICE_EVAL_BATCH = 32


GRAD_ACCUM = 1


NUM_EPOCHS = 10


# ----------------------------------------------------------------------
# Standard encoder full-fine-tuning LR.
#
# DO NOT reuse QLoRA LR = 1e-4.
# ----------------------------------------------------------------------

LEARNING_RATE = 2e-5


WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.10

MAX_GRAD_NORM = 1.0


# ----------------------------------------------------------------------
# Keep FP16 on T4.
# ----------------------------------------------------------------------

USE_BF16 = False


EFFECTIVE_BATCH = (
    PER_DEVICE_BATCH
    * WORLD_SIZE
    * GRAD_ACCUM
)


if EFFECTIVE_BATCH != 32:

    raise RuntimeError(
        f"Expected effective batch=32, "
        f"got {EFFECTIVE_BATCH}."
    )


# ======================================================================
# 3. ENVIRONMENT
# ======================================================================

if IS_MAIN_PROCESS:

    print("=" * 100)
    print("ENVIRONMENT")
    print("=" * 100)


    print(
        "World size           :",
        WORLD_SIZE
    )


    print(
        "CUDA devices         :",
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
            f"GPU {i}               : "
            f"{torch.cuda.get_device_name(i)} | "
            f"{props.total_memory / 1024**3:.2f} GB"
        )


    print()


    print(
        "Model                :",
        MODEL_ID
    )


    print(
        "Output               :",
        OUTPUT_DIR
    )


    print(
        "Training             :",
        "FULL FINE-TUNING"
    )


    print(
        "Classification       :",
        "151 classes"
    )


    print(
        "Loss                 :",
        "Cross-Entropy"
    )


    print(
        "Attention backend    :",
        "SDPA"
    )


    print(
        "Max length           :",
        MAX_LENGTH
    )


    print(
        "Batch / GPU          :",
        PER_DEVICE_BATCH
    )


    print(
        "Grad accumulation    :",
        GRAD_ACCUM
    )


    print(
        "Effective batch      :",
        EFFECTIVE_BATCH
    )


    print(
        "Learning rate        :",
        LEARNING_RATE
    )


    print(
        "Epochs               :",
        NUM_EPOCHS
    )


    print(
        "Precision            :",
        "BF16"
        if USE_BF16
        else "FP16"
    )


# ======================================================================
# 4. SEED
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

set_seed(
    SEED
)


# ======================================================================
# 5. LOAD CLINC150
# ======================================================================

if IS_MAIN_PROCESS:

    print(
        "\n"
        + "=" * 100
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
    != NUM_LABELS
):

    raise RuntimeError(
        f"Expected 151 labels, "
        f"got {len(intent_names)}."
    )


if "oos" not in intent_names:

    raise RuntimeError(
        "The 'oos' label was not found."
    )


OOS_ID = (
    intent_names.index(
        "oos"
    )
)


KNOWN_IDS = [

    i

    for i
    in range(
        NUM_LABELS
    )

    if i != OOS_ID
]


# ----------------------------------------------------------------------
# Verify native CLINC distribution.
# ----------------------------------------------------------------------

train_oos_count = sum(

    int(x) == OOS_ID

    for x
    in clinc["train"]["intent"]
)


val_oos_count = sum(

    int(x) == OOS_ID

    for x
    in clinc["validation"]["intent"]
)


test_oos_count = sum(

    int(x) == OOS_ID

    for x
    in clinc["test"]["intent"]
)


if IS_MAIN_PROCESS:

    print(
        "Labels               :",
        len(
            intent_names
        )
    )


    print(
        "OOS label ID         :",
        OOS_ID
    )


    print()


    print(
        "Train total          :",
        len(
            clinc["train"]
        )
    )


    print(
        "Train IND            :",
        len(
            clinc["train"]
        )
        - train_oos_count
    )


    print(
        "Train OOS            :",
        train_oos_count
    )


    print(
        "Train OOS ratio      :",
        f"{train_oos_count / len(clinc['train']):.4%}"
    )


    print()


    print(
        "Validation total     :",
        len(
            clinc["validation"]
        )
    )


    print(
        "Validation OOS       :",
        val_oos_count
    )


    print()


    print(
        "Test total           :",
        len(
            clinc["test"]
        )
    )


    print(
        "Test IND             :",
        len(
            clinc["test"]
        )
        - test_oos_count
    )


    print(
        "Test OOS             :",
        test_oos_count
    )


# ======================================================================
# 6. LABEL MAP
# ======================================================================

id2label = {

    i:
        label

    for i, label
    in enumerate(
        intent_names
    )
}


label2id = {

    label:
        i

    for i, label
    in enumerate(
        intent_names
    )
}


# ======================================================================
# 7. TOKENIZER
# ======================================================================

if IS_MAIN_PROCESS:

    print(
        "\n"
        + "=" * 100
    )

    print(
        "LOADING MODERNBERT TOKENIZER"
    )

    print(
        "=" * 100
    )


tokenizer = (
    AutoTokenizer
    .from_pretrained(
        MODEL_ID
    )
)


if IS_MAIN_PROCESS:

    print(
        "Tokenizer            :",
        MODEL_ID
    )


    print(
        "Model max length     :",
        tokenizer.model_max_length
    )


    print(
        "Experiment max len   :",
        MAX_LENGTH
    )


# ======================================================================
# 8. TOKENIZE DATASET
#
# IMPORTANT:
#
# Unlike Qwen generative classification:
#
# We DO NOT add:
#
# "Classify the intent..."
#
# ModernBERT receives the raw utterance directly.
#
# This is the standard encoder classification setup:
#
#     utterance
#        ↓
#    ModernBERT
#        ↓
#    151 logits
#
# ======================================================================

def tokenize_example(
    batch
):

    encoded = tokenizer(

        batch[
            "text"
        ],

        truncation=True,

        max_length=(
            MAX_LENGTH
        ),
    )


    encoded[
        "labels"
    ] = (

        batch[
            "intent"
        ]
    )


    return (
        encoded
    )


train_dataset = (
    clinc["train"]
    .map(

        tokenize_example,

        batched=True,

        remove_columns=(
            clinc["train"]
            .column_names
        ),

        desc=(
            "Tokenizing train"
        ),
    )
)


val_dataset = (
    clinc["validation"]
    .map(

        tokenize_example,

        batched=True,

        remove_columns=(
            clinc["validation"]
            .column_names
        ),

        desc=(
            "Tokenizing validation"
        ),
    )
)


if IS_MAIN_PROCESS:

    print()


    print(
        "Tokenized train      :",
        len(
            train_dataset
        )
    )


    print(
        "Tokenized validation :",
        len(
            val_dataset
        )
    )


# ======================================================================
# 9. DATA COLLATOR
#
# Dynamic padding:
# pads only to longest sample in each batch.
# ======================================================================

data_collator = (
    DataCollatorWithPadding(

        tokenizer=(
            tokenizer
        ),

        padding=True,

        return_tensors="pt",
    )
)


# ======================================================================
# 10. TOKENIZATION SANITY CHECK
# ======================================================================

if IS_MAIN_PROCESS:

    sample = (
        clinc["train"][
            0
        ]
    )


    tokenized = (
        train_dataset[
            0
        ]
    )


    decoded = (
        tokenizer.decode(

            tokenized[
                "input_ids"
            ],

            skip_special_tokens=False,
        )
    )


    gold_id = int(
        sample[
            "intent"
        ]
    )


    gold_label = (
        intent_feature.int2str(
            gold_id
        )
    )


    print(
        "\n"
        + "=" * 100
    )

    print(
        "TOKENIZATION SANITY CHECK"
    )

    print(
        "=" * 100
    )


    print(
        "Raw utterance:"
    )


    print(
        repr(
            sample[
                "text"
            ]
        )
    )


    print(
        "\nDecoded:"
    )


    print(
        repr(
            decoded
        )
    )


    print(
        "\nGold ID:"
    )


    print(
        gold_id
    )


    print(
        "Gold label:"
    )


    print(
        gold_label
    )


    if (
        int(
            tokenized[
                "labels"
            ]
        )
        != gold_id
    ):

        raise RuntimeError(
            "Label mapping sanity check failed."
        )


    print(
        "\nModernBERT tokenization check: OK"
    )


# ======================================================================
# 11. LOAD MODERNBERT FOR SEQUENCE CLASSIFICATION
#
# The classification head is NEW / randomly initialized.
# A warning about classifier weights being newly initialized is NORMAL.
#
# No device_map:
# Trainer/Accelerate handles DDP placement.
#
# SDPA avoids requiring flash-attn on T4.
# ======================================================================

if IS_MAIN_PROCESS:

    print(
        "\n"
        + "=" * 100
    )

    print(
        "LOADING MODERNBERT-BASE FOR 151-CLASS CLASSIFICATION"
    )

    print(
        "=" * 100
    )


model = (
    AutoModelForSequenceClassification
    .from_pretrained(

        MODEL_ID,

        num_labels=(
            NUM_LABELS
        ),

        id2label=(
            id2label
        ),

        label2id=(
            label2id
        ),

        problem_type=(
            "single_label_classification"
        ),

        attn_implementation=(
            "sdpa"
        ),
    )
)


# ======================================================================
# 12. MODEL SIZE
# ======================================================================

total_parameters = sum(

    p.numel()

    for p
    in model.parameters()
)


trainable_parameters = sum(

    p.numel()

    for p
    in model.parameters()

    if p.requires_grad
)


if IS_MAIN_PROCESS:

    print()


    print(
        "Total parameters     :",
        f"{total_parameters:,}"
    )


    print(
        "Trainable parameters :",
        f"{trainable_parameters:,}"
    )


    print(
        "Trainable ratio      :",
        f"{100 * trainable_parameters / total_parameters:.2f}%"
    )


    if (
        trainable_parameters
        != total_parameters
    ):

        raise RuntimeError(
            "Expected FULL fine-tuning, "
            "but some parameters are frozen."
        )


# ======================================================================
# 13. VALIDATION METRICS
#
# This is NOT used to choose OOS threshold.
#
# Here ModernBERT predicts one of the 151 classes directly.
#
# Continuous OOS score:
#
#     P(OOS | x)
#
# will be evaluated later in the official 5,500 test cell.
# ======================================================================

def compute_metrics(
    eval_pred
):

    logits = (
        eval_pred.predictions
    )


    if isinstance(
        logits,
        tuple
    ):

        logits = (
            logits[
                0
            ]
        )


    labels = (
        eval_pred.label_ids
    )


    predictions = np.argmax(

        logits,

        axis=-1,
    )


    # --------------------------------------------------------------
    # Overall
    # --------------------------------------------------------------

    accuracy = (
        accuracy_score(

            labels,

            predictions,
        )
    )


    macro_f1 = (
        f1_score(

            labels,

            predictions,

            labels=list(
                range(
                    NUM_LABELS
                )
            ),

            average="macro",

            zero_division=0,
        )
    )


    weighted_f1 = (
        f1_score(

            labels,

            predictions,

            labels=list(
                range(
                    NUM_LABELS
                )
            ),

            average="weighted",

            zero_division=0,
        )
    )


    # --------------------------------------------------------------
    # Known intent
    # --------------------------------------------------------------

    known_mask = (
        labels
        != OOS_ID
    )


    known_accuracy = (
        accuracy_score(

            labels[
                known_mask
            ],

            predictions[
                known_mask
            ],
        )
    )


    known_macro_f1 = (
        f1_score(

            labels[
                known_mask
            ],

            predictions[
                known_mask
            ],

            labels=(
                KNOWN_IDS
            ),

            average="macro",

            zero_division=0,
        )
    )


    # --------------------------------------------------------------
    # OOS binary
    # --------------------------------------------------------------

    true_oos = (
        labels
        == OOS_ID
    ).astype(
        int
    )


    pred_oos = (
        predictions
        == OOS_ID
    ).astype(
        int
    )


    (
        oos_precision,
        oos_recall,
        oos_f1,
        _,
    ) = (
        precision_recall_fscore_support(

            true_oos,

            pred_oos,

            average="binary",

            zero_division=0,
        )
    )


    ind_false_rejection = float(
        np.mean(

            predictions[
                known_mask
            ]

            == OOS_ID
        )
    )


    oos_mask = (
        labels
        == OOS_ID
    )


    oos_false_acceptance = float(
        np.mean(

            predictions[
                oos_mask
            ]

            != OOS_ID
        )
    )


    return {

        "accuracy":
            float(
                accuracy
            ),

        "macro_f1_151":
            float(
                macro_f1
            ),

        "weighted_f1_151":
            float(
                weighted_f1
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
            ind_false_rejection,

        "oos_false_acceptance_rate":
            oos_false_acceptance,
    }


# ======================================================================
# 14. TRAINING ARGUMENTS
# ======================================================================

training_args = TrainingArguments(

    # --------------------------------------------------------------
    # Output
    # --------------------------------------------------------------

    output_dir=(
        OUTPUT_DIR
    ),


    # --------------------------------------------------------------
    # Epochs
    # --------------------------------------------------------------

    num_train_epochs=(
        NUM_EPOCHS
    ),


    # --------------------------------------------------------------
    # Batch
    #
    # 16 x 2 T4 x 1 accumulation = 32
    # --------------------------------------------------------------

    per_device_train_batch_size=(
        PER_DEVICE_BATCH
    ),

    per_device_eval_batch_size=(
        PER_DEVICE_EVAL_BATCH
    ),

    gradient_accumulation_steps=(
        GRAD_ACCUM
    ),


    # --------------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------------

    optim=(
        "adamw_torch"
    ),

    learning_rate=(
        LEARNING_RATE
    ),

    weight_decay=(
        WEIGHT_DECAY
    ),

    max_grad_norm=(
        MAX_GRAD_NORM
    ),


    # --------------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------------

    lr_scheduler_type=(
        "linear"
    ),

    warmup_ratio=(
        WARMUP_RATIO
    ),


    # --------------------------------------------------------------
    # Precision
    #
    # T4 -> FP16
    # --------------------------------------------------------------

    fp16=(
        not USE_BF16
    ),

    bf16=(
        USE_BF16
    ),


    # --------------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------------

    eval_strategy=(
        "steps"
    ),

    eval_steps=(
        100
    ),


    # --------------------------------------------------------------
    # Save
    # --------------------------------------------------------------

    save_strategy=(
        "steps"
    ),

    save_steps=(
        100
    ),

    save_total_limit=(
        3
    ),

    save_safetensors=True,


    # --------------------------------------------------------------
    # Best checkpoint
    #
    # Same principle as QLoRA runs:
    # checkpoint selected by validation loss.
    # --------------------------------------------------------------

    load_best_model_at_end=True,

    metric_for_best_model=(
        "eval_loss"
    ),

    greater_is_better=False,


    # --------------------------------------------------------------
    # Logging
    # --------------------------------------------------------------

    logging_strategy=(
        "steps"
    ),

    logging_steps=(
        20
    ),

    report_to=(
        "none"
    ),


    # --------------------------------------------------------------
    # Dataloader
    # --------------------------------------------------------------

    dataloader_num_workers=(
        2
    ),

    dataloader_pin_memory=True,


    # --------------------------------------------------------------
    # DDP
    # --------------------------------------------------------------

    ddp_find_unused_parameters=False,


    # --------------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------------

    seed=(
        SEED
    ),

    data_seed=(
        SEED
    ),
)


# ======================================================================
# 15. TRAINER
# ======================================================================

trainer = Trainer(

    model=(
        model
    ),

    args=(
        training_args
    ),

    train_dataset=(
        train_dataset
    ),

    eval_dataset=(
        val_dataset
    ),

    data_collator=(
        data_collator
    ),

    compute_metrics=(
        compute_metrics
    ),

    callbacks=[],  # Run all 10 epochs; select best validation loss.

)


# ======================================================================
# 16. RESET PEAK VRAM
# ======================================================================

torch.cuda.empty_cache()


torch.cuda.reset_peak_memory_stats(
    LOCAL_RANK
)


torch.cuda.synchronize(
    LOCAL_RANK
)


trainer.accelerator.wait_for_everyone()


# ======================================================================
# 17. TRAIN
# ======================================================================

if IS_MAIN_PROCESS:

    print(
        "\n"
        + "=" * 100
    )

    print(
        "START MODERNBERT FULL FINE-TUNING"
    )

    print(
        "=" * 100
    )


    print(
        f"Effective batch = "
        f"{PER_DEVICE_BATCH} "
        f"x {WORLD_SIZE} GPUs "
        f"x {GRAD_ACCUM} accumulation "
        f"= {EFFECTIVE_BATCH}"
    )


    print(
        f"Learning rate   = "
        f"{LEARNING_RATE}"
    )


    print(
        f"Max length      = "
        f"{MAX_LENGTH}"
    )


train_start = (
    time.time()
)


train_result = (
    trainer.train()
)


torch.cuda.synchronize(
    LOCAL_RANK
)


trainer.accelerator.wait_for_everyone()


train_seconds = (
    time.time()
    - train_start
)


# ======================================================================
# 18. PEAK TRAINING VRAM
# ======================================================================

local_peak_allocated = (

    torch.cuda.max_memory_allocated(
        LOCAL_RANK
    )

    / 1024**3
)


local_peak_reserved = (

    torch.cuda.max_memory_reserved(
        LOCAL_RANK
    )

    / 1024**3
)


peak_tensor = torch.tensor(

    [
        local_peak_allocated,
        local_peak_reserved,
    ],

    device=DEVICE,

    dtype=torch.float32,
)


torch.distributed.all_reduce(peak_tensor, op=torch.distributed.ReduceOp.MAX)


peak_train_allocated_gb = float(
    peak_tensor[
        0
    ].item()
)


peak_train_reserved_gb = float(
    peak_tensor[
        1
    ].item()
)


# ======================================================================
# 19. FINAL VALIDATION
#
# Best checkpoint has been automatically restored.
# ======================================================================

final_eval = (
    trainer.evaluate()
)


trainer.accelerator.wait_for_everyone()


# ======================================================================
# 20. SAVE BEST MODEL
# ======================================================================

trainer.save_model(
    BEST_DIR
)


trainer.accelerator.wait_for_everyone()


if IS_MAIN_PROCESS:

    tokenizer.save_pretrained(
        BEST_DIR
    )


# ======================================================================
# 21. MAIN PROCESS OUTPUTS
# ======================================================================

if IS_MAIN_PROCESS:

    # ==================================================================
    # TRAINING LOG
    # ==================================================================

    log_df = pd.DataFrame(
        trainer.state.log_history
    )


    training_log_path = os.path.join(

        OUTPUT_DIR,

        "training_log.csv",
    )


    log_df.to_csv(

        training_log_path,

        index=False,
    )


    # ==================================================================
    # EXPERIMENT METADATA
    # ==================================================================

    metadata = {
        "early_stopping": False,
        "actual_epochs": trainer.state.epoch,
        "global_step": trainer.state.global_step,
        "comparison_note": "Fresh pretrained run; linear schedule and 10% warmup over 10 epochs; not a continuation of 3-epoch run.",

        # --------------------------------------------------------------
        # Model
        # --------------------------------------------------------------

        "model_id":
            MODEL_ID,

        "backbone":
            "ModernBERT-base",

        "architecture":
            "encoder-only Transformer",

        "training_strategy":
            "full_finetuning",

        "num_parameters":
            int(
                total_parameters
            ),

        "trainable_parameters":
            int(
                trainable_parameters
            ),


        # --------------------------------------------------------------
        # Dataset
        # --------------------------------------------------------------

        "dataset":
            "clinc/clinc_oos",

        "dataset_config":
            "plus",

        "num_labels":
            NUM_LABELS,

        "oos_label":
            "oos",

        "oos_id":
            OOS_ID,

        "train_total":
            len(
                clinc["train"]
            ),

        "train_ind":
            (
                len(
                    clinc["train"]
                )
                - train_oos_count
            ),

        "train_oos":
            train_oos_count,

        "additional_oos_oversampling":
            False,


        # --------------------------------------------------------------
        # Objective
        # --------------------------------------------------------------

        "loss":
            "CrossEntropyLoss",

        "classification":
            "single_label_151_class",


        # --------------------------------------------------------------
        # Optimization
        # --------------------------------------------------------------

        "max_length":
            MAX_LENGTH,

        "per_device_train_batch_size":
            PER_DEVICE_BATCH,

        "per_device_eval_batch_size":
            PER_DEVICE_EVAL_BATCH,

        "num_gpus":
            WORLD_SIZE,

        "gradient_accumulation_steps":
            GRAD_ACCUM,

        "effective_global_batch_size":
            EFFECTIVE_BATCH,

        "epochs":
            NUM_EPOCHS,

        "learning_rate":
            LEARNING_RATE,

        "optimizer":
            "AdamW",

        "weight_decay":
            WEIGHT_DECAY,

        "warmup_ratio":
            WARMUP_RATIO,

        "lr_scheduler":
            "linear",

        "max_grad_norm":
            MAX_GRAD_NORM,

        "precision":
            (
                "bfloat16"
                if USE_BF16
                else "float16"
            ),

        "attention_backend":
            "sdpa",

        "seed":
            SEED,


        # --------------------------------------------------------------
        # Best checkpoint
        # --------------------------------------------------------------

        "best_model_selection":
            "eval_loss",

        "best_checkpoint":
            trainer.state.best_model_checkpoint,

        "best_eval_loss":
            trainer.state.best_metric,

        "final_eval_loss":
            final_eval.get(
                "eval_loss"
            ),


        # --------------------------------------------------------------
        # Final validation metrics
        # --------------------------------------------------------------

        "final_validation_metrics": {

            key:
                float(
                    value
                )

            if isinstance(
                value,
                (
                    float,
                    int,
                    np.floating,
                    np.integer,
                )
            )

            else value

            for key, value
            in final_eval.items()
        },


        # --------------------------------------------------------------
        # Efficiency
        # --------------------------------------------------------------

        "gpu_0":
            torch.cuda.get_device_name(
                0
            ),

        "gpu_1":
            torch.cuda.get_device_name(
                1
            ),

        "train_seconds":
            train_seconds,

        "train_minutes":
            train_seconds / 60,

        "peak_train_vram_allocated_gb_max_gpu":
            peak_train_allocated_gb,

        "peak_train_vram_reserved_gb_max_gpu":
            peak_train_reserved_gb,


        # --------------------------------------------------------------
        # Environment
        # --------------------------------------------------------------

        "torch_version":
            torch.__version__,

        "cuda_version":
            torch.version.cuda,

        "python_version":
            platform.python_version(),

        "transformers_version":
            __import__(
                "transformers"
            ).__version__,

        "accelerate_version":
            __import__(
                "accelerate"
            ).__version__,
    }


    metadata_path = os.path.join(

        OUTPUT_DIR,

        "experiment_config.json",
    )


    with open(

        metadata_path,

        "w",

        encoding="utf-8",

    ) as f:

        json.dump(

            metadata,

            f,

            indent=2,

            ensure_ascii=False,
        )


    # Copy metadata inside final model.

    with open(

        os.path.join(
            BEST_DIR,
            "experiment_config.json"
        ),

        "w",

        encoding="utf-8",

    ) as f:

        json.dump(

            metadata,

            f,

            indent=2,

            ensure_ascii=False,
        )


    # ==================================================================
    # ZIP BEST MODEL
    # ==================================================================

    ZIP_BASE = os.path.join(

        OUTPUT_DIR,

        "modernbert_base_clinc150_best_model",
    )


    zip_path = shutil.make_archive(

        ZIP_BASE,

        "zip",

        root_dir=BEST_DIR,
    )


    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    print(
        "\n"
        + "=" * 100
    )

    print(
        "MODERNBERT FULL FINE-TUNING COMPLETE"
    )

    print(
        "=" * 100
    )


    print(
        "Backbone               :",
        MODEL_ID
    )


    print(
        "Training strategy      :",
        "FULL FINE-TUNING"
    )


    print(
        "Parameters             :",
        f"{total_parameters:,}"
    )


    print(
        "Trainable parameters   :",
        f"{trainable_parameters:,}"
    )


    print(
        "Classes                :",
        NUM_LABELS
    )


    print(
        "Distributed            :",
        "2 x T4 DDP"
    )


    print(
        "Effective batch        :",
        EFFECTIVE_BATCH
    )


    print(
        f"Training time          : "
        f"{train_seconds / 60:.2f} minutes"
    )


    print(
        f"Peak allocated VRAM    : "
        f"{peak_train_allocated_gb:.2f} GB"
    )


    print(
        f"Peak reserved VRAM     : "
        f"{peak_train_reserved_gb:.2f} GB"
    )


    print()


    print(
        "Best checkpoint       :",
        trainer.state.best_model_checkpoint
    )


    print(
        "Best eval loss        :",
        trainer.state.best_metric
    )


    print(
        "Final eval loss       :",
        final_eval.get(
            "eval_loss"
        )
    )


    print()


    print(
        "Validation Accuracy   :",
        final_eval.get(
            "eval_accuracy"
        )
    )


    print(
        "Validation Macro-F1   :",
        final_eval.get(
            "eval_macro_f1_151"
        )
    )


    print(
        "Known Accuracy        :",
        final_eval.get(
            "eval_known_accuracy"
        )
    )


    print(
        "Known Macro-F1        :",
        final_eval.get(
            "eval_known_macro_f1_150"
        )
    )


    print(
        "Validation OOS P      :",
        final_eval.get(
            "eval_oos_precision"
        )
    )


    print(
        "Validation OOS R      :",
        final_eval.get(
            "eval_oos_recall"
        )
    )


    print(
        "Validation OOS F1     :",
        final_eval.get(
            "eval_oos_f1"
        )
    )


    print()


    print(
        "BEST MODEL            :",
        BEST_DIR
    )


    print(
        "ZIP                   :",
        zip_path
    )


    print(
        "TRAINING LOG          :",
        training_log_path
    )


    print(
        "EXPERIMENT CONFIG     :",
        metadata_path
    )


    print(
        "\n"
        + "=" * 100
    )

    print(
        "VALIDATION HISTORY"
    )

    print(
        "=" * 100
    )


    for log in (
        trainer.state.log_history
    ):

        if "eval_loss" in log:

            print(

                f"Step "
                f"{int(log.get('step', 0)):>5}"
                f" | "

                f"loss={log['eval_loss']:.6f}"
                f" | "

                f"acc={log.get('eval_accuracy', float('nan')):.4f}"
                f" | "

                f"macroF1={log.get('eval_macro_f1_151', float('nan')):.4f}"
                f" | "

                f"OOS_F1={log.get('eval_oos_f1', float('nan')):.4f}"
            )


    print(
        "\nIMPORTANT:"
    )


    print(
        "Kaggle /kaggle/working is temporary. "
        "Save Version or download the final ZIP."
    )


trainer.accelerator.wait_for_everyone()
if torch.distributed.is_initialized():
    torch.distributed.destroy_process_group()

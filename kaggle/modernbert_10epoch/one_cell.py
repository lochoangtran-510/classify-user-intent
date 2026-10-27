# ======================================================================
# ONE CELL - KAGGLE 2 x NVIDIA TESLA T4
#
# answerdotai/ModernBERT-base
# CLINC150 OOS+ / "plus"
#
# FULL FINE-TUNING
# 151-CLASS INTENT CLASSIFICATION
#
# ENCODER BASELINE FOR:
#   Qwen3-4B-Instruct-2507 + QLoRA
#
# Dataset:
#   Train      = 15,000 IND + 250 OOS = 15,250
#   Validation = official CLINC150 validation
#   Test       = official 5,500 (test separately)
#
# No OOS oversampling.
#
# Kaggle 2 x T4:
#   batch/GPU        = 16
#   GPUs             = 2
#   grad accumulation= 1
#   Effective batch  = 16 x 2 x 1 = 32
#
# ModernBERT:
#   Full fine-tuning
#   Cross-Entropy
#   151 output classes
#
# ======================================================================


# ======================================================================
# 0. INSTALL
# ======================================================================

import os
import sys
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


os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ======================================================================
# 1. TRAINING SCRIPT PATH
# ======================================================================

SCRIPT_PATH = (
    "/kaggle/working/"
    "train_modernbert_base_clinc150_10epoch.py"
)


# ======================================================================
# 2. WRITE TRAINING SCRIPT
# ======================================================================

TRAIN_SCRIPT = '\n\n# ======================================================================\n# MODERNBERT-BASE\n# CLINC150 PLUS\n# FULL FINE-TUNING\n# KAGGLE 2 x T4 DDP\n# ======================================================================\n\nimport os\nimport time\nimport json\nimport random\nimport platform\nimport shutil\n\nimport numpy as np\nimport pandas as pd\n\nimport torch\n\nfrom datasets import load_dataset\n\nfrom sklearn.metrics import (\n    accuracy_score,\n    f1_score,\n    precision_recall_fscore_support,\n)\n\nfrom transformers import (\n    AutoTokenizer,\n    AutoModelForSequenceClassification,\n    DataCollatorWithPadding,\n    TrainingArguments,\n    Trainer,\n    EarlyStoppingCallback,\n    set_seed,\n)\n\n\n# ======================================================================\n# 1. DISTRIBUTED ENVIRONMENT\n# ======================================================================\n\nLOCAL_RANK = int(\n    os.environ.get(\n        "LOCAL_RANK",\n        "0"\n    )\n)\n\n\nRANK = int(\n    os.environ.get(\n        "RANK",\n        "0"\n    )\n)\n\n\nWORLD_SIZE = int(\n    os.environ.get(\n        "WORLD_SIZE",\n        "1"\n    )\n)\n\n\nIS_MAIN_PROCESS = (\n    RANK == 0\n)\n\n\nif WORLD_SIZE != 2:\n\n    raise RuntimeError(\n        f"This experiment requires exactly 2 GPUs, "\n        f"but WORLD_SIZE={WORLD_SIZE}."\n    )\n\n\nif not torch.cuda.is_available():\n\n    raise RuntimeError(\n        "CUDA is not available."\n    )\n\n\nif torch.cuda.device_count() < 2:\n\n    raise RuntimeError(\n        f"Only {torch.cuda.device_count()} CUDA GPU(s) detected."\n    )\n\n\ntorch.cuda.set_device(\n    LOCAL_RANK\n)\n\n\nDEVICE = torch.device(\n    f"cuda:{LOCAL_RANK}"\n)\n\n\n# ======================================================================\n# 2. CONFIG\n# ======================================================================\n\nMODEL_ID = (\n    "answerdotai/ModernBERT-base"\n)\n\n\nOUTPUT_DIR = (\n    "/kaggle/working/"\n    "modernbert_base_clinc150_10epoch"\n)\n\n\nBEST_DIR = os.path.join(\n    OUTPUT_DIR,\n    "best_model"\n)\n\n\nos.makedirs(\n    OUTPUT_DIR,\n    exist_ok=True,\n)\n\n\n# ----------------------------------------------------------------------\n# Reproducibility\n# ----------------------------------------------------------------------\n\nSEED = 42\n\n\n# ----------------------------------------------------------------------\n# Dataset\n# ----------------------------------------------------------------------\n\nNUM_LABELS = 151\n\n\n# ----------------------------------------------------------------------\n# CLINC utterances are short.\n#\n# 128 is sufficient for the encoder baseline.\n# ----------------------------------------------------------------------\n\nMAX_LENGTH = 128\n\n\n# ----------------------------------------------------------------------\n# Training\n#\n# 16 x 2 GPUs x 1 accumulation = 32\n# ----------------------------------------------------------------------\n\nPER_DEVICE_BATCH = 16\n\nPER_DEVICE_EVAL_BATCH = 32\n\n\nGRAD_ACCUM = 1\n\n\nNUM_EPOCHS = 10\n\n\n# ----------------------------------------------------------------------\n# Standard encoder full-fine-tuning LR.\n#\n# DO NOT reuse QLoRA LR = 1e-4.\n# ----------------------------------------------------------------------\n\nLEARNING_RATE = 2e-5\n\n\nWEIGHT_DECAY = 0.01\n\nWARMUP_RATIO = 0.10\n\nMAX_GRAD_NORM = 1.0\n\n\n# ----------------------------------------------------------------------\n# Keep FP16 on T4.\n# ----------------------------------------------------------------------\n\nUSE_BF16 = False\n\n\nEFFECTIVE_BATCH = (\n    PER_DEVICE_BATCH\n    * WORLD_SIZE\n    * GRAD_ACCUM\n)\n\n\nif EFFECTIVE_BATCH != 32:\n\n    raise RuntimeError(\n        f"Expected effective batch=32, "\n        f"got {EFFECTIVE_BATCH}."\n    )\n\n\n# ======================================================================\n# 3. ENVIRONMENT\n# ======================================================================\n\nif IS_MAIN_PROCESS:\n\n    print("=" * 100)\n    print("ENVIRONMENT")\n    print("=" * 100)\n\n\n    print(\n        "World size           :",\n        WORLD_SIZE\n    )\n\n\n    print(\n        "CUDA devices         :",\n        torch.cuda.device_count()\n    )\n\n\n    for i in range(\n        torch.cuda.device_count()\n    ):\n\n        props = (\n            torch.cuda.get_device_properties(\n                i\n            )\n        )\n\n\n        print(\n            f"GPU {i}               : "\n            f"{torch.cuda.get_device_name(i)} | "\n            f"{props.total_memory / 1024**3:.2f} GB"\n        )\n\n\n    print()\n\n\n    print(\n        "Model                :",\n        MODEL_ID\n    )\n\n\n    print(\n        "Output               :",\n        OUTPUT_DIR\n    )\n\n\n    print(\n        "Training             :",\n        "FULL FINE-TUNING"\n    )\n\n\n    print(\n        "Classification       :",\n        "151 classes"\n    )\n\n\n    print(\n        "Loss                 :",\n        "Cross-Entropy"\n    )\n\n\n    print(\n        "Attention backend    :",\n        "SDPA"\n    )\n\n\n    print(\n        "Max length           :",\n        MAX_LENGTH\n    )\n\n\n    print(\n        "Batch / GPU          :",\n        PER_DEVICE_BATCH\n    )\n\n\n    print(\n        "Grad accumulation    :",\n        GRAD_ACCUM\n    )\n\n\n    print(\n        "Effective batch      :",\n        EFFECTIVE_BATCH\n    )\n\n\n    print(\n        "Learning rate        :",\n        LEARNING_RATE\n    )\n\n\n    print(\n        "Epochs               :",\n        NUM_EPOCHS\n    )\n\n\n    print(\n        "Precision            :",\n        "BF16"\n        if USE_BF16\n        else "FP16"\n    )\n\n\n# ======================================================================\n# 4. SEED\n# ======================================================================\n\nrandom.seed(\n    SEED\n)\n\nnp.random.seed(\n    SEED\n)\n\ntorch.manual_seed(\n    SEED\n)\n\ntorch.cuda.manual_seed_all(\n    SEED\n)\n\nset_seed(\n    SEED\n)\n\n\n# ======================================================================\n# 5. LOAD CLINC150\n# ======================================================================\n\nif IS_MAIN_PROCESS:\n\n    print(\n        "\\n"\n        + "=" * 100\n    )\n\n    print(\n        "LOADING CLINC150"\n    )\n\n    print(\n        "=" * 100\n    )\n\n\nclinc = load_dataset(\n    "clinc/clinc_oos",\n    "plus",\n)\n\n\nintent_feature = (\n    clinc["train"]\n    .features["intent"]\n)\n\n\nintent_names = (\n    intent_feature.names\n)\n\n\nif (\n    len(\n        intent_names\n    )\n    != NUM_LABELS\n):\n\n    raise RuntimeError(\n        f"Expected 151 labels, "\n        f"got {len(intent_names)}."\n    )\n\n\nif "oos" not in intent_names:\n\n    raise RuntimeError(\n        "The \'oos\' label was not found."\n    )\n\n\nOOS_ID = (\n    intent_names.index(\n        "oos"\n    )\n)\n\n\nKNOWN_IDS = [\n\n    i\n\n    for i\n    in range(\n        NUM_LABELS\n    )\n\n    if i != OOS_ID\n]\n\n\n# ----------------------------------------------------------------------\n# Verify native CLINC distribution.\n# ----------------------------------------------------------------------\n\ntrain_oos_count = sum(\n\n    int(x) == OOS_ID\n\n    for x\n    in clinc["train"]["intent"]\n)\n\n\nval_oos_count = sum(\n\n    int(x) == OOS_ID\n\n    for x\n    in clinc["validation"]["intent"]\n)\n\n\ntest_oos_count = sum(\n\n    int(x) == OOS_ID\n\n    for x\n    in clinc["test"]["intent"]\n)\n\n\nif IS_MAIN_PROCESS:\n\n    print(\n        "Labels               :",\n        len(\n            intent_names\n        )\n    )\n\n\n    print(\n        "OOS label ID         :",\n        OOS_ID\n    )\n\n\n    print()\n\n\n    print(\n        "Train total          :",\n        len(\n            clinc["train"]\n        )\n    )\n\n\n    print(\n        "Train IND            :",\n        len(\n            clinc["train"]\n        )\n        - train_oos_count\n    )\n\n\n    print(\n        "Train OOS            :",\n        train_oos_count\n    )\n\n\n    print(\n        "Train OOS ratio      :",\n        f"{train_oos_count / len(clinc[\'train\']):.4%}"\n    )\n\n\n    print()\n\n\n    print(\n        "Validation total     :",\n        len(\n            clinc["validation"]\n        )\n    )\n\n\n    print(\n        "Validation OOS       :",\n        val_oos_count\n    )\n\n\n    print()\n\n\n    print(\n        "Test total           :",\n        len(\n            clinc["test"]\n        )\n    )\n\n\n    print(\n        "Test IND             :",\n        len(\n            clinc["test"]\n        )\n        - test_oos_count\n    )\n\n\n    print(\n        "Test OOS             :",\n        test_oos_count\n    )\n\n\n# ======================================================================\n# 6. LABEL MAP\n# ======================================================================\n\nid2label = {\n\n    i:\n        label\n\n    for i, label\n    in enumerate(\n        intent_names\n    )\n}\n\n\nlabel2id = {\n\n    label:\n        i\n\n    for i, label\n    in enumerate(\n        intent_names\n    )\n}\n\n\n# ======================================================================\n# 7. TOKENIZER\n# ======================================================================\n\nif IS_MAIN_PROCESS:\n\n    print(\n        "\\n"\n        + "=" * 100\n    )\n\n    print(\n        "LOADING MODERNBERT TOKENIZER"\n    )\n\n    print(\n        "=" * 100\n    )\n\n\ntokenizer = (\n    AutoTokenizer\n    .from_pretrained(\n        MODEL_ID\n    )\n)\n\n\nif IS_MAIN_PROCESS:\n\n    print(\n        "Tokenizer            :",\n        MODEL_ID\n    )\n\n\n    print(\n        "Model max length     :",\n        tokenizer.model_max_length\n    )\n\n\n    print(\n        "Experiment max len   :",\n        MAX_LENGTH\n    )\n\n\n# ======================================================================\n# 8. TOKENIZE DATASET\n#\n# IMPORTANT:\n#\n# Unlike Qwen generative classification:\n#\n# We DO NOT add:\n#\n# "Classify the intent..."\n#\n# ModernBERT receives the raw utterance directly.\n#\n# This is the standard encoder classification setup:\n#\n#     utterance\n#        ↓\n#    ModernBERT\n#        ↓\n#    151 logits\n#\n# ======================================================================\n\ndef tokenize_example(\n    batch\n):\n\n    encoded = tokenizer(\n\n        batch[\n            "text"\n        ],\n\n        truncation=True,\n\n        max_length=(\n            MAX_LENGTH\n        ),\n    )\n\n\n    encoded[\n        "labels"\n    ] = (\n\n        batch[\n            "intent"\n        ]\n    )\n\n\n    return (\n        encoded\n    )\n\n\ntrain_dataset = (\n    clinc["train"]\n    .map(\n\n        tokenize_example,\n\n        batched=True,\n\n        remove_columns=(\n            clinc["train"]\n            .column_names\n        ),\n\n        desc=(\n            "Tokenizing train"\n        ),\n    )\n)\n\n\nval_dataset = (\n    clinc["validation"]\n    .map(\n\n        tokenize_example,\n\n        batched=True,\n\n        remove_columns=(\n            clinc["validation"]\n            .column_names\n        ),\n\n        desc=(\n            "Tokenizing validation"\n        ),\n    )\n)\n\n\nif IS_MAIN_PROCESS:\n\n    print()\n\n\n    print(\n        "Tokenized train      :",\n        len(\n            train_dataset\n        )\n    )\n\n\n    print(\n        "Tokenized validation :",\n        len(\n            val_dataset\n        )\n    )\n\n\n# ======================================================================\n# 9. DATA COLLATOR\n#\n# Dynamic padding:\n# pads only to longest sample in each batch.\n# ======================================================================\n\ndata_collator = (\n    DataCollatorWithPadding(\n\n        tokenizer=(\n            tokenizer\n        ),\n\n        padding=True,\n\n        return_tensors="pt",\n    )\n)\n\n\n# ======================================================================\n# 10. TOKENIZATION SANITY CHECK\n# ======================================================================\n\nif IS_MAIN_PROCESS:\n\n    sample = (\n        clinc["train"][\n            0\n        ]\n    )\n\n\n    tokenized = (\n        train_dataset[\n            0\n        ]\n    )\n\n\n    decoded = (\n        tokenizer.decode(\n\n            tokenized[\n                "input_ids"\n            ],\n\n            skip_special_tokens=False,\n        )\n    )\n\n\n    gold_id = int(\n        sample[\n            "intent"\n        ]\n    )\n\n\n    gold_label = (\n        intent_feature.int2str(\n            gold_id\n        )\n    )\n\n\n    print(\n        "\\n"\n        + "=" * 100\n    )\n\n    print(\n        "TOKENIZATION SANITY CHECK"\n    )\n\n    print(\n        "=" * 100\n    )\n\n\n    print(\n        "Raw utterance:"\n    )\n\n\n    print(\n        repr(\n            sample[\n                "text"\n            ]\n        )\n    )\n\n\n    print(\n        "\\nDecoded:"\n    )\n\n\n    print(\n        repr(\n            decoded\n        )\n    )\n\n\n    print(\n        "\\nGold ID:"\n    )\n\n\n    print(\n        gold_id\n    )\n\n\n    print(\n        "Gold label:"\n    )\n\n\n    print(\n        gold_label\n    )\n\n\n    if (\n        int(\n            tokenized[\n                "labels"\n            ]\n        )\n        != gold_id\n    ):\n\n        raise RuntimeError(\n            "Label mapping sanity check failed."\n        )\n\n\n    print(\n        "\\nModernBERT tokenization check: OK"\n    )\n\n\n# ======================================================================\n# 11. LOAD MODERNBERT FOR SEQUENCE CLASSIFICATION\n#\n# The classification head is NEW / randomly initialized.\n# A warning about classifier weights being newly initialized is NORMAL.\n#\n# No device_map:\n# Trainer/Accelerate handles DDP placement.\n#\n# SDPA avoids requiring flash-attn on T4.\n# ======================================================================\n\nif IS_MAIN_PROCESS:\n\n    print(\n        "\\n"\n        + "=" * 100\n    )\n\n    print(\n        "LOADING MODERNBERT-BASE FOR 151-CLASS CLASSIFICATION"\n    )\n\n    print(\n        "=" * 100\n    )\n\n\nmodel = (\n    AutoModelForSequenceClassification\n    .from_pretrained(\n\n        MODEL_ID,\n\n        num_labels=(\n            NUM_LABELS\n        ),\n\n        id2label=(\n            id2label\n        ),\n\n        label2id=(\n            label2id\n        ),\n\n        problem_type=(\n            "single_label_classification"\n        ),\n\n        attn_implementation=(\n            "sdpa"\n        ),\n    )\n)\n\n\n# ======================================================================\n# 12. MODEL SIZE\n# ======================================================================\n\ntotal_parameters = sum(\n\n    p.numel()\n\n    for p\n    in model.parameters()\n)\n\n\ntrainable_parameters = sum(\n\n    p.numel()\n\n    for p\n    in model.parameters()\n\n    if p.requires_grad\n)\n\n\nif IS_MAIN_PROCESS:\n\n    print()\n\n\n    print(\n        "Total parameters     :",\n        f"{total_parameters:,}"\n    )\n\n\n    print(\n        "Trainable parameters :",\n        f"{trainable_parameters:,}"\n    )\n\n\n    print(\n        "Trainable ratio      :",\n        f"{100 * trainable_parameters / total_parameters:.2f}%"\n    )\n\n\n    if (\n        trainable_parameters\n        != total_parameters\n    ):\n\n        raise RuntimeError(\n            "Expected FULL fine-tuning, "\n            "but some parameters are frozen."\n        )\n\n\n# ======================================================================\n# 13. VALIDATION METRICS\n#\n# This is NOT used to choose OOS threshold.\n#\n# Here ModernBERT predicts one of the 151 classes directly.\n#\n# Continuous OOS score:\n#\n#     P(OOS | x)\n#\n# will be evaluated later in the official 5,500 test cell.\n# ======================================================================\n\ndef compute_metrics(\n    eval_pred\n):\n\n    logits = (\n        eval_pred.predictions\n    )\n\n\n    if isinstance(\n        logits,\n        tuple\n    ):\n\n        logits = (\n            logits[\n                0\n            ]\n        )\n\n\n    labels = (\n        eval_pred.label_ids\n    )\n\n\n    predictions = np.argmax(\n\n        logits,\n\n        axis=-1,\n    )\n\n\n    # --------------------------------------------------------------\n    # Overall\n    # --------------------------------------------------------------\n\n    accuracy = (\n        accuracy_score(\n\n            labels,\n\n            predictions,\n        )\n    )\n\n\n    macro_f1 = (\n        f1_score(\n\n            labels,\n\n            predictions,\n\n            labels=list(\n                range(\n                    NUM_LABELS\n                )\n            ),\n\n            average="macro",\n\n            zero_division=0,\n        )\n    )\n\n\n    weighted_f1 = (\n        f1_score(\n\n            labels,\n\n            predictions,\n\n            labels=list(\n                range(\n                    NUM_LABELS\n                )\n            ),\n\n            average="weighted",\n\n            zero_division=0,\n        )\n    )\n\n\n    # --------------------------------------------------------------\n    # Known intent\n    # --------------------------------------------------------------\n\n    known_mask = (\n        labels\n        != OOS_ID\n    )\n\n\n    known_accuracy = (\n        accuracy_score(\n\n            labels[\n                known_mask\n            ],\n\n            predictions[\n                known_mask\n            ],\n        )\n    )\n\n\n    known_macro_f1 = (\n        f1_score(\n\n            labels[\n                known_mask\n            ],\n\n            predictions[\n                known_mask\n            ],\n\n            labels=(\n                KNOWN_IDS\n            ),\n\n            average="macro",\n\n            zero_division=0,\n        )\n    )\n\n\n    # --------------------------------------------------------------\n    # OOS binary\n    # --------------------------------------------------------------\n\n    true_oos = (\n        labels\n        == OOS_ID\n    ).astype(\n        int\n    )\n\n\n    pred_oos = (\n        predictions\n        == OOS_ID\n    ).astype(\n        int\n    )\n\n\n    (\n        oos_precision,\n        oos_recall,\n        oos_f1,\n        _,\n    ) = (\n        precision_recall_fscore_support(\n\n            true_oos,\n\n            pred_oos,\n\n            average="binary",\n\n            zero_division=0,\n        )\n    )\n\n\n    ind_false_rejection = float(\n        np.mean(\n\n            predictions[\n                known_mask\n            ]\n\n            == OOS_ID\n        )\n    )\n\n\n    oos_mask = (\n        labels\n        == OOS_ID\n    )\n\n\n    oos_false_acceptance = float(\n        np.mean(\n\n            predictions[\n                oos_mask\n            ]\n\n            != OOS_ID\n        )\n    )\n\n\n    return {\n\n        "accuracy":\n            float(\n                accuracy\n            ),\n\n        "macro_f1_151":\n            float(\n                macro_f1\n            ),\n\n        "weighted_f1_151":\n            float(\n                weighted_f1\n            ),\n\n        "known_accuracy":\n            float(\n                known_accuracy\n            ),\n\n        "known_macro_f1_150":\n            float(\n                known_macro_f1\n            ),\n\n        "oos_precision":\n            float(\n                oos_precision\n            ),\n\n        "oos_recall":\n            float(\n                oos_recall\n            ),\n\n        "oos_f1":\n            float(\n                oos_f1\n            ),\n\n        "ind_false_rejection_rate":\n            ind_false_rejection,\n\n        "oos_false_acceptance_rate":\n            oos_false_acceptance,\n    }\n\n\n# ======================================================================\n# 14. TRAINING ARGUMENTS\n# ======================================================================\n\ntraining_args = TrainingArguments(\n\n    # --------------------------------------------------------------\n    # Output\n    # --------------------------------------------------------------\n\n    output_dir=(\n        OUTPUT_DIR\n    ),\n\n\n    # --------------------------------------------------------------\n    # Epochs\n    # --------------------------------------------------------------\n\n    num_train_epochs=(\n        NUM_EPOCHS\n    ),\n\n\n    # --------------------------------------------------------------\n    # Batch\n    #\n    # 16 x 2 T4 x 1 accumulation = 32\n    # --------------------------------------------------------------\n\n    per_device_train_batch_size=(\n        PER_DEVICE_BATCH\n    ),\n\n    per_device_eval_batch_size=(\n        PER_DEVICE_EVAL_BATCH\n    ),\n\n    gradient_accumulation_steps=(\n        GRAD_ACCUM\n    ),\n\n\n    # --------------------------------------------------------------\n    # Optimizer\n    # --------------------------------------------------------------\n\n    optim=(\n        "adamw_torch"\n    ),\n\n    learning_rate=(\n        LEARNING_RATE\n    ),\n\n    weight_decay=(\n        WEIGHT_DECAY\n    ),\n\n    max_grad_norm=(\n        MAX_GRAD_NORM\n    ),\n\n\n    # --------------------------------------------------------------\n    # Scheduler\n    # --------------------------------------------------------------\n\n    lr_scheduler_type=(\n        "linear"\n    ),\n\n    warmup_ratio=(\n        WARMUP_RATIO\n    ),\n\n\n    # --------------------------------------------------------------\n    # Precision\n    #\n    # T4 -> FP16\n    # --------------------------------------------------------------\n\n    fp16=(\n        not USE_BF16\n    ),\n\n    bf16=(\n        USE_BF16\n    ),\n\n\n    # --------------------------------------------------------------\n    # Evaluation\n    # --------------------------------------------------------------\n\n    eval_strategy=(\n        "steps"\n    ),\n\n    eval_steps=(\n        100\n    ),\n\n\n    # --------------------------------------------------------------\n    # Save\n    # --------------------------------------------------------------\n\n    save_strategy=(\n        "steps"\n    ),\n\n    save_steps=(\n        100\n    ),\n\n    save_total_limit=(\n        3\n    ),\n\n    save_safetensors=True,\n\n\n    # --------------------------------------------------------------\n    # Best checkpoint\n    #\n    # Same principle as QLoRA runs:\n    # checkpoint selected by validation loss.\n    # --------------------------------------------------------------\n\n    load_best_model_at_end=True,\n\n    metric_for_best_model=(\n        "eval_loss"\n    ),\n\n    greater_is_better=False,\n\n\n    # --------------------------------------------------------------\n    # Logging\n    # --------------------------------------------------------------\n\n    logging_strategy=(\n        "steps"\n    ),\n\n    logging_steps=(\n        20\n    ),\n\n    report_to=(\n        "none"\n    ),\n\n\n    # --------------------------------------------------------------\n    # Dataloader\n    # --------------------------------------------------------------\n\n    dataloader_num_workers=(\n        2\n    ),\n\n    dataloader_pin_memory=True,\n\n\n    # --------------------------------------------------------------\n    # DDP\n    # --------------------------------------------------------------\n\n    ddp_find_unused_parameters=False,\n\n\n    # --------------------------------------------------------------\n    # Reproducibility\n    # --------------------------------------------------------------\n\n    seed=(\n        SEED\n    ),\n\n    data_seed=(\n        SEED\n    ),\n)\n\n\n# ======================================================================\n# 15. TRAINER\n# ======================================================================\n\ntrainer = Trainer(\n\n    model=(\n        model\n    ),\n\n    args=(\n        training_args\n    ),\n\n    train_dataset=(\n        train_dataset\n    ),\n\n    eval_dataset=(\n        val_dataset\n    ),\n\n    data_collator=(\n        data_collator\n    ),\n\n    compute_metrics=(\n        compute_metrics\n    ),\n\n    callbacks=[],  # Run all 10 epochs; select best validation loss.\n\n)\n\n\n# ======================================================================\n# 16. RESET PEAK VRAM\n# ======================================================================\n\ntorch.cuda.empty_cache()\n\n\ntorch.cuda.reset_peak_memory_stats(\n    LOCAL_RANK\n)\n\n\ntorch.cuda.synchronize(\n    LOCAL_RANK\n)\n\n\ntrainer.accelerator.wait_for_everyone()\n\n\n# ======================================================================\n# 17. TRAIN\n# ======================================================================\n\nif IS_MAIN_PROCESS:\n\n    print(\n        "\\n"\n        + "=" * 100\n    )\n\n    print(\n        "START MODERNBERT FULL FINE-TUNING"\n    )\n\n    print(\n        "=" * 100\n    )\n\n\n    print(\n        f"Effective batch = "\n        f"{PER_DEVICE_BATCH} "\n        f"x {WORLD_SIZE} GPUs "\n        f"x {GRAD_ACCUM} accumulation "\n        f"= {EFFECTIVE_BATCH}"\n    )\n\n\n    print(\n        f"Learning rate   = "\n        f"{LEARNING_RATE}"\n    )\n\n\n    print(\n        f"Max length      = "\n        f"{MAX_LENGTH}"\n    )\n\n\ntrain_start = (\n    time.time()\n)\n\n\ntrain_result = (\n    trainer.train()\n)\n\n\ntorch.cuda.synchronize(\n    LOCAL_RANK\n)\n\n\ntrainer.accelerator.wait_for_everyone()\n\n\ntrain_seconds = (\n    time.time()\n    - train_start\n)\n\n\n# ======================================================================\n# 18. PEAK TRAINING VRAM\n# ======================================================================\n\nlocal_peak_allocated = (\n\n    torch.cuda.max_memory_allocated(\n        LOCAL_RANK\n    )\n\n    / 1024**3\n)\n\n\nlocal_peak_reserved = (\n\n    torch.cuda.max_memory_reserved(\n        LOCAL_RANK\n    )\n\n    / 1024**3\n)\n\n\npeak_tensor = torch.tensor(\n\n    [\n        local_peak_allocated,\n        local_peak_reserved,\n    ],\n\n    device=DEVICE,\n\n    dtype=torch.float32,\n)\n\n\ntorch.distributed.all_reduce(peak_tensor, op=torch.distributed.ReduceOp.MAX)\n\n\npeak_train_allocated_gb = float(\n    peak_tensor[\n        0\n    ].item()\n)\n\n\npeak_train_reserved_gb = float(\n    peak_tensor[\n        1\n    ].item()\n)\n\n\n# ======================================================================\n# 19. FINAL VALIDATION\n#\n# Best checkpoint has been automatically restored.\n# ======================================================================\n\nfinal_eval = (\n    trainer.evaluate()\n)\n\n\ntrainer.accelerator.wait_for_everyone()\n\n\n# ======================================================================\n# 20. SAVE BEST MODEL\n# ======================================================================\n\ntrainer.save_model(\n    BEST_DIR\n)\n\n\ntrainer.accelerator.wait_for_everyone()\n\n\nif IS_MAIN_PROCESS:\n\n    tokenizer.save_pretrained(\n        BEST_DIR\n    )\n\n\n# ======================================================================\n# 21. MAIN PROCESS OUTPUTS\n# ======================================================================\n\nif IS_MAIN_PROCESS:\n\n    # ==================================================================\n    # TRAINING LOG\n    # ==================================================================\n\n    log_df = pd.DataFrame(\n        trainer.state.log_history\n    )\n\n\n    training_log_path = os.path.join(\n\n        OUTPUT_DIR,\n\n        "training_log.csv",\n    )\n\n\n    log_df.to_csv(\n\n        training_log_path,\n\n        index=False,\n    )\n\n\n    # ==================================================================\n    # EXPERIMENT METADATA\n    # ==================================================================\n\n    metadata = {\n        "early_stopping": False,\n        "actual_epochs": trainer.state.epoch,\n        "global_step": trainer.state.global_step,\n        "comparison_note": "Fresh pretrained run; linear schedule and 10% warmup over 10 epochs; not a continuation of 3-epoch run.",\n\n        # --------------------------------------------------------------\n        # Model\n        # --------------------------------------------------------------\n\n        "model_id":\n            MODEL_ID,\n\n        "backbone":\n            "ModernBERT-base",\n\n        "architecture":\n            "encoder-only Transformer",\n\n        "training_strategy":\n            "full_finetuning",\n\n        "num_parameters":\n            int(\n                total_parameters\n            ),\n\n        "trainable_parameters":\n            int(\n                trainable_parameters\n            ),\n\n\n        # --------------------------------------------------------------\n        # Dataset\n        # --------------------------------------------------------------\n\n        "dataset":\n            "clinc/clinc_oos",\n\n        "dataset_config":\n            "plus",\n\n        "num_labels":\n            NUM_LABELS,\n\n        "oos_label":\n            "oos",\n\n        "oos_id":\n            OOS_ID,\n\n        "train_total":\n            len(\n                clinc["train"]\n            ),\n\n        "train_ind":\n            (\n                len(\n                    clinc["train"]\n                )\n                - train_oos_count\n            ),\n\n        "train_oos":\n            train_oos_count,\n\n        "additional_oos_oversampling":\n            False,\n\n\n        # --------------------------------------------------------------\n        # Objective\n        # --------------------------------------------------------------\n\n        "loss":\n            "CrossEntropyLoss",\n\n        "classification":\n            "single_label_151_class",\n\n\n        # --------------------------------------------------------------\n        # Optimization\n        # --------------------------------------------------------------\n\n        "max_length":\n            MAX_LENGTH,\n\n        "per_device_train_batch_size":\n            PER_DEVICE_BATCH,\n\n        "per_device_eval_batch_size":\n            PER_DEVICE_EVAL_BATCH,\n\n        "num_gpus":\n            WORLD_SIZE,\n\n        "gradient_accumulation_steps":\n            GRAD_ACCUM,\n\n        "effective_global_batch_size":\n            EFFECTIVE_BATCH,\n\n        "epochs":\n            NUM_EPOCHS,\n\n        "learning_rate":\n            LEARNING_RATE,\n\n        "optimizer":\n            "AdamW",\n\n        "weight_decay":\n            WEIGHT_DECAY,\n\n        "warmup_ratio":\n            WARMUP_RATIO,\n\n        "lr_scheduler":\n            "linear",\n\n        "max_grad_norm":\n            MAX_GRAD_NORM,\n\n        "precision":\n            (\n                "bfloat16"\n                if USE_BF16\n                else "float16"\n            ),\n\n        "attention_backend":\n            "sdpa",\n\n        "seed":\n            SEED,\n\n\n        # --------------------------------------------------------------\n        # Best checkpoint\n        # --------------------------------------------------------------\n\n        "best_model_selection":\n            "eval_loss",\n\n        "best_checkpoint":\n            trainer.state.best_model_checkpoint,\n\n        "best_eval_loss":\n            trainer.state.best_metric,\n\n        "final_eval_loss":\n            final_eval.get(\n                "eval_loss"\n            ),\n\n\n        # --------------------------------------------------------------\n        # Final validation metrics\n        # --------------------------------------------------------------\n\n        "final_validation_metrics": {\n\n            key:\n                float(\n                    value\n                )\n\n            if isinstance(\n                value,\n                (\n                    float,\n                    int,\n                    np.floating,\n                    np.integer,\n                )\n            )\n\n            else value\n\n            for key, value\n            in final_eval.items()\n        },\n\n\n        # --------------------------------------------------------------\n        # Efficiency\n        # --------------------------------------------------------------\n\n        "gpu_0":\n            torch.cuda.get_device_name(\n                0\n            ),\n\n        "gpu_1":\n            torch.cuda.get_device_name(\n                1\n            ),\n\n        "train_seconds":\n            train_seconds,\n\n        "train_minutes":\n            train_seconds / 60,\n\n        "peak_train_vram_allocated_gb_max_gpu":\n            peak_train_allocated_gb,\n\n        "peak_train_vram_reserved_gb_max_gpu":\n            peak_train_reserved_gb,\n\n\n        # --------------------------------------------------------------\n        # Environment\n        # --------------------------------------------------------------\n\n        "torch_version":\n            torch.__version__,\n\n        "cuda_version":\n            torch.version.cuda,\n\n        "python_version":\n            platform.python_version(),\n\n        "transformers_version":\n            __import__(\n                "transformers"\n            ).__version__,\n\n        "accelerate_version":\n            __import__(\n                "accelerate"\n            ).__version__,\n    }\n\n\n    metadata_path = os.path.join(\n\n        OUTPUT_DIR,\n\n        "experiment_config.json",\n    )\n\n\n    with open(\n\n        metadata_path,\n\n        "w",\n\n        encoding="utf-8",\n\n    ) as f:\n\n        json.dump(\n\n            metadata,\n\n            f,\n\n            indent=2,\n\n            ensure_ascii=False,\n        )\n\n\n    # Copy metadata inside final model.\n\n    with open(\n\n        os.path.join(\n            BEST_DIR,\n            "experiment_config.json"\n        ),\n\n        "w",\n\n        encoding="utf-8",\n\n    ) as f:\n\n        json.dump(\n\n            metadata,\n\n            f,\n\n            indent=2,\n\n            ensure_ascii=False,\n        )\n\n\n    # ==================================================================\n    # ZIP BEST MODEL\n    # ==================================================================\n\n    ZIP_BASE = os.path.join(\n\n        OUTPUT_DIR,\n\n        "modernbert_base_clinc150_best_model",\n    )\n\n\n    zip_path = shutil.make_archive(\n\n        ZIP_BASE,\n\n        "zip",\n\n        root_dir=BEST_DIR,\n    )\n\n\n    # ==================================================================\n    # FINAL SUMMARY\n    # ==================================================================\n\n    print(\n        "\\n"\n        + "=" * 100\n    )\n\n    print(\n        "MODERNBERT FULL FINE-TUNING COMPLETE"\n    )\n\n    print(\n        "=" * 100\n    )\n\n\n    print(\n        "Backbone               :",\n        MODEL_ID\n    )\n\n\n    print(\n        "Training strategy      :",\n        "FULL FINE-TUNING"\n    )\n\n\n    print(\n        "Parameters             :",\n        f"{total_parameters:,}"\n    )\n\n\n    print(\n        "Trainable parameters   :",\n        f"{trainable_parameters:,}"\n    )\n\n\n    print(\n        "Classes                :",\n        NUM_LABELS\n    )\n\n\n    print(\n        "Distributed            :",\n        "2 x T4 DDP"\n    )\n\n\n    print(\n        "Effective batch        :",\n        EFFECTIVE_BATCH\n    )\n\n\n    print(\n        f"Training time          : "\n        f"{train_seconds / 60:.2f} minutes"\n    )\n\n\n    print(\n        f"Peak allocated VRAM    : "\n        f"{peak_train_allocated_gb:.2f} GB"\n    )\n\n\n    print(\n        f"Peak reserved VRAM     : "\n        f"{peak_train_reserved_gb:.2f} GB"\n    )\n\n\n    print()\n\n\n    print(\n        "Best checkpoint       :",\n        trainer.state.best_model_checkpoint\n    )\n\n\n    print(\n        "Best eval loss        :",\n        trainer.state.best_metric\n    )\n\n\n    print(\n        "Final eval loss       :",\n        final_eval.get(\n            "eval_loss"\n        )\n    )\n\n\n    print()\n\n\n    print(\n        "Validation Accuracy   :",\n        final_eval.get(\n            "eval_accuracy"\n        )\n    )\n\n\n    print(\n        "Validation Macro-F1   :",\n        final_eval.get(\n            "eval_macro_f1_151"\n        )\n    )\n\n\n    print(\n        "Known Accuracy        :",\n        final_eval.get(\n            "eval_known_accuracy"\n        )\n    )\n\n\n    print(\n        "Known Macro-F1        :",\n        final_eval.get(\n            "eval_known_macro_f1_150"\n        )\n    )\n\n\n    print(\n        "Validation OOS P      :",\n        final_eval.get(\n            "eval_oos_precision"\n        )\n    )\n\n\n    print(\n        "Validation OOS R      :",\n        final_eval.get(\n            "eval_oos_recall"\n        )\n    )\n\n\n    print(\n        "Validation OOS F1     :",\n        final_eval.get(\n            "eval_oos_f1"\n        )\n    )\n\n\n    print()\n\n\n    print(\n        "BEST MODEL            :",\n        BEST_DIR\n    )\n\n\n    print(\n        "ZIP                   :",\n        zip_path\n    )\n\n\n    print(\n        "TRAINING LOG          :",\n        training_log_path\n    )\n\n\n    print(\n        "EXPERIMENT CONFIG     :",\n        metadata_path\n    )\n\n\n    print(\n        "\\n"\n        + "=" * 100\n    )\n\n    print(\n        "VALIDATION HISTORY"\n    )\n\n    print(\n        "=" * 100\n    )\n\n\n    for log in (\n        trainer.state.log_history\n    ):\n\n        if "eval_loss" in log:\n\n            print(\n\n                f"Step "\n                f"{int(log.get(\'step\', 0)):>5}"\n                f" | "\n\n                f"loss={log[\'eval_loss\']:.6f}"\n                f" | "\n\n                f"acc={log.get(\'eval_accuracy\', float(\'nan\')):.4f}"\n                f" | "\n\n                f"macroF1={log.get(\'eval_macro_f1_151\', float(\'nan\')):.4f}"\n                f" | "\n\n                f"OOS_F1={log.get(\'eval_oos_f1\', float(\'nan\')):.4f}"\n            )\n\n\n    print(\n        "\\nIMPORTANT:"\n    )\n\n\n    print(\n        "Kaggle /kaggle/working is temporary. "\n        "Save Version or download the final ZIP."\n    )\n\n\ntrainer.accelerator.wait_for_everyone()\nif torch.distributed.is_initialized():\n    torch.distributed.destroy_process_group()\n'


# ======================================================================
# 3. WRITE SCRIPT
# ======================================================================

with open(
    SCRIPT_PATH,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        TRAIN_SCRIPT
    )


print(
    "Training script:"
)

print(
    SCRIPT_PATH
)


# ======================================================================
# 4. GPU CHECK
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
        "This experiment requires Kaggle GPU T4 x2.\n"
        "Settings -> Accelerator -> GPU T4 x2."
    )


# ======================================================================
# 5. LAUNCH REAL DDP
# ======================================================================

print(
    "\n"
    + "=" * 100
)

print(
    "LAUNCHING MODERNBERT FULL FINE-TUNING ON 2 x T4"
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
    "29508",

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


subprocess.check_call(
    LAUNCH_COMMAND
)


# ======================================================================
# 6. COMPLETE
# ======================================================================

OUTPUT_DIR = (
    "/kaggle/working/"
    "modernbert_base_clinc150_10epoch"
)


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
    "Best model:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "best_model"
    )
)


print(
    "\nZIP:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "modernbert_base_clinc150_best_model.zip"
    )
)


print(
    "\nTraining log:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "training_log.csv"
    )
)


print(
    "\nExperiment config:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "experiment_config.json"
    )
)
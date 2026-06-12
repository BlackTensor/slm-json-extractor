"""QLoRA fine-tuning for Indian electricity bill JSON extraction.

=============================================================
COLAB / KAGGLE SETUP  (run once in a cell BEFORE this script)
=============================================================

    # Select GPU runtime: Runtime > Change runtime type > T4 / L4 / A100
    # Uses latest/unpinned unsloth, trl, and transformers — tested against
    # unsloth==2026.6.3, trl==1.6.0, transformers==5.11.0.
    !pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
    !pip install --no-deps trl transformers peft accelerate bitsandbytes xformers

=============================================================
UPLOAD / MOUNT YOUR REPO
=============================================================

    # Option A — upload zip and unzip:
    from google.colab import files
    files.upload()          # upload slm-json-extractor.zip
    !unzip slm-json-extractor.zip -d /content/
    %cd /content/slm-json-extractor

    # Option B — mount Google Drive (if repo lives there):
    from google.colab import drive
    drive.mount("/content/drive")
    %cd /content/drive/MyDrive/slm-json-extractor

=============================================================
RUN
=============================================================

    # Default: Llama 3.2 3B Instruct, 3 epochs
    python train/train_qlora.py

    # Gemma 2 2B IT, 5 epochs, custom LR:
    python train/train_qlora.py --model gemma2 --epochs 5 --lr 1e-4

    # Dry-run (data loading + model init only, no training):
    python train/train_qlora.py --dry-run

=============================================================
OUTPUTS  (download these when done)
=============================================================

    outputs/<run_name>/
        adapter/            <- LoRA adapter weights
        merged_16bit/       <- full merged model (optional; use with HuggingFaceBackend)
        trainer_state.json  <- step-level loss history
        loss_log.jsonl      <- simplified per-step loss log
        run_config.json     <- hyperparams snapshot for reproducibility

    After the run:
        1. Keep loss_log.jsonl (or trainer_state.json) to plot the loss curve
        2. Use the adapter path with eval/run_eval.py --model-path

=============================================================
EXPECTED RUNTIME (3 epochs, Llama 3.2 3B)
=============================================================

    T4  (Colab free)   ~3 h
    L4  (Colab Pro)    ~55 min
    A100               ~20 min

=============================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# ── Inlined constants (self-contained — no infer/ or schema/ imports) ─────────
#
# This script must run on Colab with ONLY train.jsonl/val.jsonl uploaded, so the
# values below are MIRRORED from the repo's source of truth and must be kept in
# sync with it:
#   EXTRACTION_INSTRUCTION  <- infer/pipeline.py
#   ALPACA_*                <- infer/pipeline.py
#   _FIELD_ORDER / REQUIRED_FIELDS <- schema/bill_schema.py (declaration order)
# _verify_dataset() below cross-checks the loaded data against EXTRACTION_INSTRUCTION
# and REQUIRED_FIELDS and warns loudly on any drift.

# Schema field declaration order (mirrors schema/bill_schema.py).
_FIELD_ORDER: list[str] = [
    "consumer_number", "consumer_name", "discom_name", "division",
    "supply_address", "meter_number", "previous_reading", "current_reading",
    "units_consumed", "tariff_category", "sanctioned_load",
    "billing_period_from", "billing_period_to", "due_date",
    "energy_charges", "fixed_charges", "electricity_duty",
    "other_charges", "arrears", "subsidy", "total_amount_due",
]
REQUIRED_FIELDS: frozenset[str] = frozenset({
    "consumer_number", "consumer_name", "units_consumed",
    "billing_period_from", "billing_period_to", "due_date", "total_amount_due",
})
_REQ = [f for f in _FIELD_ORDER if f in REQUIRED_FIELDS]
_OPT = [f for f in _FIELD_ORDER if f not in REQUIRED_FIELDS]

# Extraction instruction — identical to infer/pipeline.py EXTRACTION_INSTRUCTION.
EXTRACTION_INSTRUCTION: str = (
    "Extract structured fields from the Indian electricity bill text below. "
    "Return ONLY a valid JSON object. Use null for any field not present in the text. "
    "Dates must be in YYYY-MM-DD format. "
    "Monetary values must be plain floats in INR (no currency symbols).\n\n"
    f"Required fields: {', '.join(_REQ)}\n"
    f"Optional fields: {', '.join(_OPT)}"
)

# Alpaca prompt format — identical to infer/pipeline.py. The markers are reused
# by train_on_responses_only() to mask prompt tokens (loss on the JSON only).
ALPACA_HEADER = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes the request.\n\n"
)
ALPACA_INSTRUCTION_PART = "### Instruction:\n"
ALPACA_RESPONSE_PART = "### Response:\n"
ALPACA_TEMPLATE = (
    ALPACA_HEADER
    + ALPACA_INSTRUCTION_PART + "{instruction}\n\n"
    + "### Input:\n{input}\n\n"
    + ALPACA_RESPONSE_PART + "{output}{eos}"
)


# ── Model registry ────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    hf_name: str       # Unsloth Hub ID
    max_seq_len: int   # safe upper bound for bills + JSON
    bf16_ok: bool      # True = A100/L4; False = T4


_MODELS: dict[str, ModelConfig] = {
    "llama3": ModelConfig(
        hf_name="unsloth/Llama-3.2-3B-Instruct",
        max_seq_len=2048,
        bf16_ok=False,   # default to fp16 (T4 safe); override at CLI if on A100
    ),
    "gemma2": ModelConfig(
        hf_name="unsloth/gemma-2-2b-it",
        max_seq_len=2048,
        bf16_ok=False,
    ),
}


# ── Hyperparameter defaults ───────────────────────────────────────────────────

@dataclass
class HParams:
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32          # 2× r is standard
    lora_dropout: float = 0.05
    lora_target_modules: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    # Training
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4   # effective batch = 16
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_steps: int = 50
    max_grad_norm: float = 0.3
    weight_decay: float = 0.01
    # Logging / saving
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    save_total_limit: int = 2
    # Precision (auto-overridden below based on GPU)
    fp16: bool = True
    bf16: bool = False
    # Sequences
    max_seq_length: int = 2048
    # Optimizer
    optim: str = "adamw_8bit"     # memory-efficient; from bitsandbytes
    # Seed
    seed: int = 42


# ── JSONL loading ─────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── Formatting ────────────────────────────────────────────────────────────────

def format_example(rec: dict, eos_token: str) -> str:
    """Format one JSONL record into a full alpaca-style training string."""
    return ALPACA_TEMPLATE.format(
        instruction=rec["instruction"],
        input=rec["input"],
        output=rec["output"],
        eos=eos_token,
    )


def _verify_dataset(records: list[dict], split: str) -> None:
    """Warn if the loaded data drifted from the inlined instruction / schema.

    Since this script mirrors EXTRACTION_INSTRUCTION and REQUIRED_FIELDS rather
    than importing them, this guards against training on a dataset built with a
    different prompt or schema (which would silently skew train vs inference).
    """
    if not records:
        return
    if records[0].get("instruction") != EXTRACTION_INSTRUCTION:
        print(
            f"WARNING [{split}]: record instruction differs from the inlined "
            "EXTRACTION_INSTRUCTION — train/inference prompt may be skewed. "
            "Re-sync this script with infer/pipeline.py or rebuild the dataset."
        )
    try:
        sample_gold = json.loads(records[0]["output"])
        missing = sorted(REQUIRED_FIELDS - sample_gold.keys())
        if missing:
            print(f"WARNING [{split}]: gold output missing required fields {missing}")
    except (json.JSONDecodeError, KeyError, TypeError):
        print(f"WARNING [{split}]: could not parse record output as JSON for schema check")


# ── Loss-log callback ─────────────────────────────────────────────────────────

def _make_loss_callback(log_path: Path) -> Any:
    """Return a TrainerCallback that appends JSON lines to log_path."""
    from transformers import TrainerCallback

    class _LossLogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            entry: dict = {
                "step": state.global_step,
                "epoch": round(state.epoch, 4),
            }
            for key in ("loss", "eval_loss", "learning_rate",
                        "grad_norm", "train_runtime"):
                if key in logs:
                    entry[key] = logs[key]
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")

    return _LossLogCallback()


# ── Main training function ────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    # ── 0. Resolve paths ──────────────────────────────────────────────────────
    repo_root = Path(__file__).resolve().parent.parent
    train_path = repo_root / "data" / "train.jsonl"
    val_path   = repo_root / "data" / "val.jsonl"

    for p in (train_path, val_path):
        if not p.exists():
            print(f"ERROR: {p} not found. Run data/build_dataset.py first.")
            sys.exit(1)

    model_cfg = _MODELS.get(args.model)
    if model_cfg is None:
        print(f"ERROR: unknown model {args.model!r}. Choose from {list(_MODELS)}")
        sys.exit(1)

    hp = HParams(
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        max_seq_length=model_cfg.max_seq_len,
    )

    # Auto-detect bf16 capability
    try:
        import torch
        if torch.cuda.is_bf16_supported():
            hp.bf16 = True
            hp.fp16 = False
    except Exception:
        pass

    run_name = f"{args.model}_r{hp.lora_r}_ep{hp.num_train_epochs}"
    run_name += f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = repo_root / "outputs" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Print config ───────────────────────────────────────────────────────
    print("=" * 60)
    print(f"  Model  : {model_cfg.hf_name}")
    print(f"  Run    : {run_name}")
    print(f"  Output : {output_dir}")
    print(f"  Epochs : {hp.num_train_epochs}")
    print(f"  LR     : {hp.learning_rate}")
    print(f"  LoRA r : {hp.lora_r}  alpha: {hp.lora_alpha}")
    print(f"  fp16   : {hp.fp16}  bf16: {hp.bf16}")
    print("=" * 60)

    # Save run config for reproducibility
    config_doc = {
        "model": args.model,
        "hf_name": model_cfg.hf_name,
        "run_name": run_name,
        **asdict(hp),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config_doc, indent=2), encoding="utf-8"
    )

    # ── 2. Load data ──────────────────────────────────────────────────────────
    train_raw = load_jsonl(train_path)
    val_raw   = load_jsonl(val_path)
    print(f"Data: {len(train_raw)} train / {len(val_raw)} val")
    _verify_dataset(train_raw, "train")
    _verify_dataset(val_raw, "val")

    if args.dry_run:
        print("\nDry-run: data loading OK. Skipping model init and training.")
        return

    # ── 3. Load model via Unsloth ─────────────────────────────────────────────
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        print("ERROR: unsloth is not installed. Follow the SETUP header in this file.")
        sys.exit(1)

    print(f"Loading {model_cfg.hf_name} (4-bit) ...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg.hf_name,
        max_seq_length=hp.max_seq_length,
        dtype=None,          # auto-detect float16 vs bfloat16
        load_in_4bit=True,
    )

    # ── 4. Apply LoRA ─────────────────────────────────────────────────────────
    model = FastLanguageModel.get_peft_model(
        model,
        r=hp.lora_r,
        lora_alpha=hp.lora_alpha,
        lora_dropout=hp.lora_dropout,
        target_modules=list(hp.lora_target_modules),
        bias="none",
        use_gradient_checkpointing="unsloth",  # reduces VRAM ~30%
        random_state=hp.seed,
        use_rslora=False,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} "
          f"({100 * trainable / total:.2f}%)")

    # ── 5. Build HuggingFace datasets ─────────────────────────────────────────
    from datasets import Dataset

    def _to_hf(records: list[dict]) -> Dataset:
        texts = [format_example(r, tokenizer.eos_token) for r in records]
        return Dataset.from_dict({"text": texts})

    train_dataset = _to_hf(train_raw)
    val_dataset   = _to_hf(val_raw)
    print(f"Formatted datasets: {len(train_dataset)} train / {len(val_dataset)} val")

    # ── 6. Configure SFTTrainer ───────────────────────────────────────────────
    # trl 1.x: SFTConfig owns all parameters (TrainingArguments fields +
    # SFT-specific fields like max_seq_length/dataset_text_field/packing).
    # Never construct a TrainingArguments dict and splat it into SFTConfig —
    # the extra fields (push_to_hub_token, etc.) cause TypeError in trl 1.6.0.
    from trl import SFTConfig, SFTTrainer
    from unsloth import train_on_responses_only

    loss_log_path = output_dir / "loss_log.jsonl"
    loss_callback = _make_loss_callback(loss_log_path)

    sft_config = SFTConfig(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=hp.num_train_epochs,
        per_device_train_batch_size=hp.per_device_train_batch_size,
        gradient_accumulation_steps=hp.gradient_accumulation_steps,
        learning_rate=hp.learning_rate,
        lr_scheduler_type=hp.lr_scheduler_type,
        warmup_steps=hp.warmup_steps,
        max_grad_norm=hp.max_grad_norm,
        weight_decay=hp.weight_decay,
        optim=hp.optim,
        fp16=hp.fp16,
        bf16=hp.bf16,
        logging_steps=hp.logging_steps,
        eval_strategy="steps",
        eval_steps=hp.eval_steps,
        save_strategy="steps",
        save_steps=hp.save_steps,
        save_total_limit=hp.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",    # disable wandb/tensorboard; we log manually
        seed=hp.seed,
        dataloader_num_workers=0,
        # SFT-specific fields (live in SFTConfig, not TrainingArguments)
        max_seq_length=hp.max_seq_length,
        dataset_text_field="text",
        dataset_num_proc=1,
        packing=False,       # one example per sequence; simpler loss mask
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,  # trl 1.x renamed tokenizer → processing_class
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=sft_config,
        callbacks=[loss_callback],
    )

    # Mask prompt tokens — loss computed only on the JSON response
    trainer = train_on_responses_only(
        trainer,
        instruction_part=ALPACA_INSTRUCTION_PART,
        response_part=ALPACA_RESPONSE_PART,
    )

    # ── 7. Train ──────────────────────────────────────────────────────────────
    print(f"\nStarting training ({hp.num_train_epochs} epochs) ...")
    trainer_output = trainer.train()

    print("\nTraining complete.")
    print(f"  Train loss (final): {trainer_output.training_loss:.4f}")

    # ── 8. Save trainer state ─────────────────────────────────────────────────
    # trainer_state.json contains the full log_history (step, loss, eval_loss)
    import shutil
    ckpt_dir = Path(sft_config.output_dir)
    state_src = ckpt_dir / "trainer_state.json"
    if state_src.exists():
        shutil.copy(state_src, output_dir / "trainer_state.json")
        print(f"Saved trainer_state.json -> {output_dir / 'trainer_state.json'}")

    # ── 9. Save LoRA adapter ──────────────────────────────────────────────────
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"LoRA adapter saved -> {adapter_dir}")

    # ── 10. (Optional) Save merged 16-bit model ───────────────────────────────
    # Uncomment if you want a model directly loadable by HuggingFaceBackend
    # without PEFT. Warning: ~6 GB for 3B model.
    #
    # merged_dir = output_dir / "merged_16bit"
    # model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
    # print(f"Merged model saved -> {merged_dir}")

    # ── 11. Print NEXT STEPS ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("NEXT STEPS:")
    print("=" * 60)
    print(f"1. Download: {output_dir}/adapter/")
    print(f"2. Download: {output_dir}/loss_log.jsonl")
    print(f"3. Download: {output_dir}/trainer_state.json  (optional)")
    print()
    print("Then run eval:")
    print("  python eval/run_eval.py \\")
    print(f"    --model hf --model-path /local/path/to/adapter \\")
    print(f"    --model-label finetuned --prompt-template alpaca \\")
    print(f"    --cost-preset self_hosted")
    print("=" * 60)

    print(f"\nAll outputs in: {output_dir}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="QLoRA fine-tuning via Unsloth. GPU required.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--model", choices=list(_MODELS), default="llama3",
        help="Base model to fine-tune (default: llama3)",
    )
    p.add_argument(
        "--epochs", type=int, default=3,
        help="Number of training epochs (default: 3)",
    )
    p.add_argument(
        "--lr", type=float, default=2e-4,
        help="Peak learning rate (default: 2e-4)",
    )
    p.add_argument(
        "--lora-r", type=int, default=16,
        help="LoRA rank (default: 16; try 32 for harder tasks)",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Load data only — skip model init and training (for testing paths)",
    )
    return p


if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()
    train(args)

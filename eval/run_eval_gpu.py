"""GPU eval runner (Unsloth) — base model vs fine-tuned comparison.

Produces two result files in eval/results/:
    base_<timestamp>.json
    finetuned_<timestamp>.json

## Colab / Kaggle quickstart
────────────────────────────
# This script is NOT self-contained: it imports infer/, schema/, and eval/.
# The simplest way to run it without ModuleNotFoundError is to upload the WHOLE
# repo as a zip, unzip it, and cd into it so the package dirs are importable.
# (Paths below are resolved relative to the script location, not the CWD, so
#  the run is robust once the repo tree is intact.)

# Cell 1 — install (unpinned; mirrors train/train_qlora.py — the env that
#          produced the adapter: tested unsloth==2026.6.3, trl==1.6.0,
#          transformers==5.11.0, peft==0.19.1)
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install --no-deps trl transformers peft accelerate bitsandbytes xformers

# Cell 2 — upload the whole repo as a zip, then unzip and cd in
from google.colab import files
files.upload()                              # upload slm-json-extractor.zip
!unzip -q slm-json-extractor.zip -d /content/
%cd /content/slm-json-extractor

# (Alternative — mount Drive if the repo already lives there)
# from google.colab import drive; drive.mount('/content/drive')
# %cd /content/drive/MyDrive/slm-json-extractor

# Cell 3 — run (writes base_<ts>.json + finetuned_<ts>.json into eval/results/)
!python eval/run_eval_gpu.py

## CLI reference
────────────────
python eval/run_eval_gpu.py \\
    --base  unsloth/Llama-3.2-3B-Instruct \\
    --adapter train/output/adapter \\
    --data  data/test_adversarial.jsonl \\
    --output-dir eval/results \\
    --base-template llama3 \\
    --ft-template   alpaca

Flags  (path defaults are resolved relative to the repo root, not the CWD)
─────
  --base           HF model ID for the base model (default: unsloth/Llama-3.2-3B-Instruct,
                   matching train/train_qlora.py so base vs fine-tuned share a base)
  --adapter        Path to fine-tuned LoRA adapter dir (default: train/output/adapter)
  --data           JSONL test file (default: data/test_adversarial.jsonl)
  --output-dir     Where to write result JSONs (default: eval/results)
  --base-template  Prompt template for base model: alpaca|llama3|gemma|raw (default: llama3)
  --ft-template    Prompt template for fine-tuned model (default: alpaca)
  --max-records    Cap records for a quick smoke test
  --max-new-tokens Max generation tokens (default: 512)
  --max-seq-length Max context length (default: 2048)
  --skip-base      Only eval the fine-tuned model (saves ~half the VRAM time)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from infer.pipeline import format_prompt
from infer.constrained_decode import repair_to_schema
from eval.metrics import EvalRecord, evaluate_batch, schema_compliant
from eval.run_eval import load_jsonl


# ── Single-model eval loop ────────────────────────────────────────────────────

def _eval_one_model(
    model: Any,
    tokenizer: Any,
    label: str,
    records: list[dict],
    prompt_template: str,
    output_dir: Path,
    max_new_tokens: int = 512,
) -> Path:
    """Run eval for one loaded model; write + return the result JSON path.

    The caller is responsible for putting `model` in inference mode
    (e.g. FastLanguageModel.for_inference) before calling this.
    """
    import torch

    eval_records: list[EvalRecord] = []
    schema_ok = 0

    print(f"\n{'='*60}")
    print(f"  Model : {label}")
    print(f"  Prompt: {prompt_template}  |  records: {len(records)}")
    print(f"{'='*60}")

    for i, raw in enumerate(records):
        doc_id: str = raw.get("doc_id", f"rec_{i:04d}")
        bill_text: str = raw["input"]
        gold: dict = json.loads(raw["output"])

        prompt = format_prompt(bill_text, template=prompt_template)
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=2048
        ).to("cuda")

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
        raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True)
        decode = repair_to_schema(raw_output)

        ok, _ = schema_compliant(raw_output)
        if ok:
            schema_ok += 1

        eval_records.append(EvalRecord(
            doc_id=doc_id,
            raw_output=raw_output,
            pred=decode.data,
            gold=gold,
            latency_ms=latency_ms,
            input_tokens=int(inputs["input_ids"].shape[1]),
            output_tokens=int(new_tokens.shape[0]),
        ))

        if (i + 1) % 25 == 0 or (i + 1) == len(records):
            pct = 100 * schema_ok / (i + 1)
            print(
                f"  [{i+1:>4}/{len(records)}]  "
                f"schema_ok={schema_ok}/{i+1} ({pct:.0f}%)  "
                f"last={latency_ms:.0f}ms"
            )

    report = evaluate_batch(eval_records, cost_preset="self_hosted")

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"{label}_{timestamp}.json"

    result_doc = {
        "run_id": f"{label}_{timestamp}",
        "model_label": label,
        "prompt_template": prompt_template,
        "data_file": "data/test_adversarial.jsonl",
        "n_records": len(records),
        "cost_preset": "self_hosted",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "metrics": report.to_dict(),
    }

    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(result_doc, fh, indent=2)

    print(f"\n{report.summary()}")
    print(f"Written: {out_path}")
    return out_path


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="GPU eval: base vs fine-tuned model comparison (Unsloth).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--base", default="unsloth/Llama-3.2-3B-Instruct",
                   help="HF model ID for the unmodified base model "
                        "(matches train/train_qlora.py so base vs fine-tuned share a base)")
    p.add_argument("--adapter", default=None,
                   help="Path to fine-tuned LoRA adapter directory "
                        "(default: <repo>/train/output/adapter)")
    p.add_argument("--data", default=None,
                   help="Path to evaluation JSONL "
                        "(default: <repo>/data/test_adversarial.jsonl)")
    p.add_argument("--output-dir", default=None,
                   help="Directory for result JSONs (default: <repo>/eval/results)")
    p.add_argument("--base-template", default="llama3",
                   choices=["alpaca", "llama3", "gemma", "raw"],
                   help="Prompt template for the base model (default: llama3)")
    p.add_argument("--ft-template", default="alpaca",
                   choices=["alpaca", "llama3", "gemma", "raw"],
                   help="Prompt template for the fine-tuned model (default: alpaca)")
    p.add_argument("--max-records", type=int, default=None,
                   help="Cap records (quick smoke test)")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--skip-base", action="store_true",
                   help="Skip base model eval; only run fine-tuned")
    args = p.parse_args()

    try:
        from unsloth import FastLanguageModel
        import torch
    except ImportError:
        print(
            "ERROR: unsloth or torch not installed.\n"
            "Run: pip install 'unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git'",
            file=sys.stderr,
        )
        sys.exit(1)

    # Resolve path defaults relative to the repo root (NOT the CWD), mirroring
    # train/train_qlora.py. Explicit CLI paths are honoured as given.
    data_path = Path(args.data) if args.data else _REPO_ROOT / "data" / "test_adversarial.jsonl"
    adapter_path = Path(args.adapter) if args.adapter else _REPO_ROOT / "train" / "output" / "adapter"
    output_dir = Path(args.output_dir) if args.output_dir else _REPO_ROOT / "eval" / "results"

    if not data_path.exists():
        print(f"ERROR: data file not found: {data_path}", file=sys.stderr)
        sys.exit(1)

    records = load_jsonl(data_path, max_records=args.max_records)
    print(f"Loaded {len(records)} records from {data_path}")

    result_paths: list[Path] = []

    # ── 1. Base model ─────────────────────────────────────────────────────────
    if not args.skip_base:
        print(f"\nLoading base model: {args.base}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.base,
            max_seq_length=args.max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)
        result_paths.append(_eval_one_model(
            model, tokenizer,
            label="base",
            records=records,
            prompt_template=args.base_template,
            output_dir=output_dir,
            max_new_tokens=args.max_new_tokens,
        ))
        # Free VRAM before loading the fine-tuned model
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        print("Base model unloaded; VRAM freed.")

    # ── 2. Fine-tuned model ───────────────────────────────────────────────────
    if not (adapter_path / "adapter_config.json").exists():
        print(
            f"ERROR: adapter_config.json not found in {adapter_path}. "
            "Check --adapter path.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"\nLoading fine-tuned adapter: {adapter_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_path),
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    result_paths.append(_eval_one_model(
        model, tokenizer,
        label="finetuned",
        records=records,
        prompt_template=args.ft_template,
        output_dir=output_dir,
        max_new_tokens=args.max_new_tokens,
    ))

    print("\n" + "=" * 60)
    print("All evals complete. Result files:")
    for rp in result_paths:
        print(f"  {rp}")
    print("=" * 60)
    print("\nNext step: copy result files back to eval/results/ and run F2 (make_charts.py).")


if __name__ == "__main__":
    main()

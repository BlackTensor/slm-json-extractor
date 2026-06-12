"""Eval runner: drives any ModelBackend over a test JSONL and writes results.

Usage examples
--------------
# Mock run — verifies harness, no GPU/API needed:
    python eval/run_eval.py --model mock

# Quick smoke test (first 10 records):
    python eval/run_eval.py --model mock --max-records 10

# HuggingFace base model:
    python eval/run_eval.py --model hf --model-path /path/to/model \\
        --model-label base --prompt-template llama3

# Fine-tuned adapter (PEFT / Unsloth):
    python eval/run_eval.py --model hf --model-path /path/to/adapter \\
        --model-label finetuned --prompt-template llama3

# Frontier API (anthropic or openai provider):
    python eval/run_eval.py --model frontier-api --provider anthropic \\
        --model-id <frontier-model-id> --api-key $ANTHROPIC_API_KEY \\
        --cost-preset frontier_mid
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from infer.pipeline import ApiBackend, ExtractionPipeline, HuggingFaceBackend, MockBackend
from eval.metrics import (
    EvalRecord,
    EvalReport,
    evaluate_batch,
    field_accuracy,
    field_f1,
    schema_compliant,
)


# ── JSONL loading ─────────────────────────────────────────────────────────────

def load_jsonl(path: Path, max_records: int | None = None) -> list[dict]:
    """Load newline-delimited JSON records, optionally capped at max_records."""
    records: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if max_records is not None and i >= max_records:
                break
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── Token estimation ──────────────────────────────────────────────────────────

def _approx_tokens(text: str) -> int:
    """~4 chars per BPE token; used when a real tokenizer is unavailable."""
    return max(1, len(text) // 4)


# ── Backend factory ───────────────────────────────────────────────────────────

def build_backend(args: argparse.Namespace) -> Any:
    """Instantiate the ModelBackend requested by CLI args."""
    if args.model == "mock":
        return MockBackend()

    if args.model == "hf":
        if not args.model_path:
            _die("--model-path is required for --model hf")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            _die("transformers and torch must be installed for --model hf")

        adapter_path: str | None = getattr(args, "adapter_path", None)

        # Guard: if model_path is itself a PEFT adapter dir, require --adapter-path
        model_dir = Path(args.model_path)
        if (model_dir / "adapter_config.json").exists() and not adapter_path:
            _die(
                f"{args.model_path} contains adapter_config.json — it is a PEFT adapter, "
                "not a full model. Provide the base model with --model-path and pass "
                f"--adapter-path {args.model_path} to load the adapter on top."
            )

        label = "base model + adapter" if adapter_path else "model"
        print(f"Loading {label} from {args.model_path} ...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError:
                _die("pip install peft  # required for --adapter-path")
            print(f"Loading PEFT adapter from {adapter_path} ...")
            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()
            print("Adapter merged and unloaded (inference-ready).")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        return HuggingFaceBackend(model, tokenizer, device=device)

    if args.model == "frontier-api":
        if not args.model_id:
            _die("--model-id is required for --model frontier-api")
        env_var = "ANTHROPIC_API_KEY" if args.provider == "anthropic" else "OPENAI_API_KEY"
        api_key = args.api_key or os.environ.get(env_var)
        if not api_key:
            _die(f"--api-key or env var {env_var} is required for frontier-api")
        if args.provider == "anthropic":
            try:
                import anthropic
            except ImportError:
                _die("pip install anthropic")
            return ApiBackend(anthropic.Anthropic(api_key=api_key), args.model_id)
        else:
            try:
                import openai
            except ImportError:
                _die("pip install openai")
            return ApiBackend(openai.OpenAI(api_key=api_key), args.model_id)

    _die(f"unknown --model {args.model!r}")


def _die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


# ── Main eval loop ────────────────────────────────────────────────────────────

def run_eval(args: argparse.Namespace) -> Path:
    """Execute the full eval loop and return the path of the results JSON."""
    # Resolve the prompt template default: a frontier chat API should not get
    # the alpaca SFT scaffold, so it defaults to the raw instruction+input.
    if args.prompt_template is None:
        args.prompt_template = "raw" if args.model == "frontier-api" else "alpaca"

    data_path = Path(args.data)
    if not data_path.exists():
        _die(f"data file not found: {data_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_records = load_jsonl(data_path, max_records=args.max_records)
    print(f"Loaded {len(raw_records)} records from {data_path}")

    backend = build_backend(args)
    pipeline = ExtractionPipeline(backend, prompt_template=args.prompt_template)
    model_label = args.model_label or backend.name()
    print(f"Backend: {backend.name()}  |  label: {model_label}  |  template: {args.prompt_template}")

    eval_records: list[EvalRecord] = []
    record_summaries: list[dict] = []
    schema_ok_count = 0

    for i, raw in enumerate(raw_records):
        doc_id: str = raw.get("doc_id", f"rec_{i:04d}")
        bill_text: str = raw["input"]
        gold: dict = json.loads(raw["output"])

        result = pipeline.run(bill_text)

        # Token estimation: use actual counts when available, else approximate
        prompt_text = raw.get("instruction", "") + "\n\n" + bill_text
        in_tok = _approx_tokens(prompt_text)
        out_tok = _approx_tokens(result.raw_output)

        eval_records.append(EvalRecord(
            doc_id=doc_id,
            raw_output=result.raw_output,
            pred=result.decode.data,   # repaired/validated dict (None on decode failure)
            gold=gold,
            latency_ms=result.latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
        ))

        ok, _ = schema_compliant(result.raw_output)
        if ok:
            schema_ok_count += 1

        rec_summary: dict = {
            "doc_id": doc_id,
            "status": result.decode.status,
            "latency_ms": round(result.latency_ms, 3),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }
        if args.verbose:
            rec_summary["raw_output"] = result.raw_output
            pred = result.decode.data or {}
            rec_summary["field_accuracy"] = {
                k: bool(v) for k, v in field_accuracy(pred, gold).items()
            }
            rec_summary["field_f1"] = field_f1(pred, gold)

        record_summaries.append(rec_summary)

        if (i + 1) % 25 == 0 or (i + 1) == len(raw_records):
            pct = 100 * schema_ok_count / (i + 1)
            print(
                f"  [{i + 1:>4}/{len(raw_records)}]  "
                f"schema_ok={schema_ok_count}/{i + 1} ({pct:.0f}%)  "
                f"last_latency={result.latency_ms:.1f}ms"
            )

    print("Computing aggregate metrics ...")
    report = evaluate_batch(eval_records, cost_preset=args.cost_preset)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{model_label}_{timestamp}"
    out_path = output_dir / f"{run_id}.json"

    output_doc = {
        "run_id": run_id,
        "model_label": model_label,
        "backend_name": backend.name(),
        "data_file": str(data_path),
        "n_records": len(raw_records),
        "prompt_template": args.prompt_template,
        "cost_preset": args.cost_preset,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "metrics": report.to_dict(),
        "records": record_summaries,
    }

    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(output_doc, fh, indent=2, default=str)

    print(f"\n{report.summary()}")
    print(f"\nResults written to: {out_path}")
    return out_path


# ── CLI ───────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run extraction eval over a test JSONL and write metrics to eval/results/.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--model", choices=["mock", "hf", "frontier-api"], default="mock",
        help="Backend to use (default: mock)",
    )
    p.add_argument("--model-path", default=None,
                   help="HF model path or ID (--model hf); must be a full model, not an adapter")
    p.add_argument("--adapter-path", default=None,
                   help="PEFT/LoRA adapter directory to load on top of --model-path (optional)")
    p.add_argument("--model-id", default=None,
                   help="Model ID string (--model frontier-api)")
    p.add_argument("--model-label", default=None,
                   help="Label used in output filename; defaults to backend.name()")
    p.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic",
                   help="API provider (--model frontier-api, default: anthropic)")
    p.add_argument("--api-key", default=None,
                   help="API key (falls back to ANTHROPIC_API_KEY / OPENAI_API_KEY env var)")
    p.add_argument("--data", default="data/test_adversarial.jsonl",
                   help="Path to evaluation JSONL (default: data/test_adversarial.jsonl)")
    p.add_argument("--output-dir", default="eval/results",
                   help="Directory for result JSON files (default: eval/results)")
    p.add_argument(
        "--prompt-template", choices=["alpaca", "llama3", "gemma", "raw", "hf"],
        default=None,
        help="Prompt template. Default: 'raw' for --model frontier-api "
             "(no SFT scaffold for a chat API), 'alpaca' otherwise.",
    )
    p.add_argument(
        "--cost-preset", choices=["self_hosted", "frontier_cheap", "frontier_mid"],
        default="frontier_cheap",
        help="Pricing preset for cost estimation (default: frontier_cheap)",
    )
    p.add_argument("--max-records", type=int, default=None,
                   help="Cap records processed (useful for quick smoke tests)")
    p.add_argument("--verbose", action="store_true",
                   help="Include raw_output + per-record field accuracy in results JSON")
    return p


# ── Self-test (run as script) ─────────────────────────────────────────────────

if __name__ == "__main__":
    # When called with no args, run a self-test mock pass over first 10 records
    # to verify the harness end-to-end without a real model.
    if len(sys.argv) == 1:
        print("No args supplied -- running self-test mock pass (10 records) ...\n")
        test_args = _build_parser().parse_args([
            "--model", "mock",
            "--max-records", "10",
            "--verbose",
        ])
        out = run_eval(test_args)

        # Structural verification
        with out.open() as fh:
            doc = json.load(fh)

        checks = [
            ("run_id present",           "run_id" in doc),
            ("metrics present",          "metrics" in doc),
            ("records list present",     isinstance(doc.get("records"), list)),
            ("n_records == 10",          doc.get("n_records") == 10),
            ("records len == 10",        len(doc["records"]) == 10),
            ("json_validity_rate field", "json_validity_rate" in doc["metrics"]),
            ("schema_compliance field",  "schema_compliance_rate" in doc["metrics"]),
            ("pipeline_success field",   "pipeline_success_rate" in doc["metrics"]),
            ("per_field_accuracy field", "per_field_accuracy" in doc["metrics"]),
            ("per_field_f1 field",       "per_field_f1" in doc["metrics"]),
            ("field_accuracy in rec[0]", "field_accuracy" in doc["records"][0]),
            ("field_f1 in rec[0]",       "field_f1" in doc["records"][0]),
        ]

        print("\n-- Structure checks -----------------------------")
        passed = failed = 0
        for label, cond in checks:
            if cond:
                print(f"  PASS  {label}")
                passed += 1
            else:
                print(f"  FAIL  {label}")
                failed += 1

        print(f"\n{passed} passed, {failed} failed")
        print(f"Results JSON: {out}")
        sys.exit(0 if failed == 0 else 1)

    # Normal CLI invocation
    parser = _build_parser()
    args = parser.parse_args()
    run_eval(args)

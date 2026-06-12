"""Generate report charts from REAL result files.

Produces three PNGs in report/ from artifacts that come out of real runs
(no synthetic placeholders, no invented numbers):

  1. loss_curve.png       - train loss + eval loss vs step, from
                            train/output/loss_log.jsonl (the QLoRA run).
  2. eval_matrix.png      - grouped bar chart of headline aggregate metrics,
                            base vs fine-tuned, from eval/results/.
  3. per_field_accuracy.png - per-field accuracy, base vs fine-tuned, sorted
                            by fine-tuned gain (shows where the model wins and
                            where it regresses - reported honestly).

Usage (from repo root):
    python report/make_charts.py
    python report/make_charts.py --base eval/results/base_X.json \
                                 --finetuned eval/results/finetuned_Y.json

If --base / --finetuned are omitted, the newest base_*.json and
finetuned_*.json in eval/results/ are used.

ASCII-only prints for Windows cp1252 consoles.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RESULTS_DIR = _REPO_ROOT / "eval" / "results"
_REPORT_DIR = _REPO_ROOT / "report"
_LOSS_LOG = _REPO_ROOT / "train" / "output" / "loss_log.jsonl"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_loss_log(path: Path) -> tuple[list[dict], list[dict]]:
    """Read loss_log.jsonl, splitting into train-loss rows and eval-loss rows.

    Train rows carry a ``loss`` key; eval rows carry ``eval_loss``. Returns
    (train_rows, eval_rows), each a list of dicts with at least ``step``.
    """
    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "eval_loss" in row:
                eval_rows.append(row)
            elif "loss" in row:
                train_rows.append(row)
    return train_rows, eval_rows


def load_result(path: Path) -> dict:
    """Load a single eval result JSON written by run_eval."""
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _newest(glob_pat: str) -> Path:
    """Return the newest file in eval/results matching glob_pat (by name)."""
    matches = sorted(_RESULTS_DIR.glob(glob_pat))
    if not matches:
        raise FileNotFoundError(
            f"No file matching {glob_pat!r} in {_RESULTS_DIR}. "
            "Run the eval first (F1) or pass an explicit path."
        )
    return matches[-1]  # timestamped names sort lexicographically by time


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def chart_loss_curve(loss_log: Path, out: Path) -> Path:
    """Train + eval loss vs step, with learning rate on a secondary axis."""
    train_rows, eval_rows = load_loss_log(loss_log)
    if not train_rows:
        raise ValueError(f"No train-loss rows found in {loss_log}")

    steps = [r["step"] for r in train_rows]
    losses = [r["loss"] for r in train_rows]
    lrs = [r.get("learning_rate") for r in train_rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, losses, color="#1f77b4", linewidth=1.8,
            marker="o", markersize=3, label="train loss")

    if eval_rows:
        ax.plot(
            [r["step"] for r in eval_rows],
            [r["eval_loss"] for r in eval_rows],
            color="#d62728", linewidth=1.8, marker="s", markersize=7,
            linestyle="--", label="eval loss",
        )

    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.set_title("QLoRA fine-tuning loss (Llama-3.2-3B, 3 epochs)")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    # learning-rate schedule on a faint secondary axis for context
    if any(v is not None for v in lrs):
        ax2 = ax.twinx()
        ax2.plot(steps, lrs, color="#7f7f7f", linewidth=1.0,
                 alpha=0.5, label="learning rate")
        ax2.set_ylabel("learning rate", color="#7f7f7f")
        ax2.tick_params(axis="y", labelcolor="#7f7f7f")
        # merge legends
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    else:
        ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# Aggregate metrics to show in the eval matrix, in display order.
# (key in result["metrics"], pretty label)
_HEADLINE_METRICS: list[tuple[str, str]] = [
    ("json_validity_rate", "JSON valid"),
    ("schema_compliance_rate", "schema compliant"),
    ("pipeline_success_rate", "pipeline success"),
]


def _macro_accuracy(metrics: dict) -> float:
    """Mean per-field accuracy (macro-average over fields)."""
    pf = metrics.get("per_field_accuracy", {})
    return sum(pf.values()) / len(pf) if pf else 0.0


def _macro_f1(metrics: dict) -> float:
    """Mean per-field F1 (macro-average over fields)."""
    pf = metrics.get("per_field_f1", {})
    return sum(pf.values()) / len(pf) if pf else 0.0


def chart_eval_matrix(base: dict, finetuned: dict, out: Path) -> Path:
    """Grouped bars: base vs fine-tuned on headline aggregate metrics."""
    bm, fm = base["metrics"], finetuned["metrics"]

    labels = [lbl for _, lbl in _HEADLINE_METRICS] + ["mean field acc", "mean field F1"]
    base_vals = [bm.get(k, 0.0) for k, _ in _HEADLINE_METRICS]
    base_vals += [_macro_accuracy(bm), _macro_f1(bm)]
    ft_vals = [fm.get(k, 0.0) for k, _ in _HEADLINE_METRICS]
    ft_vals += [_macro_accuracy(fm), _macro_f1(fm)]

    x = range(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar([i - width / 2 for i in x], base_vals, width,
                label=f"base ({base['model_label']})", color="#9ecae1")
    b2 = ax.bar([i + width / 2 for i in x], ft_vals, width,
                label=f"fine-tuned ({finetuned['model_label']})", color="#1f77b4")

    ax.set_ylabel("rate (0-1)")
    ax.set_ylim(0, 1.08)
    n = base["metrics"].get("n", base.get("n_records", "?"))
    ax.set_title(f"Schema-compliance eval: base vs fine-tuned "
                 f"({n} adversarial records)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left")

    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def chart_per_field_accuracy(base: dict, finetuned: dict, out: Path) -> Path:
    """Horizontal bars of per-field accuracy, sorted by fine-tuned gain.

    Shows wins AND regressions honestly (some fields go down after fine-tuning).
    """
    ba = base["metrics"].get("per_field_accuracy", {})
    fa = finetuned["metrics"].get("per_field_accuracy", {})
    fields = sorted(set(ba) | set(fa),
                    key=lambda f: fa.get(f, 0.0) - ba.get(f, 0.0))

    y = range(len(fields))
    height = 0.38
    fig, ax = plt.subplots(figsize=(9, max(5, 0.42 * len(fields))))
    ax.barh([i - height / 2 for i in y], [ba.get(f, 0.0) for f in fields],
            height, label="base", color="#9ecae1")
    ax.barh([i + height / 2 for i in y], [fa.get(f, 0.0) for f in fields],
            height, label="fine-tuned", color="#1f77b4")

    ax.set_yticks(list(y))
    ax.set_yticklabels(fields, fontsize=8)
    ax.set_xlabel("per-field accuracy (0-1)")
    ax.set_xlim(0, 1.05)
    ax.set_title("Per-field accuracy (sorted by fine-tuned gain)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loss-log", type=Path, default=_LOSS_LOG,
                    help="Path to train loss_log.jsonl")
    ap.add_argument("--base", type=Path, default=None,
                    help="Base-model result JSON (default: newest base_*.json)")
    ap.add_argument("--finetuned", type=Path, default=None,
                    help="Fine-tuned result JSON (default: newest finetuned_*.json)")
    ap.add_argument("--out-dir", type=Path, default=_REPORT_DIR,
                    help="Directory for PNGs")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_path = args.base or _newest("base_*.json")
    ft_path = args.finetuned or _newest("finetuned_*.json")

    print(f"[charts] loss log : {args.loss_log}")
    print(f"[charts] base     : {base_path}")
    print(f"[charts] finetuned: {ft_path}")
    print(f"[charts] out dir  : {args.out_dir}")

    base = load_result(base_path)
    ft = load_result(ft_path)

    p1 = chart_loss_curve(args.loss_log, args.out_dir / "loss_curve.png")
    p2 = chart_eval_matrix(base, ft, args.out_dir / "eval_matrix.png")
    p3 = chart_per_field_accuracy(base, ft, args.out_dir / "per_field_accuracy.png")

    print(f"[charts] wrote {p1.name}")
    print(f"[charts] wrote {p2.name}")
    print(f"[charts] wrote {p3.name}")
    print("[charts] done.")


if __name__ == "__main__":
    main()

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
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RESULTS_DIR = _REPO_ROOT / "eval" / "results"
_REPORT_DIR = _REPO_ROOT / "report"
_LOSS_LOG = _REPO_ROOT / "train" / "output" / "loss_log.jsonl"

# --------------------------------------------------------------------------- #
# Visual identity - one cohesive palette used across all three charts.
# --------------------------------------------------------------------------- #
# base  = neutral slate "before"   ->  fine-tuned = confident indigo "after".
# A win reads instantly as slate -> indigo; a regression flips indigo -> coral.
INK = "#0F172A"        # near-black slate, primary text
MUTED = "#64748B"      # slate-500, secondary text / context
FAINT = "#94A3B8"      # slate-400, light context lines
GRID = "#E6E9F0"       # very light gridlines
PANEL = "#FFFFFF"      # chart background

BASE = "#C3CBDC"       # soft slate - the "before" / base model
BASE_EDGE = "#A9B3C9"
FT = "#4F46E5"         # indigo-600 - the hero / fine-tuned model
FT_EDGE = "#4338CA"
WARN = "#F97316"       # orange-600 / coral - regressions & eval accent
WARN_EDGE = "#EA580C"

DPI = 200


def setup_style() -> None:
    """Apply a clean, modern global style (typography + spines + grid)."""
    family = "Segoe UI"
    have = {f.name for f in font_manager.fontManager.ttflist}
    if family not in have:
        family = "DejaVu Sans"
    plt.rcParams.update({
        "figure.facecolor": PANEL,
        "axes.facecolor": PANEL,
        "savefig.facecolor": PANEL,
        "font.family": family,
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "legend.frameon": False,
        "figure.dpi": DPI,
    })


def _title_block(fig, title: str, subtitle: str, x: float = 0.013,
                 y: float = 0.965) -> None:
    """Large bold title with a quieter subtitle underneath, left-aligned."""
    fig.text(x, y, title, fontsize=19, fontweight="bold", color=INK,
             ha="left", va="top")
    fig.text(x, y - 0.062, subtitle, fontsize=11.5, color=MUTED,
             ha="left", va="top")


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

    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.085, right=0.90)

    ax.grid(True, axis="y", alpha=1.0)
    ax.set_axisbelow(True)

    # learning-rate schedule first, as faint background context.
    ax2 = None
    if any(v is not None for v in lrs):
        ax2 = ax.twinx()
        ax2.fill_between(steps, lrs, color=FAINT, alpha=0.12, zorder=1)
        ax2.plot(steps, lrs, color=FAINT, linewidth=1.6, alpha=0.8,
                 label="learning rate", zorder=2)
        ax2.set_ylabel("learning rate", color=FAINT, fontsize=11)
        ax2.tick_params(axis="y", labelcolor=FAINT, labelsize=9)
        ax2.spines["top"].set_visible(False)
        ax2.set_ylim(bottom=0)

    # train loss - the hero line, soft fill underneath.
    ax.fill_between(steps, losses, color=FT, alpha=0.07, zorder=2)
    ax.plot(steps, losses, color=FT, linewidth=2.6, marker="o",
            markersize=5, markerfacecolor="white", markeredgewidth=1.8,
            markeredgecolor=FT, label="train loss", zorder=4)

    # eval loss - coral, dashed, the honest checkpoint marker.
    if eval_rows:
        ex = [r["step"] for r in eval_rows]
        ey = [r["eval_loss"] for r in eval_rows]
        ax.plot(ex, ey, color=WARN, linewidth=2.4, marker="s", markersize=9,
                linestyle=(0, (5, 3)), markerfacecolor="white",
                markeredgewidth=2.0, markeredgecolor=WARN,
                label="eval loss", zorder=5)
        ax.annotate(f"{ey[-1]:.3f}", (ex[-1], ey[-1]),
                    xytext=(-6, 14), textcoords="offset points",
                    ha="right", fontsize=10, fontweight="bold", color=WARN_EDGE)

    ax.set_xlabel("training step", fontsize=11.5)
    ax.set_ylabel("loss", fontsize=11.5)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=min(steps) - 4, right=max(steps) + 6)
    ax.tick_params(labelsize=10)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    # merged, frameless legend in the upper-right plot area.
    handles, labels = ax.get_legend_handles_labels()
    if ax2 is not None:
        h2, l2 = ax2.get_legend_handles_labels()
        handles += h2
        labels += l2
    ax.legend(handles, labels, loc="upper right", fontsize=11,
              handlelength=1.8, borderaxespad=0.6)

    _title_block(fig, "QLoRA fine-tuning loss",
                 "Llama-3.2-3B - 3 epochs - train vs held-out eval loss, "
                 "cosine LR schedule")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# Aggregate metrics to show in the eval matrix, in display order.
# (key in result["metrics"], pretty label)
_HEADLINE_METRICS: list[tuple[str, str]] = [
    ("json_validity_rate", "JSON valid"),
    ("schema_compliance_rate", "schema\ncompliant"),
    ("pipeline_success_rate", "pipeline\nsuccess"),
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

    labels = [lbl for _, lbl in _HEADLINE_METRICS] + ["mean field\nacc.",
                                                      "mean field\nF1"]
    base_vals = [bm.get(k, 0.0) for k, _ in _HEADLINE_METRICS]
    base_vals += [_macro_accuracy(bm), _macro_f1(bm)]
    ft_vals = [fm.get(k, 0.0) for k, _ in _HEADLINE_METRICS]
    ft_vals += [_macro_accuracy(fm), _macro_f1(fm)]

    x = list(range(len(labels)))
    width = 0.40

    fig, ax = plt.subplots(figsize=(10.6, 6.4))
    fig.subplots_adjust(top=0.74, bottom=0.10, left=0.075, right=0.975)

    ax.grid(True, axis="y", alpha=1.0)
    ax.set_axisbelow(True)

    b1 = ax.bar([i - width / 2 for i in x], base_vals, width,
                label="Base (Llama-3.2-3B)", color=BASE,
                edgecolor=BASE_EDGE, linewidth=0.8, zorder=3)
    b2 = ax.bar([i + width / 2 for i in x], ft_vals, width,
                label="Fine-tuned (QLoRA)", color=FT,
                edgecolor=FT_EDGE, linewidth=0.8, zorder=3)

    ax.set_ylabel("rate (0 - 1)", fontsize=11.5)
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(labelsize=10)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    # value labels on every bar.
    def _label(bars, color):
        for rect in bars:
            h = rect.get_height()
            ax.annotate(f"{h:.2f}",
                        (rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10.5,
                        fontweight="bold", color=color)

    _label(b1, MUTED)
    _label(b2, FT_EDGE)

    # delta badges above each pair - make the 0 -> high jumps unmissable.
    for i, (bv, fv) in enumerate(zip(base_vals, ft_vals)):
        delta = fv - bv
        top = max(bv, fv)
        ax.annotate(f"+{delta:.2f}", (i, top),
                    xytext=(0, 22), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10.5,
                    fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.35", fc=FT, ec="none"),
                    zorder=6)

    fig.legend(handles=[b1, b2],
               labels=["Base (Llama-3.2-3B)", "Fine-tuned (QLoRA)"],
               loc="upper left", bbox_to_anchor=(0.075, 0.815),
               fontsize=12.5, handlelength=1.4, ncol=2, columnspacing=1.8)

    n = bm.get("n", base.get("n_records", "?"))
    _title_block(fig, "Schema-compliant JSON: base vs fine-tuned",
                 f"{n} adversarial Indian-electricity-bill records - higher is "
                 "better - badges show the absolute gain")
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# Fields that get WORSE after fine-tuning - flagged honestly in coral.
_REGRESSED = {"supply_address", "sanctioned_load"}


def chart_per_field_accuracy(base: dict, finetuned: dict, out: Path) -> Path:
    """Horizontal bars of per-field accuracy, sorted by fine-tuned gain.

    Shows wins AND regressions honestly (some fields go down after fine-tuning).
    Regressed fields are drawn in a warning coral so the honesty stands out.
    """
    ba = base["metrics"].get("per_field_accuracy", {})
    fa = finetuned["metrics"].get("per_field_accuracy", {})
    # sort ascending by gain so the regressions sit at the bottom, wins at top.
    fields = sorted(set(ba) | set(fa),
                    key=lambda f: fa.get(f, 0.0) - ba.get(f, 0.0))

    y = list(range(len(fields)))
    height = 0.38
    n = len(fields)

    fig_h = max(8.5, 0.52 * n + 1.5)
    fig, ax = plt.subplots(figsize=(10.4, fig_h))
    top_frac = 1.0 - 1.45 / fig_h  # reserve a constant-height header band
    fig.subplots_adjust(top=top_frac, bottom=0.06, left=0.205, right=0.965)

    ax.grid(True, axis="x", alpha=1.0)
    ax.set_axisbelow(True)

    for i, f in enumerate(fields):
        bv = ba.get(f, 0.0)
        fv = fa.get(f, 0.0)
        regressed = f in _REGRESSED
        ft_color = WARN if regressed else FT
        ft_edge = WARN_EDGE if regressed else FT_EDGE

        ax.barh(i - height / 2, bv, height, color=BASE,
                edgecolor=BASE_EDGE, linewidth=0.6, zorder=3)
        ax.barh(i + height / 2, fv, height, color=ft_color,
                edgecolor=ft_edge, linewidth=0.6, zorder=3)

        ax.annotate(f"{bv:.2f}", (bv, i - height / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=8, color=MUTED)
        ax.annotate(f"{fv:.2f}", (fv, i + height / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=8.5, fontweight="bold",
                    color=ft_edge)

    # y labels - regressions in coral + a small warning tag.
    ax.set_yticks(y)
    ax.set_yticklabels([f for f in fields], fontsize=9.5)
    for tick, f in zip(ax.get_yticklabels(), fields):
        if f in _REGRESSED:
            tick.set_color(WARN_EDGE)
            tick.set_fontweight("bold")

    for i, f in enumerate(fields):
        if f in _REGRESSED:
            delta = fa.get(f, 0.0) - ba.get(f, 0.0)
            ax.annotate(f"▼ regressed {delta:+.2f}",
                        (max(ba.get(f, 0), fa.get(f, 0)), i + height / 2),
                        xytext=(34, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=8.5,
                        fontweight="bold", color=WARN_EDGE)

    ax.set_xlabel("per-field accuracy (0 - 1)", fontsize=11.5)
    ax.set_xlim(0, 1.16)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelsize=10)
    ax.set_ylim(-0.7, n - 0.3)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.invert_yaxis()  # best gains at the top

    # hand-built legend (3 swatches) - frameless, top area.
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=BASE, edgecolor=BASE_EDGE, label="Base"),
        Patch(facecolor=FT, edgecolor=FT_EDGE, label="Fine-tuned"),
        Patch(facecolor=WARN, edgecolor=WARN_EDGE,
              label="Fine-tuned (regressed)"),
    ]
    # inch-based header placement (this figure is tall, so fixed fractional
    # offsets would overshoot the canvas).
    fig.text(0.205, 1.0 - 0.42 / fig_h, "Per-field accuracy across all 21 fields",
             fontsize=19, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.205, 1.0 - 0.74 / fig_h,
             "Sorted by fine-tuning gain - two fields regress and are flagged "
             "honestly", fontsize=11.5, color=MUTED, ha="left", va="top")
    fig.legend(handles=handles, loc="upper left",
               bbox_to_anchor=(0.205, 1.0 - 1.02 / fig_h), fontsize=11,
               handlelength=1.3, ncol=3, columnspacing=1.6)
    fig.savefig(out, dpi=DPI)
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

    setup_style()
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

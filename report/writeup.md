# Teaching a 3B model to emit schema-valid JSON, and proving it

**TL;DR** — A 4-bit QLoRA fine-tune of Llama-3.2-3B-Instruct takes JSON-schema
compliance on a hard, held-out set of Indian electricity bills from **0% to 91%**,
and exact-field accuracy from **0.74 to 0.87** (macro-average). The base model of
the same size produces *zero* directly-parseable JSON on this adversarial set.
Every number below traces to a file in `eval/results/`.

---

## The problem

Structured extraction from messy single-niche documents (here: Indian
electricity bills — 15 DISCOMs, inconsistent field labels, multiple date and
currency formats, missing fields) usually gets solved one of two ways:

1. **Prompt a frontier API** and hope it returns valid JSON. Works, but you pay
   per token forever and you're at the mercy of the model's formatting whims.
2. **Write a parser.** Brittle the moment a new layout shows up.

The interesting middle path: fine-tune a *small* open model so it reliably emits
**schema-valid JSON for one niche**, run it self-hosted at zero marginal cost,
and back the structural guarantee with a constrained-decode / repair layer. This
writeup is the proof that the middle path works — not a demo.

The headline is the **methodology and the honest eval**, not a 99% number.

---

## Why a small model

- **Cost.** A 3B adapter runs on commodity GPU at $0 per-token. A metered API
  does not. (Cost math below.)
- **It's one niche.** We don't need a model that can do everything; we need one
  that nails *this* schema. That's exactly what SFT on a few thousand examples
  buys.
- **Structural compliance is learnable.** "Always emit this JSON shape" is a
  narrow, well-specified behavior — the ideal target for a small fine-tune.

---

## Method

**Schema as source of truth.** `schema/bill_schema.py` is a Pydantic v2 model
(7 required + 12 optional fields, cross-field validators). Every other component
imports its field names — nothing is hardcoded twice.

**Synthetic data.** `data/generate_synthetic.py` emits realistic messy bills with
controlled variation (5 layouts, 9 label-synonym sets, 4 date / 5 currency
formats, 4 noise levels). `data/build_dataset.py` produces **1200 train / 150 val**,
plus a deliberately **harder 150-record adversarial test set** (`test_adversarial.jsonl`:
rare unseen synonyms, heavier noise, 60% of optional fields dropped, garbage
prefixes, truncation). Train/test leakage is asserted at build time.

**Training.** `train/train_qlora.py` — Unsloth + QLoRA (4-bit), r=16 / α=32, loss
masked to the JSON response only, 3 epochs. Run on GPU; artifacts in
`train/output/`.

**Inference + enforcement.** `infer/pipeline.py` runs text → model → constrained
decode → Pydantic validate. `infer/constrained_decode.py` repairs near-miss
output (trailing commas, single quotes, truncation, currency/date coercion) and
degrades to a clean structured failure rather than crashing on garbage.

---

## Results

All figures from a single eval run over the **150-record adversarial set**
(`eval/run_eval_gpu.py`, `self_hosted` cost preset).
Sources: `eval/results/base_20260612_110504.json`,
`eval/results/finetuned_20260612_113558.json`.

| Metric | Base (Llama-3.2-3B) | Fine-tuned | Source key |
|---|---|---|---|
| JSON-validity rate | **0.00** | **1.00** | `json_validity_rate` |
| Schema-compliance rate | **0.00** | **0.91** | `schema_compliance_rate` |
| Pipeline success rate | 0.76 | 1.00 | `pipeline_success_rate` |
| Mean field accuracy (macro) | 0.74 | 0.87 | mean of `per_field_accuracy` |
| Mean field F1 (macro) | 0.75 | 0.87 | mean of `per_field_f1` |
| Mean latency / record | 9.8 s | 12.3 s | `mean_latency_ms` |

Two results deserve a plain reading:

- **The base model scores 0.00 on JSON-validity and schema-compliance, yet 0.76
  on pipeline success.** That gap *is* the constrained-decode layer earning its
  keep: the raw base output is never directly parseable, but the repair pass
  recovers a valid object three times out of four. The fine-tune closes the gap
  entirely — its raw output is valid JSON 100% of the time, so the repair layer
  has almost nothing to do.

- **Latency went up, not down** (9.8 s → 12.3 s mean). Honest read: the
  fine-tuned model generates a complete object for every field, while the base
  model frequently bails early into garbage. The fine-tune is more correct, not
  faster, in this run. These numbers are indicative of one run on one GPU, not an
  optimized serving benchmark.

**Charts** (generated from the real artifacts by `report/make_charts.py`):

- `report/loss_curve.png` — train loss 0.255 → 0.052 over 225 steps; eval loss
  flat at 0.079 / 0.079 / 0.078 across the three checkpoints (no overfitting).
- `report/eval_matrix.png` — the table above, as grouped bars.
- `report/per_field_accuracy.png` — per-field accuracy, base vs fine-tuned,
  sorted by gain.

---

## Where it regresses (the honest part)

The fine-tune improves **18 of 21 fields**, is flat on one (`division`, −0.01),
and **materially regresses on two** (`per_field_accuracy`, both result files):

| Field | Base | Fine-tuned | Δ |
|---|---|---|---|
| `supply_address` | 0.69 | **0.03** | −0.66 |
| `sanctioned_load` | 0.81 | **0.24** | −0.57 |

That's a real, large regression and it should not be buried. What we *can*
establish from the data here:

**The obvious explanation is wrong.** The intuitive guess — "these are optional
fields dropped 60% of the time in the adversarial set, so the model
over-emits" — does not survive the null-rate check. Other fields are *more*
often absent and did **not** regress:

| Field | gold null-rate | Δ accuracy |
|---|---|---|
| `subsidy` | 91% | +0.03 |
| `arrears` | 90% | +0.07 |
| `division` | 86% | −0.01 |
| `sanctioned_load` | 81% | **−0.57** |
| `supply_address` | 69% | **−0.66** |

(Null-rates computed over `data/test_adversarial.jsonl`; deltas from the two
result files.) If high null-rate caused the regression, `subsidy` and `arrears`
would be the worst hit. They aren't. So null-rate is **not** the cause.

**Working hypothesis (not yet confirmed).** The two regressed fields are the only
two that are *structurally unusual*:

- `supply_address` is the **only long free-text field**. Its F1 also collapses
  (0.07), meaning near-zero token overlap — a substantive content miss, not a
  formatting-tolerance artifact. A model fine-tuned on a house address format
  tends to "tidy up" addresses (reorder, drop `H.No.`, renormalize the PIN),
  which destroys both exact-match and token overlap.
- `sanctioned_load` is the **only numeric field rendered with a unit suffix**
  (`"9.25 kW"`) and it carries confusable synonyms (`Contract Demand`,
  `Connected Load`, `Sanctioned KW`) — a setup for unit-contaminated values or
  field confusion.

**This is a hypothesis, not a finding.** Distinguishing the three candidate
causes — reformatting vs. hallucination vs. field-confusion — requires the actual
predicted strings, and the current eval runner persists only aggregate metrics
(`eval/run_eval_gpu.py` writes `report.to_dict()`, no per-record output).
Confirming it means adding per-record logging and re-running the eval on GPU,
which is **out of scope for this pass**.

---

## Cost

The fine-tuned model ran with the `self_hosted` preset, so its metered cost in
`eval/results/finetuned_20260612_113558.json` is **$0.00** — it's an adapter on a
3B model you own.

For scale, the same workload **priced under the illustrative API rates in
`eval/metrics.py` (`COST_PRESETS`)**, using the *real* token counts from the
fine-tuned run (`total_input_tokens=41801`, `total_output_tokens=32251` over 150
records):

| Pricing assumption | 150 records | per 1,000 extractions |
|---|---|---|
| Self-hosted (`self_hosted`) | $0.00 | $0.00 |
| `frontier_cheap` ($0.0003/$0.0006 per 1k) | $0.03 | ~$0.21 |
| `frontier_mid` ($0.003/$0.006 per 1k) | $0.32 | ~$2.13 |

These frontier rows are **arithmetic projections from real token counts**, not a
measured frontier run — see Limitations. The point is structural, not the exact
cent: a self-hosted niche model trades a one-time ~66-minute training run
(`train_runtime` = 3983.9 s in `train/output/loss_log.jsonl`) for $0 marginal
cost per extraction thereafter.

---

## Limitations / what is *not* proven here

- **No frontier comparison was actually run.** The eval harness supports a
  `frontier-api` backend, but no API key was supplied for this pass. The cost
  table's frontier rows are projections, and we make **no** accuracy claim
  against a frontier model. The proof here is *base 3B vs. fine-tuned 3B*.
- **Single eval run, single seed.** No variance bars. Numbers are point
  estimates over 150 records.
- **Synthetic data.** The model is proven on synthetic bills generated by our own
  templates. Real-scan OCR noise is a different, harder distribution.
- **Two unresolved field regressions** (`supply_address`, `sanctioned_load`) —
  hypothesized, not root-caused (see above).
- **DPO was scoped out.** SFT + constrained decoding already drives schema
  compliance to 91%/100%; preference optimization on ~1k pairs would be weak and
  was deliberately skipped.

---

## Reproduce

```bash
# local (CPU)
python data/generate_synthetic.py --n 1500 --seed 42
python data/build_dataset.py
python eval/run_eval.py --model mock            # harness smoke test
python report/make_charts.py                    # regenerate the 3 PNGs

# GPU (Colab/Kaggle): training + real eval
python train/train_qlora.py --model llama3 --epochs 3
python eval/run_eval_gpu.py                      # writes base_*.json + finetuned_*.json

# serve
uvicorn api.main:app --port 8000                 # POST /extract
```

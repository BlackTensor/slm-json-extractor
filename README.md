# slm-json-extractor

Fine-tune a small open model (3B–7B) to extract **schema-valid JSON** from Indian
electricity bills, and **prove** with a reproducible eval that it beats its own
base version on structural schema compliance — at a fraction of the cost.

The deliverable is the **methodology and the honest proof**, not a demo app or a
99% headline. On a hard, held-out adversarial set, a 4-bit QLoRA fine-tune of
Llama-3.2-3B-Instruct takes JSON-schema compliance from **0% → 91%** and macro
field accuracy from **0.74 → 0.87**. Full narrative and every traced number live
in [`report/writeup.md`](report/writeup.md).

---

## Repo map

```
schema/
  bill_schema.py          Pydantic v2 model = SINGLE SOURCE OF TRUTH for all fields
data/
  generate_synthetic.py   builds messy synthetic bills + gold JSON
  build_dataset.py        raw → instruction/input/output JSONL + train/val/adversarial split
  train.jsonl             1200 train records      (generated)
  val.jsonl               150 val records         (generated)
  test_adversarial.jsonl  150 hard held-out records (generated)
infer/
  constrained_decode.py   JSON repair + field coercion + schema-enforced decode interface
  pipeline.py             text → model → constrained decode → Pydantic validate
train/
  train_qlora.py          Unsloth + QLoRA (4-bit) trainer — RUNS ON GPU, not here
  output/                 real adapter weights + loss_log.jsonl (from the GPU run)
eval/
  metrics.py              schema-compliance, field accuracy, field-F1, cost, latency
  run_eval.py             CPU driver: mock / hf / frontier-api backends over a JSONL
  run_eval_gpu.py         Colab runner: base vs fine-tuned on one GPU pass
  results/                real result JSONs land here
api/
  main.py                 thin FastAPI POST /extract over the pipeline
report/
  make_charts.py          real loss curve + eval matrix + per-field PNGs
  writeup.md              the narrative — problem, method, eval matrix, limitations
  *.png                   generated charts
```

**The schema is the only source of truth for field names.** Every component
imports `REQUIRED_FIELDS` / `ALL_FIELDS` (and field-type sets) from
`schema/bill_schema.py` — nothing is hardcoded twice.

---

## What runs where

| Local (CPU / this repo)                   | Your GPU (Colab / Kaggle / cloud)        |
|-------------------------------------------|------------------------------------------|
| Synthetic data generation                 | The QLoRA training run (`train_qlora.py`) |
| Dataset build + split                     | Real base-vs-finetuned eval (`run_eval_gpu.py`) |
| Schema + Pydantic validation              |                                          |
| Constrained decode + inference pipeline   |                                          |
| Eval harness (mock backend) + metrics     |                                          |
| Charts from real result files             |                                          |
| FastAPI `/extract` (mock or local model)  |                                          |

The two GPU steps produce artifacts (`train/output/adapter/`,
`train/output/loss_log.jsonl`, `eval/results/base_*.json` +
`finetuned_*.json`) that the local steps consume. Those artifacts from a
real run are already committed, so you can reproduce the charts and writeup
**without a GPU**.

---

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` installs only the CPU-safe stack (pydantic, transformers,
torch, outlines, faker, fastapi, matplotlib). The GPU training deps (unsloth,
trl, bitsandbytes, peft, accelerate, datasets) are intentionally commented out —
install those only on your GPU box; see the header of `train/train_qlora.py`.

Commands below use forward-slash paths. On Windows PowerShell they work as-is;
substitute backslashes only if your shell requires it.

---

## Reproduce — locally (no GPU)

Everything here runs on CPU and regenerates from committed inputs or real
artifacts.

```bash
# 1. Regenerate the synthetic corpus (1500 docs → data/raw/ + gold.jsonl)
python data/generate_synthetic.py --n 1500 --seed 42

# 2. Build the instruction dataset + splits (train / val / adversarial test)
python data/build_dataset.py
#    → data/train.jsonl, data/val.jsonl, data/test_adversarial.jsonl
#    asserts zero train/test leakage and prints counts

# 3. Smoke-test the full eval harness with the mock backend (no weights needed)
python eval/run_eval.py --model mock
#    → eval/results/mock_<timestamp>.json

# 4. Regenerate the charts from the REAL committed result files
python report/make_charts.py
#    → report/loss_curve.png, eval_matrix.png, per_field_accuracy.png
```

Self-tests: most modules run their own checks when executed directly, e.g.
`python schema/bill_schema.py`, `python infer/constrained_decode.py`,
`python infer/pipeline.py`, `python eval/metrics.py`.

---

## Reproduce — GPU (training + real eval)

Zip the whole repo, upload to Colab/Kaggle, unzip, `cd` in, then:

```bash
# 1. Fine-tune (Unsloth + QLoRA, 4-bit). Installs its own GPU deps — see file header.
python train/train_qlora.py --model llama3 --epochs 3
#    → train/output/adapter/ (weights) + train/output/loss_log.jsonl

# 2. Real eval: base vs fine-tuned over the adversarial set, on one GPU pass
python eval/run_eval_gpu.py
#    → eval/results/base_<ts>.json + eval/results/finetuned_<ts>.json
```

Bring those four artifacts back into the repo and re-run
`python report/make_charts.py` to refresh the charts against your own run.

The CPU driver `eval/run_eval.py` can also load a local fine-tuned model
directly: `--model hf --model-path <base> --adapter-path train/output/adapter`.

---

## Serve — `POST /extract`

The API wraps the inference pipeline. It boots with a **mock** backend by default
(no weights required), so the contract is verifiable immediately:

```bash
uvicorn api.main:app --reload --port 8000
```

```bash
curl -s http://127.0.0.1:8000/extract \
     -H "Content-Type: application/json" \
     -d '{"text": "Consumer No: CA-1234567\nDue Date: 15/04/2024\nTotal Amount: Rs. 1,547.50"}'
```

Returns a schema-valid JSON object — HTTP 200 on `ok`/`repaired`, 422 with a
structured error when the model output cannot be parsed/validated. Interactive
docs at `http://127.0.0.1:8000/docs`.

To serve the real local model instead of the mock:

```bash
EXTRACTOR_BACKEND=hf \
EXTRACTOR_MODEL_PATH=unsloth/Llama-3.2-3B-Instruct \
EXTRACTOR_ADAPTER_PATH=train/output/adapter \
uvicorn api.main:app --port 8000
```

---

## Results at a glance

From `eval/results/base_20260612_110504.json` vs
`eval/results/finetuned_20260612_113558.json` (150 adversarial records each):

| Metric                   | Base (Llama-3.2-3B) | Fine-tuned |
|--------------------------|---------------------|------------|
| JSON-validity rate       | 0.00                | 1.00       |
| Schema-compliance rate   | 0.00                | 0.91       |
| Pipeline success rate    | 0.76                | 1.00       |
| Mean field accuracy      | 0.74                | 0.87       |

It is not all up-and-to-the-right: two fields regress (`supply_address`,
`sanctioned_load`) and latency rises. The full honest read — including the
falsified "high null-rate" hypothesis and the cost math — is in
[`report/writeup.md`](report/writeup.md).
```

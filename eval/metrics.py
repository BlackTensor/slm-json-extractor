"""Evaluation metrics for the structured extraction pipeline.

Three levels of measurement:
  1. String-level  — json_valid(), schema_compliant()
  2. Field-level   — field_accuracy(), field_f1()
  3. Batch-level   — evaluate_batch() -> EvalReport

All functions are pure / side-effect-free so they can be unit-tested
independently of any model or I/O.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from pydantic import ValidationError

from schema.bill_schema import (
    ALL_FIELDS,
    DATE_FIELDS,
    FLOAT_FIELDS,
    INT_FIELDS,
    REQUIRED_FIELDS,
    ElectricityBill,
)


# ── String-level ──────────────────────────────────────────────────────────────

def json_valid(raw: str) -> bool:
    """Return True if *raw* parses as JSON (any type)."""
    try:
        json.loads(raw)
        return True
    except (json.JSONDecodeError, ValueError):
        return False


def schema_compliant(raw: str) -> tuple[bool, Optional[dict]]:
    """Try to parse *raw* as JSON then validate against ElectricityBill.

    Returns
    -------
    (True,  parsed_dict)  — valid JSON + passes schema
    (False, None)         — invalid JSON or schema violation
    """
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return False, None
    if not isinstance(data, dict):
        return False, None
    try:
        ElectricityBill(**data)
        return True, data
    except (ValidationError, TypeError):
        return False, None


# ── Field normalization ───────────────────────────────────────────────────────
# Field-type groupings come from the schema (single source of truth).


def _normalize(value: Any, field_name: str) -> Optional[str]:
    """Canonical string representation of a field value for comparison.

    Returns None when value is None (caller decides how to handle).
    """
    if value is None:
        return None
    if field_name in DATE_FIELDS:
        if isinstance(value, date):
            return value.isoformat()
        return str(value).strip()
    if field_name in INT_FIELDS:
        try:
            return str(int(float(str(value))))
        except (ValueError, TypeError):
            return str(value).strip()
    if field_name in FLOAT_FIELDS:
        try:
            return f"{float(str(value)):.2f}"
        except (ValueError, TypeError):
            return str(value).strip()
    # String fields — lowercase + strip for case-insensitive match
    return str(value).strip().lower()


def _fields_equal(pred_val: Any, gold_val: Any, field_name: str) -> bool:
    """Normalized equality check for a single field."""
    pn = _normalize(pred_val, field_name)
    gn = _normalize(gold_val, field_name)
    if pn is None and gn is None:
        return True
    if pn is None or gn is None:
        return False
    if field_name in FLOAT_FIELDS:
        try:
            return abs(float(pn) - float(gn)) < 0.015   # ~1 paise tolerance
        except (ValueError, TypeError):
            pass
    return pn == gn


# ── Token-level F1 ────────────────────────────────────────────────────────────

def _tokenize(s: str) -> list[str]:
    """Lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", s.lower())


def _token_f1(pred_str: str, gold_str: str) -> float:
    """Token-overlap F1 between two strings (SQuAD-style)."""
    pt = _tokenize(pred_str)
    gt = _tokenize(gold_str)
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    pc: dict[str, int] = {}
    for t in pt:
        pc[t] = pc.get(t, 0) + 1
    gc: dict[str, int] = {}
    for t in gt:
        gc[t] = gc.get(t, 0) + 1
    overlap = sum(min(pc.get(t, 0), gc[t]) for t in gc)
    precision = overlap / len(pt)
    recall = overlap / len(gt)
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ── Field-level metrics ───────────────────────────────────────────────────────

def field_accuracy(pred: dict, gold: dict) -> dict[str, bool]:
    """Per-field normalized exact match over all schema fields.

    Both dicts should use the field names from ALL_FIELDS.
    Missing keys are treated as None.
    """
    return {f: _fields_equal(pred.get(f), gold.get(f), f) for f in ALL_FIELDS}


def field_f1(pred: dict, gold: dict) -> dict[str, float]:
    """Per-field token-overlap F1 over all schema fields.

    For None values: (None, None) -> 1.0; one None -> 0.0.
    For non-string fields the normalized string repr is used, so numeric /
    date fields effectively behave as exact-match (short token sets).
    """
    results: dict[str, float] = {}
    for f in ALL_FIELDS:
        pv, gv = pred.get(f), gold.get(f)
        if pv is None and gv is None:
            results[f] = 1.0
        elif pv is None or gv is None:
            results[f] = 0.0
        else:
            results[f] = _token_f1(
                _normalize(pv, f) or "",
                _normalize(gv, f) or "",
            )
    return results


# ── Cost estimation ───────────────────────────────────────────────────────────

COST_PRESETS: dict[str, dict[str, float]] = {
    "self_hosted":    {"input_per_1k": 0.0,    "output_per_1k": 0.0},
    "frontier_cheap": {"input_per_1k": 0.0003, "output_per_1k": 0.0006},
    "frontier_mid":   {"input_per_1k": 0.003,  "output_per_1k": 0.006},
}


def estimate_cost(
    total_input_tokens: int,
    total_output_tokens: int,
    preset: str = "frontier_cheap",
    custom_input_per_1k: float | None = None,
    custom_output_per_1k: float | None = None,
) -> float:
    """Estimated total cost in USD given token counts and a pricing preset."""
    p = COST_PRESETS.get(preset, COST_PRESETS["frontier_cheap"])
    inp_rate = custom_input_per_1k if custom_input_per_1k is not None else p["input_per_1k"]
    out_rate = custom_output_per_1k if custom_output_per_1k is not None else p["output_per_1k"]
    return (total_input_tokens / 1000) * inp_rate + (total_output_tokens / 1000) * out_rate


# ── Batch evaluation ──────────────────────────────────────────────────────────

@dataclass
class EvalRecord:
    """One (model output, gold) pair for batch evaluation.

    ``raw_output`` is the verbatim model string — used for the *model-only*
    measures (json_validity_rate, schema_compliance_rate). ``pred`` is the
    pipeline's repaired+validated dict (``DecodeResult.data``, ``None`` on
    decode failure) — used for field-level accuracy/F1 and pipeline_success_rate.
    """
    doc_id: str
    raw_output: str       # raw text from model
    gold: dict            # schema-valid gold dict (dates as "YYYY-MM-DD" strings)
    pred: dict | None = None  # repaired/validated output; None when decode failed
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class EvalReport:
    """Aggregated metrics over a batch of EvalRecords."""
    n: int
    json_validity_rate: float          # raw model output parses as JSON
    schema_compliance_rate: float      # raw model output validates against schema
    pipeline_success_rate: float       # repaired output recovered a valid dict
    per_field_accuracy: dict[str, float]   # field -> fraction correct (repaired pred)
    per_field_f1: dict[str, float]         # field -> mean token-F1 (repaired pred)
    mean_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    estimated_cost_usd: float
    cost_preset: str = "frontier_cheap"

    def summary(self) -> str:
        req = {f: v for f, v in self.per_field_accuracy.items() if f in REQUIRED_FIELDS}
        opt = {f: v for f, v in self.per_field_accuracy.items() if f not in REQUIRED_FIELDS}
        opt_line = (
            f"optional_field_acc (mean)={sum(opt.values()) / len(opt):.3f}"
            if opt else "optional_field_acc=n/a"
        )
        return "\n".join([
            f"n={self.n}",
            f"json_valid={self.json_validity_rate:.3f}  "
            f"schema_ok={self.schema_compliance_rate:.3f}  "
            f"pipeline_ok={self.pipeline_success_rate:.3f}",
            f"required_field_acc (mean)={sum(req.values()) / len(req):.3f}",
            opt_line,
            f"mean_latency={self.mean_latency_ms:.1f}ms  "
            f"p95={self.p95_latency_ms:.1f}ms",
            f"tokens in={self.total_input_tokens} out={self.total_output_tokens}",
            f"est_cost=${self.estimated_cost_usd:.4f} ({self.cost_preset})",
        ])

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "json_validity_rate": self.json_validity_rate,
            "schema_compliance_rate": self.schema_compliance_rate,
            "pipeline_success_rate": self.pipeline_success_rate,
            "per_field_accuracy": self.per_field_accuracy,
            "per_field_f1": self.per_field_f1,
            "mean_latency_ms": self.mean_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "cost_preset": self.cost_preset,
        }


def evaluate_batch(
    records: list[EvalRecord],
    cost_preset: str = "frontier_cheap",
    custom_input_per_1k: float | None = None,
    custom_output_per_1k: float | None = None,
) -> EvalReport:
    """Aggregate evaluation metrics over a list of EvalRecords."""
    if not records:
        raise ValueError("records must be non-empty")

    n = len(records)
    json_hits = 0
    schema_hits = 0
    pipeline_hits = 0
    field_acc_sums: dict[str, float] = {f: 0.0 for f in ALL_FIELDS}
    field_f1_sums: dict[str, float] = {f: 0.0 for f in ALL_FIELDS}
    latencies: list[float] = []
    total_in = 0
    total_out = 0

    for rec in records:
        latencies.append(rec.latency_ms)
        total_in += rec.input_tokens
        total_out += rec.output_tokens

        # Model-only measures: computed on the verbatim model output.
        if json_valid(rec.raw_output):
            json_hits += 1
        compliant, _ = schema_compliant(rec.raw_output)
        if compliant:
            schema_hits += 1

        # Pipeline measures: computed on the repaired/validated output.
        if rec.pred is not None:
            pipeline_hits += 1
        pred_dict = rec.pred if rec.pred is not None else {}
        acc = field_accuracy(pred_dict, rec.gold)
        f1s = field_f1(pred_dict, rec.gold)
        for f in ALL_FIELDS:
            field_acc_sums[f] += float(acc[f])
            field_f1_sums[f] += f1s[f]

    latencies_sorted = sorted(latencies)
    p95_idx = max(0, int(0.95 * n) - 1)

    cost = estimate_cost(
        total_in, total_out,
        preset=cost_preset,
        custom_input_per_1k=custom_input_per_1k,
        custom_output_per_1k=custom_output_per_1k,
    )

    return EvalReport(
        n=n,
        json_validity_rate=json_hits / n,
        schema_compliance_rate=schema_hits / n,
        pipeline_success_rate=pipeline_hits / n,
        per_field_accuracy={f: field_acc_sums[f] / n for f in ALL_FIELDS},
        per_field_f1={f: field_f1_sums[f] / n for f in ALL_FIELDS},
        mean_latency_ms=sum(latencies) / n,
        p95_latency_ms=latencies_sorted[p95_idx],
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        estimated_cost_usd=cost,
        cost_preset=cost_preset,
    )


# ── Self-tests ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import math

    _GOLD = {
        "consumer_number": "CA-123456",
        "consumer_name": "Ramesh Kumar",
        "billing_period_from": "2024-03-01",
        "billing_period_to": "2024-03-31",
        "due_date": "2024-04-15",
        "units_consumed": 210,
        "total_amount_due": 1547.50,
    }
    _GOLD_JSON = json.dumps(_GOLD)

    passed = 0
    failed = 0

    def check(label: str, condition: bool) -> None:
        global passed, failed
        if condition:
            print(f"  PASS  {label}")
            passed += 1
        else:
            print(f"  FAIL  {label}")
            failed += 1

    # ── 1. json_valid ────────────────────────────────────────────────────────
    print("\n[1] json_valid")
    check("valid JSON dict",        json_valid(_GOLD_JSON))
    check("plain text -> False",    not json_valid("not json at all"))
    check("empty string -> False",  not json_valid(""))
    check("unquoted value -> False", not json_valid('{"key": value}'))

    # ── 2. schema_compliant ──────────────────────────────────────────────────
    print("\n[2] schema_compliant")
    ok, parsed = schema_compliant(_GOLD_JSON)
    check("valid bill -> True",     ok and parsed is not None)

    bad_period = dict(_GOLD, billing_period_from="2024-04-01",
                      billing_period_to="2024-03-01")
    ok2, p2 = schema_compliant(json.dumps(bad_period))
    check("reversed period -> False", not ok2 and p2 is None)

    ok3, p3 = schema_compliant("this is not json")
    check("bad JSON -> False",      not ok3 and p3 is None)

    # ── 3. field_accuracy ───────────────────────────────────────────────────
    print("\n[3] field_accuracy")
    acc = field_accuracy(_GOLD, _GOLD)
    check("perfect match: required all True",
          all(acc[f] for f in REQUIRED_FIELDS))
    check("perfect match: optional None/None -> True",
          acc["discom_name"] is True)

    acc2 = field_accuracy(dict(_GOLD, consumer_name="Wrong Name"), _GOLD)
    check("wrong consumer_name -> False",       not acc2["consumer_name"])
    check("other required fields unaffected",   acc2["consumer_number"])

    check("pred has discom, gold None -> False",
          not field_accuracy(dict(_GOLD, discom_name="MSEDCL"), _GOLD)["discom_name"])
    check("pred None, gold has discom -> False",
          not field_accuracy(_GOLD, dict(_GOLD, discom_name="MSEDCL"))["discom_name"])

    acc5 = field_accuracy(dict(_GOLD, total_amount_due=1547.504), _GOLD)
    check("float diff <0.015 -> True",  acc5["total_amount_due"])
    acc6 = field_accuracy(dict(_GOLD, total_amount_due=1600.0), _GOLD)
    check("float diff >0.015 -> False", not acc6["total_amount_due"])

    # ── 4. field_f1 / _token_f1 ─────────────────────────────────────────────
    print("\n[4] field_f1 / _token_f1")
    # "Ramesh Kumar" vs "Ramesh Kumar Singh"
    # pred=[ramesh,kumar], gold=[ramesh,kumar,singh]
    # overlap=2, P=1.0, R=2/3, F1=0.8
    f1_val = _token_f1("Ramesh Kumar", "Ramesh Kumar Singh")
    check(f"partial name F1 ~0.800 (got {f1_val:.3f})",
          math.isclose(f1_val, 0.8, abs_tol=1e-6))
    check("identical -> 1.0",       math.isclose(_token_f1("210", "210"), 1.0))
    check("empty/empty -> 1.0",     math.isclose(_token_f1("", ""), 1.0))
    check("empty/token -> 0.0",     math.isclose(_token_f1("", "foo"), 0.0))
    check("token/empty -> 0.0",     math.isclose(_token_f1("foo", ""), 0.0))

    f1s = field_f1(_GOLD, _GOLD)
    check("field_f1 perfect: required all 1.0",
          all(math.isclose(f1s[f], 1.0) for f in REQUIRED_FIELDS))
    check("field_f1 optional None/None -> 1.0",
          math.isclose(f1s["discom_name"], 1.0))

    # ── 5. estimate_cost ─────────────────────────────────────────────────────
    print("\n[5] estimate_cost")
    # 1000/1000 * 0.0003 + 500/1000 * 0.0006 = 0.0003 + 0.0003 = 0.0006
    cost_val = estimate_cost(1000, 500, preset="frontier_cheap")
    check(f"frontier_cheap 1k+0.5k = $0.0006 (got {cost_val:.6f})",
          math.isclose(cost_val, 0.0006, rel_tol=1e-6))
    check("self_hosted = $0.0",
          math.isclose(estimate_cost(100_000, 50_000, preset="self_hosted"), 0.0))

    # ── 6. evaluate_batch ────────────────────────────────────────────────────
    print("\n[6] evaluate_batch")
    records = [
        EvalRecord(
            doc_id="r1",
            raw_output=_GOLD_JSON,           # perfect match
            pred=dict(_GOLD),                # decode recovered a valid dict
            gold=_GOLD,
            latency_ms=120.0,
            input_tokens=500,
            output_tokens=150,
        ),
        EvalRecord(
            doc_id="r2",
            raw_output="not json at all",    # invalid JSON
            pred=None,                       # decode failed
            gold=_GOLD,
            latency_ms=80.0,
            input_tokens=480,
            output_tokens=10,
        ),
        EvalRecord(
            doc_id="r3",
            raw_output=json.dumps(           # valid JSON, schema violation
                dict(_GOLD, billing_period_from="2024-04-01",
                     billing_period_to="2024-03-01")
            ),
            pred=None,                       # decode failed (schema violation)
            gold=_GOLD,
            latency_ms=100.0,
            input_tokens=510,
            output_tokens=140,
        ),
    ]
    report = evaluate_batch(records, cost_preset="frontier_cheap")

    check("n=3",                      report.n == 3)
    check("json_valid=0.667",         math.isclose(report.json_validity_rate,    2/3, abs_tol=1e-6))
    check("schema_compliance=0.333",  math.isclose(report.schema_compliance_rate, 1/3, abs_tol=1e-6))
    check("pipeline_success=0.333",   math.isclose(report.pipeline_success_rate,  1/3, abs_tol=1e-6))
    check("mean_latency=100ms",       math.isclose(report.mean_latency_ms, 100.0))
    check("total_input=1490",         report.total_input_tokens == 1490)

    # r1 correct (pred), r2/r3 decode failed → empty pred → 1/3 each
    for f in REQUIRED_FIELDS:
        check(f"required acc[{f}]=0.333",
              math.isclose(report.per_field_accuracy[f], 1/3, abs_tol=1e-6))

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
    print("\nSample EvalReport.summary():")
    print(report.summary())

    if failed:
        sys.exit(1)

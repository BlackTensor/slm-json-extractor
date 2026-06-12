"""Schema-enforced JSON extraction and repair for model outputs.

Two mechanisms
--------------
1. Post-hoc repair (always available, CPU-only):
       result = repair_to_schema(raw_text)   -> DecodeResult

2. Constrained generation (optional, needs outlines + GPU):
       gen_fn = build_outlines_generator(hf_model, tokenizer)
       data   = gen_fn(prompt)               -> validated dict, or None if unavailable

Repair pipeline
---------------
    raw_text
        → strip preamble / markdown fences    (extract JSON block)
        → json.loads with up to 4 fix passes  (trailing commas, quotes, truncation)
        → validate against ElectricityBill
        → if invalid: coerce field types      (dates, floats, ints)
        → re-validate
        → DecodeResult(status, data, error, raw)
        Never raises under any input.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema.bill_schema import (
    DATE_FIELDS,
    FLOAT_FIELDS,
    INT_FIELDS,
    ElectricityBill,
)


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass
class DecodeResult:
    """Outcome of a single repair attempt."""

    status: Literal["ok", "repaired", "failed"]
    data: dict | None  # validated schema dict (dates as ISO strings); None on failure
    error: str | None  # None on success
    raw: str           # original model output, verbatim

    def ok(self) -> bool:
        """True when a schema-valid dict was recovered (ok or repaired)."""
        return self.status in ("ok", "repaired")


# ── JSON block extraction ─────────────────────────────────────────────────────

_MD_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)
_BRACE_SPAN_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json_block(text: str) -> str:
    """Return the JSON object portion of a (possibly) noisy model output."""
    m = _MD_FENCE_RE.search(text)
    if m:
        return m.group(1)
    m = _BRACE_SPAN_RE.search(text)
    if m:
        return m.group(0)
    return text.strip()


# ── JSON parse with progressive repairs ──────────────────────────────────────

_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_SINGLE_QUOTE_RE = re.compile(r"(?<!\\)'([^']*)'")


def _close_truncated(text: str) -> str:
    """Append missing closing `]`/`}` chars to truncated JSON."""
    text = _TRAILING_COMMA_RE.sub(r"\1", text.rstrip().rstrip(","))
    text += "]" * max(text.count("[") - text.count("]"), 0)
    text += "}" * max(text.count("{") - text.count("}"), 0)
    return text


def _try_parse(text: str) -> dict | None:
    """Attempt json.loads with up to four progressive repair passes."""
    candidates = (
        text,                                                        # pass 0: raw
        _TRAILING_COMMA_RE.sub(r"\1", text),                        # pass 1: trailing commas
        _SINGLE_QUOTE_RE.sub(r'"\1"',                               # pass 2: quotes + commas
                             _TRAILING_COMMA_RE.sub(r"\1", text)),
        _close_truncated(text),                                      # pass 3: close truncated
    )
    for candidate in candidates:
        try:
            result = json.loads(candidate)
            if isinstance(result, dict):
                return result
        except (json.JSONDecodeError, ValueError):
            continue
    return None


# ── Field-type coercion ───────────────────────────────────────────────────────

_DATE_FMTS = (
    "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y",
    "%d.%m.%Y", "%B %d, %Y", "%d %B %Y", "%b %d, %Y",
)

_CURRENCY_PREFIX_RE = re.compile(r"^(Rs\.?\s*|INR\s*|₹\s*|₨\s*)", re.IGNORECASE)


def _coerce_date(v: Any) -> str | None:
    if not isinstance(v, str) or not v.strip():
        return None
    for fmt in _DATE_FMTS:
        try:
            return datetime.strptime(v.strip(), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _coerce_float(v: Any) -> float | None:
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = _CURRENCY_PREFIX_RE.sub("", v.strip())  # strip "Rs.", "INR", "₹"
        s = s.replace(",", "").rstrip("/-").strip()  # strip commas and trailing /-
        if s and s not in (".", "-"):
            try:
                return float(s)
            except ValueError:
                pass
    return None


def _coerce_int(v: Any) -> int | None:
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    if isinstance(v, str):
        try:
            return int(float(v.strip().replace(",", "")))
        except ValueError:
            pass
    return None


def _coerce_fields(raw: dict) -> dict:
    """Best-effort type coercion for all known schema fields; never overwrites with None."""
    out = dict(raw)
    for field in DATE_FIELDS:
        if out.get(field) is not None:
            coerced = _coerce_date(out[field])
            if coerced is not None:
                out[field] = coerced
    for field in FLOAT_FIELDS:
        if out.get(field) is not None:
            coerced = _coerce_float(out[field])
            if coerced is not None:
                out[field] = coerced
    for field in INT_FIELDS:
        if out.get(field) is not None:
            coerced = _coerce_int(out[field])
            if coerced is not None:
                out[field] = coerced
    return out


# ── Main repair pipeline ──────────────────────────────────────────────────────

def repair_to_schema(raw_text: str) -> DecodeResult:
    """
    Extract, parse, coerce, and validate model output against ElectricityBill.

    Returns a DecodeResult — never raises regardless of input.
    """
    try:
        block = _extract_json_block(raw_text)
        parsed = _try_parse(block)

        if parsed is None:
            return DecodeResult(
                status="failed",
                data=None,
                error=f"Could not parse JSON (input len={len(raw_text)})",
                raw=raw_text,
            )

        # Pass 1: validate the parsed dict as-is
        try:
            bill = ElectricityBill(**parsed)
            return DecodeResult(
                status="ok",
                data=bill.model_dump(mode="json"),
                error=None,
                raw=raw_text,
            )
        except (ValidationError, TypeError):
            pass

        # Pass 2: coerce field types, then re-validate
        coerced = _coerce_fields(parsed)
        try:
            bill = ElectricityBill(**coerced)
            return DecodeResult(
                status="repaired",
                data=bill.model_dump(mode="json"),
                error=None,
                raw=raw_text,
            )
        except (ValidationError, TypeError) as exc:
            return DecodeResult(
                status="failed",
                data=None,
                error=str(exc),
                raw=raw_text,
            )

    except Exception as exc:  # noqa: BLE001  — guarantee no caller crash
        return DecodeResult(
            status="failed",
            data=None,
            error=f"Unexpected repair-pipeline error: {exc}",
            raw=raw_text,
        )


# ── Constrained generation wrapper (outlines, optional) ───────────────────────

def build_outlines_generator(
    model: Any,
    tokenizer: Any = None,
    max_tokens: int = 512,
) -> Callable[[str], dict] | None:
    """
    Build an outlines JSON-constrained generator for ElectricityBill.

    Args:
        model:      HuggingFace model or an already-wrapped outlines model.
        tokenizer:  Required when passing a raw HuggingFace model.
        max_tokens: Token budget per generation call.

    Returns:
        Callable[[str], dict] that always returns a schema-valid dict, or
        None if outlines is not installed.

    Notes:
        Outlines constrains the token logits during sampling so the model
        can only emit tokens consistent with ElectricityBill's JSON schema —
        eliminating the need for post-hoc repair on the constrained path.
        Use repair_to_schema() as fallback when outlines is unavailable.
    """
    try:
        import outlines
        import outlines.generate
        import outlines.models as om

        # Wrap a raw HF model if needed
        if hasattr(model, "config"):
            if tokenizer is None:
                raise ValueError("tokenizer is required when passing a HuggingFace model")
            outlines_model = om.Transformers(model, tokenizer)
        else:
            outlines_model = model

        generator = outlines.generate.json(outlines_model, ElectricityBill)

        def _constrained(prompt: str) -> dict:
            result = generator(prompt, max_tokens=max_tokens)
            if hasattr(result, "model_dump"):
                return result.model_dump(mode="json")
            return dict(result)

        return _constrained

    except ImportError:
        return None


# ── Self-test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _BASE = {
        "consumer_number": "CA-1234567", "consumer_name": "Ramesh Kumar",
        "discom_name": "MSEDCL", "division": None, "supply_address": None,
        "meter_number": "M1234567", "previous_reading": 4500,
        "current_reading": 4710, "units_consumed": 210,
        "tariff_category": "LT-1 Domestic", "sanctioned_load": None,
        "billing_period_from": "2024-03-01", "billing_period_to": "2024-03-31",
        "due_date": "2024-04-15", "energy_charges": 1200.0, "fixed_charges": 200.0,
        "electricity_duty": 147.5, "other_charges": None, "arrears": None,
        "subsidy": None, "total_amount_due": 1547.5,
    }

    _CASES: list[tuple[str, str, str]] = [
        ("Perfect JSON",
         "ok",
         json.dumps(_BASE)),

        ("Markdown fenced",
         "ok",
         "```json\n" + json.dumps({**_BASE, "consumer_number": "CA-0001"}) + "\n```"),

        ("Preamble text",
         "ok",
         "Sure! Here is the result:\n" + json.dumps({**_BASE, "consumer_number": "CA-0002"})),

        ("Trailing comma",
         "ok",
         json.dumps({**_BASE, "consumer_number": "CA-0003"})[:-1] + ",}"),

        ("Wrong date + currency string",
         "repaired",
         json.dumps({**_BASE,
                     "consumer_number": "CA-0004",
                     "billing_period_from": "01/03/2024",
                     "billing_period_to": "31/03/2024",
                     "due_date": "15/04/2024",
                     "energy_charges": "Rs. 1,200.00"})),

        ("Truncated JSON",
         "failed",
         '{"consumer_number":"CA-0005","consumer_name":"Priya","billing_period_from":"2024-01-01"'),

        ("Invalid amount (ge=0)",
         "failed",
         json.dumps({**_BASE, "consumer_number": "CA-0006", "total_amount_due": -99.0})),

        ("Complete garbage",
         "failed",
         "I cannot extract anything from this document."),

        ("Broken period order",
         "failed",
         json.dumps({**_BASE, "consumer_number": "CA-0007",
                     "billing_period_from": "2024-04-01",
                     "billing_period_to": "2024-03-01"})),
    ]

    print("constrained_decode.py — self-test")
    print("=" * 52)
    all_passed = True
    for desc, expected, raw in _CASES:
        result = repair_to_schema(raw)
        mark = "PASS" if result.status == expected else "FAIL"
        if mark == "FAIL":
            all_passed = False
        detail = (
            f"total={result.data.get('total_amount_due')}"
            if result.ok() else (result.error or "")[:60]
        )
        print(f"[{mark}] [{result.status.upper():8s}] {desc}")
        if mark == "FAIL":
            print(f"       expected={expected}, got={result.status}  |  {detail}")
    print("=" * 52)
    if all_passed:
        print("All cases passed. No crashes.")
    else:
        print("Some cases did not match expected status — see above.")
        raise SystemExit(1)

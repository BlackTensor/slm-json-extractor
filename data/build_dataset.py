"""Convert raw docs + gold JSON into instruction/input/output JSONL splits.

Usage
-----
    python data/build_dataset.py

Outputs
-------
    data/train.jsonl              1,200 examples (from data/raw/)
    data/val.jsonl                  150 examples (from data/raw/)
    data/test_adversarial.jsonl     150 adversarial examples (fresh generation,
                                    seed 999; zero doc-ID overlap with train/val)

Each line
---------
    {"instruction": "...", "input": "<bill text>", "output": "<gold JSON>", "doc_id": "..."}

Adversarial properties
----------------------
    - Rare/latter-half synonyms for every field label
    - Noise levels 2–3 only (never clean)
    - 60% chance each non-essential optional field is dropped from text + gold
    - ~15% of docs get a garbage prefix; ~10% get truncated
"""

from __future__ import annotations

import json
import random
import sys
from datetime import date
from pathlib import Path

from faker import Faker
from pydantic import ValidationError
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_DATA_DIR))

from schema.bill_schema import ElectricityBill
from generate_synthetic import (
    SYNONYMS,
    _apply_noise,
    _fmt_currency,
    _fmt_date,
    _generate_gold_fields,
)
# Instruction text is owned by infer/pipeline.py (single source of truth) so the
# dataset is built with exactly the prompt used at inference and training time.
from infer.pipeline import EXTRACTION_INSTRUCTION as INSTRUCTION

# ── Field order for serialising the gold output dict ───────────────────────────

_FIELD_ORDER = list(ElectricityBill.model_fields.keys())

# ── Data loading ──────────────────────────────────────────────────────────────

def _load_raw(raw_dir: Path) -> list[tuple[str, str, dict]]:
    """Return list of (doc_id, bill_text, gold_fields) from raw_dir."""
    records: list[tuple[str, str, dict]] = []
    with (raw_dir / "gold.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            entry = json.loads(line)
            doc_id = entry["doc_id"]
            text = (raw_dir / f"{doc_id}.txt").read_text(encoding="utf-8")
            records.append((doc_id, text, entry["fields"]))
    return records


def _to_record(doc_id: str, bill_text: str, gold: dict) -> dict:
    """Wrap a single example into the instruction/input/output format."""
    ordered = {k: gold.get(k) for k in _FIELD_ORDER}
    return {
        "instruction": INSTRUCTION,
        "input": bill_text,
        "output": json.dumps(ordered, ensure_ascii=False),
        "doc_id": doc_id,
    }


# ── Adversarial generation ────────────────────────────────────────────────────

def _rare_lbl(field: str, rng: random.Random) -> str:
    """Pick from the latter half of a field's synonym list (less-common variants)."""
    choices = SYNONYMS.get(field, [field])
    rare = choices[len(choices) // 2:] or choices
    return rng.choice(rare)


def _c(v: float | None, rng: random.Random) -> str:
    return _fmt_currency(v, rng) if v is not None else ""


def _d(v: date | None, rng: random.Random) -> str:
    return _fmt_date(v, rng) if v is not None else ""


def _drop_optional(fields: dict, rng: random.Random) -> dict:
    """60% chance to null-out each droppable optional field (text + gold)."""
    droppable = [
        "discom_name", "division", "supply_address", "tariff_category",
        "sanctioned_load", "other_charges", "arrears", "subsidy",
    ]
    out = dict(fields)
    for fld in droppable:
        if out.get(fld) is not None and rng.random() < 0.60:
            out[fld] = None
    return out


def _render_adversarial(f: dict, rng: random.Random) -> str:
    """Compact renderer using rare synonyms — the hardest layout to parse."""
    sep = rng.choice([" | ", "  ", " , "])
    header = [
        f"{_rare_lbl('consumer_number', rng)}: {f['consumer_number']}",
        f"{_rare_lbl('consumer_name', rng)}: {f['consumer_name']}",
    ]
    if f.get("discom_name"):
        header.insert(0, f["discom_name"])
    if f.get("meter_number"):
        header.append(f"{_rare_lbl('meter_number', rng)}: {f['meter_number']}")
    if f.get("tariff_category"):
        header.append(f"Cat: {f['tariff_category']}")

    period = (
        f"Period: {_d(f['billing_period_from'], rng)} "
        f"to {_d(f['billing_period_to'], rng)}"
    )
    reading = (
        f"Prev:{f['previous_reading']}  "
        f"Curr:{f['current_reading']}  "
        f"{_rare_lbl('units_consumed', rng)}:{f['units_consumed']}"
    )
    charges = [
        f"{_rare_lbl('energy_charges', rng)}:{_c(f['energy_charges'], rng)}",
        f"{_rare_lbl('fixed_charges', rng)}:{_c(f['fixed_charges'], rng)}",
        f"{_rare_lbl('electricity_duty', rng)}:{_c(f['electricity_duty'], rng)}",
    ]
    if f.get("other_charges") is not None:
        charges.append(f"{_rare_lbl('other_charges', rng)}:{_c(f['other_charges'], rng)}")
    if f.get("arrears") is not None:
        charges.append(f"{_rare_lbl('arrears', rng)}:{_c(f['arrears'], rng)}")
    if f.get("subsidy") is not None:
        charges.append(f"{_rare_lbl('subsidy', rng)}:{_c(f['subsidy'], rng)}")
    charges += [
        f"{_rare_lbl('total_amount_due', rng)}:{_c(f['total_amount_due'], rng)}",
        f"{_rare_lbl('due_date', rng)}:{_d(f['due_date'], rng)}",
    ]
    text = "\n".join([sep.join(header), period, reading, sep.join(charges)])

    # Garbage prefix (~15%)
    if rng.random() < 0.15:
        text = rng.choice([
            "** DUPLICATE COPY **\n",
            "--- PAGE 2 ---\n",
            "REF: PREV BILL\n",
            "SCANNED DOCUMENT\n",
        ]) + text

    # Truncation (~10%)
    if rng.random() < 0.10:
        lines = text.split("\n")
        cut = max(1, int(len(lines) * 0.65))
        text = "\n".join(lines[:cut]) + "\n[TRUNCATED]"

    return text


def generate_adversarial(n: int = 150, seed: int = 999) -> list[tuple[str, str, dict]]:
    """Generate n adversarial (doc_id, text, gold) triples with IDs adv_XXXX."""
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)

    results: list[tuple[str, str, dict]] = []
    skipped = 0

    pbar = tqdm(total=n, desc="Generating adversarial examples")
    while len(results) < n:
        raw = _generate_gold_fields(rng, fake)
        fields = _drop_optional(raw, rng)

        gold = {
            k: (v.isoformat() if isinstance(v, date) else v)
            for k, v in fields.items()
        }
        try:
            ElectricityBill(**gold)
        except ValidationError:
            skipped += 1
            continue

        noise = rng.choices([2, 3], weights=[6, 4])[0]
        text = _render_adversarial(fields, rng)
        text = _apply_noise(text, noise, rng)

        doc_id = f"adv_{len(results):04d}"
        results.append((doc_id, text, gold))
        pbar.update(1)

    pbar.close()
    if skipped:
        print(f"  [adversarial] {skipped} attempts skipped (validation failure)")
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    raw_dir = _REPO_ROOT / "data" / "raw"
    out_dir = _REPO_ROOT / "data"

    print("Loading raw docs from data/raw/ ...")
    all_records = _load_raw(raw_dir)
    print(f"  Loaded {len(all_records)} records")

    # Deterministic shuffle then split
    rng = random.Random(0)
    rng.shuffle(all_records)

    train_records = all_records[:1200]
    val_records = all_records[1200:1350]
    # all_records[1350:] are not used; adversarial test is fresh generation

    print("\nGenerating adversarial test set (150 examples, seed=999) ...")
    adv_records = generate_adversarial(n=150, seed=999)

    # ── Leakage check ──────────────────────────────────────────────────────
    train_ids = {r[0] for r in train_records}
    val_ids = {r[0] for r in val_records}
    adv_ids = {r[0] for r in adv_records}

    assert train_ids.isdisjoint(val_ids), \
        f"LEAKAGE: {len(train_ids & val_ids)} IDs shared between train and val"
    assert train_ids.isdisjoint(adv_ids), \
        f"LEAKAGE: {len(train_ids & adv_ids)} IDs shared between train and test_adversarial"
    assert val_ids.isdisjoint(adv_ids), \
        f"LEAKAGE: {len(val_ids & adv_ids)} IDs shared between val and test_adversarial"
    print("\n  Leakage check: no ID overlap across all three splits (asserted OK)")

    # ── Write JSONL files ──────────────────────────────────────────────────
    splits = [
        ("train.jsonl", train_records),
        ("val.jsonl", val_records),
        ("test_adversarial.jsonl", adv_records),
    ]
    print()
    for fname, records in splits:
        out_path = out_dir / fname
        with out_path.open("w", encoding="utf-8") as fh:
            for doc_id, text, gold in tqdm(records, desc=f"Writing {fname}"):
                fh.write(json.dumps(_to_record(doc_id, text, gold), ensure_ascii=False) + "\n")
        print(f"  {out_path.name}: {len(records)} examples")

    print("\nSplit summary:")
    print(f"  train.jsonl            : {len(train_records):>5} examples")
    print(f"  val.jsonl              : {len(val_records):>5} examples")
    print(f"  test_adversarial.jsonl : {len(adv_records):>5} examples")
    print(f"  ID overlap (all pairs) : 0 (asserted)")


if __name__ == "__main__":
    main()

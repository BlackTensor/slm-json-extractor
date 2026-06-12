"""Generate realistic messy electricity bill documents paired with gold JSON.

Usage
-----
    python data/generate_synthetic.py --n 1500 --seed 42 --out-dir data/raw

Outputs
-------
    data/raw/doc_XXXX.txt   one messy bill text per document
    data/raw/gold.jsonl     {"doc_id": "doc_XXXX", "fields": {...}} per line;
                            100% of entries validate against ElectricityBill schema
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from faker import Faker
from pydantic import ValidationError
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema.bill_schema import ElectricityBill

# ── Constants ─────────────────────────────────────────────────────────────────

DISCOMS = [
    "MSEDCL",
    "BSES Yamuna Power Limited",
    "BSES Rajdhani Power Limited",
    "Tata Power",
    "BESCOM",
    "CESC Limited",
    "PSPCL",
    "UPPCL",
    "TANGEDCO",
    "KSEB Limited",
    "APEPDCL",
    "TSSPDCL",
    "JVVNL",
    "JDVVNL",
    "WBSEDCL",
]

TARIFF_CATEGORIES = [
    "LT-1 Domestic",
    "LT-2 Commercial",
    "LT-3 Industrial",
    "LT-1A Residential",
    "LT Domestic",
    "LT Commercial",
    "HT-1 Industrial",
    "Domestic Single Phase",
    "Domestic Three Phase",
    "BPL Domestic",
]

SYNONYMS: dict[str, list[str]] = {
    "consumer_number": [
        "Consumer No", "Account No", "Service No", "K No", "CA No",
        "BP No", "Customer ID", "Connection No", "Consumer ID",
    ],
    "consumer_name": [
        "Consumer Name", "Account Holder", "Name", "Customer Name", "Subscriber Name",
    ],
    "meter_number": [
        "Meter No", "Meter Serial No", "Meter ID", "MR No", "MTR No", "Meter Number",
    ],
    "units_consumed": [
        "Units Consumed", "Net Units", "kWh Used", "Total Units",
        "Units", "Energy Consumed (kWh)", "Units (kWh)",
    ],
    "energy_charges": [
        "Energy Charges", "Consumption Charges", "Unit Charges",
        "Variable Charges", "Energy Cost",
    ],
    "fixed_charges": [
        "Fixed Charges", "Demand Charges", "Service Charges",
        "Customer Charges", "Rental Charges",
    ],
    "electricity_duty": [
        "Electricity Duty", "ED", "State Duty", "Govt. Levy",
        "Electricity Tax", "Electricity Cess",
    ],
    "other_charges": [
        "Other Charges", "Misc. Charges", "FAC", "Fuel Adj. Charge",
        "Surcharge", "Additional Charges",
    ],
    "arrears": [
        "Arrears", "Previous Dues", "Outstanding", "Balance B/F",
        "Prior Balance", "Dues B/F",
    ],
    "subsidy": [
        "Subsidy", "Govt. Subsidy", "Consumer Subsidy",
        "State Subsidy", "Subsidy Credit",
    ],
    "total_amount_due": [
        "Total Amount", "Amount Due", "Net Payable", "Total Payable",
        "Amount Payable", "Grand Total", "Net Amount Due", "Bill Amount",
    ],
    "due_date": [
        "Due Date", "Last Date", "Pay By", "Payment Due Date",
        "Payment Before", "Last Pay Date", "Last Date of Payment",
    ],
    "tariff_category": [
        "Tariff Category", "Category", "Tariff Type",
        "Consumer Category", "Tariff", "Rate Category",
    ],
    "sanctioned_load": [
        "Sanctioned Load", "Contract Demand", "Connected Load",
        "Contracted Load", "Sanctioned KW",
    ],
    "division": ["Division", "Sub-Division", "Zone", "Circle", "Section", "SDO"],
    "supply_address": [
        "Supply Address", "Premises Address", "Connection Address",
        "Service Address", "Installation Address",
    ],
}

_OCR_SUBS: dict[str, list[str]] = {
    "0": ["O", "0", "Q"],
    "1": ["l", "1", "I"],
    "5": ["S", "5"],
    "8": ["B", "8"],
}

_DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


# ── Formatting helpers ────────────────────────────────────────────────────────

def _fmt_currency(amount: float, rng: random.Random) -> str:
    formatted = f"{amount:,.2f}"
    style = rng.randint(0, 4)
    if style == 0:
        return f"Rs. {formatted}"
    if style == 1:
        return f"Rs.{formatted}"
    if style == 2:
        return f"INR {formatted}"
    if style == 3:
        return f"{formatted}/-"
    return formatted


def _fmt_date(d: date, rng: random.Random) -> str:
    style = rng.randint(0, 5)
    if style == 0:
        return d.strftime("%d/%m/%Y")
    if style == 1:
        return d.strftime("%d-%m-%Y")
    if style == 2:
        return d.strftime("%Y-%m-%d")
    if style == 3:
        return d.strftime("%d %b %Y")
    if style == 4:
        return d.strftime("%d.%m.%Y")
    return d.strftime("%B %d, %Y")


def _lbl(field: str, rng: random.Random) -> str:
    return rng.choice(SYNONYMS.get(field, [field]))


def _c(amount: float | None, rng: random.Random) -> str:
    return _fmt_currency(amount, rng) if amount is not None else ""


def _d(d: date | None, rng: random.Random) -> str:
    return _fmt_date(d, rng) if d is not None else ""


def _apply_noise(text: str, level: int, rng: random.Random) -> str:
    if level == 0:
        return text
    lines = text.split("\n")
    result: list[str] = []
    for line in lines:
        if level >= 1 and rng.random() < 0.08:
            result.append("")
        if level >= 1 and rng.random() < 0.12:
            pos = rng.randint(0, max(len(line) - 1, 0))
            line = line[:pos] + " " + line[pos:]
        if level >= 2 and rng.random() < 0.06:
            result.append(rng.choice(["- - -", "* * *", ". . . . .", ""]))
        if level >= 3:
            new_chars: list[str] = []
            for ch in line:
                if ch in _OCR_SUBS and rng.random() < 0.12:
                    new_chars.append(rng.choice(_OCR_SUBS[ch]))
                else:
                    new_chars.append(ch)
            line = "".join(new_chars)
        result.append(line)
    return "\n".join(result)


# ── Gold data generator ───────────────────────────────────────────────────────

def _generate_gold_fields(rng: random.Random, fake: Faker) -> dict[str, Any]:
    """Sample a single bill's ground-truth field values."""
    year = rng.randint(2022, 2025)
    month = rng.randint(1, 12)
    days = _DAYS_IN_MONTH[month - 1]
    if month == 2 and year % 4 == 0:
        days = 29
    period_from = date(year, month, 1)
    period_to = date(year, month, days)
    due_date = period_to + timedelta(days=rng.randint(10, 20))

    prev_reading = rng.randint(100, 50000)
    units = rng.randint(20, 800)
    curr_reading = prev_reading + units

    energy_charges = round(units * rng.uniform(2.5, 8.5), 2)
    fixed_charges = round(rng.uniform(50, 500), 2)
    electricity_duty = round(energy_charges * rng.uniform(0.05, 0.16), 2)

    other_charges = round(rng.uniform(-200, 300), 2) if rng.random() < 0.4 else None
    arrears = round(rng.uniform(10, 2000), 2) if rng.random() < 0.35 else None
    subsidy = round(rng.uniform(50, 500), 2) if rng.random() < 0.25 else None

    total = energy_charges + fixed_charges + electricity_duty
    if other_charges is not None:
        total += other_charges
    if arrears is not None:
        total += arrears
    if subsidy is not None:
        total -= subsidy
    total = round(max(total, 0.0), 2)

    prefix = rng.choice(["CA", "SA", "K", "BP", "AC"])
    return {
        "consumer_number": f"{prefix}-{rng.randint(1000000, 9999999)}",
        "consumer_name": fake.name(),
        "discom_name": rng.choice(DISCOMS) if rng.random() < 0.85 else None,
        "division": (
            f"{fake.city()[:8].strip()}-{rng.randint(1, 9):02d}"
            if rng.random() < 0.4 else None
        ),
        "supply_address": (
            fake.address().replace("\n", ", ") if rng.random() < 0.6 else None
        ),
        "meter_number": (
            f"M{rng.randint(1000000, 9999999)}" if rng.random() < 0.8 else None
        ),
        "previous_reading": prev_reading,
        "current_reading": curr_reading,
        "units_consumed": units,
        "tariff_category": (
            rng.choice(TARIFF_CATEGORIES) if rng.random() < 0.7 else None
        ),
        "sanctioned_load": (
            round(rng.uniform(0.5, 15.0), 2) if rng.random() < 0.5 else None
        ),
        "billing_period_from": period_from,
        "billing_period_to": period_to,
        "due_date": due_date,
        "energy_charges": energy_charges,
        "fixed_charges": fixed_charges,
        "electricity_duty": electricity_duty,
        "other_charges": other_charges,
        "arrears": arrears,
        "subsidy": subsidy,
        "total_amount_due": total,
    }


# ── Layout renderers ──────────────────────────────────────────────────────────

def _layout_0(f: dict, rng: random.Random) -> str:
    """Standard key-value pairs with section headers."""
    sep = "=" * 52
    discom = f["discom_name"] or "ELECTRICITY DEPARTMENT"
    lines = [discom, "ELECTRICITY BILL", sep]
    lines += [f"{_lbl('consumer_number', rng):<22}: {f['consumer_number']}"]
    lines += [f"{_lbl('consumer_name', rng):<22}: {f['consumer_name']}"]
    if f["meter_number"]:
        lines += [f"{_lbl('meter_number', rng):<22}: {f['meter_number']}"]
    if f["tariff_category"]:
        lines += [f"{_lbl('tariff_category', rng):<22}: {f['tariff_category']}"]
    if f["division"]:
        lines += [f"{_lbl('division', rng):<22}: {f['division']}"]
    if f["sanctioned_load"]:
        lines += [f"{_lbl('sanctioned_load', rng):<22}: {f['sanctioned_load']} kW"]
    if f["supply_address"]:
        lines += [f"{_lbl('supply_address', rng):<22}: {f['supply_address']}"]
    lines += [
        sep,
        "BILLING PERIOD",
        f"  From : {_d(f['billing_period_from'], rng)}",
        f"  To   : {_d(f['billing_period_to'], rng)}",
        sep,
        "METER READING",
        f"  Previous : {f['previous_reading']}",
        f"  Current  : {f['current_reading']}",
        f"  {_lbl('units_consumed', rng)}: {f['units_consumed']}",
        sep,
        "CHARGES",
        f"  {_lbl('energy_charges', rng):<28}: {_c(f['energy_charges'], rng)}",
        f"  {_lbl('fixed_charges', rng):<28}: {_c(f['fixed_charges'], rng)}",
        f"  {_lbl('electricity_duty', rng):<28}: {_c(f['electricity_duty'], rng)}",
    ]
    if f["other_charges"] is not None:
        lines += [f"  {_lbl('other_charges', rng):<28}: {_c(f['other_charges'], rng)}"]
    if f["arrears"] is not None:
        lines += [f"  {_lbl('arrears', rng):<28}: {_c(f['arrears'], rng)}"]
    if f["subsidy"] is not None:
        lines += [f"  {_lbl('subsidy', rng):<28}: {_c(f['subsidy'], rng)}"]
    lines += [
        sep,
        f"  {_lbl('total_amount_due', rng):<28}: {_c(f['total_amount_due'], rng)}",
        sep,
        f"{_lbl('due_date', rng)}: {_d(f['due_date'], rng)}",
    ]
    return "\n".join(lines)


def _layout_1(f: dict, rng: random.Random) -> str:
    """Table style with pipe-and-border characters."""
    discom = f["discom_name"] or "ELECTRICITY BOARD"
    W = 48
    border = "+" + "-" * W + "+"

    def row(label: str, value: str) -> str:
        content = f"  {label:<22} | {value}"
        return f"|{content:<{W}}|"

    lines = [
        border,
        f"|{'  ' + discom + ' - ELECTRICITY BILL':<{W}}|",
        border,
        row(_lbl("consumer_number", rng), f["consumer_number"]),
        row(_lbl("consumer_name", rng), f["consumer_name"]),
    ]
    if f["meter_number"]:
        lines += [row(_lbl("meter_number", rng), f["meter_number"])]
    if f["tariff_category"]:
        lines += [row(_lbl("tariff_category", rng), f["tariff_category"])]
    if f["division"]:
        lines += [row(_lbl("division", rng), f["division"])]
    lines += [
        row(
            "Bill Period",
            f"{_d(f['billing_period_from'], rng)} to {_d(f['billing_period_to'], rng)}",
        ),
        border,
        row("Prev Reading", str(f["previous_reading"])),
        row("Curr Reading", str(f["current_reading"])),
        row(_lbl("units_consumed", rng), str(f["units_consumed"])),
        border,
        row(_lbl("energy_charges", rng), _c(f["energy_charges"], rng)),
        row(_lbl("fixed_charges", rng), _c(f["fixed_charges"], rng)),
        row(_lbl("electricity_duty", rng), _c(f["electricity_duty"], rng)),
    ]
    if f["other_charges"] is not None:
        lines += [row(_lbl("other_charges", rng), _c(f["other_charges"], rng))]
    if f["arrears"] is not None:
        lines += [row(_lbl("arrears", rng), _c(f["arrears"], rng))]
    if f["subsidy"] is not None:
        lines += [row(_lbl("subsidy", rng), _c(f["subsidy"], rng))]
    lines += [
        border,
        row(_lbl("total_amount_due", rng), _c(f["total_amount_due"], rng)),
        row(_lbl("due_date", rng), _d(f["due_date"], rng)),
        border,
    ]
    return "\n".join(lines)


def _layout_2(f: dict, rng: random.Random) -> str:
    """Two-column header block with right-aligned charges section."""
    discom = f["discom_name"] or "STATE ELECTRICITY BOARD"
    lines = [discom.upper(), "MONTHLY ELECTRICITY BILL", "-" * 56]
    col_a = [
        f"{_lbl('consumer_number', rng)}: {f['consumer_number']}",
        f"{_lbl('consumer_name', rng)}: {f['consumer_name']}",
    ]
    col_b = [
        f"Bill Period: {_d(f['billing_period_from'], rng)} - {_d(f['billing_period_to'], rng)}",
        f"{_lbl('due_date', rng)}: {_d(f['due_date'], rng)}",
    ]
    if f["meter_number"]:
        col_a.append(f"{_lbl('meter_number', rng)}: {f['meter_number']}")
    if f["tariff_category"]:
        col_b.append(f"{_lbl('tariff_category', rng)}: {f['tariff_category']}")
    if f["division"]:
        col_a.append(f"{_lbl('division', rng)}: {f['division']}")
    if f["sanctioned_load"]:
        col_b.append(f"{_lbl('sanctioned_load', rng)}: {f['sanctioned_load']} kW")
    for a, b in zip(col_a, col_b):
        lines.append(f"{a:<30}  {b}")
    for extra in col_a[len(col_b):]:
        lines.append(extra)
    for extra in col_b[len(col_a):]:
        lines.append(" " * 32 + extra)
    if f["supply_address"]:
        lines.append(f"{_lbl('supply_address', rng)}: {f['supply_address']}")
    lines += [
        "-" * 56,
        "CONSUMPTION DETAILS",
        f"  Prev Reading: {f['previous_reading']}   Curr Reading: {f['current_reading']}",
        f"  {_lbl('units_consumed', rng)}: {f['units_consumed']} kWh",
        "-" * 56,
        "CHARGES BREAKUP",
        f"  {_lbl('energy_charges', rng):<30} {_c(f['energy_charges'], rng):>12}",
        f"  {_lbl('fixed_charges', rng):<30} {_c(f['fixed_charges'], rng):>12}",
        f"  {_lbl('electricity_duty', rng):<30} {_c(f['electricity_duty'], rng):>12}",
    ]
    if f["other_charges"] is not None:
        lines.append(
            f"  {_lbl('other_charges', rng):<30} {_c(f['other_charges'], rng):>12}"
        )
    if f["arrears"] is not None:
        lines.append(f"  {_lbl('arrears', rng):<30} {_c(f['arrears'], rng):>12}")
    if f["subsidy"] is not None:
        lines.append(f"  {_lbl('subsidy', rng):<30} {_c(f['subsidy'], rng):>12}")
    lines += [
        "  " + "-" * 44,
        f"  {_lbl('total_amount_due', rng):<30} {_c(f['total_amount_due'], rng):>12}",
    ]
    return "\n".join(lines)


def _layout_3(f: dict, rng: random.Random) -> str:
    """Compact few-line format (simulates poorly-extracted PDF text)."""
    discom = f["discom_name"] or "ELECTRICITY DEPT"
    sep = rng.choice([" | ", "  ", "   ", " , "])
    header_parts = [
        discom,
        f"{_lbl('consumer_number', rng)}: {f['consumer_number']}",
        f"{_lbl('consumer_name', rng)}: {f['consumer_name']}",
    ]
    if f["meter_number"]:
        header_parts.append(f"{_lbl('meter_number', rng)}: {f['meter_number']}")
    if f["tariff_category"]:
        header_parts.append(f"Cat: {f['tariff_category']}")
    period_str = (
        f"Period: {_d(f['billing_period_from'], rng)} to {_d(f['billing_period_to'], rng)}"
    )
    reading_parts = [
        f"Prev: {f['previous_reading']}",
        f"Curr: {f['current_reading']}",
        f"{_lbl('units_consumed', rng)}: {f['units_consumed']}",
    ]
    charges_parts = [
        f"{_lbl('energy_charges', rng)}: {_c(f['energy_charges'], rng)}",
        f"{_lbl('fixed_charges', rng)}: {_c(f['fixed_charges'], rng)}",
        f"{_lbl('electricity_duty', rng)}: {_c(f['electricity_duty'], rng)}",
    ]
    if f["other_charges"] is not None:
        charges_parts.append(
            f"{_lbl('other_charges', rng)}: {_c(f['other_charges'], rng)}"
        )
    if f["arrears"] is not None:
        charges_parts.append(f"{_lbl('arrears', rng)}: {_c(f['arrears'], rng)}")
    if f["subsidy"] is not None:
        charges_parts.append(f"{_lbl('subsidy', rng)}: {_c(f['subsidy'], rng)}")
    charges_parts += [
        f"{_lbl('total_amount_due', rng)}: {_c(f['total_amount_due'], rng)}",
        f"{_lbl('due_date', rng)}: {_d(f['due_date'], rng)}",
    ]
    return "\n".join([
        sep.join(header_parts),
        period_str,
        sep.join(reading_parts),
        sep.join(charges_parts),
    ])


def _layout_4(f: dict, rng: random.Random) -> str:
    """Narrative / paragraph format."""
    discom = f["discom_name"] or "the electricity board"
    intro = (
        f"{discom.upper()}\n"
        f"ELECTRICITY BILL\n\n"
        f"This bill is issued to consumer {f['consumer_name'].upper()} "
        f"({_lbl('consumer_number', rng)}: {f['consumer_number']}) "
        f"for the billing period "
        f"{_d(f['billing_period_from'], rng)} to {_d(f['billing_period_to'], rng)}.\n"
    )
    if f["meter_number"]:
        intro += f"{_lbl('meter_number', rng)}: {f['meter_number']}.  "
    if f["tariff_category"]:
        intro += f"Category: {f['tariff_category']}.\n"
    detail = (
        f"A total of {f['units_consumed']} units were recorded "
        f"(Previous: {f['previous_reading']}, Current: {f['current_reading']}).\n"
    )
    if f["supply_address"]:
        detail += f"{_lbl('supply_address', rng)}: {f['supply_address']}\n"
    if f["division"]:
        detail += f"{_lbl('division', rng)}: {f['division']}\n"

    charge_lines = ["\nCHARGES BREAKUP:"]
    charge_lines.append(
        f"  {_lbl('energy_charges', rng):<30}: {_c(f['energy_charges'], rng)}"
    )
    charge_lines.append(
        f"  {_lbl('fixed_charges', rng):<30}: {_c(f['fixed_charges'], rng)}"
    )
    charge_lines.append(
        f"  {_lbl('electricity_duty', rng):<30}: {_c(f['electricity_duty'], rng)}"
    )
    if f["other_charges"] is not None:
        charge_lines.append(
            f"  {_lbl('other_charges', rng):<30}: {_c(f['other_charges'], rng)}"
        )
    if f["arrears"] is not None:
        charge_lines.append(
            f"  {_lbl('arrears', rng):<30}: {_c(f['arrears'], rng)}"
        )
    if f["subsidy"] is not None:
        charge_lines.append(
            f"  {_lbl('subsidy', rng):<30}: {_c(f['subsidy'], rng)}"
        )
    footer = (
        f"\n{_lbl('total_amount_due', rng).upper()}: {_c(f['total_amount_due'], rng)}\n"
        f"Please pay on or before {_d(f['due_date'], rng)} to avoid disconnection.\n"
    )
    return intro + detail + "\n".join(charge_lines) + footer


_RENDERERS = [_layout_0, _layout_1, _layout_2, _layout_3, _layout_4]


# ── Public API ────────────────────────────────────────────────────────────────

def generate_bill(rng: random.Random, fake: Faker) -> tuple[str, dict]:
    """Return (bill_text, gold_dict) with dates serialised to ISO strings."""
    fields = _generate_gold_fields(rng, fake)
    renderer = rng.choice(_RENDERERS)
    noise_level = rng.choices([0, 1, 2, 3], weights=[15, 40, 35, 10])[0]
    text = renderer(fields, rng)
    text = _apply_noise(text, noise_level, rng)
    gold = {
        k: (v.isoformat() if isinstance(v, date) else v)
        for k, v in fields.items()
    }
    return text, gold


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic electricity bills")
    parser.add_argument("--n", type=int, default=1500, help="Number of bills")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "raw",
        help="Output directory for .txt files and gold.jsonl",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    fake = Faker("en_IN")
    fake.seed_instance(args.seed)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_path = out_dir / "gold.jsonl"
    written = 0
    skipped = 0

    with gold_path.open("w", encoding="utf-8") as gf:
        for i in tqdm(range(args.n), desc="Generating bills"):
            text, gold = generate_bill(rng, fake)
            try:
                ElectricityBill(**gold)
            except ValidationError as exc:
                skipped += 1
                print(f"\n[WARN] doc_{i:04d} failed validation: {exc}", file=sys.stderr)
                continue

            doc_id = f"doc_{i:04d}"
            (out_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            gf.write(json.dumps({"doc_id": doc_id, "fields": gold}) + "\n")
            written += 1

    print(f"\nGenerated : {written} bills in '{out_dir}/'")
    print(f"Gold JSONL: {gold_path}")
    if skipped:
        print(f"[WARN] {skipped}/{args.n} bills failed validation and were skipped")
    else:
        print(f"Validation: 100% of gold dicts passed ElectricityBill schema")


if __name__ == "__main__":
    main()

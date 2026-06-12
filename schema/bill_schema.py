"""Pydantic v2 schema for Indian electricity bills — single source of truth.

Every other module in this repo imports field definitions from here.
Never hardcode field names elsewhere.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Optional, get_args

from pydantic import BaseModel, Field, model_validator


class ElectricityBill(BaseModel):
    """Structured representation of an Indian electricity bill."""

    model_config = {"str_strip_whitespace": True}

    # ── Identity ──────────────────────────────────────────────────────────────
    consumer_number: str = Field(
        description=(
            "Unique consumer/account identifier. "
            "Synonyms: Account No, Service No, K No, CA No, BP No"
        )
    )
    consumer_name: str = Field(description="Name of the electricity consumer")
    discom_name: Optional[str] = Field(
        default=None,
        description="Distribution company. E.g. BSES Yamuna, MSEDCL, TATA Power, TNEB",
    )
    division: Optional[str] = Field(
        default=None, description="Billing division or sub-division code"
    )
    supply_address: Optional[str] = Field(
        default=None, description="Address of the metered connection"
    )

    # ── Meter ─────────────────────────────────────────────────────────────────
    meter_number: Optional[str] = Field(
        default=None, description="Meter serial number"
    )
    previous_reading: Optional[int] = Field(
        default=None, ge=0, description="Previous meter reading in kWh"
    )
    current_reading: Optional[int] = Field(
        default=None, ge=0, description="Current meter reading in kWh"
    )
    units_consumed: int = Field(
        ge=0, description="Net units consumed this billing period (kWh)"
    )

    # ── Tariff ────────────────────────────────────────────────────────────────
    tariff_category: Optional[str] = Field(
        default=None,
        description="Tariff slab. E.g. LT-1 Domestic, LT-2 Commercial, HT-1",
    )
    sanctioned_load: Optional[float] = Field(
        default=None, ge=0.0, description="Sanctioned/contracted load in kW"
    )

    # ── Billing period ────────────────────────────────────────────────────────
    billing_period_from: date = Field(
        description="Start date of billing period (YYYY-MM-DD)"
    )
    billing_period_to: date = Field(
        description="End date of billing period (YYYY-MM-DD)"
    )
    due_date: date = Field(description="Payment due date (YYYY-MM-DD)")

    # ── Charges (all in INR) ──────────────────────────────────────────────────
    energy_charges: Optional[float] = Field(
        default=None, ge=0.0, description="Energy / consumption charges (INR)"
    )
    fixed_charges: Optional[float] = Field(
        default=None, ge=0.0, description="Fixed / demand charges (INR)"
    )
    electricity_duty: Optional[float] = Field(
        default=None, ge=0.0, description="Electricity duty or tax (INR)"
    )
    other_charges: Optional[float] = Field(
        default=None,
        description="Miscellaneous charges or credits (INR); negative = credit",
    )
    arrears: Optional[float] = Field(
        default=None, description="Outstanding arrears from prior bills (INR)"
    )
    subsidy: Optional[float] = Field(
        default=None, ge=0.0, description="Government subsidy applied (INR)"
    )
    total_amount_due: float = Field(
        ge=0.0, description="Total amount payable (INR)"
    )

    # ── Cross-field validators ────────────────────────────────────────────────
    @model_validator(mode="after")
    def _billing_period_order(self) -> "ElectricityBill":
        if self.billing_period_from >= self.billing_period_to:
            raise ValueError(
                f"billing_period_from ({self.billing_period_from}) must be "
                f"strictly before billing_period_to ({self.billing_period_to})"
            )
        return self

    @model_validator(mode="after")
    def _reading_order(self) -> "ElectricityBill":
        if (
            self.previous_reading is not None
            and self.current_reading is not None
            and self.current_reading < self.previous_reading
        ):
            raise ValueError(
                f"current_reading ({self.current_reading}) must be >= "
                f"previous_reading ({self.previous_reading})"
            )
        return self


# Convenience sets — import these instead of hardcoding field names
REQUIRED_FIELDS: frozenset[str] = frozenset(
    name
    for name, info in ElectricityBill.model_fields.items()
    if info.is_required()
)
ALL_FIELDS: frozenset[str] = frozenset(ElectricityBill.model_fields.keys())


def _field_base_type(annotation: Any) -> Any:
    """Return the non-None type of an Optional[...] annotation, else the type itself.

    e.g. ``Optional[int]`` -> ``int``; ``date`` -> ``date``.
    """
    non_none = [a for a in get_args(annotation) if a is not type(None)]
    return non_none[0] if non_none else annotation


# Field-type groupings derived from the model's annotations — the single source
# of truth for type-aware coercion (infer/) and normalization (eval/).
DATE_FIELDS: frozenset[str] = frozenset(
    name
    for name, info in ElectricityBill.model_fields.items()
    if _field_base_type(info.annotation) is date
)
INT_FIELDS: frozenset[str] = frozenset(
    name
    for name, info in ElectricityBill.model_fields.items()
    if _field_base_type(info.annotation) is int
)
FLOAT_FIELDS: frozenset[str] = frozenset(
    name
    for name, info in ElectricityBill.model_fields.items()
    if _field_base_type(info.annotation) is float
)


if __name__ == "__main__":
    from pydantic import ValidationError

    good = {
        "consumer_number": "CA-123456",
        "consumer_name": "Ramesh Kumar",
        "billing_period_from": "2024-03-01",
        "billing_period_to": "2024-03-31",
        "due_date": "2024-04-15",
        "units_consumed": 210,
        "total_amount_due": 1547.50,
        "energy_charges": 1200.00,
        "fixed_charges": 200.00,
        "electricity_duty": 147.50,
        "meter_number": "M-9900123",
        "previous_reading": 4500,
        "current_reading": 4710,
        "discom_name": "MSEDCL",
        "tariff_category": "LT-1 Domestic",
    }
    bill = ElectricityBill(**good)
    print("GOOD dict: validated OK")
    print(f"  Required fields : {REQUIRED_FIELDS}")
    print(f"  total_amount_due: {bill.total_amount_due}")

    bad = {"consumer_number": "X", "consumer_name": "Y",
           "billing_period_from": "2024-04-01", "billing_period_to": "2024-03-01",
           "due_date": "2024-05-01", "units_consumed": -5, "total_amount_due": -100}
    try:
        ElectricityBill(**bad)
        print("BAD dict: should have raised!")
    except ValidationError as exc:
        print(f"BAD dict: ValidationError raised correctly ({exc.error_count()} errors)")

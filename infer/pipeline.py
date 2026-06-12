"""End-to-end inference pipeline: bill text -> model -> constrained decode -> validated JSON.

The model call is behind a ModelBackend protocol so a base HuggingFace model,
fine-tuned adapter, frontier API client, or mock can all be swapped in without
touching the pipeline.

Usage
-----
    from infer.pipeline import ExtractionPipeline, MockBackend

    pipeline = ExtractionPipeline(MockBackend())
    result   = pipeline.run(bill_text)
    if result.ok():
        data = result.data()   # -> validated dict, dates as ISO strings
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from schema.bill_schema import ElectricityBill, REQUIRED_FIELDS
from infer.constrained_decode import DecodeResult, repair_to_schema

# ── Extraction instruction (derived from schema — no hardcoded field names) ───

_FIELD_ORDER = list(ElectricityBill.model_fields.keys())
_REQ_FIELDS = [f for f in _FIELD_ORDER if f in REQUIRED_FIELDS]
_OPT_FIELDS = [f for f in _FIELD_ORDER if f not in REQUIRED_FIELDS]

EXTRACTION_INSTRUCTION: str = (
    "Extract structured fields from the Indian electricity bill text below. "
    "Return ONLY a valid JSON object. Use null for any field not present in the text. "
    "Dates must be in YYYY-MM-DD format. "
    "Monetary values must be plain floats in INR (no currency symbols).\n\n"
    f"Required fields: {', '.join(_REQ_FIELDS)}\n"
    f"Optional fields: {', '.join(_OPT_FIELDS)}"
)

# ── Prompt templates ──────────────────────────────────────────────────────────
# These constants are the SINGLE SOURCE OF TRUTH for the alpaca prompt format.
# data/build_dataset.py and train/train_qlora.py import them so training and
# inference can never drift apart.

ALPACA_HEADER = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes the request.\n\n"
)

# Markers used both to assemble the prompt and by train_on_responses_only() to
# mask the prompt tokens during training.
ALPACA_INSTRUCTION_PART = "### Instruction:\n"
ALPACA_RESPONSE_PART = "### Response:\n"

# Inference prompt — everything up to (and including) the response marker.
ALPACA_INFER_TEMPLATE = (
    ALPACA_HEADER
    + ALPACA_INSTRUCTION_PART + "{instruction}\n\n"
    + "### Input:\n{input}\n\n"
    + ALPACA_RESPONSE_PART
)

# Training prompt — same prefix plus the target output and EOS token.
ALPACA_TRAIN_TEMPLATE = ALPACA_INFER_TEMPLATE + "{output}{eos}"

_TEMPLATES: dict[str, str] = {
    "alpaca": ALPACA_INFER_TEMPLATE,
    "llama3": (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "{instruction}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "{input}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    ),
    "gemma": (
        "<start_of_turn>user\n"
        "{instruction}\n\n"
        "{input}<end_of_turn>\n"
        "<start_of_turn>model\n"
    ),
    "raw": "{instruction}\n\n{input}",
}


def format_prompt(bill_text: str, template: str = "alpaca") -> str:
    """Return a formatted prompt string for the given template name."""
    tmpl = _TEMPLATES.get(template)
    if tmpl is None:
        raise ValueError(
            f"Unknown template {template!r}. "
            f"Choose from: {list(_TEMPLATES)}"
        )
    return tmpl.format(instruction=EXTRACTION_INSTRUCTION, input=bill_text)


def format_prompt_hf(bill_text: str, tokenizer: Any) -> str:
    """Format using a HuggingFace tokenizer's apply_chat_template."""
    messages = [
        {"role": "system", "content": EXTRACTION_INSTRUCTION},
        {"role": "user", "content": bill_text},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# ── ModelBackend protocol ─────────────────────────────────────────────────────

@runtime_checkable
class ModelBackend(Protocol):
    """Any object with generate + name satisfies this protocol."""

    def generate(self, prompt: str) -> str:
        """Run the model on prompt; return raw text output."""
        ...

    def name(self) -> str:
        """Human-readable identifier for this backend (used in results)."""
        ...


# ── Concrete backends ─────────────────────────────────────────────────────────

class MockBackend:
    """Returns canned strings for unit-testing the pipeline without a real model."""

    _DEFAULT: dict = {
        "consumer_number": "CA-MOCK001",
        "consumer_name": "Test Consumer",
        "discom_name": "MSEDCL",
        "division": None,
        "supply_address": None,
        "meter_number": "M9999999",
        "previous_reading": 1000,
        "current_reading": 1200,
        "units_consumed": 200,
        "tariff_category": "LT-1 Domestic",
        "sanctioned_load": 5.0,
        "billing_period_from": "2024-03-01",
        "billing_period_to": "2024-03-31",
        "due_date": "2024-04-15",
        "energy_charges": 1000.0,
        "fixed_charges": 150.0,
        "electricity_duty": 100.0,
        "other_charges": None,
        "arrears": None,
        "subsidy": None,
        "total_amount_due": 1250.0,
    }

    def __init__(self, responses: list[str] | str | None = None) -> None:
        """
        Args:
            responses: Cycle through these strings on successive generate() calls.
                       None → use a single valid schema JSON response.
        """
        if responses is None:
            responses = [json.dumps(self._DEFAULT)]
        if isinstance(responses, str):
            responses = [responses]
        self._responses = responses
        self._idx = 0

    def generate(self, prompt: str) -> str:  # noqa: ARG002
        resp = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return resp

    def name(self) -> str:
        return "mock"


class HuggingFaceBackend:
    """Wraps a loaded HuggingFace model + tokenizer for local inference."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int = 512,
        device: str = "cuda",
        use_hf_template: bool = True,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._max_new_tokens = max_new_tokens
        self._device = device
        self._use_hf_template = use_hf_template

    def generate(self, prompt: str) -> str:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch is required for HuggingFaceBackend") from exc

        inputs = self._tokenizer(
            prompt, return_tensors="pt", truncation=True
        ).to(self._device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    def name(self) -> str:
        return getattr(
            getattr(self._model, "config", None), "name_or_path", "hf-model"
        )


class ApiBackend:
    """Calls a frontier API (Anthropic, OpenAI, etc.) for extraction."""

    def __init__(
        self,
        client: Any,
        model_id: str,
        max_tokens: int = 512,
        system_in_user_turn: bool = False,
    ) -> None:
        """
        Args:
            client:             anthropic.Anthropic() or openai.OpenAI() instance.
            model_id:           Provider's model identifier string.
            max_tokens:         Max output tokens.
            system_in_user_turn: True for providers that don't support system role.
        """
        self._client = client
        self._model_id = model_id
        self._max_tokens = max_tokens
        self._system_in_user_turn = system_in_user_turn

    def generate(self, prompt: str) -> str:
        # Anthropic SDK path
        if hasattr(self._client, "messages"):
            msg = self._client.messages.create(
                model=self._model_id,
                max_tokens=self._max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        # OpenAI-compatible SDK path
        resp = self._client.chat.completions.create(
            model=self._model_id,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content

    def name(self) -> str:
        return self._model_id


# ── Pipeline result ───────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    """Complete output from one pipeline.run() call."""

    input_text: str
    raw_output: str
    decode: DecodeResult
    latency_ms: float
    backend_name: str

    def ok(self) -> bool:
        return self.decode.ok()

    def data(self) -> dict | None:
        return self.decode.data

    def to_dict(self) -> dict:
        """Serialisable summary suitable for eval/results JSON."""
        return {
            "ok": self.ok(),
            "status": self.decode.status,
            "data": self.decode.data,
            "error": self.decode.error,
            "latency_ms": round(self.latency_ms, 2),
            "backend": self.backend_name,
        }


# ── Extraction pipeline ───────────────────────────────────────────────────────

class ExtractionPipeline:
    """
    Orchestrates: format_prompt → backend.generate → repair_to_schema.

    Parameters
    ----------
    backend:         Any ModelBackend implementation.
    prompt_template: One of "alpaca", "llama3", "gemma", "raw", or "hf".
                     "hf" requires passing tokenizer to run().
    tokenizer:       Required when prompt_template="hf".
    """

    def __init__(
        self,
        backend: ModelBackend,
        prompt_template: str = "alpaca",
        tokenizer: Any = None,
    ) -> None:
        self.backend = backend
        self.prompt_template = prompt_template
        self.tokenizer = tokenizer

    def run(self, bill_text: str) -> PipelineResult:
        """Run the full extraction pipeline on a single bill text string."""
        if self.prompt_template == "hf":
            if self.tokenizer is None:
                raise ValueError("prompt_template='hf' requires a tokenizer")
            prompt = format_prompt_hf(bill_text, self.tokenizer)
        else:
            prompt = format_prompt(bill_text, self.prompt_template)

        t0 = time.perf_counter()
        raw_output = self.backend.generate(prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        decode = repair_to_schema(raw_output)

        return PipelineResult(
            input_text=bill_text,
            raw_output=raw_output,
            decode=decode,
            latency_ms=latency_ms,
            backend_name=self.backend.name(),
        )

    def run_batch(self, bill_texts: list[str]) -> list[PipelineResult]:
        """Run pipeline over a list of texts; returns results in order."""
        return [self.run(t) for t in bill_texts]


# ── Self-test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _SAMPLE_BILL = """\
MSEDCL
ELECTRICITY BILL
====================================================
Consumer No   : CA-1234567
Consumer Name : Ramesh Kumar
Meter No      : M9000123
Tariff Category: LT-1 Domestic
====================================================
BILLING PERIOD
  From : 01/03/2024
  To   : 31/03/2024
====================================================
METER READING
  Previous : 4500
  Current  : 4710
  Units Consumed: 210
====================================================
CHARGES
  Energy Charges          : Rs. 1,200.00
  Fixed Charges           : Rs.   200.00
  Electricity Duty        : Rs.   147.50
====================================================
  Total Amount            : Rs. 1,547.50
====================================================
Due Date: 15/04/2024
"""

    _BROKEN_JSON = (
        '```json\n'
        '{"consumer_number":"CA-9999","consumer_name":"Priya Sharma",'
        '"billing_period_from":"01/04/2024","billing_period_to":"30/04/2024",'
        '"due_date":"15/05/2024","units_consumed":180,'
        '"total_amount_due":"Rs. 900.00","energy_charges":"Rs. 720.50"}'
        '\n```'
    )

    _GARBAGE = "Sorry, I cannot extract any information from this text."

    cases = [
        ("Perfect mock (valid JSON)",        "ok",      MockBackend()),
        ("Broken mock (dates + currency)",   "repaired", MockBackend(_BROKEN_JSON)),
        ("Garbage mock",                     "failed",   MockBackend(_GARBAGE)),
    ]

    print("pipeline.py — self-test")
    print("=" * 56)
    all_passed = True
    for desc, expected_status, backend in cases:
        pipeline = ExtractionPipeline(backend, prompt_template="alpaca")
        result = pipeline.run(_SAMPLE_BILL)
        mark = "PASS" if result.decode.status == expected_status else "FAIL"
        if mark == "FAIL":
            all_passed = False
        detail = (
            f"total={result.data().get('total_amount_due')}"
            if result.ok()
            else (result.decode.error or "")[:60]
        )
        print(f"[{mark}] [{result.decode.status.upper():8s}] {desc}")
        if mark == "FAIL":
            print(f"       expected={expected_status}  |  {detail}")
        print(f"       backend={result.backend_name}  latency={result.latency_ms:.1f}ms")

    print("=" * 56)
    if all_passed:
        print("All cases passed. Pipeline runs end-to-end without crashes.")
    else:
        print("Some cases failed — see above.")
        raise SystemExit(1)

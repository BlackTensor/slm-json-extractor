"""FastAPI app: POST /extract — bill text in, schema-validated JSON out.

Thin wrapper around infer.pipeline.ExtractionPipeline. The model backend is
chosen at startup from the EXTRACTOR_BACKEND env var so the same app can serve
a mock (default, no weights needed), a local fine-tuned model, or a frontier
API — without touching this file.

Run locally
-----------
    pip install -r requirements.txt
    uvicorn api.main:app --reload --port 8000

    # interactive docs:  http://127.0.0.1:8000/docs

Backend selection (env)
-----------------------
    EXTRACTOR_BACKEND=mock      # default — canned response, for smoke tests
    EXTRACTOR_BACKEND=hf        # local HF model; also set EXTRACTOR_MODEL_PATH
                                # (and optionally EXTRACTOR_ADAPTER_PATH)
    EXTRACTOR_PROMPT_TEMPLATE=alpaca   # alpaca|llama3|gemma|raw (default alpaca)

Example
-------
    curl -s http://127.0.0.1:8000/extract \
         -H "Content-Type: application/json" \
         -d '{"text": "Consumer No: CA-1234567\\nTotal Amount: Rs. 1,547.50"}'
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from infer.pipeline import (  # noqa: E402
    ExtractionPipeline,
    MockBackend,
    ModelBackend,
)


# ── Request / response models ─────────────────────────────────────────────────

class ExtractRequest(BaseModel):
    """Body for POST /extract."""

    text: str = Field(
        ...,
        min_length=1,
        description="Raw electricity-bill text to extract structured fields from.",
        json_schema_extra={"example": "Consumer No: CA-1234567\nTotal Amount: Rs. 1,547.50"},
    )


class ExtractResponse(BaseModel):
    """Successful (ok/repaired) extraction envelope."""

    ok: bool = Field(..., description="True when JSON was parsed and schema-validated.")
    status: str = Field(..., description="'ok' (clean) or 'repaired' (recovered).")
    data: dict = Field(..., description="Schema-valid extracted fields (dates as ISO strings).")
    latency_ms: float = Field(..., description="Model generation latency in milliseconds.")
    backend: str = Field(..., description="Identifier of the model backend that served this.")


# ── Backend wiring ────────────────────────────────────────────────────────────

def _build_backend() -> ModelBackend:
    """Construct the model backend from environment variables.

    Defaults to MockBackend so the API boots and serves valid JSON with no
    model weights present (the local / CI path).
    """
    kind = os.environ.get("EXTRACTOR_BACKEND", "mock").lower()
    if kind == "mock":
        return MockBackend()
    if kind == "hf":
        # Imported lazily: torch/transformers are heavy and GPU-oriented.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from infer.pipeline import HuggingFaceBackend

        model_path = os.environ.get("EXTRACTOR_MODEL_PATH")
        if not model_path:
            raise RuntimeError(
                "EXTRACTOR_BACKEND=hf requires EXTRACTOR_MODEL_PATH to be set."
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
        adapter = os.environ.get("EXTRACTOR_ADAPTER_PATH")
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        return HuggingFaceBackend(model, tokenizer)
    raise RuntimeError(f"Unknown EXTRACTOR_BACKEND={kind!r} (expected 'mock' or 'hf').")


@lru_cache(maxsize=1)
def get_pipeline() -> ExtractionPipeline:
    """Build the pipeline once and reuse it across requests."""
    template = os.environ.get("EXTRACTOR_PROMPT_TEMPLATE", "alpaca")
    return ExtractionPipeline(_build_backend(), prompt_template=template)


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SLM JSON Extractor",
    version="1.0.0",
    description="Extract schema-valid JSON from Indian electricity-bill text.",
)


@app.get("/health")
def health() -> dict:
    """Liveness probe; also reports which backend is wired in."""
    return {"status": "ok", "backend": get_pipeline().backend.name()}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest) -> ExtractResponse:
    """Extract structured fields from bill text.

    Returns 200 with the validated JSON on success (ok/repaired), or 422 with a
    structured error when the model output could not be parsed/validated.
    """
    result = get_pipeline().run(req.text)
    if not result.ok():
        raise HTTPException(
            status_code=422,
            detail={
                "ok": False,
                "status": result.decode.status,
                "error": result.decode.error,
                "raw_output": result.raw_output[:500],
                "backend": result.backend_name,
            },
        )
    return ExtractResponse(
        ok=True,
        status=result.decode.status,
        data=result.data() or {},
        latency_ms=round(result.latency_ms, 2),
        backend=result.backend_name,
    )

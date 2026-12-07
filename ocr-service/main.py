"""
FMCG Invoice OCR & AI Text/Speech Microservice
----------------------------------------------
FastAPI entrypoint delegating caching, Hinglish speech normalization, PDF/image
preprocessing, audio compression, and pooled async Gemini calls to ``app/``.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Optional

import httpx
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, model_validator

from app.gemini_client import (
    FALLBACK_MODELS,
    OCR_MODELS,
    TEXT_MODELS,
    GeminiClient,
)
from app.ocr_utils import (
    audit_and_fix_financial_calculations,
    compress_invoice_image,
    extract_digital_pdf_text,
    strip_json_fences,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("ocr-service")

PROMPT_OCR = """
You are an expert accountant parsing a retail shop purchase tax invoice.
Scan the uploaded image of the tax invoice.

First, look at the header area of the invoice and extract:
- "invoice_number": Locate and extract the Invoice Number (or Bill Number / Inv No., e.g., '26-27/SA-0821', 'SA-0820'). If not found, return null.
- "invoice_date": Locate and extract the Invoice Date / Bill Date and format strictly as "YYYY-MM-DD" (convert DD/MM/YYYY or DD-MM-YY to YYYY-MM-DD). If not found, return null.

Next, parse the listed invoice items. The invoice is a structured table with the following columns:
S No. | Item Name | Hsn Code | Batch Number | Expiry Date | MRP | UOM | Total Invoice Cases | Price/Piece | Net Amt. | GST Discount (%) | GST Discount | Total Scheme Dis. | Taxable Value | GST (%)

CRITICAL ALIGNMENT RULE:
You MUST read the table row-by-row. Do NOT mix up columns from different rows!
For each serial number (S No.), extract all of its columns from the same horizontal line.
For example, for a single row, the 'Item Name', 'Batch Number', 'Expiry Date', 'MRP', 'UOM', 'Total Invoice Cases', 'Price/Piece', and 'Taxable Value' must all belong to that same row.

Please extract each item with:
1. "name": The exact name of the item (preserve all digits, e.g., "MRP 5|13 GM" not "5|3 GM").
2. "mrp": Maximum Retail Price per piece/packet.
3. "batch_number": Alphanumeric batch string (Do NOT confuse with numeric HSN code).
4. "expiry_date": Format strictly as "YYYY-MM-DD" (convert DD/MM/YY to YYYY-MM-DD).
5. "invoice_cases": Total purchased cases quantity (verify: invoice_cases * packs_per_case * buy_price_per_piece ≈ net_amount).
6. "packs_per_case": Units per case (from UOM / UOM 1 column).
7. "buy_price_per_piece": Purchase price per piece excluding tax.
8. "net_amount": Gross row total before discount.
9. "cst_discount": Sum of GST Discount + Total Scheme Dis. for this row (read the "Total Scheme Dis." column carefully — do NOT default to 0 if a non-zero number is printed).
10. "taxable_value": Net amount after discount, before GST (taxable_value = net_amount - cst_discount).
11. "gst_percent": GST percentage rate.
12. "offer_secondary_received": Free/bonus scheme units received for this product row.

Return a JSON object with keys "invoice_number", "invoice_date", and "rawItems". Do not include markdown code block explanations outside the JSON.
"""

_ITEM_NUMERIC_DEFAULTS: dict[str, int | float] = {
    "mrp": 0.0,
    "invoice_cases": 1,
    "packs_per_case": 1,
    "buy_price_per_piece": 0.0,
    "net_amount": 0.0,
    "cst_discount": 0.0,
    "taxable_value": 0.0,
    "gst_percent": 5.0,
    "offer_secondary_received": 0,
}


class InvoiceItem(BaseModel):
    name: str
    mrp: float = 0.0
    batch_number: Optional[str] = None
    expiry_date: Optional[str] = None
    invoice_cases: int = 1
    packs_per_case: int = 1
    buy_price_per_piece: float = 0.0
    net_amount: float = 0.0
    cst_discount: float = 0.0
    taxable_value: float = 0.0
    gst_percent: float = 5.0
    offer_secondary_received: int = 0

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_numerics(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        cleaned = dict(data)
        for field_name, default_val in _ITEM_NUMERIC_DEFAULTS.items():
            if cleaned.get(field_name) is None:
                cleaned[field_name] = default_val
        return cleaned


class ScanResponse(BaseModel):
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    rawItems: list[InvoiceItem]


class TextGenerationRequest(BaseModel):
    prompt: str


class StructuredRequest(BaseModel):
    prompt: str
    systemInstruction: Optional[str] = None


class SpeechGenerationRequest(BaseModel):
    prompt: str
    voice_name: Optional[str] = "Puck"


def _create_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=30.0,
        ),
        timeout=httpx.Timeout(connect=10.0, read=45.0, write=15.0, pool=10.0),
        headers={"Content-Type": "application/json"},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the shared ``httpx.AsyncClient`` and ``GeminiClient`` lifecycle."""
    http_client = _create_http_client()
    gemini_client = GeminiClient(http_client=http_client)
    app.state.http_client = http_client
    app.state.gemini_client = gemini_client
    if not gemini_client.api_keys:
        logger.warning(
            "GEMINI_API_KEY / GEMINI_API_KEYS not configured; AI calls will use fallbacks or fail."
        )
    try:
        yield
    finally:
        await gemini_client.aclose()
        if not http_client.is_closed:
            await http_client.aclose()


app = FastAPI(
    title="FMCG Invoice OCR & AI Text Service",
    version="2.1.0",
    description="High-performance microservice for invoice OCR, digital PDF extraction, Hinglish AI copilot, and TTS audio.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_internal_secret() -> Optional[str]:
    return (
        os.environ.get("WA_INTERNAL_SECRET")
        or os.environ.get("INTERNAL_SECRET")
        or os.environ.get("OCR_INTERNAL_SECRET")
    )


def verify_internal_secret(x_internal_secret: Optional[str] = Header(None)) -> None:
    """Enforce ``X-Internal-Secret`` authorization between backend and OCR service."""
    configured = _get_internal_secret()
    if configured:
        if not x_internal_secret or x_internal_secret.strip() != configured.strip():
            logger.warning("Unauthorized access attempt: invalid or missing X-Internal-Secret")
            raise HTTPException(
                status_code=403,
                detail="Forbidden: Invalid or missing X-Internal-Secret",
            )


def get_gemini_client(request: Request) -> GeminiClient:
    """Retrieve the app-scoped ``GeminiClient``, lazily initializing if lifespan was skipped."""
    client = getattr(request.app.state, "gemini_client", None)
    if client is None:
        client = GeminiClient()
        request.app.state.gemini_client = client
    return client


def _normalize_scan_payload(parsed_data: Any) -> dict[str, Any]:
    if isinstance(parsed_data, list):
        return {"rawItems": audit_and_fix_financial_calculations(parsed_data)}
    if isinstance(parsed_data, dict):
        if "rawItems" in parsed_data:
            raw_items = parsed_data.get("rawItems")
            parsed_data["rawItems"] = audit_and_fix_financial_calculations(
                raw_items if isinstance(raw_items, list) else []
            )
            return parsed_data
        for val in parsed_data.values():
            if isinstance(val, list):
                return {
                    "invoice_number": parsed_data.get("invoice_number"),
                    "invoice_date": parsed_data.get("invoice_date"),
                    "rawItems": audit_and_fix_financial_calculations(val),
                }
        return {
            "invoice_number": parsed_data.get("invoice_number"),
            "invoice_date": parsed_data.get("invoice_date"),
            "rawItems": [],
        }
    return {"rawItems": []}


@app.api_route("/health", methods=["GET", "HEAD"])
def health_check(request: Request) -> dict[str, Any]:
    """Health check endpoint exposing service readiness, cache telemetry, and cooldowns."""
    client = get_gemini_client(request)
    stats = client.stats()
    return {
        "status": "UP",
        "service": "FMCG OCR Service",
        "api_configured": stats["api_configured"],
        "api_keys_count": stats["api_keys_count"],
        "models_count": len(FALLBACK_MODELS),
        "cache": {
            "content": stats["content_cache"],
            "speech": stats["speech_cache"],
        },
        "cooldowns": stats["cooldowns"],
    }


_MAX_UPLOAD_BYTES = 20 * 1024 * 1024


async def _read_bounded_upload(file: UploadFile) -> bytes:
    """Reads uploaded bytes incrementally while enforcing a 20MB safety cap."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > _MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded file exceeds 20MB limit",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.post(
    "/ocr/scan-invoice",
    response_model=ScanResponse,
    dependencies=[Depends(verify_internal_secret)],
)
async def scan_invoice(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Parse a purchase tax invoice PDF or image into structured line items."""
    client = get_gemini_client(request)
    try:
        contents = await _read_bounded_upload(file)
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        # Hash raw uploaded bytes once to avoid duplicating multi-MB base64 strings for caching
        from app.cache import sha256_key
        raw_cache_key = sha256_key("ocr", contents)

        logger.info("Received file: %s, raw size: %d bytes", file.filename, len(contents))
        raw_ct = (file.content_type or "").split(";")[0].strip().lower()
        if not raw_ct:
            ext = os.path.splitext(file.filename or "")[1].lower()
            raw_ct = "application/pdf" if ext == ".pdf" else "image/jpeg"

        if raw_ct == "application/pdf":
            digital_text = await asyncio.to_thread(extract_digital_pdf_text, contents)
            if digital_text:
                parts: list[dict[str, Any]] = [
                    {
                        "text": (
                            f"{PROMPT_OCR}\n\n"
                            "NOTE: The invoice text below was extracted directly from a digital PDF.\n"
                            f"DIGITAL INVOICE TEXT:\n{digital_text}"
                        )
                    }
                ]
            else:
                pdf_b64 = base64.b64encode(contents).decode("ascii")
                parts = [
                    {"text": PROMPT_OCR},
                    {"inlineData": {"mime_type": "application/pdf", "data": pdf_b64}},
                ]
        else:
            mime_type, image_b64 = await asyncio.to_thread(compress_invoice_image, contents)
            parts = [
                {"text": PROMPT_OCR},
                {"inlineData": {"mime_type": mime_type, "data": image_b64}},
            ]

        raw_ai_output = await client.generate_content(
            parts,
            json_mode=True,
            models=OCR_MODELS,
            cache_key=raw_cache_key,
        )
        cleaned_json_str = strip_json_fences(raw_ai_output)
        parsed_data = json.loads(cleaned_json_str)
        return _normalize_scan_payload(parsed_data)
    except json.JSONDecodeError as jde:
        logger.error("JSON Parse Error: %s", jde)
        raise HTTPException(
            status_code=500,
            detail=f"AI returned invalid JSON format: {jde}",
        ) from jde
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Unhandled error in invoice scanning: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"OCR processing failed: {exc}",
        ) from exc


@app.post("/ocr/generate-text", dependencies=[Depends(verify_internal_secret)])
async def generate_text(
    req: TextGenerationRequest,
    request: Request,
) -> dict[str, str]:
    """Generate free-form AI text or business copilot insights."""
    client = get_gemini_client(request)
    text = await client.generate_content(
        [{"text": req.prompt}],
        json_mode=False,
        models=TEXT_MODELS,
    )
    return {"text": text}


@app.post("/ocr/parse-structured", dependencies=[Depends(verify_internal_secret)])
async def parse_structured(
    req: StructuredRequest,
    request: Request,
) -> Any:
    """Generate structured JSON data (with fast O(k) voice intent routing when applicable)."""
    client = get_gemini_client(request)
    response_text = await client.generate_content(
        [{"text": req.prompt}],
        json_mode=True,
        system_instruction=req.systemInstruction,
        models=TEXT_MODELS,
    )
    cleaned = strip_json_fences(response_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            return parsed[0]
        return parsed
    except json.JSONDecodeError:
        return {"rawText": response_text}


@app.post("/ocr/generate-speech", dependencies=[Depends(verify_internal_secret)])
async def generate_speech(
    req: SpeechGenerationRequest,
    request: Request,
) -> dict[str, Any]:
    """Generate Hinglish-normalized neural voice audio (MP3/WAV base64 data URL)."""
    client = get_gemini_client(request)
    return await client.generate_speech(
        req.prompt,
        voice_name=req.voice_name or "Puck",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8087)

"""Comprehensive unit and API contract tests for the FMCG OCR & AI microservice."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader, PdfWriter

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

import app.cache as cache_mod
import main as main_mod
from app.cache import ModelCooldownTracker, TTLLRUCache, sha256_key
from app.gemini_client import GeminiClient
from app.ocr_utils import (
    audit_and_fix_financial_calculations,
    compress_invoice_image,
    compress_pcm_or_wav_to_mp3,
    extract_digital_pdf_text,
    pcm_to_wav,
    strip_json_fences,
)
from app.speech_normalizer import (
    normalize_hinglish_for_speech,
    try_fast_parse_voice_intent,
)


def _build_digital_pdf(text: str) -> bytes:
    """Create a valid minimal 1-page PDF with embedded searchable text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_body = f"BT\n/F1 11 Tf\n36 740 Td\n({escaped}) Tj\nET\n".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode("ascii")
            + stream_body
            + b"endstream\nendobj\n"
        ),
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for offset in offsets:
        buf.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    buf.write(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return buf.getvalue()


def _build_blank_pdf() -> bytes:
    """Create a valid PDF with no embedded text (simulating a scanned PDF)."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _build_test_jpeg(width: int = 2400, height: int = 1200) -> bytes:
    img = Image.new("RGBA", (width, height), (240, 120, 60, 255))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


# ── 1. TTLLRUCache Tests ────────────────────────────────────────────────────

def test_ttl_lru_cache_eviction_and_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1000.0
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: now)

    cache = TTLLRUCache(max_entries=2, max_bytes=1024 * 1024, default_ttl_seconds=30.0)
    assert cache.set("k1", "v1") is True
    assert cache.set("k2", "v2") is True

    # Promote k1 to MRU so k2 is evicted on inserting k3
    assert cache.get("k1") == "v1"
    assert cache.set("k3", "v3") is True
    assert cache.get("k2") is None
    assert cache.get("k1") == "v1"
    assert cache.get("k3") == "v3"

    stats = cache.stats()
    assert stats["entries"] == 2
    assert stats["evictions"] >= 1
    assert stats["hits"] == 3
    assert stats["misses"] == 1

    # Advance past TTL -> k1 and k3 expire
    now += 31.0
    assert cache.get("k1") is None
    assert cache.get("k3") is None
    assert cache.stats()["entries"] == 0


def test_ttl_lru_cache_max_bytes_bound() -> None:
    cache = TTLLRUCache(max_entries=100, max_bytes=300, default_ttl_seconds=60.0)
    assert cache.set("oversized", "x" * 500) is False
    assert len(cache) == 0

    assert cache.set("a", "1" * 80) is True
    assert cache.set("b", "2" * 80) is True
    assert cache.stats()["bytes"] <= 300
    assert cache.get("a") is None
    assert cache.get("b") == "2" * 80
    assert sha256_key("a", b"b") == sha256_key("a", b"b")
    assert sha256_key("ab", "c") != sha256_key("a", "bc")


# ── 2. ModelCooldownTracker Tests ───────────────────────────────────────────

def test_model_cooldown_tracker_cooldown_and_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 500.0
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: now)

    tracker = ModelCooldownTracker()
    assert tracker.is_available("key1", "gemini-2.5-flash") is True

    dur_429 = tracker.mark_failed("key1", "gemini-2.5-flash", status_code=429)
    assert dur_429 == 600.0
    assert tracker.is_available("key1", "gemini-2.5-flash") is False
    # Other key or model remains available
    assert tracker.is_available("key2", "gemini-2.5-flash") is True
    assert tracker.is_available("key1", "gemini-3.5-flash") is True

    dur_503 = tracker.mark_failed("key1", "gemini-3.5-flash", status_code=503)
    assert dur_503 == 60.0
    available = tracker.filter_available(
        ["gemini-2.5-flash", "gemini-3.5-flash", "gemini-2.5-flash-lite"],
        key_prefix="key1",
    )
    assert available == ["gemini-2.5-flash-lite"]

    # After 61s, 503 model recovers while 429 model stays cooled down
    now += 61.0
    assert tracker.is_available("key1", "gemini-3.5-flash") is True
    assert tracker.is_available("key1", "gemini-2.5-flash") is False

    # After another 550s (total 611s > 600s), 429 model recovers
    now += 550.0
    assert tracker.is_available("key1", "gemini-2.5-flash") is True
    assert tracker.stats()["active_cooldowns"] == 0


# ── 3. Speech Normalizer & Voice Intent Router Tests ────────────────────────

def test_normalize_hinglish_for_speech() -> None:
    raw = "Good morning Mahmood bhaiya! **Lari Traders** ki kal ki bikri ₹14,500 aur Rs. 500 udhar bakaya GST/MRP PDF — 12/06/2026."
    normalized = normalize_hinglish_for_speech(raw)

    assert "Good morning," in normalized
    assert "भैया" in normalized
    assert "लारी ट्रेडर्स" in normalized
    assert "बिक्री" in normalized
    assert "14,500 रुपये" in normalized
    assert "500 रुपये" in normalized
    assert "उधार" in normalized
    assert "बकाया" in normalized
    assert "GST और MRP" in normalized
    assert "पीडीएफ" in normalized
    assert "12/06/2026" in normalized
    assert "**" not in normalized


def test_fast_voice_intent_router_and_cfo_guard() -> None:
    voice_sys = "Parse voice command into SEND_WHATSAPP_REMINDER or SEND_SALESMAN_ALERT JSON."
    cfo_sys = "You are a CFO and Financial Analyst. Return overallScore, healthExplanation, actionChecklist."

    rem = try_fast_parse_voice_intent("Gupta Kirana ko WhatsApp reminder bhej do", voice_sys)
    assert rem == {
        "action": "SEND_WHATSAPP_REMINDER",
        "params": {"customer": "Gupta Kirana", "shopName": "Gupta Kirana"},
    }

    alert = try_fast_parse_voice_intent("Anas ko Gauri Bazar route ka alert bhej do", voice_sys)
    assert alert is not None
    assert alert["action"] == "SEND_SALESMAN_ALERT"
    assert alert["params"]["route"] == "Gauri Bazar Route"

    # Interrogative / negative / CFO report must NEVER fast-route
    assert try_fast_parse_voice_intent("Gupta Kirana ko reminder bheja kya?", voice_sys) is None
    assert try_fast_parse_voice_intent("Gupta Kirana ko WhatsApp reminder bhej do", cfo_sys) is None


# ── 4. Digital PDF vs Scanned PDF & Image Compression Tests ─────────────────

def test_digital_pdf_fast_path_vs_scanned_pdf_fallback() -> None:
    invoice_text = (
        "TAX INVOICE SAURABH AGENCY Inv No 26-27/SA-0821 Date 05/12/2026 "
        "Item: Parle G 50g MRP 5.00 Cases 10 Packs 24 Rate 4.10 Net 984.00 "
        "Discount 44.00 Taxable 940.00 GST 5% Total 987.00"
    )
    digital_pdf = _build_digital_pdf(invoice_text)
    reader = PdfReader(io.BytesIO(digital_pdf))
    assert len(reader.pages) == 1

    extracted = extract_digital_pdf_text(digital_pdf)
    assert extracted is not None
    assert "SAURABH AGENCY" in extracted
    assert len("".join(extracted.split())) >= 120

    scanned_pdf = _build_blank_pdf()
    assert extract_digital_pdf_text(scanned_pdf) is None


def test_compress_invoice_image_resizes_and_outputs_jpeg() -> None:
    raw = _build_test_jpeg(width=2400, height=1200)
    mime, b64_str = compress_invoice_image(raw)
    assert mime == "image/jpeg"
    decoded = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(decoded)) as out_img:
        assert out_img.format == "JPEG"
        assert max(out_img.size) <= 1536


# ── 5. Financial Audit & Strip Fences Tests ─────────────────────────────────

def test_audit_and_fix_financial_calculations() -> None:
    items = [
        {
            "name": "Biscuit Pack",
            "invoice_cases": 1,  # wrong, should be 5 (5 * 20 * 10 = 1000)
            "packs_per_case": 20,
            "buy_price_per_piece": 10.0,
            "net_amount": 1000.0,
            "cst_discount": 50.0,
            "taxable_value": 1000.0,  # out of sync, should become 950.0
        },
        {
            "name": "Oil Pouch",
            "invoice_cases": 2,
            "packs_per_case": 10,
            "buy_price_per_piece": 50.0,
            "net_amount": 1000.0,
            "cst_discount": 0.0,
            "taxable_value": 920.0,  # should infer cst_discount = 80.0
        },
        {
            "name": "Soap Bar",
            "invoice_cases": 1,
            "packs_per_case": 10,
            "buy_price_per_piece": 20.0,
            "net_amount": 200.0,
            "cst_discount": 20.0,
            "taxable_value": 250.0,  # > net_amount, should become 180.0
        },
    ]
    audited = audit_and_fix_financial_calculations(items)
    assert audited[0]["invoice_cases"] == 5
    assert audited[0]["taxable_value"] == 950.0
    assert audited[1]["cst_discount"] == 80.0
    assert audited[2]["taxable_value"] == 180.0

    assert strip_json_fences('```json\n{"a": 1}\n```') == '{"a": 1}'


# ── 6. MP3 / WAV Audio Compression & Fallback Tests ─────────────────────────

def test_pcm_to_wav_and_mp3_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    pcm = b"\x00\x01" * 1200  # 2400 bytes of 16-bit PCM
    wav = pcm_to_wav(pcm, sample_rate=24000, channels=1, bits_per_sample=16)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"
    assert len(wav) == 44 + len(pcm)

    # Case A: lame unavailable -> clean WAV fallback
    monkeypatch.setattr("app.ocr_utils.shutil.which", lambda _: None)
    audio_bytes, mime = asyncio.run(compress_pcm_or_wav_to_mp3(pcm, sample_rate=24000))
    assert mime == "audio/wav"
    assert audio_bytes == wav

    # Case B: lame available -> MP3 output
    async def fake_exec(*cmd: str, **kwargs: Any) -> Any:
        class _FakeProc:
            returncode = 0

            async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
                assert input == pcm
                return (b"ID3-FAKE-MP3-DATA", b"")

        return _FakeProc()

    monkeypatch.setattr("app.ocr_utils.shutil.which", lambda _: "/usr/bin/lame")
    monkeypatch.setattr("app.ocr_utils.asyncio.create_subprocess_exec", fake_exec)
    mp3_bytes, mp3_mime = asyncio.run(compress_pcm_or_wav_to_mp3(pcm, sample_rate=24000))
    assert mp3_mime == "audio/mpeg"
    assert mp3_bytes == b"ID3-FAKE-MP3-DATA"


# ── 7. Full FastAPI Endpoint Contract Tests (Mocked Gemini Transport) ───────

@pytest.fixture()
def mock_ocr_env(monkeypatch: pytest.MonkeyPatch):
    captured_requests: list[dict[str, Any]] = []
    call_counter = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_counter["count"] += 1
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append({"url": str(request.url), "body": body})

        # Simulate key rotation on first key when multi-key header/query matches key-one
        if "key=key-one" in str(request.url):
            return httpx.Response(429, text="quota exceeded")

        gen_cfg = body.get("generationConfig", {})
        modalities = gen_cfg.get("responseModalities", [])

        if "AUDIO" in modalities:
            pcm_b64 = base64.b64encode(b"\x01\x02" * 600).decode("ascii")
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/L16;rate=24000",
                                            "data": pcm_b64,
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        if gen_cfg.get("responseMimeType") == "application/json":
            if "systemInstruction" in body:
                payload_obj = {"overallScore": 82, "status": "HEALTHY"}
            else:
                payload_obj = {
                    "invoice_number": "26-27/SA-0821",
                    "invoice_date": "2026-12-05",
                    "rawItems": [
                        {
                            "name": "Parle G 50g",
                            "mrp": 5.0,
                            "batch_number": "B101",
                            "expiry_date": "2027-06-30",
                            "invoice_cases": 1,
                            "packs_per_case": 20,
                            "buy_price_per_piece": 4.0,
                            "net_amount": 400.0,  # should auto-correct invoice_cases to 5
                            "cst_discount": 20.0,
                            "taxable_value": 400.0,  # should sync to 380.0
                            "gst_percent": 5.0,
                            "offer_secondary_received": 2,
                        }
                    ],
                }
            text_out = f"```json\n{json.dumps(payload_obj)}\n```"
        else:
            text_out = "Lari Traders ka business report stable hai."

        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": text_out}]}}]},
        )

    monkeypatch.setenv("GEMINI_API_KEYS", "key-one,key-two")
    monkeypatch.setenv("INTERNAL_SECRET", "test-secret-123")

    transport = httpx.MockTransport(handler)
    mock_http = httpx.AsyncClient(transport=transport)
    monkeypatch.setattr(main_mod, "_create_http_client", lambda: mock_http)

    return SimpleNamespace(requests=captured_requests, calls=call_counter)


def test_health_auth_and_all_four_ocr_endpoints(
    mock_ocr_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = {"X-Internal-Secret": "test-secret-123"}

    with TestClient(main_mod.app) as client:
        # 1. /health (GET + HEAD)
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_json = health_res.json()
        assert health_json["status"] == "UP"
        assert health_json["api_configured"] is True
        assert health_json["api_keys_count"] == 2
        assert "content" in health_json["cache"]
        assert "speech" in health_json["cache"]
        assert client.head("/health").status_code == 200

        # Auth guard check
        assert client.post("/ocr/generate-text", json={"prompt": "hi"}).status_code == 403

        # 2. /ocr/generate-text + O(1) cache hit on repeat
        gen_res1 = client.post("/ocr/generate-text", json={"prompt": "Summary do"}, headers=headers)
        assert gen_res1.status_code == 200
        assert gen_res1.json() == {"text": "Lari Traders ka business report stable hai."}
        calls_after_first = mock_ocr_env.calls["count"]
        assert calls_after_first == 2  # key-one 429 + key-two 200

        gen_res2 = client.post("/ocr/generate-text", json={"prompt": "Summary do"}, headers=headers)
        assert gen_res2.status_code == 200
        assert gen_res2.json() == gen_res1.json()
        assert mock_ocr_env.calls["count"] == calls_after_first  # served from cache

        # 3. /ocr/parse-structured: fast-path voice intent vs CFO report
        voice_res = client.post(
            "/ocr/parse-structured",
            json={
                "prompt": "Sharma Store ko WhatsApp reminder bhej do",
                "systemInstruction": "Return JSON with SEND_WHATSAPP_REMINDER or SEND_SALESMAN_ALERT.",
            },
            headers=headers,
        )
        assert voice_res.status_code == 200
        assert voice_res.json()["action"] == "SEND_WHATSAPP_REMINDER"
        assert mock_ocr_env.calls["count"] == calls_after_first  # zero Gemini calls

        cfo_res = client.post(
            "/ocr/parse-structured",
            json={
                "prompt": "Analyze monthly CFO metrics",
                "systemInstruction": "You are a CFO. Return overallScore and healthExplanation JSON.",
            },
            headers=headers,
        )
        assert cfo_res.status_code == 200
        assert cfo_res.json() == {"overallScore": 82, "status": "HEALTHY"}

        # 4a. /ocr/scan-invoice with Digital PDF (text-only fast-path, no inlineData)
        digital_pdf = _build_digital_pdf(
            "TAX INVOICE SAURABH AGENCY DISTRIBUTORS GSTIN 09AABCS1234F1Z5 "
            "Inv No 26-27/SA-0821 Date 05-12-2026 Buyer Lari Traders Deoria "
            "Item Parle G 50g Batch B101 Expiry 06/2027 MRP 5.00 Cases 5 Packs 20 Rate 4.00 Net 400.00 Disc 20.00 Taxable 380.00 GST 5%"
        )
        pdf_res = client.post(
            "/ocr/scan-invoice",
            files={"file": ("invoice.pdf", digital_pdf, "application/pdf")},
            headers=headers,
        )
        assert pdf_res.status_code == 200
        pdf_body = pdf_res.json()
        assert pdf_body["invoice_number"] == "26-27/SA-0821"
        assert pdf_body["rawItems"][0]["invoice_cases"] == 5
        assert pdf_body["rawItems"][0]["taxable_value"] == 380.0
        last_pdf_parts = mock_ocr_env.requests[-1]["body"]["contents"][0]["parts"]
        assert len(last_pdf_parts) == 1
        assert "inlineData" not in last_pdf_parts[0]

        # 4b. /ocr/scan-invoice with Scanned PDF (multimodal inlineData fallback)
        scanned_pdf = _build_blank_pdf()
        scanned_res = client.post(
            "/ocr/scan-invoice",
            files={"file": ("scanned.pdf", scanned_pdf, "application/pdf")},
            headers=headers,
        )
        assert scanned_res.status_code == 200
        last_scanned_parts = mock_ocr_env.requests[-1]["body"]["contents"][0]["parts"]
        assert last_scanned_parts[1]["inlineData"]["mime_type"] == "application/pdf"

        # 4c. /ocr/scan-invoice with Image upload (JPEG compression)
        img_bytes = _build_test_jpeg(1800, 900)
        img_res = client.post(
            "/ocr/scan-invoice",
            files={"file": ("bill.png", img_bytes, "image/png")},
            headers=headers,
        )
        assert img_res.status_code == 200
        last_img_parts = mock_ocr_env.requests[-1]["body"]["contents"][0]["parts"]
        assert last_img_parts[1]["inlineData"]["mime_type"] == "image/jpeg"

        # 5. /ocr/generate-speech (Gemini TTS -> MP3/WAV + cache hit)
        speech_res = client.post(
            "/ocr/generate-speech",
            json={"prompt": "Good morning Lari Traders bikri ₹14,500", "voice_name": "Puck"},
            headers=headers,
        )
        assert speech_res.status_code == 200
        speech_json = speech_res.json()
        assert speech_json["success"] is True
        assert speech_json["voice"] == "Puck"
        assert speech_json["format"] in {"mp3", "wav"}
        assert speech_json["audioBase64"].startswith("data:audio/")

        # Confirm /health reflects non-zero cache hits
        final_health = client.get("/health").json()
        assert final_health["cache"]["content"]["hits"] >= 1


def test_generate_speech_edge_tts_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fallback to tuned edge-tts when Gemini TTS keys/models fail."""
    async def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="overloaded")

    class _FakeCommunicate:
        def __init__(
            self,
            text: str,
            voice: str,
            rate: str = "+0%",
            pitch: str = "+0Hz",
        ) -> None:
            assert "लारी ट्रेडर्स" in text
            assert voice == "hi-IN-SwaraNeural"
            assert rate == "+0%"
            assert pitch == "-2Hz"

        async def stream(self):
            yield {"type": "audio", "data": b"EDGE-MP3-BYTES"}

    import edge_tts

    monkeypatch.setattr(edge_tts, "Communicate", _FakeCommunicate)
    client = GeminiClient(
        api_keys=["only-key"],
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)),
    )
    res = asyncio.run(client.generate_speech("Good morning Lari Traders", voice_name="Kore"))
    asyncio.run(client.aclose())
    assert res["success"] is True
    assert res["voice"] == "hi-IN-SwaraNeural"
    assert res["format"] == "mp3"
    assert res["audioBase64"] == "data:audio/mpeg;base64," + base64.b64encode(b"EDGE-MP3-BYTES").decode("ascii")

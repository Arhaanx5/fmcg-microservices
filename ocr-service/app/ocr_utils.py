"""OCR document, image, financial audit, and audio compression utilities."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import shutil
import struct
from typing import Any

from PIL import Image, ImageOps
from pypdf import PdfReader

logger = logging.getLogger("ocr-service.utils")

_MIN_DIGITAL_PDF_NON_WS_CHARS: int = 120
_MAX_IMAGE_DIMENSION: int = 1536
_JPEG_QUALITY: int = 92
_LAME_TIMEOUT_SECONDS: float = 30.0


def strip_json_fences(raw_text: str) -> str:
    """Remove markdown ```json or ``` fences from raw AI output."""
    if not raw_text:
        return ""
    cleaned = raw_text.strip()
    lower = cleaned.lower()
    if "```json" in lower:
        start = lower.find("```json") + len("```json")
        end = cleaned.find("```", start)
        if end != -1:
            return cleaned[start:end].strip()
        return cleaned[start:].strip()
    if "```" in cleaned:
        start = cleaned.find("```") + len("```")
        end = cleaned.find("```", start)
        if end != -1:
            return cleaned[start:end].strip()
        return cleaned[start:].strip()
    return cleaned


def extract_digital_pdf_text(
    pdf_bytes: bytes,
    max_pages: int = 10,
) -> str | None:
    """Extract embedded text from digital PDFs up to ``max_pages``.

    Returns the extracted text when at least 120 non-whitespace characters are
    present (avoiding multimodal vision tokens on digital e-invoices), or
    ``None`` so scanned/image PDFs fall back cleanly to Gemini vision.
    """
    if not pdf_bytes or max_pages <= 0:
        return None

    try:
        with io.BytesIO(pdf_bytes) as pdf_buf:
            reader = PdfReader(pdf_buf)
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception:
                    return None

            page_texts: list[str] = []
            non_ws_count = 0
            limit = min(max_pages, len(reader.pages))

            for idx in range(limit):
                text = (reader.pages[idx].extract_text() or "").strip()
                if text:
                    page_texts.append(text)
                    non_ws_count += sum(1 for ch in text if not ch.isspace())

            if non_ws_count >= _MIN_DIGITAL_PDF_NON_WS_CHARS:
                combined = "\n".join(page_texts)
                logger.info(
                    "Extracted digital PDF text (%d pages, %d non-ws chars).",
                    limit,
                    non_ws_count,
                )
                return combined

            logger.info(
                "PDF yielded only %d non-ws chars (< %d); falling back to multimodal vision.",
                non_ws_count,
                _MIN_DIGITAL_PDF_NON_WS_CHARS,
            )
            return None
    except Exception as exc:
        logger.warning("Digital PDF text extraction failed (%s); falling back to vision.", exc)
        return None


def _detect_fallback_image_mime(raw_bytes: bytes) -> str:
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def compress_invoice_image(raw_bytes: bytes) -> tuple[str, str]:
    """Normalize EXIF orientation, resize to max 1536px RGB, JPEG-encode (q=92).

    Returns ``(mime_type, base64_data)`` and promptly releases intermediate
    image and byte buffers.
    """
    if not raw_bytes:
        return ("image/jpeg", "")

    img: Image.Image | None = None
    transposed: Image.Image | None = None
    rgb_img: Image.Image | None = None

    try:
        with io.BytesIO(raw_bytes) as in_buf:
            img = Image.open(in_buf)
            img.load()

            try:
                transposed = ImageOps.exif_transpose(img)
            except Exception as rot_err:
                logger.warning("EXIF rotation skipped: %s", rot_err)
                transposed = img

            if transposed is not img:
                img.close()
                img = transposed
            transposed = None

            if img.mode != "RGB":
                rgb_img = img.convert("RGB")
                img.close()
                img = rgb_img
                rgb_img = None

            if img.width > _MAX_IMAGE_DIMENSION or img.height > _MAX_IMAGE_DIMENSION:
                img.thumbnail(
                    (_MAX_IMAGE_DIMENSION, _MAX_IMAGE_DIMENSION),
                    Image.Resampling.LANCZOS,
                )

            with io.BytesIO() as out_buf:
                img.save(out_buf, format="JPEG", quality=_JPEG_QUALITY, optimize=True)
                compressed_bytes = out_buf.getvalue()

        b64_data = base64.b64encode(compressed_bytes).decode("ascii")
        logger.info(
            "Compressed invoice image from %d to %d bytes.",
            len(raw_bytes),
            len(compressed_bytes),
        )
        return ("image/jpeg", b64_data)
    except Exception as exc:
        logger.error("Failed to compress image (%s); returning raw payload.", exc)
        fallback_mime = _detect_fallback_image_mime(raw_bytes)
        return (fallback_mime, base64.b64encode(raw_bytes).decode("ascii"))
    finally:
        for handle in (rgb_img, transposed, img):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def audit_and_fix_financial_calculations(
    items_list: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Single-pass O(n) financial audit on extracted invoice line items.

    1. Corrects swapped/misread ``invoice_cases`` via ``net_amount / (buy_price * packs_per_case)``.
    2. Caps ``taxable_value`` when it exceeds ``net_amount``.
    3. Keeps ``cst_discount`` and ``taxable_value`` consistent (``taxable_value = net_amount - cst_discount``).
    """
    if not items_list:
        return []

    for item in items_list:
        if not isinstance(item, dict):
            continue

        net_amt = _safe_float(item.get("net_amount"))
        cst_disc = _safe_float(item.get("cst_discount"))
        taxable = _safe_float(item.get("taxable_value"))
        buy_price = _safe_float(item.get("buy_price_per_piece"))
        packs_per_case = _safe_int(item.get("packs_per_case"))
        cases = _safe_int(item.get("invoice_cases"))

        # 1. Verify invoice_cases mathematically against net_amount
        if net_amt > 0 and buy_price > 0 and packs_per_case > 0:
            per_case_cost = buy_price * packs_per_case
            expected_cases = round(net_amt / per_case_cost)
            if expected_cases >= 1 and expected_cases != cases:
                expected_net = expected_cases * per_case_cost
                tolerance = max(2.0, net_amt * 0.01)
                if abs(net_amt - expected_net) <= tolerance:
                    logger.warning(
                        "Cases Audit Corrected for '%s': was %s, corrected to %s (net=%s, per_case=%.2f)",
                        item.get("name"),
                        cases,
                        expected_cases,
                        net_amt,
                        per_case_cost,
                    )
                    item["invoice_cases"] = expected_cases

        # 2. If taxable > net_amount, AI read wrong column — apply auto-correction
        if net_amt > 0 and taxable > net_amt:
            corrected = round(max(0.0, net_amt - cst_disc), 2)
            logger.warning(
                "Financial Audit Corrected taxable_value for '%s': was %s, corrected to %s (net=%s, disc=%s)",
                item.get("name"),
                taxable,
                corrected,
                net_amt,
                cst_disc,
            )
            item["taxable_value"] = corrected
            taxable = corrected

        # 3. Keep cst_discount and taxable_value in sync
        if net_amt > 0 and cst_disc > 0 and abs(taxable - net_amt) < 0.01:
            corrected = round(max(0.0, net_amt - cst_disc), 2)
            logger.warning(
                "Discount Sync Corrected taxable_value for '%s': was %s, corrected to %s (net=%s, disc=%s)",
                item.get("name"),
                taxable,
                corrected,
                net_amt,
                cst_disc,
            )
            item["taxable_value"] = corrected
        elif net_amt > 0 and 0 < taxable < net_amt and cst_disc == 0:
            inferred_disc = round(net_amt - taxable, 2)
            if inferred_disc >= 0.05:
                logger.warning(
                    "Discount Audit Inferred cst_discount for '%s': %s (net=%s, taxable=%s)",
                    item.get("name"),
                    inferred_disc,
                    net_amt,
                    taxable,
                )
                item["cst_discount"] = inferred_disc

    return items_list


def pcm_to_wav(
    pcm_bytes: bytes,
    sample_rate: int = 24000,
    channels: int = 1,
    bits_per_sample: int = 16,
) -> bytes:
    """Wrap raw signed little-endian PCM bytes in a 44-byte RIFF/WAVE header."""
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    subchunk2_size = len(pcm_bytes)
    chunk_size = 36 + subchunk2_size
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        chunk_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        subchunk2_size,
    )
    return header + pcm_bytes


def _extract_pcm_and_wav(
    audio_bytes: bytes,
    sample_rate: int,
    channels: int,
    bits_per_sample: int,
) -> tuple[bytes, bytes | None, int, int]:
    """Return ``(pcm_bytes, existing_wav_or_none, sample_rate, channels)``."""
    is_wav = (
        len(audio_bytes) >= 44
        and audio_bytes[:4] == b"RIFF"
        and audio_bytes[8:12] == b"WAVE"
    )
    if not is_wav:
        return (audio_bytes, None, sample_rate, channels)

    parsed_channels = channels
    parsed_rate = sample_rate
    offset = 12
    pcm_data = audio_bytes[44:]
    total = len(audio_bytes)

    while offset + 8 <= total:
        chunk_id = audio_bytes[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", audio_bytes, offset + 4)[0]
        data_start = offset + 8
        data_end = min(total, data_start + chunk_size)
        if chunk_id == b"fmt " and chunk_size >= 16 and data_end - data_start >= 16:
            _, parsed_channels, parsed_rate = struct.unpack_from("<HHI", audio_bytes, data_start)
        elif chunk_id == b"data":
            pcm_data = audio_bytes[data_start:data_end]
            break
        offset = data_start + chunk_size + (chunk_size & 1)

    return (pcm_data, audio_bytes, parsed_rate or sample_rate, parsed_channels or channels)


async def compress_pcm_or_wav_to_mp3(
    audio_bytes: bytes,
    sample_rate: int = 24000,
    channels: int = 1,
    bits_per_sample: int = 16,
) -> tuple[bytes, str]:
    """Encode raw PCM or WAV audio to 64kbps MP3 via ``lame`` stdin/stdout.

    Falls back cleanly to ``(wav_bytes, "audio/wav")`` if ``lame`` is missing
    or fails during execution.
    """
    pcm_bytes, existing_wav, effective_rate, effective_channels = _extract_pcm_and_wav(
        audio_bytes,
        sample_rate=sample_rate,
        channels=channels,
        bits_per_sample=bits_per_sample,
    )

    def _wav_fallback() -> tuple[bytes, str]:
        if existing_wav is not None:
            return (existing_wav, "audio/wav")
        return (
            pcm_to_wav(
                pcm_bytes,
                sample_rate=effective_rate,
                channels=effective_channels,
                bits_per_sample=bits_per_sample,
            ),
            "audio/wav",
        )

    if not pcm_bytes:
        return _wav_fallback()

    lame_bin = shutil.which("lame")
    if not lame_bin:
        return _wav_fallback()

    rate_khz = f"{effective_rate / 1000.0:g}"
    cmd = [
        lame_bin,
        "-r",
        "-s",
        rate_khz,
    ]
    if effective_channels == 1:
        cmd.extend(["-m", "m"])
    cmd.extend([
        "-b",
        "64",
        "--signed",
        "--little-endian",
        "--quiet",
        "-",
        "-",
    ])

    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_data, stderr_data = await asyncio.wait_for(
            proc.communicate(input=pcm_bytes),
            timeout=_LAME_TIMEOUT_SECONDS,
        )
        if proc.returncode == 0 and stdout_data:
            return (stdout_data, "audio/mpeg")
        logger.warning(
            "lame exited with code %s: %s",
            proc.returncode,
            (stderr_data or b"").decode("utf-8", errors="replace")[:200],
        )
    except asyncio.TimeoutError:
        logger.warning("lame MP3 encoding timed out after %.1fs; falling back to WAV.", _LAME_TIMEOUT_SECONDS)
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
    except Exception as exc:
        logger.warning("lame MP3 encoding failed (%s); falling back to WAV.", exc)

    return _wav_fallback()

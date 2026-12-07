"""Shared async Gemini HTTP client with multi-key cooldowns, caching, and TTS compression."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from typing import Any, Sequence

import httpx
from fastapi import HTTPException

from app.cache import ModelCooldownTracker, TTLLRUCache, key_prefix, sha256_key
from app.ocr_utils import compress_pcm_or_wav_to_mp3, strip_json_fences
from app.speech_normalizer import (
    normalize_hinglish_for_speech,
    try_fast_parse_voice_intent,
)

logger = logging.getLogger("ocr-service.gemini")

GEMINI_API_BASE: str = "https://generativelanguage.googleapis.com/v1beta/models"

# Dedicated Gemini model pools so Chat/Briefing traffic never exhausts Invoice OCR quota
OCR_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
)

TEXT_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
)

FALLBACK_MODELS: tuple[str, ...] = OCR_MODELS

TTS_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-3.8-flash-lite-tts",
)

FEMALE_VOICES: frozenset[str] = frozenset({
    "kore",
    "aoede",
    "leda",
    "zephyr",
    "callirrhoe",
    "despina",
    "erinome",
    "achernar",
    "autonoe",
    "laomedeia",
})

_EDGE_TTS_RATE: str = "+0%"
_EDGE_TTS_PITCH: str = "-2Hz"
_FALLBACK_SPEECH_CACHE_TTL_SECONDS: float = 300.0
_MIME_RATE_RE: re.Pattern[str] = re.compile(r"rate=(\d+)", re.IGNORECASE)


class GeminiClientError(HTTPException):
    """HTTP-compatible exception raised when Gemini/TTS generation fails."""

    def __init__(self, status_code: int = 500, detail: str = "Gemini request failed") -> None:
        super().__init__(status_code=status_code, detail=detail)


def load_gemini_api_keys() -> list[str]:
    """Load unique Gemini API keys from ``GEMINI_API_KEYS`` or ``GEMINI_API_KEY``."""
    raw_multi = os.environ.get("GEMINI_API_KEYS", "")
    keys: list[str] = []
    seen: set[str] = set()

    if raw_multi:
        for candidate in raw_multi.split(","):
            cleaned = candidate.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                keys.append(cleaned)

    if not keys:
        single = os.environ.get("GEMINI_API_KEY", "").strip()
        if single:
            keys.append(single)

    return keys


def _build_content_cache_key(
    parts: Sequence[dict[str, Any]],
    json_mode: bool,
    system_instruction: str | None,
    models: Sequence[str],
) -> str:
    key_parts: list[bytes | str] = [
        "content",
        "json" if json_mode else "text",
        system_instruction or "",
        ",".join(models),
    ]
    for part in parts:
        if isinstance(part, dict) and "text" in part and len(part) == 1:
            key_parts.append("t")
            key_parts.append(str(part["text"]))
        elif isinstance(part, dict) and "inlineData" in part:
            inline = part["inlineData"] or {}
            key_parts.append("i")
            key_parts.append(str(inline.get("mime_type", "")))
            key_parts.append(str(inline.get("data", "")))
        else:
            key_parts.append("o")
            key_parts.append(json.dumps(part, sort_keys=True, ensure_ascii=False))
    return sha256_key(*key_parts)


def _extract_text_from_response(res_data: dict[str, Any]) -> str:
    candidates = res_data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini response contained no candidates")
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    if not parts:
        raise ValueError("Gemini response candidate contained no parts")

    non_thought_texts: list[str] = []
    fallback_texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        text = part.get("text")
        if isinstance(text, str) and text.strip():
            fallback_texts.append(text.strip())
            if not part.get("thought"):
                non_thought_texts.append(text.strip())

    chosen = non_thought_texts or fallback_texts
    if not chosen:
        raise ValueError("Gemini response contained no text output")
    return "\n".join(chosen).strip()


def _parse_pcm_sample_rate(mime_type: str | None, default: int = 24000) -> int:
    if not mime_type:
        return default
    match = _MIME_RATE_RE.search(mime_type)
    if match:
        try:
            rate = int(match.group(1))
            if 8000 <= rate <= 96000:
                return rate
        except ValueError:
            pass
    return default


class GeminiClient:
    """Async Gemini client with connection pooling, key+model cooldowns, and O(1) caches."""

    def __init__(
        self,
        *,
        api_keys: Sequence[str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        content_cache: TTLLRUCache | None = None,
        speech_cache: TTLLRUCache | None = None,
        cooldown_tracker: ModelCooldownTracker | None = None,
        request_timeout: float = 25.0,
        tts_timeout: float = 45.0,
    ) -> None:
        self._explicit_api_keys: list[str] | None = (
            [k.strip() for k in api_keys if k and k.strip()]
            if api_keys is not None
            else None
        )
        self._client: httpx.AsyncClient | None = http_client
        self._owns_client: bool = http_client is None

        self.content_cache: TTLLRUCache = content_cache or TTLLRUCache(
            max_entries=256,
            max_bytes=32 * 1024 * 1024,
            default_ttl_seconds=3600.0,
        )
        self.speech_cache: TTLLRUCache = speech_cache or TTLLRUCache(
            max_entries=128,
            max_bytes=24 * 1024 * 1024,
            default_ttl_seconds=3600.0,
        )
        self.cooldown_tracker: ModelCooldownTracker = (
            cooldown_tracker or ModelCooldownTracker()
        )
        self.request_timeout: float = float(request_timeout)
        self.tts_timeout: float = float(tts_timeout)

    @property
    def api_keys(self) -> list[str]:
        if self._explicit_api_keys is not None:
            return self._explicit_api_keys
        return load_gemini_api_keys()

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_connections=100,
                    max_keepalive_connections=20,
                    keepalive_expiry=30.0,
                ),
                timeout=httpx.Timeout(
                    connect=10.0,
                    read=max(self.request_timeout, self.tts_timeout),
                    write=15.0,
                    pool=10.0,
                ),
                headers={"Content-Type": "application/json"},
            )
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        """Close the owned ``httpx.AsyncClient`` connection pool cleanly."""
        if self._owns_client and self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def stats(self) -> dict[str, Any]:
        """Return O(1) client health, cache, and cooldown telemetry."""
        keys = self.api_keys
        return {
            "api_configured": bool(keys),
            "api_keys_count": len(keys),
            "content_cache": self.content_cache.stats(),
            "speech_cache": self.speech_cache.stats(),
            "cooldowns": self.cooldown_tracker.stats(),
        }

    async def generate_content(
        self,
        parts: Sequence[dict[str, Any]],
        *,
        json_mode: bool = False,
        system_instruction: str | None = None,
        models: Sequence[str] | None = None,
        use_cache: bool = True,
        cache_ttl_seconds: float | None = None,
        cache_key: str | None = None,
    ) -> str:
        """Execute a Gemini ``generateContent`` request with O(1) caching and cooldowns."""
        model_pool: tuple[str, ...] = tuple(models) if models else FALLBACK_MODELS

        # Deterministic O(k) fast-path for unambiguous structured voice action commands
        if (
            json_mode
            and system_instruction
            and len(parts) == 1
            and isinstance(parts[0], dict)
            and isinstance(parts[0].get("text"), str)
        ):
            fast_intent = try_fast_parse_voice_intent(
                parts[0]["text"],
                system_instruction=system_instruction,
            )
            if fast_intent is not None:
                logger.info("Resolved structured voice intent via deterministic fast-path.")
                return json.dumps(fast_intent)

        effective_cache_key: str | None = None
        if use_cache:
            effective_cache_key = cache_key or _build_content_cache_key(
                parts,
                json_mode,
                system_instruction,
                model_pool,
            )
            cached = self.content_cache.get(effective_cache_key)
            if cached is not None:
                logger.info("Content cache hit (key=%s...).", effective_cache_key[:12])
                return cached

        keys = self.api_keys
        if not keys:
            raise GeminiClientError(
                status_code=500,
                detail="GEMINI_API_KEY environment variable is not configured.",
            )

        base_gen_config: dict[str, Any] = {}
        if json_mode:
            base_gen_config["responseMimeType"] = "application/json"

        base_payload: dict[str, Any] = {
            "contents": [{"parts": list(parts)}],
            "generationConfig": base_gen_config,
        }
        if system_instruction:
            base_payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }

        client = self._ensure_client()
        last_error: str | None = None
        attempted_any = False

        for model_name in model_pool:
            model_gen_config = dict(base_gen_config)
            if "2.5-flash" in model_name:
                model_gen_config["thinkingConfig"] = {"thinkingBudget": 256}
            model_payload = dict(base_payload)
            model_payload["generationConfig"] = model_gen_config

            for api_key in keys:
                kp = key_prefix(api_key)
                if not self.cooldown_tracker.is_available(kp, model_name):
                    continue

                attempted_any = True
                url = f"{GEMINI_API_BASE}/{model_name}:generateContent?key={api_key}"
                logger.info(
                    "Attempting Gemini request (model=%s, key=%s...).",
                    model_name,
                    kp,
                )

                try:
                    res = await client.post(
                        url,
                        json=model_payload,
                        timeout=self.request_timeout,
                    )
                    if res.status_code == 200:
                        text = _extract_text_from_response(res.json())
                        self.cooldown_tracker.mark_success(kp, model_name)
                        if use_cache and effective_cache_key and text:
                            should_cache = True
                            if json_mode:
                                try:
                                    json.loads(strip_json_fences(text))
                                except Exception:
                                    should_cache = False
                                    logger.warning(
                                        "Skipping content cache for invalid JSON response (model=%s).",
                                        model_name,
                                    )
                            if should_cache:
                                self.content_cache.set(
                                    effective_cache_key,
                                    text,
                                    ttl_seconds=cache_ttl_seconds,
                                )
                        logger.info(
                            "Gemini request succeeded (model=%s, key=%s...).",
                            model_name,
                            kp,
                        )
                        return text

                    self.cooldown_tracker.mark_failed(
                        kp,
                        model_name,
                        status_code=res.status_code,
                    )
                    last_error = f"HTTP {res.status_code}: {res.text[:200]}"
                    logger.warning(
                        "Model %s (key=%s...) failed with %s",
                        model_name,
                        kp,
                        last_error,
                    )
                except Exception as exc:
                    self.cooldown_tracker.mark_failed(kp, model_name, status_code=None)
                    last_error = str(exc)
                    logger.error(
                        "Error calling Gemini model %s (key=%s...): %s",
                        model_name,
                        kp,
                        exc,
                    )

        if not attempted_any and last_error is None:
            last_error = "All (key, model) pairs are currently in cooldown"

        raise GeminiClientError(
            status_code=500,
            detail=f"All Gemini models exhausted. Last error: {last_error}",
        )

    async def generate_speech(
        self,
        prompt: str,
        voice_name: str = "Puck",
        *,
        use_cache: bool = True,
        cache_ttl_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Generate Hinglish-normalized neural TTS audio with MP3 compression & caching."""
        spoken_prompt = normalize_hinglish_for_speech(prompt)
        if not spoken_prompt:
            raise GeminiClientError(
                status_code=400,
                detail="Speech prompt cannot be empty.",
            )

        resolved_voice = (voice_name or "Puck").strip() or "Puck"
        is_female_voice = resolved_voice.lower() in FEMALE_VOICES
        cache_key = sha256_key("speech", resolved_voice.lower(), spoken_prompt)

        if use_cache:
            cached = self.speech_cache.get(cache_key)
            if cached is not None:
                logger.info("Speech cache hit (voice=%s).", resolved_voice)
                return dict(cached)

        keys = self.api_keys
        last_error: str | None = None

        if keys:
            payload = {
                "contents": [{"parts": [{"text": spoken_prompt}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {
                                "voiceName": resolved_voice,
                            }
                        }
                    },
                },
            }
            client = self._ensure_client()

            for model_name in TTS_MODELS:
                for api_key in keys:
                    kp = key_prefix(api_key)
                    if not self.cooldown_tracker.is_available(kp, model_name):
                        continue

                    url = f"{GEMINI_API_BASE}/{model_name}:generateContent?key={api_key}"
                    logger.info(
                        "Attempting Gemini TTS (model=%s, voice=%s, key=%s...).",
                        model_name,
                        resolved_voice,
                        kp,
                    )
                    try:
                        res = await client.post(
                            url,
                            json=payload,
                            timeout=self.tts_timeout,
                        )
                        if res.status_code == 200:
                            res_data = res.json()
                            cand = (res_data.get("candidates") or [{}])[0]
                            part = ((cand.get("content") or {}).get("parts") or [{}])[0]
                            inline_data = part.get("inlineData") or {}
                            raw_audio_b64 = inline_data.get("data")
                            if raw_audio_b64:
                                self.cooldown_tracker.mark_success(kp, model_name)
                                raw_bytes = base64.b64decode(raw_audio_b64)
                                inline_mime = (inline_data.get("mimeType") or "").lower()

                                if "mpeg" in inline_mime or "mp3" in inline_mime:
                                    audio_bytes = raw_bytes
                                    mime_type = "audio/mpeg"
                                else:
                                    sample_rate = _parse_pcm_sample_rate(inline_mime, default=24000)
                                    audio_bytes, mime_type = await compress_pcm_or_wav_to_mp3(
                                        raw_bytes,
                                        sample_rate=sample_rate,
                                    )

                                audio_fmt = "mp3" if mime_type == "audio/mpeg" else "wav"
                                audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
                                result = {
                                    "success": True,
                                    "audioBase64": f"data:{mime_type};base64,{audio_b64}",
                                    "voice": resolved_voice,
                                    "format": audio_fmt,
                                }
                                if use_cache:
                                    self.speech_cache.set(
                                        cache_key,
                                        result,
                                        ttl_seconds=cache_ttl_seconds,
                                    )
                                logger.info(
                                    "Generated %d bytes %s audio via %s (%s).",
                                    len(audio_bytes),
                                    audio_fmt.upper(),
                                    model_name,
                                    resolved_voice,
                                )
                                return dict(result)

                            last_error = f"Empty inlineData from {model_name}"
                            self.cooldown_tracker.mark_failed(kp, model_name, status_code=500)
                        else:
                            self.cooldown_tracker.mark_failed(
                                kp,
                                model_name,
                                status_code=res.status_code,
                            )
                            last_error = f"HTTP {res.status_code}: {res.text[:200]}"
                            logger.warning(
                                "TTS Model %s (key=%s...) failed: %s",
                                model_name,
                                kp,
                                last_error,
                            )
                    except Exception as exc:
                        self.cooldown_tracker.mark_failed(kp, model_name, status_code=None)
                        last_error = str(exc)
                        logger.error(
                            "Error during Gemini TTS with %s (key=%s...): %s",
                            model_name,
                            kp,
                            exc,
                        )
            if last_error is None:
                last_error = "All Gemini TTS (key, model) pairs are in cooldown"
        else:
            last_error = "GEMINI_API_KEY not configured"

        # Fallback: Tuned Microsoft Edge Neural TTS
        try:
            import edge_tts

            edge_voice = (
                "hi-IN-SwaraNeural"
                if is_female_voice
                else "hi-IN-MadhurNeural"
            )
            logger.info(
                "Falling back to edge-tts (%s, rate=%s, pitch=%s)...",
                edge_voice,
                _EDGE_TTS_RATE,
                _EDGE_TTS_PITCH,
            )
            communicate = edge_tts.Communicate(
                spoken_prompt,
                edge_voice,
                rate=_EDGE_TTS_RATE,
                pitch=_EDGE_TTS_PITCH,
            )
            audio_chunks: list[bytes] = []
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    audio_chunks.append(chunk["data"])
            mp3_bytes = b"".join(audio_chunks)
            if mp3_bytes:
                mp3_b64 = base64.b64encode(mp3_bytes).decode("ascii")
                result = {
                    "success": True,
                    "audioBase64": f"data:audio/mpeg;base64,{mp3_b64}",
                    "voice": edge_voice,
                    "format": "mp3",
                }
                if use_cache:
                    fallback_ttl = (
                        min(float(cache_ttl_seconds), _FALLBACK_SPEECH_CACHE_TTL_SECONDS)
                        if cache_ttl_seconds is not None
                        else _FALLBACK_SPEECH_CACHE_TTL_SECONDS
                    )
                    self.speech_cache.set(
                        cache_key,
                        result,
                        ttl_seconds=fallback_ttl,
                    )
                logger.info(
                    "Generated %d bytes MP3 audio via edge-tts fallback (%s).",
                    len(mp3_bytes),
                    edge_voice,
                )
                return dict(result)
            last_error = f"{last_error}; edge-tts returned empty audio"
        except Exception as edge_err:
            logger.error("edge-tts fallback failed: %s", edge_err)
            last_error = f"{last_error}; edge-tts: {edge_err}"

        raise GeminiClientError(
            status_code=500,
            detail=f"TTS generation failed. Last error: {last_error}",
        )

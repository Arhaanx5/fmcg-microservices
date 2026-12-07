"""Pre-compiled single-pass Hinglish speech normalizer and fast voice intent router."""

from __future__ import annotations

import re
from typing import Any

# ── Speech Normalization (Single-pass O(n), zero per-call regex compile) ─────

_HINGLISH_DEVANAGARI_MAP: dict[str, str] = {
    "udhar": "उधार",
    "udhaar": "उधार",
    "bakaya": "बकाया",
    "bakaaya": "बकाया",
    "bikri": "बिक्री",
    "bikree": "बिक्री",
    "rupaye": "रुपये",
    "rupees": "रुपये",
    "dukan": "दुकान",
    "dukaan": "दुकान",
    "maal": "माल",
    "mahine": "महीने",
    "subah": "सुबह",
    "bhai": "भाई",
    "bhaiya": "भैया",
    "cod": "सीओडी",
    "pdf": "पीडीएफ",
    "uat": "यूएटी",
}

# Single-pass master pattern covering greetings, currency, Hinglish phonetics,
# acronym slashes, dashes, stray markdown markers, and extra horizontal spaces.
_MASTER_SPEECH_RE: re.Pattern[str] = re.compile(
    r"(?:"
    # 1. Gentle pause comma after greeting when followed by words without punctuation
    r"(?<![\w])(?P<greeting>(?i:Good\s+(?:morning|afternoon|evening)|Namaste|Namaskar|Suprabhat|Assalam\s+(?:o\s+)?(?:alaikum|walekum)|Hello))(?=\s+(?![,!.?:;\u2014-])\w)"
    r"|"
    # 2. Indian currency amounts: ₹14,500 / Rs. 500 / INR 1,200 (avoid duplicating existing rupaye)
    r"(?P<currency>(?:₹|\b(?i:Rs\.?|INR))\s*(?P<amount>\d[\d,]*(?:\.\d+)?)(?:\s*/-)?)(?:\s*(?i:rupaye|rupees))?"
    r"|"
    # 3. Brand and phonetic Hindi/Hinglish normalization (single tone for Swara & Gemini)
    r"\b(?P<lari_traders>(?i:Lari\s+Traders))\b"
    r"|"
    r"\b(?P<lari>(?i:Lari))\b"
    r"|"
    r"\b(?P<hinglish>(?i:udha+r|baka+ya|bikr(?:i|ee)|rupaye|rupees|duka+n|maal|mahine|subah|bhai(?:ya)?)|COD|PDF|UAT)\b"
    r"|"
    # 4. Word/acronym separators like MRP/GST -> " और " (preserves dates 12/06/2026)
    r"(?P<slash>(?<=[A-Za-z])/(?=[A-Za-z]))"
    r"|"
    # 5. Em-dash / double-hyphen pauses -> natural comma pause
    r"(?P<dash>\s*(?:\u2014|--)\s*)"
    r"|"
    # 6. Stray markdown characters that TTS engines may read literally
    r"(?P<markdown>[*_`#]+)"
    r"|"
    # 7. Repeated horizontal whitespace
    r"(?P<spaces>[ \t]{2,})"
    r")"
)


def _speech_replace(match: re.Match[str]) -> str:
    group = match.lastgroup
    if group == "greeting":
        return f"{match.group('greeting')},"
    if group == "currency":
        return f"{match.group('amount')} रुपये"
    if group == "lari_traders":
        return "लारी ट्रेडर्स"
    if group == "lari":
        return "लारी"
    if group == "hinglish":
        return _HINGLISH_DEVANAGARI_MAP[match.group("hinglish").lower()]
    if group == "slash":
        return " और "
    if group == "dash":
        return ", "
    if group == "markdown":
        return ""
    if group == "spaces":
        return " "
    return match.group(0)


def normalize_hinglish_for_speech(text: str) -> str:
    """Normalize Hinglish text in O(n) single pass for natural Indian TTS playback.

    - Formats ``₹14,500`` / ``Rs. 500`` / ``INR 500`` as ``14,500 रुपये``.
    - Converts Roman Hindi problem-words (``Lari Traders``, ``udhar``, ``bakaya``,
      ``bikri``, ``dukan``, ``bhai``) to Devanagari so both ``hi-IN-SwaraNeural``
      and Gemini TTS maintain one natural Indian voice cadence.
    - Expands letter slashes like ``MRP/GST`` to ``MRP और GST`` (preserving dates).
    - Adds a gentle comma pause after greetings without injecting prompt instructions.
    """
    if not text:
        return ""
    stripped = text.strip()
    if not stripped:
        return ""
    normalized = _MASTER_SPEECH_RE.sub(_speech_replace, stripped)
    return normalized.strip()


# ── Deterministic Fast-Path Voice Intent Router (O(k), zero Gemini call) ─────

_MAX_FAST_VOICE_PROMPT_CHARS: int = 240

# Only activate when system_instruction explicitly describes structured voice action parsing,
# never for CFO Business Health Reports (DashboardAiService.java lines 218-440) or other schemas.
_CFO_HEALTH_SCHEMA_RE: re.Pattern[str] = re.compile(
    r"(?:overallScore|healthExplanation|actionChecklist|Financial\s+Analyst|Business\s+Health\s+Report)",
    re.IGNORECASE,
)
_VOICE_ACTION_SYSTEM_RE: re.Pattern[str] = re.compile(
    r"(?:SEND_WHATSAPP_REMINDER|SEND_SALESMAN_ALERT|\bvoice[\s_-]*(?:action|command|intent)\b)",
    re.IGNORECASE,
)

# Reject complex, negated, multi-clause, or interrogative queries so Gemini handles them safely.
_AMBIGUOUS_VOICE_RE: re.Pattern[str] = re.compile(
    r"(?:[?？]|\b(?:kya|kyun|kyu|kaise|kitna|kitne|kitni|kab|kaun|kaha|kahan|mat|nahi|nahin|don't|dont|not|what|why|how|when|which|aur|ya|or)\b)",
    re.IGNORECASE,
)

# Salesman route alert: e.g. "Anas ko Gauri Bazar route ka alert bhej do"
_SALESMAN_KEYWORD_RE: re.Pattern[str] = re.compile(
    r"\b(?:salesman|anas|route)\b",
    re.IGNORECASE,
)
_SALESMAN_ROUTE_EXTRACT_RE: re.Pattern[str] = re.compile(
    r"(?:(?:\b(?:anas|salesman)\b.*?\b(?:ko|on|for|pe|par)\s+)|^)(?!(?:anas|salesman)\b)(?P<route>[A-Za-z0-9][A-Za-z0-9\s-]{1,40}?)\s+route\b",
    re.IGNORECASE,
)
_ALERT_VERB_RE: re.Pattern[str] = re.compile(
    r"\b(?:alert|bhej|bhejo|bhejna|send|message|notify|bata|batao)\b",
    re.IGNORECASE,
)

# WhatsApp reminder: e.g. "Gupta Kirana ko WhatsApp reminder bhej do" / "send whatsapp reminder to Sharma Store"
_WHATSAPP_REMINDER_TRIGGER_RE: re.Pattern[str] = re.compile(
    r"\b(?:whatsapp|reminder|vasooli)\b",
    re.IGNORECASE,
)
_WHATSAPP_TARGET_BEFORE_KO_RE: re.Pattern[str] = re.compile(
    r"^(?:(?:please|plz|bhai|admin)\s+)?(?P<target>[A-Za-z0-9][A-Za-z0-9&'.\-\s]{1,50}?)\s+(?:ko|ka|ki)\s+(?:ek\s+)?(?:whatsapp|payment|udhar|udhaar|bakaya|bakaaya|vasooli)?\s*(?:whatsapp|reminder|alert|message)\b",
    re.IGNORECASE,
)
_WHATSAPP_TARGET_AFTER_TO_RE: re.Pattern[str] = re.compile(
    r"\b(?:whatsapp|reminder|alert)\s+(?:to|for|ko)\s+(?P<target>[A-Za-z0-9][A-Za-z0-9&'.\-\s]{1,50}?)(?:\s+(?:please|plz|karo|kar\s+do|bhej\s+do|bhejo|send))?$",
    re.IGNORECASE,
)
_WHITESPACE_COLLAPSE_RE: re.Pattern[str] = re.compile(r"\s+")


def _clean_entity(raw: str) -> str:
    return _WHITESPACE_COLLAPSE_RE.sub(" ", raw).strip(" ,.!?-")


def try_fast_parse_voice_intent(
    prompt: str,
    system_instruction: str | None = None,
) -> dict[str, Any] | None:
    """Fast O(k) Hinglish intent router for unambiguous voice action commands.

    Activates ONLY when ``system_instruction`` specifies structured voice action
    parsing (``SEND_WHATSAPP_REMINDER`` / ``SEND_SALESMAN_ALERT`` schema matching
    ``DashboardAiService.executeVoiceAction``). Always returns ``None`` for
    CFO health reports, complex/interrogative queries, or uncertain utterances so
    Gemini handles them safely.
    """
    if not prompt or not system_instruction:
        return None

    if _CFO_HEALTH_SCHEMA_RE.search(system_instruction):
        return None
    if not _VOICE_ACTION_SYSTEM_RE.search(system_instruction):
        return None

    cleaned = prompt.strip()
    if not cleaned or len(cleaned) > _MAX_FAST_VOICE_PROMPT_CHARS:
        return None

    if _AMBIGUOUS_VOICE_RE.search(cleaned):
        return None

    # 1. Salesman route alert (checked before WhatsApp reminder so salesman route alerts never misroute)
    if _SALESMAN_KEYWORD_RE.search(cleaned) and _ALERT_VERB_RE.search(cleaned):
        route_match = _SALESMAN_ROUTE_EXTRACT_RE.search(cleaned)
        extracted_route = _clean_entity(route_match.group("route")) if route_match else ""
        route_name = (
            f"{extracted_route} Route"
            if extracted_route and extracted_route.lower() not in {"anas", "salesman", "aaj", "today"}
            else "Gauri Bazar Route"
        )
        return {
            "action": "SEND_SALESMAN_ALERT",
            "params": {
                "route": route_name,
                "note": "Aaj ka priority recovery aur retail order booking route",
            },
        }

    # 2. Unambiguous WhatsApp payment reminder for a named customer/shop
    if _WHATSAPP_REMINDER_TRIGGER_RE.search(cleaned) and _ALERT_VERB_RE.search(cleaned):
        target_match = (
            _WHATSAPP_TARGET_BEFORE_KO_RE.search(cleaned)
            or _WHATSAPP_TARGET_AFTER_TO_RE.search(cleaned)
        )
        if target_match:
            target = _clean_entity(target_match.group("target"))
            if target and target.lower() not in {"customer", "shop", "dukan", "someone", "kisi"}:
                return {
                    "action": "SEND_WHATSAPP_REMINDER",
                    "params": {
                        "customer": target,
                        "shopName": target,
                    },
                }

    return None

"""O(1) bounded TTL-LRU cache and Gemini (key, model) cooldown tracker."""

from __future__ import annotations

import hashlib
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Iterable

_DEFAULT_STATUS_COOLDOWNS: dict[int, float] = {
    400: 900.0,  # 15m: unsupported argument / model mismatch
    401: 900.0,  # 15m: invalid API key
    403: 900.0,  # 15m: forbidden / disabled API key
    404: 900.0,  # 15m: deprecated or unavailable model
    429: 600.0,  # 10m: rate limit / quota exhausted
    503: 60.0,   # 60s: transient service capacity issue
    500: 45.0,
    502: 45.0,
    504: 45.0,
}
_DEFAULT_NETWORK_COOLDOWN: float = 30.0
_MAX_ESTIMATE_DEPTH: int = 4


def key_prefix(api_key: str | None) -> str:
    """Return a non-sensitive prefix identifier for an API key."""
    if not api_key:
        return "none"
    cleaned = api_key.strip()
    return cleaned[:8] if cleaned else "none"


def sha256_key(*parts: bytes | str) -> str:
    """Compute a collision-free SHA-256 cache key with length-prefixed parts."""
    hasher = hashlib.sha256()
    for part in parts:
        if isinstance(part, bytes):
            raw = part
        elif isinstance(part, str):
            raw = part.encode("utf-8")
        elif isinstance(part, (bytearray, memoryview)):
            raw = bytes(part)
        else:
            raw = str(part).encode("utf-8")
        hasher.update(len(raw).to_bytes(8, "big"))
        hasher.update(raw)
    return hasher.hexdigest()


def _estimate_object_bytes(obj: Any, depth: int = 0) -> int:
    """Estimate memory footprint in O(1) for primitives/buffers and small DTOs."""
    if isinstance(obj, memoryview):
        return sys.getsizeof(obj) + obj.nbytes
    if isinstance(obj, (bytes, bytearray, str, int, float, bool)) or obj is None:
        return sys.getsizeof(obj)

    base = sys.getsizeof(obj)
    if depth >= _MAX_ESTIMATE_DEPTH:
        return base

    if isinstance(obj, (tuple, list, set, frozenset)):
        return base + sum(_estimate_object_bytes(item, depth + 1) for item in obj)
    if isinstance(obj, dict):
        return base + sum(
            _estimate_object_bytes(k, depth + 1) + _estimate_object_bytes(v, depth + 1)
            for k, v in obj.items()
        )
    return base


class TTLLRUCache:
    """Thread-safe TTL + LRU cache with strict entry count and byte-size bounds.

    Both ``get()`` and ``set()`` execute in O(1) amortized time using an
    ``OrderedDict`` and ``time.monotonic()``, keeping memory strictly bounded
    at O(max_bytes).
    """

    def __init__(
        self,
        max_entries: int = 256,
        max_bytes: int = 32 * 1024 * 1024,
        default_ttl_seconds: float = 3600.0,
    ) -> None:
        self.max_entries: int = max(0, int(max_entries))
        self.max_bytes: int = max(0, int(max_bytes))
        self.default_ttl_seconds: float = float(default_ttl_seconds)

        # key -> (value, expires_at_monotonic, estimated_bytes)
        self._entries: OrderedDict[str, tuple[Any, float, int]] = OrderedDict()
        self._current_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._lock = threading.RLock()

    def get(self, key: str, default: Any = None) -> Any:
        """Fetch a non-expired cached value and mark it most-recently-used in O(1)."""
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return default

            value, expires_at, size_bytes = entry
            if now >= expires_at:
                del self._entries[key]
                self._current_bytes -= size_bytes
                self._misses += 1
                return default

            self._entries.move_to_end(key, last=True)
            self._hits += 1
            return value

    def set(
        self,
        key: str,
        value: Any,
        ttl_seconds: float | None = None,
    ) -> bool:
        """Insert or update a cached value in O(1) amortized time.

        Returns ``False`` without storing if TTL <= 0 or the entry exceeds ``max_bytes``.
        """
        effective_ttl = (
            self.default_ttl_seconds
            if ttl_seconds is None
            else float(ttl_seconds)
        )
        size_bytes = _estimate_object_bytes(key) + _estimate_object_bytes(value)

        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._current_bytes -= existing[2]

            if (
                effective_ttl <= 0.0
                or self.max_entries <= 0
                or self.max_bytes <= 0
                or size_bytes > self.max_bytes
            ):
                return False

            while self._entries and (
                len(self._entries) >= self.max_entries
                or (self._current_bytes + size_bytes) > self.max_bytes
            ):
                _, (_, _, evicted_size) = self._entries.popitem(last=False)
                self._current_bytes -= evicted_size
                self._evictions += 1

            expires_at = time.monotonic() + effective_ttl
            self._entries[key] = (value, expires_at, size_bytes)
            self._current_bytes += size_bytes
            return True

    def delete(self, key: str) -> bool:
        """Remove a key from the cache in O(1) if present."""
        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is None:
                return False
            self._current_bytes -= existing[2]
            return True

    def clear(self) -> None:
        """Remove all cached entries and reset byte usage."""
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def stats(self) -> dict[str, int | float]:
        """Return O(1) cache telemetry including hits, misses, entries, and bytes."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round(self._hits / total, 4) if total > 0 else 0.0
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._entries),
                "bytes": self._current_bytes,
                "max_entries": self.max_entries,
                "max_bytes": self.max_bytes,
                "evictions": self._evictions,
                "hit_rate": hit_rate,
            }


class ModelCooldownTracker:
    """Tracks temporary cooldown windows keyed by ``(key_prefix, model_name)``.

    All availability checks, failure recordings, and recoveries are O(1).
    """

    def __init__(
        self,
        status_cooldowns: dict[int, float] | None = None,
        default_cooldown_seconds: float = _DEFAULT_NETWORK_COOLDOWN,
    ) -> None:
        self._cooldowns: dict[tuple[str, str], float] = {}
        self._status_cooldowns: dict[int, float] = (
            dict(status_cooldowns)
            if status_cooldowns is not None
            else dict(_DEFAULT_STATUS_COOLDOWNS)
        )
        self._default_cooldown_seconds: float = float(default_cooldown_seconds)
        self._lock = threading.RLock()

    def is_available(self, key_prefix: str, model_name: str) -> bool:
        """Return ``True`` if ``(key_prefix, model_name)`` is not in cooldown (O(1))."""
        pair = (key_prefix, model_name)
        now = time.monotonic()
        with self._lock:
            until = self._cooldowns.get(pair)
            if until is None:
                return True
            if now >= until:
                del self._cooldowns[pair]
                return True
            return False

    def mark_failed(
        self,
        key_prefix: str,
        model_name: str,
        status_code: int | None = None,
        cooldown_seconds: float | None = None,
    ) -> float:
        """Place ``(key_prefix, model_name)`` into cooldown based on HTTP status (O(1))."""
        if cooldown_seconds is not None:
            duration = max(0.0, float(cooldown_seconds))
        elif status_code is not None:
            duration = self._status_cooldowns.get(
                int(status_code),
                self._default_cooldown_seconds,
            )
        else:
            duration = self._default_cooldown_seconds

        if duration <= 0.0:
            return 0.0

        pair = (key_prefix, model_name)
        until = time.monotonic() + duration
        with self._lock:
            existing = self._cooldowns.get(pair, 0.0)
            self._cooldowns[pair] = until if until > existing else existing
        return duration

    def mark_success(self, key_prefix: str, model_name: str) -> None:
        """Clear any cooldown for ``(key_prefix, model_name)`` in O(1)."""
        with self._lock:
            self._cooldowns.pop((key_prefix, model_name), None)

    def filter_available(
        self,
        models: Iterable[str],
        key_prefix: str = "default",
    ) -> list[str]:
        """Return available models for ``key_prefix`` preserving input order."""
        now = time.monotonic()
        available: list[str] = []
        with self._lock:
            for model_name in models:
                pair = (key_prefix, model_name)
                until = self._cooldowns.get(pair)
                if until is None:
                    available.append(model_name)
                elif now >= until:
                    del self._cooldowns[pair]
                    available.append(model_name)
        return available

    def cooldown_remaining(self, key_prefix: str, model_name: str) -> float:
        """Return remaining cooldown seconds for ``(key_prefix, model_name)`` (O(1))."""
        pair = (key_prefix, model_name)
        now = time.monotonic()
        with self._lock:
            until = self._cooldowns.get(pair)
            if until is None:
                return 0.0
            remaining = until - now
            if remaining <= 0.0:
                del self._cooldowns[pair]
                return 0.0
            return remaining

    def stats(self) -> dict[str, int]:
        """Return count of currently active cooldown pairs."""
        now = time.monotonic()
        with self._lock:
            expired = [k for k, until in self._cooldowns.items() if now >= until]
            for k in expired:
                del self._cooldowns[k]
            return {"active_cooldowns": len(self._cooldowns)}

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import threading
from typing import Any

from app.core.models import ChatMessage, ChatRequest, ChatResponse

DEFAULT_CACHE_MAX_TEMPERATURE = 0.2


def normalize_messages(messages: Sequence[ChatMessage]) -> list[dict[str, str]]:
    """Return the canonical, key-relevant representation of messages."""
    return [
        {"role": message.role.strip(), "content": message.content}
        for message in messages
    ]


def is_cacheable(
    request: ChatRequest,
    *,
    max_temperature: float = DEFAULT_CACHE_MAX_TEMPERATURE,
) -> bool:
    """Only deterministic (low-temperature) non-streaming requests are cached."""
    if request.stream:
        return False
    if request.temperature is None:
        return True
    return request.temperature <= max_temperature


def build_exact_cache_key(
    request: ChatRequest,
    *,
    tenant_id: str,
) -> str:
    payload: dict[str, Any] = {
        "tenant_id": tenant_id,
        "model": request.model,
        "messages": normalize_messages(request.messages),
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "tools": request.tools,
        "tool_choice": request.tool_choice,
        "response_format": request.response_format,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CacheEntry:
    response: ChatResponse
    provider: str


class ExactResponseCache:
    """Process-local exact response cache keyed by a normalized request hash."""

    def __init__(
        self,
        *,
        max_temperature: float = DEFAULT_CACHE_MAX_TEMPERATURE,
    ) -> None:
        self._max_temperature = max_temperature
        self._entries: dict[str, CacheEntry] = {}
        self._lock = threading.Lock()

    @property
    def max_temperature(self) -> float:
        return self._max_temperature

    def key_for(self, request: ChatRequest, tenant_id: str) -> str | None:
        if not is_cacheable(request, max_temperature=self._max_temperature):
            return None
        return build_exact_cache_key(request, tenant_id=tenant_id)

    def get(self, key: str) -> CacheEntry | None:
        with self._lock:
            return self._entries.get(key)

    def set(self, key: str, entry: CacheEntry) -> None:
        with self._lock:
            self._entries[key] = entry

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

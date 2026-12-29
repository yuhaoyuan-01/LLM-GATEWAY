from collections.abc import Callable
from dataclasses import dataclass
import threading
import time
from typing import Protocol

from app.limiting.models import TokenBucketDecision


class RateLimiterBackend(Protocol):
    """Request-rate limiter backend.

    Implement this async protocol with a Redis token bucket later without
    changing the API dependency or the request-limit service.
    """

    async def consume(self, tenant_id: str) -> TokenBucketDecision:
        ...


@dataclass
class _Bucket:
    tokens: float
    last_refill_at: float


class InMemoryTokenBucket:
    """Per-tenant token bucket for a single gateway instance."""

    def __init__(
        self,
        *,
        capacity: int,
        refill_rate_per_second: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity < 1:
            raise ValueError("token bucket capacity must be at least 1")
        if refill_rate_per_second <= 0:
            raise ValueError("token bucket refill rate must be positive")
        self._capacity = float(capacity)
        self._refill_rate_per_second = float(refill_rate_per_second)
        self._clock = clock
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    async def consume(self, tenant_id: str) -> TokenBucketDecision:
        with self._lock:
            now = self._clock()
            bucket = self._buckets.get(tenant_id)
            if bucket is None:
                bucket = _Bucket(
                    tokens=self._capacity,
                    last_refill_at=now,
                )
                self._buckets[tenant_id] = bucket
            else:
                elapsed = max(0.0, now - bucket.last_refill_at)
                bucket.tokens = min(
                    self._capacity,
                    bucket.tokens + elapsed * self._refill_rate_per_second,
                )
                bucket.last_refill_at = now

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return TokenBucketDecision(
                    allowed=True,
                    remaining_tokens=int(bucket.tokens),
                    retry_after_seconds=0.0,
                )

            retry_after = (1.0 - bucket.tokens) / self._refill_rate_per_second
            return TokenBucketDecision(
                allowed=False,
                remaining_tokens=0,
                retry_after_seconds=max(0.0, retry_after),
            )

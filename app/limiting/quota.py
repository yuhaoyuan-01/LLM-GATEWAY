from collections.abc import Callable
from datetime import datetime, timezone

from app.limiting.models import QuotaDecision
from app.metering.service import MeteringService


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _month_start(value: datetime) -> datetime:
    utc_value = _as_utc(value)
    return datetime(utc_value.year, utc_value.month, 1, tzinfo=timezone.utc)


def _next_month_start(value: datetime) -> datetime:
    utc_value = _as_utc(value)
    if utc_value.month == 12:
        return datetime(utc_value.year + 1, 1, 1, tzinfo=timezone.utc)
    return datetime(utc_value.year, utc_value.month + 1, 1, tzinfo=timezone.utc)


class MonthlyQuotaChecker:
    """Approximate monthly token quota check.

    UsageRecord rows are written only after an upstream response completes.
    This checker reads the already-persisted usage snapshot at request entry,
    so concurrent requests can all observe the same under-limit snapshot and
    briefly exceed the monthly quota. This is intentionally approximate, not
    an exact reservation or enforcement mechanism.
    """

    def __init__(
        self,
        *,
        metering: MeteringService,
        monthly_token_limit: int,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        if monthly_token_limit < 0:
            raise ValueError("monthly token limit must be non-negative")
        self._metering = metering
        self._monthly_token_limit = monthly_token_limit
        self._clock = clock

    def check(self, tenant_id: str) -> QuotaDecision:
        now = _as_utc(self._clock())
        month_start = _month_start(now)
        next_month_start = _next_month_start(now)
        summary = self._metering.summary(
            tenant_id=tenant_id,
            from_time=month_start,
            to_time=now,
        )
        used_tokens = summary.total_input_tokens + summary.total_output_tokens
        remaining_quota = max(0, self._monthly_token_limit - used_tokens)

        if used_tokens >= self._monthly_token_limit:
            retry_after = max(
                1.0,
                (next_month_start - now).total_seconds(),
            )
            return QuotaDecision(
                allowed=False,
                used_tokens=used_tokens,
                limit_tokens=self._monthly_token_limit,
                remaining_quota=0,
                retry_after_seconds=retry_after,
            )

        return QuotaDecision(
            allowed=True,
            used_tokens=used_tokens,
            limit_tokens=self._monthly_token_limit,
            remaining_quota=remaining_quota,
            retry_after_seconds=0.0,
        )

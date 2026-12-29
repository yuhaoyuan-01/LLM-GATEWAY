import asyncio

from app.limiting.models import LimitDecision
from app.limiting.quota import MonthlyQuotaChecker
from app.limiting.rate_limit import RateLimiterBackend


class TenantRequestLimiter:
    def __init__(
        self,
        *,
        rate_limiter: RateLimiterBackend,
        quota_checker: MonthlyQuotaChecker | None = None,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._quota_checker = quota_checker

    async def check(self, tenant_id: str) -> LimitDecision:
        rate_decision = await self._rate_limiter.consume(tenant_id)
        if not rate_decision.allowed:
            return LimitDecision(
                allowed=False,
                limit_type="request_rate",
                retry_after_seconds=rate_decision.retry_after_seconds,
                remaining_quota=rate_decision.remaining_tokens,
                rate_limit_remaining_tokens=rate_decision.remaining_tokens,
            )

        remaining_quota = 0
        if self._quota_checker is not None:
            # The quota check reads committed UsageRecord rows off the event
            # loop. Because usage is recorded after the response, this check
            # is approximate under concurrency rather than a token reservation.
            quota_decision = await asyncio.to_thread(
                self._quota_checker.check,
                tenant_id,
            )
            if not quota_decision.allowed:
                return LimitDecision(
                    allowed=False,
                    limit_type="monthly_tokens",
                    retry_after_seconds=quota_decision.retry_after_seconds,
                    remaining_quota=quota_decision.remaining_quota,
                    rate_limit_remaining_tokens=rate_decision.remaining_tokens,
                )
            remaining_quota = quota_decision.remaining_quota

        return LimitDecision(
            allowed=True,
            remaining_quota=remaining_quota,
            rate_limit_remaining_tokens=rate_decision.remaining_tokens,
        )


class TenantLimitExceeded(Exception):
    def __init__(self, decision: LimitDecision) -> None:
        self.decision = decision
        super().__init__(decision.limit_type or "limit_exceeded")

import asyncio
from datetime import datetime, timezone

import pytest

from app.core.config import load_gateway_settings
from app.core.models import UsageRecord
from app.limiting.quota import MonthlyQuotaChecker
from app.limiting.rate_limit import InMemoryTokenBucket
from app.metering.service import MeteringService
from app.metering.store import MeteringStore


def make_usage_record(**overrides) -> UsageRecord:
    values = {
        "request_id": "seed-1",
        "tenant_id": "tenant-1",
        "logical_model": "logical-model",
        "provider": "seed",
        "upstream_model": "upstream-model",
        "input_tokens": 6,
        "output_tokens": 4,
        "latency_ms": 1.0,
        "created_at": datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return UsageRecord(**values)


def test_token_bucket_exhaustion_is_per_tenant_and_reports_retry_after():
    now = [100.0]
    limiter = InMemoryTokenBucket(
        capacity=2,
        refill_rate_per_second=0.5,
        clock=lambda: now[0],
    )

    first = asyncio.run(limiter.consume("tenant-a"))
    second = asyncio.run(limiter.consume("tenant-a"))
    denied = asyncio.run(limiter.consume("tenant-a"))
    other_tenant = asyncio.run(limiter.consume("tenant-b"))

    assert first.allowed is True
    assert first.remaining_tokens == 1
    assert second.allowed is True
    assert second.remaining_tokens == 0
    assert denied.allowed is False
    assert denied.remaining_tokens == 0
    assert denied.retry_after_seconds == pytest.approx(2.0)
    assert other_tenant.allowed is True

    now[0] += 1.0
    partial = asyncio.run(limiter.consume("tenant-a"))
    assert partial.allowed is False
    assert partial.retry_after_seconds == pytest.approx(1.0)

    now[0] += 1.0
    refilled = asyncio.run(limiter.consume("tenant-a"))
    assert refilled.allowed is True


def test_monthly_quota_uses_current_month_and_tenant_aggregate(mysql_pool):
    service = MeteringService(store=MeteringStore(mysql_pool))
    service.write_record(
        make_usage_record(
            request_id="previous-month",
            input_tokens=100,
            output_tokens=100,
            created_at=datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc),
        )
    )
    service.write_record(
        make_usage_record(
            request_id="other-tenant",
            tenant_id="tenant-2",
            input_tokens=100,
            output_tokens=100,
        )
    )
    service.write_record(make_usage_record(request_id="current-usage"))
    now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)

    denied_checker = MonthlyQuotaChecker(
        metering=service,
        monthly_token_limit=10,
        clock=lambda: now,
    )
    denied = denied_checker.check("tenant-1")

    assert denied.allowed is False
    assert denied.used_tokens == 10
    assert denied.remaining_quota == 0
    expected_retry = (
        datetime(2027, 1, 1, tzinfo=timezone.utc) - now
    ).total_seconds()
    assert denied.retry_after_seconds == pytest.approx(expected_retry)

    allowed_checker = MonthlyQuotaChecker(
        metering=service,
        monthly_token_limit=11,
        clock=lambda: now,
    )
    allowed = allowed_checker.check("tenant-1")
    assert allowed.allowed is True
    assert allowed.used_tokens == 10
    assert allowed.remaining_quota == 1


def test_settings_parse_limiting_parameters():
    settings = load_gateway_settings(
        env={
            "GATEWAY_MYSQL_PASSWORD": "test-password",
            "GATEWAY_RATE_LIMIT_CAPACITY": "5",
            "GATEWAY_RATE_LIMIT_REFILL_PER_SECOND": "0.25",
            "GATEWAY_MONTHLY_TOKEN_QUOTA": "1234",
        }
    )

    assert settings.rate_limit_capacity == 5
    assert settings.rate_limit_refill_per_second == 0.25
    assert settings.monthly_token_quota == 1234

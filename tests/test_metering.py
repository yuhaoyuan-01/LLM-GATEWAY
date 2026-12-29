from datetime import datetime, timedelta, timezone

import pytest

from app.core.models import UsageRecord
from app.metering.pricing import ModelPricing, calculate_cost_usd
from app.metering.service import MeteringService
from app.metering.store import MeteringStore


def make_record(**overrides):
    values = {
        "request_id": "req-1",
        "tenant_id": "tenant-a",
        "logical_model": "qwen-plus",
        "provider": "openai-compatible",
        "upstream_model": "qwen-plus",
        "input_tokens": 1000,
        "output_tokens": 500,
        "latency_ms": 120.0,
        "ttft_ms": 30.0,
        "cache_hit": False,
        "estimated": False,
        "created_at": datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return UsageRecord(**values)


def make_service(mysql_pool):
    pricing = {
        "qwen-plus": ModelPricing(
            input_usd_per_million_tokens=0.4,
            output_usd_per_million_tokens=1.2,
        )
    }
    return MeteringService(
        store=MeteringStore(mysql_pool),
        pricing=pricing,
    )


def test_calculate_cost_usd_with_pricing():
    pricing = ModelPricing(
        input_usd_per_million_tokens=0.4,
        output_usd_per_million_tokens=1.2,
    )

    cost = calculate_cost_usd(pricing, input_tokens=1000, output_tokens=500)

    assert cost == pytest.approx(0.001)


def test_finalize_record_without_pricing_marks_estimated(mysql_pool):
    service = make_service(mysql_pool)
    record = make_record(upstream_model="unpriced-model", cost_usd=0.0)

    finalized = service.finalize_record(record)
    service.write_record(record)

    assert finalized.cost_usd is None
    assert finalized.estimated is True
    summary = service.summary()
    assert summary.total_cost_usd is None


def test_finalize_record_with_pricing_sets_cost(mysql_pool):
    service = make_service(mysql_pool)
    record = make_record(input_tokens=1000, output_tokens=500)

    finalized = service.finalize_record(record)

    assert finalized.cost_usd == pytest.approx(0.001)
    assert finalized.estimated is False


def test_write_and_summarize_records(mysql_pool):
    service = make_service(mysql_pool)
    service.write_record(
        make_record(
            request_id="req-1",
            input_tokens=1000,
            output_tokens=500,
            cache_hit=True,
            created_at=datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc),
        )
    )
    service.write_record(
        make_record(
            request_id="req-2",
            input_tokens=2000,
            output_tokens=1000,
            created_at=datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc),
        )
    )
    service.write_record(
        make_record(
            request_id="req-3",
            tenant_id="tenant-b",
            logical_model="other-model",
            upstream_model="unpriced-model",
            input_tokens=700,
            output_tokens=300,
            created_at=datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc),
        )
    )

    filtered = service.summary(
        tenant_id="tenant-a",
        logical_model="qwen-plus",
    )
    assert filtered.total_requests == 2
    assert filtered.total_input_tokens == 3000
    assert filtered.total_output_tokens == 1500
    assert filtered.total_cost_usd == pytest.approx(0.002)
    assert filtered.cache_hit_count == 1

    overall = service.summary()
    assert overall.total_requests == 3
    assert overall.total_input_tokens == 3700
    assert overall.total_output_tokens == 1800
    assert overall.total_cost_usd is None
    assert overall.cache_hit_count == 1

    empty = service.summary(tenant_id="missing-tenant")
    assert empty.total_requests == 0
    assert empty.total_input_tokens == 0
    assert empty.total_output_tokens == 0
    assert empty.total_cost_usd == 0.0
    assert empty.cache_hit_count == 0


def test_summary_time_range_is_inclusive_and_timezone_aware(mysql_pool):
    service = make_service(mysql_pool)
    first = datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc)
    second = datetime(2026, 12, 22, 0, 0, tzinfo=timezone.utc)
    third = datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
    for index, created_at in enumerate((first, second, third), start=1):
        service.write_record(
            make_record(
                request_id=f"req-{index}",
                input_tokens=index,
                output_tokens=0,
                created_at=created_at,
            )
        )

    inclusive = service.summary(from_time=first, to_time=second)
    assert inclusive.total_requests == 2
    assert inclusive.total_input_tokens == 3

    after_second = service.summary(
        from_time=second + timedelta(microseconds=1),
        to_time=third,
    )
    assert after_second.total_requests == 1
    assert after_second.total_input_tokens == 3

    same_instant_other_timezone = service.summary(
        from_time=datetime(2026, 12, 21, 8, 0, tzinfo=timezone(timedelta(hours=8))),
        to_time=first,
    )
    assert same_instant_other_timezone.total_requests == 1
    assert same_instant_other_timezone.total_input_tokens == 1


def test_usage_records_table_matches_usage_record_fields(mysql_pool, mysql_query):
    store = MeteringStore(mysql_pool)
    store.summary()

    rows = mysql_query(
        """
        SELECT COLUMN_NAME, DATA_TYPE
        FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE()
          AND TABLE_NAME = 'usage_records'
        """
    )
    columns = {row["COLUMN_NAME"]: row["DATA_TYPE"] for row in rows}

    assert {
        "request_id",
        "tenant_id",
        "logical_model",
        "provider",
        "upstream_model",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "saved_cost_usd",
        "latency_ms",
        "routing_latency_ms",
        "ttft_ms",
        "cache_hit",
        "estimated",
        "created_at",
    } <= set(columns)
    assert columns["cost_usd"] == "decimal"
    assert columns["saved_cost_usd"] == "decimal"
    assert columns["created_at"] == "datetime"

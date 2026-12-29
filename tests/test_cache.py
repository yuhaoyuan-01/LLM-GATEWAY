import pytest

from app.cache import (
    CacheEntry,
    ExactResponseCache,
    build_exact_cache_key,
    is_cacheable,
)
from app.core.config import load_gateway_settings
from app.core.models import (
    ChatChoice,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Usage,
    UsageRecord,
)
from app.metering.pricing import ModelPricing
from app.metering.service import MeteringService
from app.metering.store import MeteringStore


def make_request(**overrides) -> ChatRequest:
    values = {
        "model": "logical-model",
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0.0,
        "max_tokens": 32,
        "metadata": {"tenant_id": "tenant-a"},
    }
    values.update(overrides)
    return ChatRequest(**values)


def make_response() -> ChatResponse:
    return ChatResponse(
        id="resp-1",
        model="upstream-model",
        choices=[
            ChatChoice(
                message=ChatMessage(role="assistant", content="pong"),
                finish_reason="stop",
            )
        ],
        usage=Usage(input_tokens=11, output_tokens=7),
    )


def test_exact_cache_key_contains_contract_fields_and_ignores_metadata():
    base = make_request(metadata={"tenant_id": "tenant-a", "trace_id": "one"})
    same = make_request(metadata={"tenant_id": "tenant-a", "trace_id": "two"})

    base_key = build_exact_cache_key(base, tenant_id="tenant-a")
    assert base_key == build_exact_cache_key(same, tenant_id="tenant-a")
    assert base_key == build_exact_cache_key(base, tenant_id="tenant-a")

    variants = [
        make_request(model="other-model"),
        make_request(messages=[{"role": "user", "content": "different"}]),
        make_request(temperature=0.1),
        make_request(max_tokens=64),
    ]
    for variant in variants:
        assert build_exact_cache_key(variant, tenant_id="tenant-a") != base_key
    assert build_exact_cache_key(base, tenant_id="tenant-b") != base_key


def test_exact_cache_key_is_sensitive_to_message_order():
    first = make_request(
        messages=[
            {"role": "system", "content": "be concise"},
            {"role": "user", "content": "ping"},
        ]
    )
    second = make_request(
        messages=[
            {"role": "user", "content": "ping"},
            {"role": "system", "content": "be concise"},
        ]
    )

    assert build_exact_cache_key(first, tenant_id="tenant-a") != build_exact_cache_key(
        second, tenant_id="tenant-a"
    )


def test_only_low_temperature_non_streaming_requests_are_cacheable():
    assert is_cacheable(make_request(temperature=None)) is True
    assert is_cacheable(make_request(temperature=0.0)) is True
    assert is_cacheable(make_request(temperature=0.2)) is True
    assert is_cacheable(make_request(temperature=0.21)) is False
    assert is_cacheable(make_request(temperature=0.7)) is False
    assert is_cacheable(make_request(temperature=0.0, stream=True)) is False


def test_exact_cache_get_set_and_clear():
    cache = ExactResponseCache()
    request = make_request()
    key = cache.key_for(request, "tenant-a")
    assert key is not None

    entry = CacheEntry(response=make_response(), provider="openai-compatible")
    cache.set(key, entry)

    assert cache.get(key) == entry
    assert cache.get("missing") is None
    assert len(cache) == 1
    cache.clear()
    assert cache.get(key) is None
    assert len(cache) == 0


def test_exact_cache_skips_high_temperature_key():
    cache = ExactResponseCache(max_temperature=0.2)
    assert cache.key_for(make_request(temperature=0.7), "tenant-a") is None


def test_cache_hit_finalize_sets_zero_cost_and_saved_cost(mysql_pool):
    service = MeteringService(
        store=MeteringStore(mysql_pool),
        pricing={
            "upstream-model": ModelPricing(
                input_usd_per_million_tokens=0.5,
                output_usd_per_million_tokens=1.5,
            )
        },
    )
    record = UsageRecord(
        request_id="hit-1",
        tenant_id="tenant-a",
        logical_model="logical-model",
        provider="openai-compatible",
        upstream_model="upstream-model",
        input_tokens=11,
        output_tokens=7,
        cost_usd=0.0,
        latency_ms=1.0,
        cache_hit=True,
        estimated=False,
    )

    finalized = service.write_record(record)

    assert finalized.cost_usd == 0.0
    assert finalized.saved_cost_usd == pytest.approx(0.000016)
    assert finalized.estimated is False


def test_cache_hit_finalize_without_pricing_marks_saved_cost_unknown(mysql_pool):
    service = MeteringService(
        store=MeteringStore(mysql_pool),
        pricing={},
    )
    record = UsageRecord(
        request_id="hit-2",
        tenant_id="tenant-a",
        logical_model="logical-model",
        provider="openai-compatible",
        upstream_model="unpriced-model",
        input_tokens=11,
        output_tokens=7,
        cost_usd=0.0,
        latency_ms=1.0,
        cache_hit=True,
        estimated=False,
    )

    finalized = service.finalize_record(record)

    assert finalized.cost_usd == 0.0
    assert finalized.saved_cost_usd is None
    assert finalized.estimated is True


def test_cache_max_temperature_setting_defaults_and_env(monkeypatch):
    env = {"GATEWAY_MYSQL_PASSWORD": "test-password"}
    settings = load_gateway_settings(env=env)
    assert settings.cache_max_temperature == 0.2
    custom = load_gateway_settings(
        env={**env, "GATEWAY_CACHE_MAX_TEMPERATURE": "0.35"}
    )
    assert custom.cache_max_temperature == 0.35

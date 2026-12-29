from app.core.models import UsageRecord
from app.routing.models import RouteCandidate, RouteDecision
from app.tracing import RequestTrace, TraceLimiting, TraceStore


def make_trace(request_id: str = "req-1") -> RequestTrace:
    return RequestTrace(
        request_id=request_id,
        tenant_id="tenant-a",
        logical_model="logical-model",
        cache_hit=False,
        limiting=TraceLimiting(
            allowed=True,
            remaining_quota=100,
            rate_limit_remaining_tokens=59,
        ),
        routing=RouteDecision(
            candidates=[
                RouteCandidate(
                    provider="primary",
                    upstream_model="upstream-model",
                    score=1.0,
                    provider_index=0,
                    cost_score=1.0,
                    latency_score=1.0,
                    health_score=1.0,
                )
            ],
            excluded=[],
            routing_latency_ms=0.5,
        ),
        actual_provider="primary",
        fallback_triggered=False,
        attempted_providers=["primary"],
        usage_record=UsageRecord(
            request_id=request_id,
            tenant_id="tenant-a",
            logical_model="logical-model",
            provider="primary",
            upstream_model="upstream-model",
            input_tokens=11,
            output_tokens=7,
            cost_usd=0.0,
            latency_ms=12.0,
            routing_latency_ms=0.5,
            cache_hit=False,
            estimated=False,
        ),
    )


def test_trace_store_round_trips_metadata_only(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    trace = make_trace()

    store.save(trace)
    loaded = store.get("req-1")

    assert loaded == trace
    assert "messages" not in loaded.model_dump()
    assert store.get("missing") is None


def test_trace_store_replaces_existing_trace_for_same_request(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    store.save(make_trace())
    updated = make_trace().model_copy(
        update={
            "cache_hit": True,
            "routing": None,
            "actual_provider": None,
            "attempted_providers": [],
        }
    )

    store.save(updated)

    loaded = store.get("req-1")
    assert loaded is not None
    assert loaded.cache_hit is True
    assert loaded.routing is None
    assert loaded.attempted_providers == []

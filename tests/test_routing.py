import json

import pytest

from app.core.config import load_gateway_settings
from app.core.models import ChatRequest
from app.metering.latency import LatencyTracker
from app.metering.pricing import ModelPricing
from app.providers.base import ModelCapabilities
from app.providers.health import ProviderHealthRegistry
from app.routing import (
    NoRouteAvailable,
    RoutingCandidateSpec,
    RoutingEngine,
    RoutingWeights,
)

BASE_CAPABILITIES = ModelCapabilities(
    context_window_tokens=1_000,
    supports_tools=False,
    supports_json=False,
)


def _candidate(
    provider: str,
    *,
    index: int = 0,
    logical_model: str | None = "logical-model",
    upstream_model: str = "upstream-model",
    capabilities: ModelCapabilities | None = None,
) -> RoutingCandidateSpec:
    return RoutingCandidateSpec(
        provider=provider,
        provider_index=index,
        upstream_model_map=(
            {logical_model: upstream_model} if logical_model is not None else {}
        ),
        capabilities=capabilities or BASE_CAPABILITIES,
    )


def test_hard_constraints_exclude_ineligible_candidates() -> None:
    engine = RoutingEngine(
        [
            _candidate(
                "context",
                index=0,
                upstream_model="upstream-context",
                capabilities=ModelCapabilities(
                    context_window_tokens=3,
                    supports_tools=True,
                    supports_json=True,
                ),
            ),
            _candidate("tools", index=1, upstream_model="upstream-tools"),
            _candidate(
                "json",
                index=2,
                upstream_model="upstream-json",
                capabilities=ModelCapabilities(
                    context_window_tokens=1_000,
                    supports_tools=True,
                    supports_json=False,
                ),
            ),
            _candidate(
                "good",
                index=3,
                upstream_model="upstream-good",
                capabilities=ModelCapabilities(
                    context_window_tokens=1_000,
                    supports_tools=True,
                    supports_json=True,
                ),
            ),
            _candidate("unmapped", index=4, logical_model=None),
        ]
    )
    request = ChatRequest(
        model="logical-model",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=1,
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        response_format={"type": "json_object"},
    )

    decision = engine.route(request)

    assert [candidate.provider for candidate in decision.candidates] == ["good"]
    assert decision.routing_latency_ms >= 0.0
    assert {item.provider: item.reason for item in decision.excluded} == {
        "context": "context_window_exceeded",
        "tools": "tools_not_supported",
        "json": "json_not_supported",
        "unmapped": "model_not_mapped",
    }


def test_cost_latency_health_scoring_orders_candidates() -> None:
    pricing = {
        "cheap": ModelPricing(
            input_usd_per_million_tokens=1.0,
            output_usd_per_million_tokens=1.0,
        ),
        "expensive": ModelPricing(
            input_usd_per_million_tokens=10.0,
            output_usd_per_million_tokens=10.0,
        ),
    }
    tracker = LatencyTracker()
    tracker.observe("cheap-slow", "cheap", 500.0)
    tracker.observe("expensive-fast", "expensive", 50.0)
    engine = RoutingEngine(
        [
            _candidate(
                "cheap-slow",
                index=0,
                upstream_model="cheap",
                capabilities=ModelCapabilities(context_window_tokens=1_000),
            ),
            _candidate(
                "expensive-fast",
                index=1,
                upstream_model="expensive",
                capabilities=ModelCapabilities(context_window_tokens=1_000),
            ),
        ],
        pricing=pricing,
        latency_tracker=tracker,
        health_registry=ProviderHealthRegistry(),
        weights=RoutingWeights(),
    )
    request = ChatRequest(
        model="logical-model",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=100,
    )

    decision = engine.route(request)

    assert [candidate.provider for candidate in decision.candidates] == [
        "cheap-slow",
        "expensive-fast",
    ]
    cheap, expensive = decision.candidates
    assert cheap.cost_score == pytest.approx(1.0)
    assert cheap.latency_score == pytest.approx(0.0)
    assert cheap.health_score == pytest.approx(1.0)
    assert cheap.score == pytest.approx(0.7)
    assert expensive.cost_score == pytest.approx(0.0)
    assert expensive.latency_score == pytest.approx(1.0)
    assert expensive.score == pytest.approx(0.6)


def test_health_state_affects_score() -> None:
    pricing = {
        "cheap": ModelPricing(
            input_usd_per_million_tokens=1.0,
            output_usd_per_million_tokens=1.0,
        ),
        "expensive": ModelPricing(
            input_usd_per_million_tokens=10.0,
            output_usd_per_million_tokens=10.0,
        ),
    }
    tracker = LatencyTracker()
    tracker.observe("cheap-slow", "cheap", 500.0)
    tracker.observe("expensive-fast", "expensive", 50.0)
    health = ProviderHealthRegistry(
        {"cheap-slow": "half_open", "expensive-fast": "closed"}
    )
    engine = RoutingEngine(
        [
            _candidate(
                "cheap-slow",
                index=0,
                upstream_model="cheap",
                capabilities=ModelCapabilities(context_window_tokens=1_000),
            ),
            _candidate(
                "expensive-fast",
                index=1,
                upstream_model="expensive",
                capabilities=ModelCapabilities(context_window_tokens=1_000),
            ),
        ],
        pricing=pricing,
        latency_tracker=tracker,
        health_registry=health,
        weights=RoutingWeights(cost=0.1, latency=0.1, health=0.8),
    )
    request = ChatRequest(
        model="logical-model",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=100,
    )

    decision = engine.route(request)

    assert [candidate.provider for candidate in decision.candidates] == [
        "expensive-fast",
        "cheap-slow",
    ]
    cheap, expensive = decision.candidates[1], decision.candidates[0]
    assert cheap.score == pytest.approx(0.5)
    assert expensive.score == pytest.approx(0.9)


def test_weight_change_changes_ranking() -> None:
    pricing = {
        "cheap": ModelPricing(
            input_usd_per_million_tokens=1.0,
            output_usd_per_million_tokens=1.0,
        ),
        "expensive": ModelPricing(
            input_usd_per_million_tokens=10.0,
            output_usd_per_million_tokens=10.0,
        ),
    }
    tracker = LatencyTracker()
    tracker.observe("cheap-slow", "cheap", 500.0)
    tracker.observe("expensive-fast", "expensive", 50.0)
    candidates = [
        _candidate(
            "cheap-slow",
            index=0,
            upstream_model="cheap",
            capabilities=ModelCapabilities(context_window_tokens=1_000),
        ),
        _candidate(
            "expensive-fast",
            index=1,
            upstream_model="expensive",
            capabilities=ModelCapabilities(context_window_tokens=1_000),
        ),
    ]
    request = ChatRequest(
        model="logical-model",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=100,
    )
    default_engine = RoutingEngine(
        candidates,
        pricing=pricing,
        latency_tracker=tracker,
    )
    latency_engine = RoutingEngine(
        candidates,
        pricing=pricing,
        latency_tracker=tracker,
        weights=RoutingWeights(cost=0.1, latency=0.9, health=0.0),
    )

    assert [
        item.provider for item in default_engine.route(request).candidates
    ] == ["cheap-slow", "expensive-fast"]
    assert [
        item.provider for item in latency_engine.route(request).candidates
    ] == ["expensive-fast", "cheap-slow"]


def test_all_excluded_raises_no_route_available() -> None:
    engine = RoutingEngine([_candidate("no-tools", index=0)])
    request = ChatRequest(
        model="logical-model",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function", "function": {"name": "lookup"}}],
    )

    with pytest.raises(NoRouteAvailable) as exc_info:
        engine.route(request)

    error = exc_info.value
    assert error.code == "no_route_available"
    assert error.status_code == 503
    assert error.routing_latency_ms >= 0.0
    assert [item.reason for item in error.excluded] == ["tools_not_supported"]


def test_all_candidates_below_threshold_raises_no_route_available() -> None:
    health = ProviderHealthRegistry({"degraded": "half_open"})
    engine = RoutingEngine(
        [
            _candidate(
                "degraded",
                index=0,
                capabilities=ModelCapabilities(context_window_tokens=1_000),
            )
        ],
        health_registry=health,
        weights=RoutingWeights(cost=0.1, latency=0.1, health=0.8),
        score_threshold=0.7,
    )
    request = ChatRequest(
        model="logical-model",
        messages=[{"role": "user", "content": "hello"}],
    )

    with pytest.raises(NoRouteAvailable) as exc_info:
        engine.route(request)

    assert [item.reason for item in exc_info.value.excluded] == [
        "score_below_threshold"
    ]


def test_routing_weights_and_alpha_load_from_env() -> None:
    default_settings = load_gateway_settings(
        {"GATEWAY_MYSQL_PASSWORD": "test-password"}
    )
    assert default_settings.routing_weights == RoutingWeights(
        cost=0.4,
        latency=0.3,
        health=0.3,
    )
    assert default_settings.routing_score_threshold == 0.0
    assert default_settings.routing_latency_ewma_alpha == 0.2

    candidates = [
        {
            "base_url": "http://127.0.0.1:9001",
            "api_key_env": "FIRST_KEY",
            "upstream_model_map": {"logical-model": "first"},
        },
        {
            "base_url": "http://127.0.0.1:9002",
            "api_key_env": "SECOND_KEY",
            "upstream_model_map": {"logical-model": "second"},
        },
    ]
    settings = load_gateway_settings(
        {
            "GATEWAY_MYSQL_PASSWORD": "test-password",
            "GATEWAY_CANDIDATES": json.dumps(candidates),
            "GATEWAY_ROUTING_COST_WEIGHT": "0.6",
            "GATEWAY_ROUTING_LATENCY_WEIGHT": "0.2",
            "GATEWAY_ROUTING_HEALTH_WEIGHT": "0.2",
            "GATEWAY_ROUTING_SCORE_THRESHOLD": "0.25",
            "GATEWAY_ROUTING_LATENCY_EWMA_ALPHA": "0.3",
        }
    )

    assert settings.routing_weights == RoutingWeights(
        cost=0.6,
        latency=0.2,
        health=0.2,
    )
    assert settings.routing_score_threshold == 0.25
    assert settings.routing_latency_ewma_alpha == 0.3

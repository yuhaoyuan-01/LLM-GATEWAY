import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from app.core.config import load_gateway_settings
from app.core.models import (
    ChatChoice,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Usage,
)
from app.providers.base import (
    Provider,
    ProviderCallError,
    ProviderConfig,
    StreamEvent,
)
from app.providers.health import CircuitState, ProviderHealthRegistry
from app.providers.openai_compatible import ProviderChain


class _FakeProvider(Provider):
    def __init__(
        self,
        name: str,
        *,
        error: ProviderCallError | None = None,
    ) -> None:
        super().__init__(
            ProviderConfig(
                name=name,
                base_url="http://127.0.0.1:1",
                api_key_env="TEST_KEY",
                upstream_model_map={"logical-model": "upstream-model"},
            )
        )
        self.error = error
        self.calls: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return ChatResponse(
            id=f"{self.provider_name}-{len(self.calls)}",
            model="upstream-model",
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="ok"),
                    finish_reason="stop",
                )
            ],
            usage=Usage(input_tokens=1, output_tokens=1, estimated=False),
        )

    async def stream_complete(self, request: ChatRequest):
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        yield StreamEvent(sse_data="data: [DONE]\n\n")


def _request() -> ChatRequest:
    return ChatRequest(
        model="logical-model",
        messages=[{"role": "user", "content": "hi"}],
    )


def test_fake_clock_lifecycle_threshold_open_probe_close() -> None:
    now = [0.0]
    health = ProviderHealthRegistry(
        failure_threshold=2,
        open_seconds=10.0,
        half_open_max_probes=1,
        clock=lambda: now[0],
    )

    first = health.try_acquire("primary")
    assert first is not None and first.probe is False
    health.record_failure(first, "upstream_error")
    assert health.get_state("primary") is CircuitState.CLOSED

    second = health.try_acquire("primary")
    assert second is not None
    health.record_failure(second, "upstream_error")
    assert health.get_state("primary") is CircuitState.OPEN
    assert health.try_acquire("primary") is None

    now[0] = 10.0
    assert health.get_state("primary") is CircuitState.HALF_OPEN
    probe = health.try_acquire("primary")
    assert probe is not None and probe.probe is True
    assert health.try_acquire("primary") is None
    health.record_success(probe)
    assert health.get_state("primary") is CircuitState.CLOSED
    normal = health.try_acquire("primary")
    assert normal is not None and normal.probe is False
    health.release(normal)


def test_probe_failure_reopens_and_resets_cooldown() -> None:
    now = [0.0]
    health = ProviderHealthRegistry(
        failure_threshold=1,
        open_seconds=10.0,
        clock=lambda: now[0],
    )
    permit = health.try_acquire("primary")
    assert permit is not None
    health.record_failure(permit, "upstream_timeout")
    assert health.get_state("primary") is CircuitState.OPEN

    now[0] = 10.0
    probe = health.try_acquire("primary")
    assert probe is not None and probe.probe is True
    health.record_failure(probe, "upstream_error")
    assert health.get_state("primary") is CircuitState.OPEN

    now[0] = 19.5
    assert health.get_state("primary") is CircuitState.OPEN
    now[0] = 20.0
    assert health.get_state("primary") is CircuitState.HALF_OPEN


def test_release_is_neutral_and_settlement_is_idempotent() -> None:
    health = ProviderHealthRegistry(failure_threshold=1, open_seconds=10.0)
    permit = health.try_acquire("primary")
    assert permit is not None
    health.release(permit)
    health.record_failure(permit, "late")
    assert health.get_state("primary") is CircuitState.CLOSED

    health.set_state("primary", CircuitState.HALF_OPEN)
    probe = health.try_acquire("primary")
    assert probe is not None and probe.probe is True
    health.release(probe)
    assert health.get_state("primary") is CircuitState.HALF_OPEN

    next_probe = health.try_acquire("primary")
    assert next_probe is not None and next_probe.probe is True
    health.record_success(next_probe)
    health.record_failure(next_probe, "stale")
    assert health.get_state("primary") is CircuitState.CLOSED


def test_half_open_allows_only_one_probe_across_threads() -> None:
    health = ProviderHealthRegistry(
        half_open_max_probes=1,
    )
    health.set_state("primary", CircuitState.HALF_OPEN)
    barrier = threading.Barrier(12)

    def acquire():
        barrier.wait()
        return health.try_acquire("primary")

    with ThreadPoolExecutor(max_workers=12) as executor:
        permits = list(executor.map(lambda _: acquire(), range(12)))

    admitted = [permit for permit in permits if permit is not None]
    assert len(admitted) == 1
    assert admitted[0].probe is True
    health.release(admitted[0])
    retry = health.try_acquire("primary")
    assert retry is not None and retry.probe is True


def test_chain_all_open_returns_503_and_skips_upstream() -> None:
    health = ProviderHealthRegistry(
        {"primary": CircuitState.OPEN, "fallback": CircuitState.OPEN}
    )
    primary = _FakeProvider("primary")
    fallback = _FakeProvider("fallback")
    chain = ProviderChain([primary, fallback], health_registry=health)
    skipped_log: list[dict[str, str]] = []
    attempt_log: list[str] = []
    probe_log: list[str] = []

    with pytest.raises(ProviderCallError) as exc_info:
        asyncio.run(
            chain.complete_with_provider(
                _request(),
                attempt_log=attempt_log,
                skipped_log=skipped_log,
                probe_log=probe_log,
            )
        )

    assert exc_info.value.code == "no_route_available"
    assert exc_info.value.status_code == 503
    assert primary.calls == []
    assert fallback.calls == []
    assert attempt_log == []
    assert probe_log == []
    assert skipped_log == [
        {"provider": "primary", "reason": "circuit_open"},
        {"provider": "fallback", "reason": "circuit_open"},
    ]


@pytest.mark.parametrize(
    "error",
    [
        ProviderCallError(
            "upstream returned HTTP 503",
            code="upstream_error",
            status_code=503,
            fallbackable=True,
        ),
        ProviderCallError(
            "upstream returned HTTP 429",
            code="upstream_rate_limited",
            status_code=429,
            fallbackable=True,
        ),
        ProviderCallError(
            "upstream request timed out",
            code="upstream_timeout",
            fallbackable=True,
        ),
    ],
)
def test_chain_health_failures_open_circuit_and_skip_later(
    error: ProviderCallError,
) -> None:
    health = ProviderHealthRegistry(failure_threshold=1)
    primary = _FakeProvider("primary", error=error)
    fallback = _FakeProvider("fallback")
    chain = ProviderChain([primary, fallback], health_registry=health)

    response, provider = asyncio.run(
        chain.complete_with_provider(_request())
    )
    assert response.id.startswith("fallback-")
    assert provider is fallback
    assert health.get_state("primary") is CircuitState.OPEN
    assert len(primary.calls) == 1

    skipped_log: list[dict[str, str]] = []
    attempt_log: list[str] = []
    response, provider = asyncio.run(
        chain.complete_with_provider(
            _request(),
            attempt_log=attempt_log,
            skipped_log=skipped_log,
        )
    )
    assert provider is fallback
    assert len(primary.calls) == 1
    assert attempt_log == ["fallback"]
    assert skipped_log == [{"provider": "primary", "reason": "circuit_open"}]


@pytest.mark.parametrize(
    "error",
    [
        ProviderCallError(
            "upstream returned HTTP 400",
            code="upstream_error",
            status_code=400,
            fallbackable=False,
        ),
        ProviderCallError(
            "upstream returned HTTP 401",
            code="upstream_error",
            status_code=401,
            fallbackable=False,
        ),
        ProviderCallError(
            "upstream returned HTTP 403",
            code="upstream_error",
            status_code=403,
            fallbackable=False,
        ),
        ProviderCallError(
            "environment variable missing",
            code="provider_api_key_missing",
            status_code=500,
            fallbackable=False,
        ),
    ],
)
def test_chain_non_health_failures_leave_circuit_closed(
    error: ProviderCallError,
) -> None:
    health = ProviderHealthRegistry(failure_threshold=1)
    primary = _FakeProvider("primary", error=error)
    fallback = _FakeProvider("fallback")
    chain = ProviderChain([primary, fallback], health_registry=health)

    for _ in range(2):
        with pytest.raises(ProviderCallError):
            asyncio.run(chain.complete_with_provider(_request()))
        assert health.get_state("primary") is CircuitState.CLOSED

    assert len(primary.calls) == 2
    assert fallback.calls == []


def test_chain_half_open_probe_busy_is_skipped_and_logged() -> None:
    health = ProviderHealthRegistry(failure_threshold=1)
    health.set_state("primary", CircuitState.HALF_OPEN)
    holder = health.try_acquire("primary")
    assert holder is not None and holder.probe is True
    primary = _FakeProvider("primary")
    fallback = _FakeProvider("fallback")
    chain = ProviderChain([primary, fallback], health_registry=health)
    skipped_log: list[dict[str, str]] = []
    probe_log: list[str] = []

    response, provider = asyncio.run(
        chain.complete_with_provider(
            _request(),
            skipped_log=skipped_log,
            probe_log=probe_log,
        )
    )
    assert provider is fallback
    assert primary.calls == []
    assert skipped_log == [
        {"provider": "primary", "reason": "half_open_probe_busy"}
    ]
    assert probe_log == []

    health.release(holder)
    response, provider = asyncio.run(
        chain.complete_with_provider(
            _request(),
            probe_log=probe_log,
        )
    )
    assert provider is primary
    assert response.id.startswith("primary-")
    assert probe_log == ["primary"]
    assert health.get_state("primary") is CircuitState.CLOSED


def test_circuit_settings_load_from_env() -> None:
    defaults = load_gateway_settings(
        {"GATEWAY_MYSQL_PASSWORD": "test-password"}
    )
    assert defaults.circuit_failure_threshold == 5
    assert defaults.circuit_open_seconds == 30.0
    assert defaults.circuit_half_open_max_probes == 1

    settings = load_gateway_settings(
        {
            "GATEWAY_MYSQL_PASSWORD": "test-password",
            "GATEWAY_CIRCUIT_FAILURE_THRESHOLD": "2",
            "GATEWAY_CIRCUIT_OPEN_SECONDS": "12.5",
            "GATEWAY_CIRCUIT_HALF_OPEN_MAX_PROBES": "2",
        }
    )
    assert settings.circuit_failure_threshold == 2
    assert settings.circuit_open_seconds == 12.5
    assert settings.circuit_half_open_max_probes == 2


def test_routing_engine_excludes_open_and_keeps_half_open_probe() -> None:
    from app.routing import RoutingCandidateSpec, RoutingEngine

    health = ProviderHealthRegistry(
        {"closed-provider": CircuitState.CLOSED, "half-provider": CircuitState.HALF_OPEN, "open-provider": CircuitState.OPEN}
    )
    engine = RoutingEngine(
        [
            RoutingCandidateSpec(
                provider="closed-provider",
                provider_index=0,
                upstream_model_map={"logical-model": "upstream-model"},
            ),
            RoutingCandidateSpec(
                provider="half-provider",
                provider_index=1,
                upstream_model_map={"logical-model": "upstream-model"},
            ),
            RoutingCandidateSpec(
                provider="open-provider",
                provider_index=2,
                upstream_model_map={"logical-model": "upstream-model"},
            ),
        ],
        health_registry=health,
    )

    decision = engine.route(_request())

    assert {item.provider for item in decision.candidates} == {
        "closed-provider",
        "half-provider",
    }
    assert any(
        item.provider == "open-provider" and item.reason == "circuit_open"
        for item in decision.excluded
    )
    half = next(
        item for item in decision.candidates if item.provider == "half-provider"
    )
    assert half.health_score == 0.5
    assert half.circuit_state is CircuitState.HALF_OPEN
    assert half.probe_required is True

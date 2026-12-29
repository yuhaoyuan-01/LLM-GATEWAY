from collections.abc import Mapping, Sequence
import time

from app.core.models import ChatRequest
from app.metering.latency import LatencyTracker
from app.metering.pricing import ModelPricing, calculate_cost_usd
from app.providers.base import ModelCapabilities
from app.providers.health import CircuitState, ProviderHealthRegistry
from app.routing.models import (
    ExcludedCandidate,
    RouteCandidate,
    RouteDecision,
    RoutingCandidateSpec,
    RoutingWeights,
)

DEFAULT_EXPECTED_OUTPUT_TOKENS = 256
DEFAULT_UNKNOWN_LATENCY_MS = 1000.0
DEFAULT_UNKNOWN_COST_USD = 1.0


class NoRouteAvailable(Exception):
    code = "no_route_available"
    status_code = 503

    def __init__(
        self,
        message: str = (
            "no eligible upstream candidate for the requested model and constraints"
        ),
        *,
        excluded: Sequence[ExcludedCandidate] | None = None,
        routing_latency_ms: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.excluded = list(excluded or [])
        self.routing_latency_ms = routing_latency_ms


def estimate_input_tokens(request: ChatRequest) -> int:
    return sum(len(message.content) for message in request.messages)


def estimate_context_tokens(request: ChatRequest) -> int:
    return estimate_input_tokens(request) + (request.max_tokens or 0)


def request_requires_tools(request: ChatRequest) -> bool:
    if request.tools:
        return True
    return request.tool_choice is not None and request.tool_choice != "none"


def request_requires_json(request: ChatRequest) -> bool:
    response_format = request.response_format
    if not isinstance(response_format, dict):
        return False
    return response_format.get("type") not in (None, "text")


def _fill_unknown(
    raw_values: Sequence[float | None],
    *,
    default: float,
) -> list[float]:
    known = [value for value in raw_values if value is not None]
    if not known:
        return [default for _ in raw_values]
    worst_known = max(known)
    replacement = worst_known * 2.0 if worst_known > 0.0 else default
    return [
        value if value is not None else replacement
        for value in raw_values
    ]


def _normalize_lower_is_better(raw_values: Sequence[float]) -> list[float]:
    minimum = min(raw_values)
    maximum = max(raw_values)
    if maximum <= minimum:
        return [1.0 for _ in raw_values]
    span = maximum - minimum
    return [1.0 - (value - minimum) / span for value in raw_values]


class RoutingEngine:
    """Deterministic hard-constraint filter followed by weighted soft scoring."""

    def __init__(
        self,
        candidates: Sequence[RoutingCandidateSpec],
        *,
        pricing: Mapping[str, ModelPricing] | None = None,
        latency_tracker: LatencyTracker | None = None,
        health_registry: ProviderHealthRegistry | None = None,
        weights: RoutingWeights | None = None,
        score_threshold: float = 0.0,
        default_output_tokens: int = DEFAULT_EXPECTED_OUTPUT_TOKENS,
    ) -> None:
        if score_threshold < 0.0:
            raise ValueError("score_threshold must be non-negative")
        if default_output_tokens < 1:
            raise ValueError("default_output_tokens must be positive")
        self._candidates = tuple(candidates)
        self._pricing = dict(pricing or {})
        self._latency_tracker = latency_tracker or LatencyTracker()
        self._health_registry = health_registry or ProviderHealthRegistry()
        self._weights = weights or RoutingWeights()
        self._score_threshold = score_threshold
        self._default_output_tokens = default_output_tokens

    @property
    def weights(self) -> RoutingWeights:
        return self._weights

    @property
    def score_threshold(self) -> float:
        return self._score_threshold

    def route(self, request: ChatRequest) -> RouteDecision:
        started_at = time.perf_counter()
        excluded: list[ExcludedCandidate] = []
        eligible: list[
            tuple[
                RoutingCandidateSpec,
                str,
                float,
                float | None,
                float | None,
                CircuitState,
            ]
        ] = []
        input_tokens = estimate_input_tokens(request)
        context_tokens = estimate_context_tokens(request)
        requires_tools = request_requires_tools(request)
        requires_json = request_requires_json(request)

        for candidate in self._candidates:
            upstream_model = candidate.upstream_model_map.get(request.model)
            if not upstream_model:
                excluded.append(
                    ExcludedCandidate(
                        provider=candidate.provider,
                        provider_index=candidate.provider_index,
                        reason="model_not_mapped",
                    )
                )
                continue
            capabilities: ModelCapabilities = candidate.capabilities
            reason = self._hard_constraint_reason(
                capabilities=capabilities,
                context_tokens=context_tokens,
                requires_tools=requires_tools,
                requires_json=requires_json,
            )
            if reason is not None:
                excluded.append(
                    ExcludedCandidate(
                        provider=candidate.provider,
                        upstream_model=upstream_model,
                        provider_index=candidate.provider_index,
                        reason=reason,
                    )
                )
                continue
            health_state = self._health_registry.get_state(candidate.provider)
            if health_state is CircuitState.OPEN:
                excluded.append(
                    ExcludedCandidate(
                        provider=candidate.provider,
                        upstream_model=upstream_model,
                        provider_index=candidate.provider_index,
                        reason="circuit_open",
                    )
                )
                continue

            pricing = self._pricing.get(upstream_model)
            if pricing is None:
                estimated_cost: float | None = None
            else:
                estimated_cost = calculate_cost_usd(
                    pricing,
                    input_tokens=input_tokens,
                    output_tokens=(
                        request.max_tokens
                        if request.max_tokens is not None
                        else self._default_output_tokens
                    ),
                )
            latency_ms = self._latency_tracker.get(
                candidate.provider,
                upstream_model,
            )
            health_score = self._health_registry.health_score(candidate.provider)
            eligible.append(
                (
                    candidate,
                    upstream_model,
                    health_score,
                    estimated_cost,
                    latency_ms,
                    health_state,
                )
            )

        if not eligible:
            raise NoRouteAvailable(
                excluded=excluded,
                routing_latency_ms=(time.perf_counter() - started_at) * 1000,
            )

        cost_values = _fill_unknown(
            [item[3] for item in eligible],
            default=DEFAULT_UNKNOWN_COST_USD,
        )
        latency_values = _fill_unknown(
            [item[4] for item in eligible],
            default=DEFAULT_UNKNOWN_LATENCY_MS,
        )
        cost_scores = _normalize_lower_is_better(cost_values)
        latency_scores = _normalize_lower_is_better(latency_values)

        scored: list[RouteCandidate] = []
        for index, (
            candidate,
            upstream_model,
            health_score,
            _,
            _,
            health_state,
        ) in enumerate(eligible):
            score = (
                self._weights.cost * cost_scores[index]
                + self._weights.latency * latency_scores[index]
                + self._weights.health * health_score
            )
            if score < self._score_threshold:
                excluded.append(
                    ExcludedCandidate(
                        provider=candidate.provider,
                        upstream_model=upstream_model,
                        provider_index=candidate.provider_index,
                        reason="score_below_threshold",
                    )
                )
                continue
            scored.append(
                RouteCandidate(
                    provider=candidate.provider,
                    upstream_model=upstream_model,
                    score=score,
                    provider_index=candidate.provider_index,
                    cost_score=cost_scores[index],
                    latency_score=latency_scores[index],
                    health_score=health_score,
                    circuit_state=health_state,
                    probe_required=health_state is CircuitState.HALF_OPEN,
                )
            )

        if not scored:
            raise NoRouteAvailable(
                excluded=excluded,
                routing_latency_ms=(time.perf_counter() - started_at) * 1000,
            )

        scored.sort(key=lambda candidate: (-candidate.score, candidate.provider_index))
        return RouteDecision(
            candidates=scored,
            excluded=excluded,
            routing_latency_ms=(time.perf_counter() - started_at) * 1000,
        )

    @staticmethod
    def _hard_constraint_reason(
        *,
        capabilities: ModelCapabilities,
        context_tokens: int,
        requires_tools: bool,
        requires_json: bool,
    ) -> str | None:
        if context_tokens > capabilities.context_window_tokens:
            return "context_window_exceeded"
        if requires_tools and not capabilities.supports_tools:
            return "tools_not_supported"
        if requires_json and not capabilities.supports_json:
            return "json_not_supported"
        return None

from collections.abc import Mapping
from enum import Enum
import threading


class CircuitState(str, Enum):
    CLOSED = "closed"
    HALF_OPEN = "half_open"
    OPEN = "open"


_HEALTH_SCORES: dict[CircuitState, float] = {
    CircuitState.CLOSED: 1.0,
    CircuitState.HALF_OPEN: 0.5,
    CircuitState.OPEN: 0.0,
}


class ProviderHealthRegistry:
    """Process-local provider circuit state consumed by the routing engine.

    This registry is the integration point for a future circuit breaker; a
    provider without an explicit state is treated as CLOSED.
    """

    def __init__(
        self,
        initial: Mapping[str, CircuitState] | None = None,
    ) -> None:
        self._states: dict[str, CircuitState] = {}
        self._lock = threading.Lock()
        if initial is not None:
            for provider, state in initial.items():
                self.set_state(provider, state)

    def get_state(self, provider: str) -> CircuitState:
        with self._lock:
            return self._states.get(provider, CircuitState.CLOSED)

    def set_state(self, provider: str, state: CircuitState | str) -> None:
        resolved = CircuitState(state)
        with self._lock:
            self._states[provider] = resolved

    def health_score(self, provider: str) -> float:
        return _HEALTH_SCORES[self.get_state(provider)]

    def snapshot(self) -> dict[str, CircuitState]:
        with self._lock:
            return dict(self._states)

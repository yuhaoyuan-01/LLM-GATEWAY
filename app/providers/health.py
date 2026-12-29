from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
import threading
import time


class CircuitState(str, Enum):
    CLOSED = "closed"
    HALF_OPEN = "half_open"
    OPEN = "open"


_HEALTH_SCORES: dict[CircuitState, float] = {
    CircuitState.CLOSED: 1.0,
    CircuitState.HALF_OPEN: 0.5,
    CircuitState.OPEN: 0.0,
}


@dataclass
class CircuitPermit:
    """A single in-flight attempt admitted by the circuit breaker.

    A permit is settled exactly once. Releasing a permit is neutral: it does
    not change the circuit state (used for client errors, cancellation, and
    failures after a stream has already committed).
    """

    provider: str
    probe: bool
    token: int
    settled: bool = False


@dataclass
class _CircuitRecord:
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    opened_at: float | None = None
    probe_tokens: set[int] = field(default_factory=set)


class ProviderHealthRegistry:
    """Process-local per-provider circuit breaker state machine.

    State transitions are decided inside a short ``threading.Lock`` critical
    section (there is no ``await`` inside it), which also makes probe-slot
    allocation atomic for asyncio callers. The routing engine reads
    ``get_state``/``health_score``; the provider chain acquires and settles
    permits around each upstream attempt.
    """

    def __init__(
        self,
        initial: Mapping[str, CircuitState] | None = None,
        *,
        failure_threshold: int = 5,
        open_seconds: float = 30.0,
        half_open_max_probes: int = 1,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be positive")
        if open_seconds <= 0.0:
            raise ValueError("open_seconds must be positive")
        if half_open_max_probes < 1:
            raise ValueError("half_open_max_probes must be positive")
        self._failure_threshold = failure_threshold
        self._open_seconds = open_seconds
        self._half_open_max_probes = half_open_max_probes
        self._clock = clock or time.monotonic
        self._circuits: dict[str, _CircuitRecord] = {}
        self._next_token = 0
        self._lock = threading.Lock()
        if initial is not None:
            for provider, state in initial.items():
                self.set_state(provider, state)

    @property
    def failure_threshold(self) -> int:
        return self._failure_threshold

    @property
    def open_seconds(self) -> float:
        return self._open_seconds

    @property
    def half_open_max_probes(self) -> int:
        return self._half_open_max_probes

    def _next_permit_token(self) -> int:
        self._next_token += 1
        return self._next_token

    def _effective_state_locked(
        self,
        record: _CircuitRecord,
        now: float,
    ) -> CircuitState:
        if (
            record.state is CircuitState.OPEN
            and record.opened_at is not None
            and now - record.opened_at >= self._open_seconds
        ):
            record.state = CircuitState.HALF_OPEN
            record.failure_count = 0
            record.opened_at = None
            record.probe_tokens.clear()
        return record.state

    def get_state(self, provider: str) -> CircuitState:
        with self._lock:
            record = self._circuits.get(provider)
            if record is None:
                return CircuitState.CLOSED
            return self._effective_state_locked(record, self._clock())

    def set_state(self, provider: str, state: CircuitState | str) -> None:
        resolved = CircuitState(state)
        with self._lock:
            record = self._circuits.setdefault(provider, _CircuitRecord())
            record.state = resolved
            record.failure_count = 0
            record.probe_tokens.clear()
            record.opened_at = (
                self._clock() if resolved is CircuitState.OPEN else None
            )

    def health_score(self, provider: str) -> float:
        return _HEALTH_SCORES[self.get_state(provider)]

    def try_acquire(self, provider: str) -> CircuitPermit | None:
        """Admit an attempt, atomically allocating a HALF_OPEN probe slot."""
        with self._lock:
            record = self._circuits.get(provider)
            if record is None:
                record = _CircuitRecord()
                self._circuits[provider] = record
            state = self._effective_state_locked(record, self._clock())
            if state is CircuitState.OPEN:
                return None
            token = self._next_permit_token()
            if state is CircuitState.HALF_OPEN:
                if len(record.probe_tokens) >= self._half_open_max_probes:
                    return None
                record.probe_tokens.add(token)
                return CircuitPermit(provider=provider, probe=True, token=token)
            return CircuitPermit(provider=provider, probe=False, token=token)

    def record_success(self, permit: CircuitPermit) -> None:
        with self._lock:
            if permit.settled:
                return
            permit.settled = True
            record = self._circuits.get(permit.provider)
            if record is None:
                return
            state = self._effective_state_locked(record, self._clock())
            if permit.probe:
                if (
                    state is not CircuitState.HALF_OPEN
                    or permit.token not in record.probe_tokens
                ):
                    return
                record.state = CircuitState.CLOSED
                record.failure_count = 0
                record.opened_at = None
                record.probe_tokens.clear()
                return
            if state is CircuitState.CLOSED:
                record.failure_count = 0

    def record_failure(self, permit: CircuitPermit, reason: str = "") -> None:
        with self._lock:
            if permit.settled:
                return
            permit.settled = True
            record = self._circuits.get(permit.provider)
            if record is None:
                return
            state = self._effective_state_locked(record, self._clock())
            if permit.probe:
                if (
                    state is not CircuitState.HALF_OPEN
                    or permit.token not in record.probe_tokens
                ):
                    return
                record.probe_tokens.clear()
                record.state = CircuitState.OPEN
                record.opened_at = self._clock()
                record.failure_count = 0
                return
            if state is not CircuitState.CLOSED:
                return
            record.failure_count += 1
            if record.failure_count >= self._failure_threshold:
                record.state = CircuitState.OPEN
                record.opened_at = self._clock()
                record.failure_count = 0
                record.probe_tokens.clear()

    def release(self, permit: CircuitPermit) -> None:
        """Settle an attempt neutrally without recording health feedback."""
        with self._lock:
            if permit.settled:
                return
            permit.settled = True
            if not permit.probe:
                return
            record = self._circuits.get(permit.provider)
            if record is None:
                return
            state = self._effective_state_locked(record, self._clock())
            if state is CircuitState.HALF_OPEN:
                record.probe_tokens.discard(permit.token)

    def snapshot(self) -> dict[str, CircuitState]:
        with self._lock:
            now = self._clock()
            return {
                provider: self._effective_state_locked(record, now)
                for provider, record in self._circuits.items()
            }

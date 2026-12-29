import threading


class LatencyTracker:
    """Exponentially weighted moving average of observed request latency."""

    def __init__(self, alpha: float = 0.2) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self._alpha = alpha
        self._samples: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    @property
    def alpha(self) -> float:
        return self._alpha

    def observe(
        self,
        provider: str,
        upstream_model: str,
        latency_ms: float,
    ) -> None:
        if latency_ms < 0.0:
            raise ValueError("latency_ms must be non-negative")
        key = (provider, upstream_model)
        with self._lock:
            previous = self._samples.get(key)
            if previous is None:
                self._samples[key] = float(latency_ms)
            else:
                self._samples[key] = (
                    self._alpha * latency_ms + (1.0 - self._alpha) * previous
                )

    def get(self, provider: str, upstream_model: str) -> float | None:
        with self._lock:
            return self._samples.get((provider, upstream_model))

    def snapshot(self) -> dict[tuple[str, str], float]:
        with self._lock:
            return dict(self._samples)

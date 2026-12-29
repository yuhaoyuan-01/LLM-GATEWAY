from collections.abc import Mapping
from datetime import datetime

from app.core.models import UsageRecord
from app.metering.latency import LatencyTracker
from app.metering.models import MeteringSummary
from app.metering.pricing import ModelPricing, calculate_cost_usd
from app.metering.store import MeteringStore


class MeteringService:
    def __init__(
        self,
        store: MeteringStore,
        pricing: Mapping[str, ModelPricing] | None = None,
        latency_tracker: LatencyTracker | None = None,
    ) -> None:
        self._store = store
        self._pricing = dict(pricing or {})
        self._latency_tracker = latency_tracker or LatencyTracker()
        for provider, upstream_model, latency_ms in self._store.latency_samples():
            self._latency_tracker.observe(provider, upstream_model, latency_ms)

    @property
    def latency_tracker(self) -> LatencyTracker:
        return self._latency_tracker

    def estimate_saved_cost_usd(
        self,
        *,
        upstream_model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float | None:
        pricing = self._pricing.get(upstream_model)
        if pricing is None:
            return None
        return calculate_cost_usd(
            pricing,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def finalize_record(self, record: UsageRecord) -> UsageRecord:
        if record.cache_hit:
            saved_cost_usd = record.saved_cost_usd
            if saved_cost_usd is None:
                saved_cost_usd = self.estimate_saved_cost_usd(
                    upstream_model=record.upstream_model,
                    input_tokens=record.input_tokens,
                    output_tokens=record.output_tokens,
                )
            updates: dict[str, object] = {
                "cost_usd": 0.0,
                "saved_cost_usd": saved_cost_usd,
            }
            if saved_cost_usd is None:
                updates["estimated"] = True
            return record.model_copy(update=updates)

        pricing = self._pricing.get(record.upstream_model)
        if pricing is None:
            return record.model_copy(
                update={"cost_usd": None, "estimated": True}
            )
        cost_usd = calculate_cost_usd(
            pricing,
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
        )
        return record.model_copy(update={"cost_usd": cost_usd})

    def write_record(self, record: UsageRecord) -> UsageRecord:
        finalized = self.finalize_record(record)
        self._store.insert(finalized)
        if not finalized.cache_hit:
            self._latency_tracker.observe(
                finalized.provider,
                finalized.upstream_model,
                finalized.latency_ms,
            )
        return finalized

    def summary(
        self,
        *,
        tenant_id: str | None = None,
        logical_model: str | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
    ) -> MeteringSummary:
        return self._store.summary(
            tenant_id=tenant_id,
            logical_model=logical_model,
            from_time=from_time,
            to_time=to_time,
        )

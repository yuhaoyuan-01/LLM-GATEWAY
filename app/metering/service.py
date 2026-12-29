from collections.abc import Mapping
from datetime import datetime

from app.core.models import UsageRecord
from app.metering.models import MeteringSummary
from app.metering.pricing import ModelPricing, calculate_cost_usd
from app.metering.store import MeteringStore


class MeteringService:
    def __init__(
        self,
        store: MeteringStore,
        pricing: Mapping[str, ModelPricing] | None = None,
    ) -> None:
        self._store = store
        self._pricing = dict(pricing or {})

    def finalize_record(self, record: UsageRecord) -> UsageRecord:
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

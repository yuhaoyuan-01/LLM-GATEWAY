from datetime import datetime, timezone

from pydantic import BaseModel, Field

from app.core.models import UsageRecord
from app.limiting.models import LimitType
from app.routing.models import RouteDecision


class TraceLimiting(BaseModel):
    allowed: bool
    limit_type: LimitType | None = None
    retry_after_seconds: float = 0.0
    remaining_quota: int = 0
    rate_limit_remaining_tokens: int | None = None


class TraceSkippedProvider(BaseModel):
    provider: str
    reason: str


class RequestTrace(BaseModel):
    request_id: str
    tenant_id: str
    logical_model: str
    cache_hit: bool
    limiting: TraceLimiting
    routing: RouteDecision | None = None
    actual_provider: str | None = None
    fallback_triggered: bool = False
    attempted_providers: list[str] = Field(default_factory=list)
    skipped_providers: list[TraceSkippedProvider] = Field(default_factory=list)
    half_open_probe_triggered: bool = False
    usage_record: UsageRecord
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from app.core.errors import ErrorDetail

LimitType = Literal["request_rate", "monthly_tokens"]


@dataclass(frozen=True)
class TokenBucketDecision:
    allowed: bool
    remaining_tokens: int
    retry_after_seconds: float


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    used_tokens: int
    limit_tokens: int
    remaining_quota: int
    retry_after_seconds: float


@dataclass(frozen=True)
class LimitDecision:
    allowed: bool
    limit_type: LimitType | None = None
    retry_after_seconds: float = 0.0
    remaining_quota: int = 0
    rate_limit_remaining_tokens: int | None = None


class LimitExceededResponse(BaseModel):
    error: ErrorDetail
    limit_type: LimitType
    retry_after_seconds: float
    remaining_quota: int

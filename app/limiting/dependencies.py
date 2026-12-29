import math

from fastapi import Request
from fastapi.responses import JSONResponse

from app.core.errors import ErrorDetail
from app.core.models import ChatRequest
from app.limiting.models import LimitExceededResponse, LimitType
from app.limiting.service import TenantLimitExceeded, TenantRequestLimiter

_LIMIT_ERRORS: dict[LimitType, tuple[str, str]] = {
    "request_rate": (
        "request_rate_limit_exceeded",
        "tenant request rate limit exceeded",
    ),
    "monthly_tokens": (
        "monthly_token_quota_exceeded",
        "tenant monthly token quota exceeded",
    ),
}


def extract_tenant_id(chat_request: ChatRequest) -> str:
    raw_tenant_id = chat_request.metadata.get("tenant_id")
    return str(raw_tenant_id) if raw_tenant_id is not None else ""


async def _tenant_id_from_request(request: Request) -> str:
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        return ""
    raw_tenant_id = metadata.get("tenant_id")
    return str(raw_tenant_id) if raw_tenant_id is not None else ""


async def enforce_tenant_limits(request: Request) -> None:
    limiter: TenantRequestLimiter = request.app.state.limiter
    tenant_id = await _tenant_id_from_request(request)
    decision = await limiter.check(tenant_id)
    request.state.limit_decision = decision
    if not decision.allowed:
        raise TenantLimitExceeded(decision)


async def tenant_limit_exceeded_handler(
    _request: Request,
    exc: TenantLimitExceeded,
) -> JSONResponse:
    decision = exc.decision
    limit_type: LimitType = decision.limit_type or "request_rate"
    code, message = _LIMIT_ERRORS[limit_type]
    retry_after_seconds = max(
        0.0,
        round(decision.retry_after_seconds, 3),
    )
    payload = LimitExceededResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            type="rate_limit_error",
        ),
        limit_type=limit_type,
        retry_after_seconds=retry_after_seconds,
        remaining_quota=decision.remaining_quota,
    )
    return JSONResponse(
        status_code=429,
        content=payload.model_dump(),
        headers={
            "Retry-After": str(max(1, math.ceil(retry_after_seconds))),
        },
    )

import asyncio
from datetime import datetime

from fastapi import APIRouter, Query, Request

from app.metering.models import MeteringSummary
from app.metering.service import MeteringService

router = APIRouter(prefix="/v1/metering", tags=["metering"])


@router.get("/summary", response_model=MeteringSummary)
async def get_metering_summary(
    request: Request,
    tenant_id: str | None = Query(default=None),
    logical_model: str | None = Query(default=None),
    from_: datetime | None = Query(default=None, alias="from"),
    to: datetime | None = Query(default=None),
) -> MeteringSummary:
    metering: MeteringService = request.app.state.metering
    return await asyncio.to_thread(
        metering.summary,
        tenant_id=tenant_id or None,
        logical_model=logical_model or None,
        from_time=from_,
        to_time=to,
    )

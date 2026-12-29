import asyncio

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.errors import ErrorDetail, ErrorResponse
from app.tracing import RequestTrace, TraceStore

router = APIRouter(prefix="/v1/traces", tags=["traces"])


@router.get(
    "/{request_id}",
    response_model=RequestTrace,
    responses={
        404: {
            "model": ErrorResponse,
            "description": "No trace stored for request_id",
        }
    },
)
async def get_request_trace(
    request_id: str,
    request: Request,
) -> RequestTrace | JSONResponse:
    trace_store: TraceStore = request.app.state.trace_store
    trace = await asyncio.to_thread(trace_store.get, request_id)
    if trace is None:
        return JSONResponse(
            status_code=404,
            content=ErrorResponse(
                error=ErrorDetail(
                    code="trace_not_found",
                    message=f"trace '{request_id}' was not found",
                    type="trace_error",
                )
            ).model_dump(),
        )
    return trace

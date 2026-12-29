import asyncio
from collections.abc import AsyncIterator
import time
from uuid import uuid4

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.core.errors import ErrorDetail, ErrorResponse
from app.core.models import ChatRequest, ChatResponse, UsageRecord
from app.metering.service import MeteringService
from app.providers.base import ProviderCallError, StreamEvent
from app.providers.openai_compatible import ProviderChain

router = APIRouter(prefix="/v1", tags=["chat"])


def _error_payload(error: ProviderCallError) -> ErrorResponse:
    return ErrorResponse(
        error=ErrorDetail(
            code=error.code,
            message=error.message,
            type="upstream_error" if error.status_code is not None else "provider_error",
        )
    )


def _error_response(error: ProviderCallError) -> JSONResponse:
    status_code = (
        error.status_code
        if error.status_code is not None and 400 <= error.status_code < 600
        else status.HTTP_502_BAD_GATEWAY
    )
    return JSONResponse(
        status_code=status_code,
        content=_error_payload(error).model_dump(),
    )


def _sse_error(error: ProviderCallError) -> str:
    return f"data: {_error_payload(error).model_dump_json()}\n\n"


@router.post(
    "/chat/completions",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "model": ErrorResponse,
            "description": "Invalid request or unmapped model",
        },
        status.HTTP_401_UNAUTHORIZED: {
            "model": ErrorResponse,
            "description": "Upstream authentication failed",
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "model": ErrorResponse,
            "description": "All upstream candidates are rate limited",
        },
        status.HTTP_502_BAD_GATEWAY: {
            "model": ErrorResponse,
            "description": "All upstream candidates failed",
        },
    },
)
async def create_chat_completion(
    request: ChatRequest,
    http_request: Request,
) -> ChatResponse | JSONResponse | StreamingResponse:
    chain: ProviderChain = http_request.app.state.provider_chain
    metering: MeteringService = http_request.app.state.metering

    if not request.stream:
        started_at = time.perf_counter()
        try:
            response, provider = await chain.complete_with_provider(request)
        except ProviderCallError as error:
            return _error_response(error)
        latency_ms = (time.perf_counter() - started_at) * 1000
        record = UsageRecord(
            request_id=response.id or uuid4().hex,
            tenant_id=str(request.metadata.get("tenant_id", "")),
            logical_model=request.model,
            provider=getattr(provider, "provider_name", type(provider).__name__),
            upstream_model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=None,
            latency_ms=latency_ms,
            ttft_ms=None,
            cache_hit=False,
            estimated=response.usage.estimated,
        )
        await asyncio.to_thread(metering.write_record, record)
        return response

    iterator = chain.stream_complete(request)
    prefetched: list[StreamEvent] = []
    try:
        while True:
            event = await anext(iterator)
            prefetched.append(event)
            if event.sse_data is not None:
                break
    except StopAsyncIteration:
        return _error_response(
            ProviderCallError(
                "upstream returned an empty stream",
                code="upstream_empty_stream",
                status_code=502,
            )
        )
    except ProviderCallError as error:
        return _error_response(error)

    async def event_stream() -> AsyncIterator[str]:
        usage_record: UsageRecord | None = None
        try:
            for event in prefetched:
                if event.usage_record is not None:
                    usage_record = event.usage_record
                if event.sse_data is not None:
                    yield event.sse_data
            async for event in iterator:
                if event.usage_record is not None:
                    usage_record = event.usage_record
                if event.sse_data is not None:
                    yield event.sse_data
            if usage_record is not None:
                await asyncio.to_thread(metering.write_record, usage_record)
        except ProviderCallError as error:
            yield _sse_error(error)
        finally:
            aclose = getattr(iterator, "aclose", None)
            if aclose is not None:
                await aclose()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

import asyncio
from collections.abc import AsyncIterator
import time
from uuid import uuid4

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.cache import CacheEntry, ExactResponseCache
from app.core.errors import ErrorDetail, ErrorResponse
from app.core.models import ChatRequest, ChatResponse, UsageRecord
from app.limiting.dependencies import enforce_tenant_limits, extract_tenant_id
from app.metering.service import MeteringService
from app.providers.base import ProviderCallError, StreamEvent
from app.providers.openai_compatible import ProviderChain
from app.routing import NoRouteAvailable, RoutingEngine
from app.tracing import (
    RequestTrace,
    TraceLimiting,
    TraceSkippedProvider,
    TraceStore,
)

router = APIRouter(prefix="/v1", tags=["chat"])


def _error_payload(error: ProviderCallError) -> ErrorResponse:
    error_type = (
        "routing_error"
        if error.code == "no_route_available"
        else ("upstream_error" if error.status_code is not None else "provider_error")
    )
    return ErrorResponse(
        error=ErrorDetail(
            code=error.code,
            message=error.message,
            type=error_type,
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


def _routing_error_response(error: NoRouteAvailable) -> JSONResponse:
    return JSONResponse(
        status_code=error.status_code,
        content=ErrorResponse(
            error=ErrorDetail(
                code=error.code,
                message=error.message,
                type="routing_error",
            )
        ).model_dump(),
    )


def _trace_limiting(http_request: Request) -> TraceLimiting:
    decision = getattr(http_request.state, "limit_decision", None)
    if decision is None:
        return TraceLimiting(allowed=True)
    return TraceLimiting(
        allowed=decision.allowed,
        limit_type=decision.limit_type,
        retry_after_seconds=decision.retry_after_seconds,
        remaining_quota=decision.remaining_quota,
        rate_limit_remaining_tokens=decision.rate_limit_remaining_tokens,
    )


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
            "description": "Tenant request rate limit or monthly token quota exceeded",
        },
        status.HTTP_502_BAD_GATEWAY: {
            "model": ErrorResponse,
            "description": "All upstream candidates failed",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "No upstream candidate satisfies routing constraints",
        },
    },
    dependencies=[Depends(enforce_tenant_limits)],
)
async def create_chat_completion(
    request: ChatRequest,
    http_request: Request,
) -> ChatResponse | JSONResponse | StreamingResponse:
    chain: ProviderChain = http_request.app.state.provider_chain
    metering: MeteringService = http_request.app.state.metering
    cache: ExactResponseCache = http_request.app.state.cache
    routing: RoutingEngine = http_request.app.state.routing
    trace_store: TraceStore = http_request.app.state.trace_store
    tenant_id = extract_tenant_id(request)
    limiting = _trace_limiting(http_request)

    if not request.stream:
        started_at = time.perf_counter()
        cache_key = cache.key_for(request, tenant_id)
        cache_entry = cache.get(cache_key) if cache_key is not None else None
        if cache_entry is not None:
            latency_ms = (time.perf_counter() - started_at) * 1000
            record = UsageRecord(
                request_id=cache_entry.response.id or uuid4().hex,
                tenant_id=tenant_id,
                logical_model=request.model,
                provider=cache_entry.provider,
                upstream_model=cache_entry.response.model,
                input_tokens=cache_entry.response.usage.input_tokens,
                output_tokens=cache_entry.response.usage.output_tokens,
                cost_usd=0.0,
                latency_ms=latency_ms,
                ttft_ms=None,
                cache_hit=True,
                estimated=cache_entry.response.usage.estimated,
            )
            finalized = await asyncio.to_thread(metering.write_record, record)
            trace = RequestTrace(
                request_id=finalized.request_id,
                tenant_id=tenant_id,
                logical_model=request.model,
                cache_hit=True,
                limiting=limiting,
                routing=None,
                actual_provider=cache_entry.provider,
                fallback_triggered=False,
                attempted_providers=[],
                usage_record=finalized,
            )
            await asyncio.to_thread(trace_store.save, trace)
            return cache_entry.response

        try:
            decision = routing.route(request)
        except NoRouteAvailable as error:
            return _routing_error_response(error)
        ordered_providers = [
            chain.providers[candidate.provider_index]
            for candidate in decision.candidates
        ]
        attempt_log: list[str] = []
        skipped_log: list[dict[str, str]] = []
        probe_log: list[str] = []
        try:
            response, provider = await chain.complete_with_provider(
                request,
                providers=ordered_providers,
                attempt_log=attempt_log,
                skipped_log=skipped_log,
                probe_log=probe_log,
            )
        except ProviderCallError as error:
            return _error_response(error)
        latency_ms = (time.perf_counter() - started_at) * 1000
        provider_name = getattr(provider, "provider_name", type(provider).__name__)
        record = UsageRecord(
            request_id=response.id or uuid4().hex,
            tenant_id=tenant_id,
            logical_model=request.model,
            provider=provider_name,
            upstream_model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=None,
            latency_ms=latency_ms,
            routing_latency_ms=decision.routing_latency_ms,
            ttft_ms=None,
            cache_hit=False,
            estimated=response.usage.estimated,
        )
        finalized = await asyncio.to_thread(metering.write_record, record)
        if cache_key is not None:
            cache.set(
                cache_key,
                CacheEntry(response=response, provider=provider_name),
            )
        trace = RequestTrace(
            request_id=finalized.request_id,
            tenant_id=tenant_id,
            logical_model=request.model,
            cache_hit=False,
            limiting=limiting,
            routing=decision,
            actual_provider=provider_name,
            fallback_triggered=len(attempt_log) > 1,
            attempted_providers=list(attempt_log),
            skipped_providers=[
                TraceSkippedProvider(
                    provider=item["provider"],
                    reason=item["reason"],
                )
                for item in skipped_log
            ],
            half_open_probe_triggered=bool(probe_log),
            usage_record=finalized,
        )
        await asyncio.to_thread(trace_store.save, trace)
        return response

    try:
        decision = routing.route(request)
    except NoRouteAvailable as error:
        return _routing_error_response(error)
    ordered_providers = [
        chain.providers[candidate.provider_index]
        for candidate in decision.candidates
    ]
    attempt_log: list[str] = []
    skipped_log: list[dict[str, str]] = []
    probe_log: list[str] = []
    iterator = chain.stream_complete(
        request,
        providers=ordered_providers,
        attempt_log=attempt_log,
        skipped_log=skipped_log,
        probe_log=probe_log,
    )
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
                usage_record = usage_record.model_copy(
                    update={
                        "routing_latency_ms": decision.routing_latency_ms,
                    }
                )
                finalized = await asyncio.to_thread(
                    metering.write_record,
                    usage_record,
                )
                trace = RequestTrace(
                    request_id=finalized.request_id,
                    tenant_id=tenant_id,
                    logical_model=request.model,
                    cache_hit=False,
                    limiting=limiting,
                    routing=decision,
                    actual_provider=finalized.provider,
                    fallback_triggered=len(attempt_log) > 1,
                    attempted_providers=list(attempt_log),
                    skipped_providers=[
                        TraceSkippedProvider(
                            provider=item["provider"],
                            reason=item["reason"],
                        )
                        for item in skipped_log
                    ],
                    half_open_probe_triggered=bool(probe_log),
                    usage_record=finalized,
                )
                await asyncio.to_thread(trace_store.save, trace)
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

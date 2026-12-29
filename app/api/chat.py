from collections.abc import AsyncIterator

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.core.errors import ErrorDetail, ErrorResponse
from app.core.models import ChatRequest, ChatResponse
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

    if not request.stream:
        try:
            return await chain.complete(request)
        except ProviderCallError as error:
            return _error_response(error)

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
        try:
            for event in prefetched:
                if event.sse_data is not None:
                    yield event.sse_data
            async for event in iterator:
                if event.sse_data is not None:
                    yield event.sse_data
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

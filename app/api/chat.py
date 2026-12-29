from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.core.errors import ErrorDetail, ErrorResponse
from app.core.models import ChatRequest, ChatResponse
from app.providers.base import Provider
from app.providers.mock import MockProvider

router = APIRouter(prefix="/v1", tags=["chat"])
provider: Provider = MockProvider()


@router.post(
    "/chat/completions",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_501_NOT_IMPLEMENTED: {
            "model": ErrorResponse,
            "description": "Streaming is not implemented",
        },
    },
)
async def create_chat_completion(
    request: ChatRequest,
) -> ChatResponse | JSONResponse:
    if request.stream:
        error = ErrorResponse(
            error=ErrorDetail(
                code="streaming_not_implemented",
                message="Streaming chat completions are not implemented yet",
                type="not_implemented",
            )
        )
        return JSONResponse(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            content=error.model_dump(),
        )
    return await provider.complete(request)

import hashlib
import json
from collections.abc import AsyncIterator

from app.core.models import (
    ChatChoice,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Usage,
    UsageRecord,
)
from app.providers.base import Provider, ProviderConfig, StreamEvent


DEFAULT_MOCK_CONFIG = ProviderConfig(
    base_url="mock://local",
    api_key_env="MOCK_API_KEY",
    upstream_model_map={},
)


class MockProvider(Provider):
    provider_name = "mock"

    def __init__(self, config: ProviderConfig | None = None) -> None:
        super().__init__(config or DEFAULT_MOCK_CONFIG)

    @staticmethod
    def _fingerprint(request: ChatRequest) -> str:
        payload = request.model_dump(mode="json")
        canonical = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    async def complete(self, request: ChatRequest) -> ChatResponse:
        upstream_model = self.config.upstream_model_map.get(
            request.model, f"mock-{request.model}"
        )
        last_user_message = next(
            (
                message.content
                for message in reversed(request.messages)
                if message.role == "user"
            ),
            "",
        )
        if last_user_message:
            content = f"mock response for {request.model}: {last_user_message}"
        else:
            content = f"mock response for {request.model}"

        # Mock usage is estimated from character counts, not tokenized text.
        input_tokens = sum(len(message.content) for message in request.messages)
        output_tokens = len(content)
        return ChatResponse(
            id=f"mock-{self._fingerprint(request)}",
            model=upstream_model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                estimated=True,
            ),
        )

    async def stream_complete(
        self, request: ChatRequest
    ) -> AsyncIterator[StreamEvent]:
        raise NotImplementedError("MockProvider does not implement streaming")
        yield StreamEvent()  # pragma: no cover

    def build_usage_record(
        self,
        request: ChatRequest,
        response: ChatResponse,
        *,
        tenant_id: str | None = None,
        latency_ms: float = 0.0,
        ttft_ms: float | None = None,
        cache_hit: bool = False,
    ) -> UsageRecord:
        resolved_tenant_id = (
            tenant_id
            if tenant_id is not None
            else str(request.metadata.get("tenant_id", ""))
        )
        return UsageRecord(
            request_id=response.id,
            tenant_id=resolved_tenant_id,
            logical_model=request.model,
            provider=self.provider_name,
            upstream_model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=None,
            latency_ms=latency_ms,
            ttft_ms=ttft_ms,
            cache_hit=cache_hit,
            estimated=True,
        )

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
import re

from pydantic import BaseModel, Field, field_validator

from app.core.models import ChatRequest, ChatResponse, UsageRecord


class ModelCapabilities(BaseModel):
    context_window_tokens: int = Field(default=64_000, ge=1)
    supports_tools: bool = False
    supports_json: bool = False


class ProviderConfig(BaseModel):
    name: str | None = Field(
        default=None,
        min_length=1,
        description="Stable provider/candidate name used by health and routing",
    )
    base_url: str = Field(..., min_length=1)
    api_key_env: str = Field(
        ...,
        min_length=1,
        description="Name of the environment variable holding the API key, never the key itself",
    )
    upstream_model_map: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping from logical model name to upstream model name",
    )
    capabilities: ModelCapabilities = Field(
        default_factory=ModelCapabilities,
        description="Model capabilities used by routing hard constraints",
    )

    @field_validator("api_key_env")
    @classmethod
    def validate_api_key_env(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError(
                "api_key_env must be an environment variable name, not the secret value"
            )
        return value


@dataclass(frozen=True)
class StreamEvent:
    sse_data: str | None = None
    usage_record: UsageRecord | None = None


class ProviderCallError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        status_code: int | None = None,
        fallbackable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.fallbackable = fallbackable


class Provider(ABC):
    provider_name = "provider"

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        if config.name:
            self.provider_name = config.name

    @abstractmethod
    async def complete(self, request: ChatRequest) -> ChatResponse:
        raise NotImplementedError

    @abstractmethod
    async def stream_complete(
        self, request: ChatRequest
    ) -> AsyncIterator[StreamEvent]:
        raise NotImplementedError

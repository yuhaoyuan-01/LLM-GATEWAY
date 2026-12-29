from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
import re

from pydantic import BaseModel, Field, field_validator

from app.core.models import ChatRequest, ChatResponse


class ProviderConfig(BaseModel):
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

    @field_validator("api_key_env")
    @classmethod
    def validate_api_key_env(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError(
                "api_key_env must be an environment variable name, not the secret value"
            )
        return value


class Provider(ABC):
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @abstractmethod
    async def complete(self, request: ChatRequest) -> ChatResponse:
        raise NotImplementedError

    @abstractmethod
    async def stream_complete(
        self, request: ChatRequest
    ) -> AsyncIterator[ChatResponse]:
        raise NotImplementedError

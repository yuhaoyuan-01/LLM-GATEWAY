from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(..., min_length=1)
    content: str


class ChatRequest(BaseModel):
    model: str = Field(..., min_length=1, description="Logical model name")
    messages: list[ChatMessage]
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    tools: list[dict[str, Any]] = Field(default_factory=list)
    tool_choice: Any | None = None
    response_format: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Usage(BaseModel):
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    estimated: bool = False


class ChatChoice(BaseModel):
    index: int = Field(default=0, ge=0)
    message: ChatMessage
    finish_reason: str | None = None


class ChatResponse(BaseModel):
    id: str
    model: str = Field(..., description="Actual upstream model")
    choices: list[ChatChoice]
    usage: Usage


class UsageRecord(BaseModel):
    request_id: str
    tenant_id: str
    logical_model: str
    provider: str
    upstream_model: str
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    saved_cost_usd: float | None = Field(default=None, ge=0.0)
    latency_ms: float = Field(..., ge=0.0)
    routing_latency_ms: float | None = Field(default=None, ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    cache_hit: bool = False
    estimated: bool = False
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

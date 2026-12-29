import asyncio

from fastapi.testclient import TestClient

from app.core.models import (
    ChatChoice,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Usage,
    UsageRecord,
)
from app.main import app
from app.providers.mock import MockProvider


def make_request(**overrides):
    data = {
        "model": "demo-logical-model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    data.update(overrides)
    return ChatRequest(**data)


def test_models_can_be_instantiated():
    request = make_request(
        stream=False,
        max_tokens=32,
        temperature=0.2,
        metadata={"tenant_id": "tenant-1"},
    )
    assert request.model == "demo-logical-model"
    assert request.messages[0].content == "hello"

    response = ChatResponse(
        id="resp-1",
        model="upstream-model",
        choices=[
            ChatChoice(
                message=ChatMessage(role="assistant", content="hi"),
                finish_reason="stop",
            )
        ],
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    assert response.usage.input_tokens == 1
    assert response.choices[0].message.content == "hi"

    record = UsageRecord(
        request_id="resp-1",
        tenant_id="tenant-1",
        logical_model="demo-logical-model",
        provider="mock",
        upstream_model="upstream-model",
        input_tokens=1,
        output_tokens=1,
        cost_usd=0.0,
        latency_ms=12.5,
        ttft_ms=None,
        cache_hit=False,
        estimated=True,
    )
    assert record.cost_usd == 0.0
    assert record.estimated is True


def test_mock_provider_returns_chat_response():
    provider = MockProvider()
    request = make_request(metadata={"tenant_id": "tenant-1"})

    first = asyncio.run(provider.complete(request))
    second = asyncio.run(provider.complete(request))

    assert isinstance(first, ChatResponse)
    assert first.model_dump() == second.model_dump()
    assert first.model == "mock-demo-logical-model"
    assert len(first.choices) == 1
    assert first.choices[0].message.role == "assistant"
    assert first.usage.input_tokens == len("hello")
    assert first.usage.output_tokens == len(first.choices[0].message.content)

    record = provider.build_usage_record(request, first)
    assert record.cost_usd == 0.0
    assert record.provider == "mock"
    assert record.tenant_id == "tenant-1"
    assert record.estimated is True


def test_chat_completions_returns_200():
    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "demo-logical-model",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    body = response.json()
    ChatResponse.model_validate(body)
    assert body["id"].startswith("mock-")
    assert body["choices"][0]["message"]["role"] == "assistant"


def test_streaming_returns_501_with_error_structure():
    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "demo-logical-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    )

    assert response.status_code == 501
    body = response.json()
    assert body["error"]["code"] == "streaming_not_implemented"
    assert body["error"]["type"] == "not_implemented"

import asyncio
from datetime import datetime, timezone
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

from app.core.config import GatewaySettings, load_gateway_settings
from app.core.models import ChatRequest, UsageRecord
from app.limiting.quota import MonthlyQuotaChecker
from app.limiting.rate_limit import InMemoryTokenBucket
from app.limiting.service import TenantRequestLimiter
from app.main import create_app
from app.metering.pricing import ModelPricing
from app.providers.base import ProviderConfig
from app.providers.openai_compatible import OpenAICompatibleProvider, ProviderChain
from app.routing import RoutingWeights

Responder = Callable[[BaseHTTPRequestHandler, dict[str, Any] | None], None]


class _MockServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, responder: Responder) -> None:
        super().__init__(("127.0.0.1", 0), _MockHandler)
        self.responder = responder
        self.requests: list[dict[str, Any]] = []


class _MockHandler(BaseHTTPRequestHandler):
    server: _MockServer

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = None
        self.server.requests.append(
            {
                "path": self.path,
                "headers": {
                    key.lower(): value for key, value in self.headers.items()
                },
                "body": body,
            }
        )
        self.server.responder(self, body)

    def log_message(self, format: str, *args: Any) -> None:
        return


class MockUpstream:
    def __init__(self, responder: Responder) -> None:
        self.server = _MockServer(responder)
        self.requests = self.server.requests
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        )
        self.thread.start()

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


@pytest.fixture
def start_upstream():
    servers: list[MockUpstream] = []

    def _start(responder: Responder) -> MockUpstream:
        server = MockUpstream(responder)
        servers.append(server)
        return server

    yield _start
    for server in servers:
        server.stop()


def _send_json(handler: BaseHTTPRequestHandler, status_code: int, payload: Any) -> None:
    raw = json.dumps(payload).encode("utf-8")
    handler.send_response(status_code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def _send_sse(
    handler: BaseHTTPRequestHandler,
    chunks: list[dict[str, Any]],
    *,
    done: bool = True,
) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.end_headers()
    for chunk in chunks:
        handler.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        handler.wfile.flush()
    if done:
        handler.wfile.write(b"data: [DONE]\n\n")
        handler.wfile.flush()


def completion_payload(
    content: str = "hello from upstream",
    model: str = "upstream-model",
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-normal",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
        },
    }


def json_responder(
    payload: dict[str, Any] | None = None,
) -> Responder:
    response_payload = payload or completion_payload()

    def responder(handler: BaseHTTPRequestHandler, body: dict[str, Any] | None) -> None:
        _send_json(handler, 200, response_payload)

    return responder


def status_responder(status_code: int) -> Responder:
    def responder(handler: BaseHTTPRequestHandler, body: dict[str, Any] | None) -> None:
        _send_json(handler, status_code, {"error": {"message": "mock failure"}})

    return responder


def sse_responder(
    chunks: list[dict[str, Any]],
    *,
    done: bool = True,
) -> Responder:
    def responder(handler: BaseHTTPRequestHandler, body: dict[str, Any] | None) -> None:
        _send_sse(handler, chunks, done=done)

    return responder


def role_chunk() -> dict[str, Any]:
    return {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "model": "upstream-model",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant"},
                "finish_reason": None,
            }
        ],
    }


def token_chunk(token: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "model": "upstream-model",
        "choices": [
            {
                "index": 0,
                "delta": {"content": token},
                "finish_reason": None,
            }
        ],
    }


def finish_chunk() -> dict[str, Any]:
    return {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "model": "upstream-model",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }


def stream_chunks(
    tokens: tuple[str, ...] = ("Hello", " world"),
    *,
    include_usage: bool = False,
) -> list[dict[str, Any]]:
    chunks = [role_chunk(), *(token_chunk(token) for token in tokens), finish_chunk()]
    if include_usage:
        chunks.append(
            {
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "model": "upstream-model",
                "choices": [],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 2,
                    "total_tokens": 11,
                },
            }
        )
    return chunks


def candidate(upstream: MockUpstream) -> ProviderConfig:
    return ProviderConfig(
        base_url=upstream.base_url,
        api_key_env="TEST_UPSTREAM_API_KEY",
        upstream_model_map={"logical-model": "upstream-model"},
    )


def make_app(
    monkeypatch: pytest.MonkeyPatch,
    *upstreams: MockUpstream,
    model_pricing: dict[str, ModelPricing] | None = None,
    rate_limit_capacity: int = 60,
    rate_limit_refill_per_second: float = 1.0,
    monthly_token_quota: int = 1_000_000,
    cache_max_temperature: float = 0.2,
    circuit_failure_threshold: int = 5,
    circuit_open_seconds: float = 30.0,
    circuit_half_open_max_probes: int = 1,
    provider_names: tuple[str, ...] | None = None,
    routing_weights: RoutingWeights | None = None,
):
    monkeypatch.setenv("TEST_UPSTREAM_API_KEY", "test-secret")
    candidates = [candidate(upstream) for upstream in upstreams]
    if provider_names is not None:
        if len(provider_names) != len(candidates):
            raise ValueError("provider_names must match upstream count")
        candidates = [
            config.model_copy(update={"name": name})
            for config, name in zip(candidates, provider_names)
        ]
    if len(candidates) == 1:
        candidates.append(candidates[0].model_copy())
    settings = GatewaySettings(
        candidates=candidates,
        connect_timeout_seconds=2.0,
        read_timeout_seconds=5.0,
        model_pricing=model_pricing or {},
        mysql=load_gateway_settings().mysql,
        rate_limit_capacity=rate_limit_capacity,
        rate_limit_refill_per_second=rate_limit_refill_per_second,
        monthly_token_quota=monthly_token_quota,
        cache_max_temperature=cache_max_temperature,
        circuit_failure_threshold=circuit_failure_threshold,
        circuit_open_seconds=circuit_open_seconds,
        circuit_half_open_max_probes=circuit_half_open_max_probes,
        routing_weights=routing_weights or RoutingWeights(),
    )
    return create_app(settings=settings)


def chat_payload(*, stream: bool = False) -> dict[str, Any]:
    return {
        "model": "logical-model",
        "messages": [{"role": "user", "content": "ping"}],
        "stream": stream,
    }


def extract_stream_tokens(body: str) -> list[str]:
    tokens: list[str] = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        data_text = line[6:]
        if data_text == "[DONE]":
            continue
        chunk = json.loads(data_text)
        for choice in chunk.get("choices", []):
            content = (choice.get("delta") or {}).get("content")
            if content is not None:
                tokens.append(content)
    return tokens


def test_non_streaming_normal_call(start_upstream, monkeypatch):
    upstream = start_upstream(json_responder())
    app = make_app(monkeypatch, upstream)

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "upstream-model"
    assert body["choices"][0]["message"]["content"] == "hello from upstream"
    assert body["usage"] == {
        "input_tokens": 11,
        "output_tokens": 7,
        "estimated": False,
    }
    assert len(upstream.requests) == 1
    sent = upstream.requests[0]
    assert sent["path"] == "/chat/completions"
    assert sent["headers"]["authorization"] == "Bearer test-secret"
    assert sent["body"]["model"] == "upstream-model"
    assert sent["body"]["stream"] is False


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_fallback_on_retryable_status(start_upstream, monkeypatch, status_code):
    primary = start_upstream(status_responder(status_code))
    secondary = start_upstream(json_responder())
    app = make_app(monkeypatch, primary, secondary)

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload())

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hello from upstream"
    assert len(primary.requests) == 1
    assert len(secondary.requests) == 1
    assert secondary.requests[0]["body"]["model"] == "upstream-model"


@pytest.mark.parametrize("status_code", [400, 401])
def test_no_fallback_on_non_retryable_client_error(
    start_upstream, monkeypatch, status_code
):
    primary = start_upstream(status_responder(status_code))
    secondary = start_upstream(json_responder())
    app = make_app(monkeypatch, primary, secondary)

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload())

    assert response.status_code == status_code
    assert response.json()["error"]["type"] == "upstream_error"
    assert len(primary.requests) == 1
    assert secondary.requests == []


def test_streaming_forwards_tokens_as_sse(start_upstream, monkeypatch):
    upstream = start_upstream(
        sse_responder(stream_chunks(("Hello", " world")))
    )
    app = make_app(monkeypatch, upstream)

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json=chat_payload(stream=True),
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            body = "".join(response.iter_text())

    assert extract_stream_tokens(body) == ["Hello", " world"]
    assert "data: [DONE]" in body
    assert len(upstream.requests) == 1
    assert upstream.requests[0]["body"]["stream"] is True


def test_streaming_falls_back_when_first_candidate_returns_503(
    start_upstream, monkeypatch
):
    primary = start_upstream(status_responder(503))
    secondary = start_upstream(sse_responder(stream_chunks(("from-second",))))
    app = make_app(monkeypatch, primary, secondary)

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(stream=True))

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert extract_stream_tokens(response.text) == ["from-second"]
    assert len(primary.requests) == 1
    assert len(secondary.requests) == 1


def test_streaming_falls_back_on_failure_before_first_token(
    start_upstream, monkeypatch
):
    primary = start_upstream(sse_responder([role_chunk()], done=False))
    secondary = start_upstream(sse_responder(stream_chunks(("second-token",))))
    app = make_app(monkeypatch, primary, secondary)

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(stream=True))

    assert response.status_code == 200
    assert extract_stream_tokens(response.text) == ["second-token"]
    assert len(primary.requests) == 1
    assert len(secondary.requests) == 1


def test_streaming_does_not_fall_back_after_first_token(start_upstream, monkeypatch):
    primary = start_upstream(
        sse_responder(
            [role_chunk(), token_chunk("first-only")],
            done=False,
        )
    )
    secondary = start_upstream(sse_responder(stream_chunks(("second-only",))))
    app = make_app(monkeypatch, primary, secondary)

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(stream=True))

    assert response.status_code == 200
    assert "first-only" in response.text
    assert "second-only" not in response.text
    assert "upstream_incomplete_stream" in response.text
    assert len(primary.requests) == 1
    assert secondary.requests == []


def test_streaming_usage_is_marked_estimated_without_upstream_usage(
    start_upstream, monkeypatch
):
    monkeypatch.setenv("TEST_UPSTREAM_API_KEY", "test-secret")
    upstream = start_upstream(sse_responder(stream_chunks(("Hello", " world"))))
    provider = OpenAICompatibleProvider(candidate(upstream))
    request = ChatRequest(
        model="logical-model",
        messages=[{"role": "user", "content": "ping"}],
        stream=True,
    )

    async def collect():
        chain = ProviderChain([provider, provider])
        return [event async for event in chain.stream_complete(request)]

    events = asyncio.run(collect())
    usage_events = [event.usage_record for event in events if event.usage_record]
    assert len(usage_events) == 1
    record = usage_events[0]
    assert record.estimated is True
    assert record.input_tokens == len("ping")
    assert record.output_tokens == len("Hello world")
    assert record.provider == "openai-compatible"
    assert record.ttft_ms is not None


def test_streaming_usage_is_exact_when_upstream_returns_usage(
    start_upstream, monkeypatch
):
    monkeypatch.setenv("TEST_UPSTREAM_API_KEY", "test-secret")
    upstream = start_upstream(
        sse_responder(stream_chunks(("Hi",), include_usage=True))
    )
    provider = OpenAICompatibleProvider(candidate(upstream))
    request = ChatRequest(
        model="logical-model",
        messages=[{"role": "user", "content": "ping"}],
        stream=True,
    )

    async def collect():
        chain = ProviderChain([provider, provider])
        return [event async for event in chain.stream_complete(request)]

    events = asyncio.run(collect())
    usage_events = [event.usage_record for event in events if event.usage_record]
    assert len(usage_events) == 1
    record = usage_events[0]
    assert record.estimated is False
    assert record.input_tokens == 9
    assert record.output_tokens == 2


def test_default_settings_have_two_deepseek_candidates():
    settings = load_gateway_settings(
        env={"GATEWAY_MYSQL_PASSWORD": "test-password"}
    )

    assert len(settings.candidates) == 2
    assert settings.candidates[0].base_url == "https://api.deepseek.com"
    assert settings.candidates[0].api_key_env == "DEEPSEEK_API_KEY"
    assert settings.candidates[1].base_url == "https://api.deepseek.com"
    assert settings.candidates[0].upstream_model_map["deepseek-chat"] == "deepseek-chat"


def test_settings_can_override_candidates_with_json():
    raw = json.dumps(
        [
            {
                "base_url": "http://first.example",
                "api_key_env": "FIRST_KEY",
                "upstream_model_map": {"logical": "first-model"},
            },
            {
                "base_url": "http://second.example",
                "api_key_env": "SECOND_KEY",
                "upstream_model_map": {"logical": "second-model"},
            },
        ]
    )

    settings = load_gateway_settings(
        env={
            "GATEWAY_CANDIDATES": raw,
            "GATEWAY_MYSQL_PASSWORD": "test-password",
        }
    )

    assert [item.base_url for item in settings.candidates] == [
        "http://first.example",
        "http://second.example",
    ]
    assert settings.candidates[1].api_key_env == "SECOND_KEY"


def test_settings_parse_model_pricing_and_mysql_configuration():
    pricing = json.dumps(
        {
            "qwen-plus": {
                "input_usd_per_million_tokens": 0.4,
                "output_usd_per_million_tokens": 1.2,
            }
        }
    )

    settings = load_gateway_settings(
        env={
            "GATEWAY_MODEL_PRICING": pricing,
            "GATEWAY_MYSQL_HOST": "db.example",
            "GATEWAY_MYSQL_PORT": "3307",
            "GATEWAY_MYSQL_USER": "app",
            "GATEWAY_MYSQL_PASSWORD": "secret",
            "GATEWAY_MYSQL_DATABASE": "gateway_db",
            "GATEWAY_MYSQL_POOL_SIZE": "4",
        }
    )

    assert settings.mysql.host == "db.example"
    assert settings.mysql.port == 3307
    assert settings.mysql.user == "app"
    assert settings.mysql.password.get_secret_value() == "secret"
    assert settings.mysql.database == "gateway_db"
    assert settings.mysql.pool_size == 4
    assert settings.model_pricing["qwen-plus"].input_usd_per_million_tokens == 0.4
    assert settings.model_pricing["qwen-plus"].output_usd_per_million_tokens == 1.2


def test_non_streaming_call_is_recorded_and_summary_returns_totals(
    start_upstream, monkeypatch, mysql_query
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
        model_pricing={
            "upstream-model": ModelPricing(
                input_usd_per_million_tokens=0.5,
                output_usd_per_million_tokens=1.5,
            )
        },
    )
    payload = chat_payload()
    payload["metadata"] = {"tenant_id": "tenant-1"}

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200

        summary_response = client.get(
            "/v1/metering/summary",
            params={
                "tenant_id": "tenant-1",
                "logical_model": "logical-model",
            },
        )
        assert summary_response.status_code == 200
        summary = summary_response.json()
        assert summary["total_requests"] == 1
        assert summary["total_input_tokens"] == 11
        assert summary["total_output_tokens"] == 7
        assert summary["cache_hit_count"] == 0
        assert summary["total_cost_usd"] == pytest.approx(0.000016)

        empty_summary = client.get(
            "/v1/metering/summary",
            params={"tenant_id": "missing-tenant"},
        )
        assert empty_summary.status_code == 200
        assert empty_summary.json() == {
            "total_requests": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost_usd": 0.0,
            "cache_hit_count": 0,
        }

    routing_latency_ms = mysql_query(
        "SELECT routing_latency_ms FROM usage_records ORDER BY id"
    )[0]["routing_latency_ms"]
    assert routing_latency_ms is not None
    assert routing_latency_ms >= 0.0


def test_streaming_call_is_recorded_after_stream_ends(
    start_upstream, monkeypatch, mysql_query
):
    upstream = start_upstream(
        sse_responder(stream_chunks(("Hello",), include_usage=True))
    )
    app = make_app(
        monkeypatch,
        upstream,
        model_pricing={
            "upstream-model": ModelPricing(
                input_usd_per_million_tokens=1.0,
                output_usd_per_million_tokens=2.0,
            )
        },
    )
    payload = chat_payload(stream=True)
    payload["metadata"] = {"tenant_id": "tenant-1"}

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json=payload,
        ) as response:
            assert response.status_code == 200
            body = "".join(response.iter_text())
        assert extract_stream_tokens(body) == ["Hello"]

        summary = client.get(
            "/v1/metering/summary",
            params={
                "tenant_id": "tenant-1",
                "logical_model": "logical-model",
            },
        ).json()
        assert summary["total_requests"] == 1
        assert summary["total_input_tokens"] == 9
        assert summary["total_output_tokens"] == 2
        assert summary["total_cost_usd"] == pytest.approx(0.000013)

    routing_latency_ms = mysql_query(
        "SELECT routing_latency_ms FROM usage_records ORDER BY id"
    )[0]["routing_latency_ms"]
    assert routing_latency_ms is not None
    assert routing_latency_ms >= 0.0


def test_rate_limit_exhaustion_returns_429_with_retry_after(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
        monthly_token_quota=1000,
    )
    now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    app.state.limiter = TenantRequestLimiter(
        rate_limiter=InMemoryTokenBucket(
            capacity=1,
            refill_rate_per_second=2.0,
            clock=lambda: 50.0,
        ),
        quota_checker=MonthlyQuotaChecker(
            metering=app.state.metering,
            monthly_token_limit=1000,
            clock=lambda: now,
        ),
    )
    payload = chat_payload()
    payload["metadata"] = {"tenant_id": "tenant-1"}

    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)

    assert first.status_code == 200
    assert second.status_code == 429
    body = second.json()
    assert body["error"]["code"] == "request_rate_limit_exceeded"
    assert body["limit_type"] == "request_rate"
    assert body["retry_after_seconds"] == pytest.approx(0.5)
    assert body["remaining_quota"] == 0
    assert second.headers["retry-after"] == "1"
    assert len(upstream.requests) == 1


def test_monthly_quota_exhaustion_returns_429_and_skips_upstream(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
        monthly_token_quota=10,
    )
    now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    app.state.metering.write_record(
        UsageRecord(
            request_id="seed",
            tenant_id="tenant-1",
            logical_model="logical-model",
            provider="seed",
            upstream_model="upstream-model",
            input_tokens=6,
            output_tokens=4,
            latency_ms=1.0,
            created_at=datetime(
                2026,
                12,
                15,
                8,
                0,
                tzinfo=timezone.utc,
            ),
        )
    )
    app.state.limiter = TenantRequestLimiter(
        rate_limiter=InMemoryTokenBucket(
            capacity=10,
            refill_rate_per_second=1.0,
            clock=lambda: 50.0,
        ),
        quota_checker=MonthlyQuotaChecker(
            metering=app.state.metering,
            monthly_token_limit=10,
            clock=lambda: now,
        ),
    )
    payload = chat_payload()
    payload["metadata"] = {"tenant_id": "tenant-1"}

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 429
    body = response.json()
    assert body["error"]["code"] == "monthly_token_quota_exceeded"
    assert body["limit_type"] == "monthly_tokens"
    assert body["remaining_quota"] == 0
    expected_retry = (
        datetime(2027, 1, 1, tzinfo=timezone.utc) - now
    ).total_seconds()
    assert body["retry_after_seconds"] == pytest.approx(expected_retry)
    assert response.headers["retry-after"] == "1425600"
    assert upstream.requests == []


def test_request_under_limits_is_allowed_for_another_tenant(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
        monthly_token_quota=100,
    )
    now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    app.state.metering.write_record(
        UsageRecord(
            request_id="other-tenant-seed",
            tenant_id="other-tenant",
            logical_model="logical-model",
            provider="seed",
            upstream_model="upstream-model",
            input_tokens=60,
            output_tokens=50,
            latency_ms=1.0,
            created_at=datetime(
                2026,
                12,
                15,
                8,
                0,
                tzinfo=timezone.utc,
            ),
        )
    )
    app.state.limiter = TenantRequestLimiter(
        rate_limiter=InMemoryTokenBucket(
            capacity=2,
            refill_rate_per_second=1.0,
            clock=lambda: 50.0,
        ),
        quota_checker=MonthlyQuotaChecker(
            metering=app.state.metering,
            monthly_token_limit=100,
            clock=lambda: now,
        ),
    )
    payload = chat_payload()
    payload["metadata"] = {"tenant_id": "tenant-under-limit"}

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert response.json()["usage"]["input_tokens"] == 11
    assert len(upstream.requests) == 1


def test_exact_cache_second_identical_request_hits_and_records_saved_cost(
    start_upstream,
    monkeypatch,
    mysql_query,
):
    upstream = start_upstream(
        json_responder(completion_payload(content="cached answer"))
    )
    app = make_app(
        monkeypatch,
        upstream,
        model_pricing={
            "upstream-model": ModelPricing(
                input_usd_per_million_tokens=0.5,
                output_usd_per_million_tokens=1.5,
            )
        },
    )
    payload = {
        "model": "logical-model",
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0.0,
        "max_tokens": 64,
        "metadata": {"tenant_id": "tenant-1", "trace_id": "first"},
    }
    hit_payload = {
        **payload,
        "metadata": {"tenant_id": "tenant-1", "trace_id": "second"},
    }

    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=hit_payload)
        summary = client.get(
            "/v1/metering/summary",
            params={
                "tenant_id": "tenant-1",
                "logical_model": "logical-model",
            },
        ).json()

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["choices"][0]["message"]["content"] == "cached answer"
    assert len(upstream.requests) == 1
    assert upstream.requests[0]["body"]["metadata"] == {
        "tenant_id": "tenant-1",
        "trace_id": "first",
    }
    assert summary["total_requests"] == 2
    assert summary["cache_hit_count"] == 1
    assert summary["total_input_tokens"] == 22
    assert summary["total_output_tokens"] == 14
    assert summary["total_cost_usd"] == pytest.approx(0.000016)

    rows = mysql_query(
        "SELECT cache_hit, cost_usd, saved_cost_usd, estimated "
        "FROM usage_records ORDER BY id"
    )
    assert rows[0]["cache_hit"] == 0
    assert float(rows[0]["cost_usd"]) == pytest.approx(0.000016)
    assert rows[0]["saved_cost_usd"] is None
    assert rows[0]["estimated"] == 0
    assert rows[1]["cache_hit"] == 1
    assert float(rows[1]["cost_usd"]) == 0.0
    assert float(rows[1]["saved_cost_usd"]) == pytest.approx(0.000016)
    assert rows[1]["estimated"] == 0


def test_high_temperature_request_is_not_cached(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
    )
    payload = {
        "model": "logical-model",
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0.7,
        "metadata": {"tenant_id": "tenant-1"},
    }

    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)
        summary = client.get(
            "/v1/metering/summary",
            params={"tenant_id": "tenant-1"},
        ).json()

    assert first.status_code == 200
    assert second.status_code == 200
    assert len(upstream.requests) == 2
    assert summary["total_requests"] == 2
    assert summary["cache_hit_count"] == 0


def test_different_tenants_do_not_share_cache(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
    )
    base = {
        "model": "logical-model",
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0.0,
    }

    with TestClient(app) as client:
        first = client.post(
            "/v1/chat/completions",
            json={**base, "metadata": {"tenant_id": "tenant-a"}},
        )
        second = client.post(
            "/v1/chat/completions",
            json={**base, "metadata": {"tenant_id": "tenant-b"}},
        )
        summary_a = client.get(
            "/v1/metering/summary",
            params={"tenant_id": "tenant-a"},
        ).json()
        summary_b = client.get(
            "/v1/metering/summary",
            params={"tenant_id": "tenant-b"},
        ).json()

    assert first.status_code == 200
    assert second.status_code == 200
    assert len(upstream.requests) == 2
    assert summary_a["total_requests"] == 1
    assert summary_a["cache_hit_count"] == 0
    assert summary_b["total_requests"] == 1
    assert summary_b["cache_hit_count"] == 0


def test_cache_hit_saved_cost_is_unknown_when_upstream_model_unpriced(
    start_upstream,
    monkeypatch,
    mysql_query,
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
        model_pricing={},
    )
    payload = {
        "model": "logical-model",
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0.0,
        "metadata": {"tenant_id": "tenant-1"},
    }

    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)
        summary = client.get(
            "/v1/metering/summary",
            params={"tenant_id": "tenant-1"},
        ).json()

    assert first.status_code == 200
    assert second.status_code == 200
    assert len(upstream.requests) == 1
    assert summary["total_requests"] == 2
    assert summary["cache_hit_count"] == 1
    assert summary["total_cost_usd"] is None

    rows = mysql_query(
        "SELECT cache_hit, cost_usd, saved_cost_usd, estimated "
        "FROM usage_records ORDER BY id"
    )
    assert rows[1]["cache_hit"] == 1
    assert float(rows[1]["cost_usd"]) == 0.0
    assert rows[1]["saved_cost_usd"] is None
    assert rows[1]["estimated"] == 1


def test_streaming_requests_are_not_cached(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    upstream = start_upstream(
        sse_responder(stream_chunks(("Hello",), include_usage=True))
    )
    app = make_app(
        monkeypatch,
        upstream,
    )
    payload = {
        "model": "logical-model",
        "messages": [{"role": "user", "content": "ping"}],
        "stream": True,
        "temperature": 0.0,
        "metadata": {"tenant_id": "tenant-1"},
    }

    with TestClient(app) as client:
        for _ in range(2):
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json=payload,
            ) as response:
                assert response.status_code == 200
                "".join(response.iter_text())
        summary = client.get(
            "/v1/metering/summary",
            params={"tenant_id": "tenant-1"},
        ).json()

    assert len(upstream.requests) == 2
    assert summary["total_requests"] == 2
    assert summary["cache_hit_count"] == 0


def test_no_route_request_returns_503_without_calling_upstream(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
    )
    payload = {
        "model": "unmapped-model",
        "messages": [{"role": "user", "content": "ping"}],
    }

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "code": "no_route_available",
            "message": (
                "no eligible upstream candidate for the requested model "
                "and constraints"
            ),
            "type": "routing_error",
        }
    }
    assert upstream.requests == []


def test_trace_records_successful_request_decision_chain(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
        provider_names=("primary",),
    )
    payload = chat_payload()
    payload["metadata"] = {"tenant_id": "tenant-trace"}
    payload["messages"] = [{"role": "user", "content": "secret-prompt"}]

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200
        request_id = response.json()["id"]
        trace_response = client.get(f"/v1/traces/{request_id}")

    assert trace_response.status_code == 200
    trace = trace_response.json()
    assert trace["request_id"] == request_id
    assert trace["tenant_id"] == "tenant-trace"
    assert trace["logical_model"] == "logical-model"
    assert trace["cache_hit"] is False
    assert trace["limiting"]["allowed"] is True
    assert trace["limiting"]["limit_type"] is None
    assert trace["limiting"]["rate_limit_remaining_tokens"] is not None
    assert trace["limiting"]["remaining_quota"] >= 0
    assert trace["routing"]["routing_latency_ms"] >= 0
    candidates = trace["routing"]["candidates"]
    assert candidates
    assert all(
        {
            "provider",
            "upstream_model",
            "score",
            "cost_score",
            "latency_score",
            "health_score",
        }
        <= candidate.keys()
        for candidate in candidates
    )
    assert candidates[0]["provider"] == "primary"
    assert candidates[0]["upstream_model"] == "upstream-model"
    assert trace["actual_provider"] == "primary"
    assert trace["fallback_triggered"] is False
    assert trace["attempted_providers"] == ["primary"]
    assert trace["usage_record"]["request_id"] == request_id
    assert trace["usage_record"]["cache_hit"] is False
    assert trace["usage_record"]["routing_latency_ms"] is not None
    assert "secret-prompt" not in trace_response.text
    assert '"messages"' not in trace_response.text


def test_trace_marks_fallback_and_attempted_providers(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    primary = start_upstream(status_responder(503))
    secondary = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        primary,
        secondary,
        provider_names=("primary", "fallback"),
    )

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload())
        assert response.status_code == 200
        trace_response = client.get(f"/v1/traces/{response.json()['id']}")

    assert trace_response.status_code == 200
    trace = trace_response.json()
    assert trace["cache_hit"] is False
    assert trace["actual_provider"] == "fallback"
    assert trace["fallback_triggered"] is True
    assert trace["attempted_providers"] == ["primary", "fallback"]
    assert {
        candidate["provider"] for candidate in trace["routing"]["candidates"]
    } == {"primary", "fallback"}
    assert trace["usage_record"]["provider"] == "fallback"


def test_trace_for_cache_hit_and_missing_trace(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    upstream = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        upstream,
        model_pricing={
            "upstream-model": ModelPricing(
                input_usd_per_million_tokens=1.0,
                output_usd_per_million_tokens=2.0,
            )
        },
    )

    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=chat_payload())
        second = client.post("/v1/chat/completions", json=chat_payload())
        assert first.status_code == 200
        assert second.status_code == 200
        trace_response = client.get(
            f"/v1/traces/{second.json()['id']}"
        )
        missing_response = client.get("/v1/traces/does-not-exist")

    assert trace_response.status_code == 200
    trace = trace_response.json()
    assert trace["cache_hit"] is True
    assert trace["routing"] is None
    assert trace["actual_provider"] == "openai-compatible"
    assert trace["fallback_triggered"] is False
    assert trace["attempted_providers"] == []
    assert trace["usage_record"]["cache_hit"] is True
    assert trace["usage_record"]["cost_usd"] == 0.0
    assert trace["usage_record"]["saved_cost_usd"] > 0
    assert missing_response.status_code == 404
    assert missing_response.json()["error"]["code"] == "trace_not_found"


def test_circuit_opens_after_failures_and_skips_primary_upstream(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    primary = start_upstream(status_responder(503))
    secondary = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        primary,
        secondary,
        provider_names=("primary", "fallback"),
        circuit_failure_threshold=2,
        circuit_open_seconds=30.0,
        routing_weights=RoutingWeights(cost=1.0, latency=0.0, health=0.0),
    )

    payload = chat_payload()
    payload["temperature"] = 0.7
    with TestClient(app) as client:
        assert client.post("/v1/chat/completions", json=payload).status_code == 200
        assert client.post("/v1/chat/completions", json=payload).status_code == 200
        assert app.state.provider_health.get_state("primary") == "open"
        third = client.post("/v1/chat/completions", json=payload)
        trace = client.get(f"/v1/traces/{third.json()['id']}")

    assert third.status_code == 200
    assert len(primary.requests) == 2
    assert len(secondary.requests) == 3
    assert trace.status_code == 200
    payload = trace.json()
    assert payload["actual_provider"] == "fallback"
    assert payload["routing"]["candidates"][0]["provider"] == "fallback"
    assert {
        item["provider"]: item["reason"]
        for item in payload["routing"]["excluded"]
    }["primary"] == "circuit_open"
    assert payload["skipped_providers"] == []
    assert payload["half_open_probe_triggered"] is False


@pytest.mark.parametrize("status_code", [400, 401])
def test_client_errors_do_not_open_circuit(
    start_upstream,
    monkeypatch,
    status_code,
):
    primary = start_upstream(status_responder(status_code))
    secondary = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        primary,
        secondary,
        provider_names=("primary", "fallback"),
        circuit_failure_threshold=1,
    )

    payload = chat_payload()
    payload["temperature"] = 0.7
    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=payload)
        second = client.post("/v1/chat/completions", json=payload)
        state = app.state.provider_health.get_state("primary")

    assert first.status_code == status_code
    assert second.status_code == status_code
    assert len(primary.requests) == 2
    assert secondary.requests == []
    assert state == "closed"


def test_half_open_probe_success_closes_circuit_and_reports_trace(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    primary_attempts = 0

    def primary_responder(handler, body):
        nonlocal primary_attempts
        primary_attempts += 1
        if primary_attempts == 1:
            _send_json(handler, 503, {"error": {"message": "temporary failure"}})
            return
        _send_json(handler, 200, completion_payload(content="primary-recovered"))

    primary = start_upstream(primary_responder)
    secondary = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        primary,
        secondary,
        provider_names=("primary", "fallback"),
        circuit_failure_threshold=1,
        circuit_open_seconds=30.0,
        circuit_half_open_max_probes=1,
        routing_weights=RoutingWeights(cost=1.0, latency=0.0, health=0.0),
    )
    payload = chat_payload()
    payload["temperature"] = 0.7

    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=payload)
        assert first.status_code == 200
        assert app.state.provider_health.get_state("primary") == "open"
        app.state.provider_health.set_state("primary", "half_open")
        second = client.post("/v1/chat/completions", json=payload)
        trace = client.get(f"/v1/traces/{second.json()['id']}")
        state = app.state.provider_health.get_state("primary")

    assert second.status_code == 200
    assert second.json()["choices"][0]["message"]["content"] == "primary-recovered"
    assert state == "closed"
    assert len(primary.requests) == 2
    assert len(secondary.requests) == 1
    payload = trace.json()
    assert payload["actual_provider"] == "primary"
    assert payload["half_open_probe_triggered"] is True
    assert payload["routing"]["candidates"][0]["circuit_state"] == "half_open"
    assert payload["routing"]["candidates"][0]["probe_required"] is True


def test_all_open_circuits_return_503_without_upstream_calls(
    start_upstream,
    monkeypatch,
):
    primary = start_upstream(json_responder())
    secondary = start_upstream(json_responder())
    app = make_app(
        monkeypatch,
        primary,
        secondary,
        provider_names=("primary", "fallback"),
        circuit_failure_threshold=1,
    )
    app.state.provider_health.set_state("primary", "open")
    app.state.provider_health.set_state("fallback", "open")
    payload = chat_payload()
    payload["temperature"] = 0.7

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "no_route_available"
    assert body["error"]["type"] == "routing_error"
    assert primary.requests == []
    assert secondary.requests == []


def test_streaming_pre_first_packet_failure_opens_circuit(
    start_upstream,
    monkeypatch,
):
    primary = start_upstream(sse_responder([role_chunk()], done=False))
    secondary = start_upstream(sse_responder(stream_chunks(("second-token",))))
    app = make_app(
        monkeypatch,
        primary,
        secondary,
        provider_names=("primary", "fallback"),
        circuit_failure_threshold=1,
        circuit_open_seconds=30.0,
    )

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(stream=True))
        state = app.state.provider_health.get_state("primary")

    assert response.status_code == 200
    assert extract_stream_tokens(response.text) == ["second-token"]
    assert state == "open"
    assert len(primary.requests) == 1


def test_streaming_post_first_packet_failure_does_not_open_circuit(
    start_upstream,
    monkeypatch,
):
    primary = start_upstream(
        sse_responder(
            [role_chunk(), token_chunk("first-only")],
            done=False,
        )
    )
    secondary = start_upstream(sse_responder(stream_chunks(("second-only",))))
    app = make_app(
        monkeypatch,
        primary,
        secondary,
        provider_names=("primary", "fallback"),
        circuit_failure_threshold=1,
        circuit_open_seconds=30.0,
    )

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=chat_payload(stream=True))
        state = app.state.provider_health.get_state("primary")

    assert response.status_code == 200
    assert "first-only" in response.text
    assert "second-only" not in response.text
    assert state == "closed"
    assert len(primary.requests) == 1
    assert secondary.requests == []


def test_streaming_request_writes_trace_after_stream_ends(
    start_upstream,
    monkeypatch,
    tmp_path,
):
    primary = start_upstream(status_responder(503))
    secondary = start_upstream(sse_responder(stream_chunks(("Hello",))))
    app = make_app(
        monkeypatch,
        primary,
        secondary,
        provider_names=("primary", "fallback"),
    )

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json=chat_payload(stream=True),
        ) as response:
            assert response.status_code == 200
            body = "".join(response.iter_text())
        trace_response = client.get("/v1/traces/chatcmpl-stream")

    assert "Hello" in body
    assert trace_response.status_code == 200
    trace = trace_response.json()
    assert trace["cache_hit"] is False
    assert trace["routing"] is not None
    assert trace["actual_provider"] == "fallback"
    assert trace["fallback_triggered"] is True
    assert trace["attempted_providers"] == ["primary", "fallback"]
    assert trace["usage_record"]["request_id"] == "chatcmpl-stream"
    assert trace["usage_record"]["routing_latency_ms"] is not None
    assert "ping" not in trace_response.text

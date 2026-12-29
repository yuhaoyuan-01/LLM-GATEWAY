from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
import json
import os
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from app.core.models import (
    ChatChoice,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Usage,
    UsageRecord,
)
from app.providers.base import (
    Provider,
    ProviderCallError,
    ProviderConfig,
    StreamEvent,
)
from app.providers.health import (
    CircuitPermit,
    CircuitState,
    ProviderHealthRegistry,
)


def _estimate_text_chars(texts: Sequence[str]) -> int:
    return sum(len(text) for text in texts)


def _extract_usage(
    raw_usage: dict[str, Any] | None,
) -> tuple[int | None, int | None]:
    if not isinstance(raw_usage, dict):
        return None, None
    prompt = raw_usage.get("prompt_tokens", raw_usage.get("input_tokens"))
    completion = raw_usage.get("completion_tokens", raw_usage.get("output_tokens"))
    return (
        int(prompt) if prompt is not None else None,
        int(completion) if completion is not None else None,
    )


class OpenAICompatibleProvider(Provider):
    provider_name = "openai-compatible"

    def __init__(
        self,
        config: ProviderConfig,
        *,
        connect_timeout: float = 5.0,
        read_timeout: float = 60.0,
    ) -> None:
        super().__init__(config)
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout

    @property
    def endpoint(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/chat/completions"

    def _api_key(self) -> str:
        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise ProviderCallError(
                f"environment variable {self.config.api_key_env} is not set",
                code="provider_api_key_missing",
                status_code=500,
                fallbackable=False,
            )
        return api_key

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self._connect_timeout,
            read=self._read_timeout,
            write=self._read_timeout,
            pool=self._connect_timeout,
        )

    def _client(self) -> httpx.AsyncClient:
        host = (urlparse(self.config.base_url).hostname or "").lower()
        trust_env = host not in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
        return httpx.AsyncClient(
            timeout=self._timeout(),
            trust_env=trust_env,
        )

    def _headers(self, api_key: str, accept: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": accept,
        }

    def _upstream_model(self, request: ChatRequest) -> str:
        upstream_model = self.config.upstream_model_map.get(request.model)
        if not upstream_model:
            raise ProviderCallError(
                f"logical model '{request.model}' is not mapped for this provider",
                code="model_not_mapped",
                status_code=400,
                fallbackable=False,
            )
        return upstream_model

    @staticmethod
    def _payload(request: ChatRequest, upstream_model: str, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": upstream_model,
            "messages": [message.model_dump() for message in request.messages],
            "stream": stream,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.metadata:
            payload["metadata"] = request.metadata
        if request.tools:
            payload["tools"] = request.tools
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        if request.response_format is not None:
            payload["response_format"] = request.response_format
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    @staticmethod
    def _status_error(response: httpx.Response) -> ProviderCallError:
        status_code = response.status_code
        fallbackable = status_code == 429 or 500 <= status_code < 600
        code = "upstream_rate_limited" if status_code == 429 else "upstream_error"
        return ProviderCallError(
            f"upstream returned HTTP {status_code}",
            code=code,
            status_code=status_code,
            fallbackable=fallbackable,
        )

    @staticmethod
    def _transport_error(exc: httpx.HTTPError) -> ProviderCallError:
        if isinstance(exc, httpx.TimeoutException):
            return ProviderCallError(
                "upstream request timed out",
                code="upstream_timeout",
                fallbackable=True,
            )
        return ProviderCallError(
            f"upstream transport error: {type(exc).__name__}",
            code="upstream_transport_error",
            fallbackable=True,
        )

    def _parse_completion(
        self,
        data: dict[str, Any],
        request: ChatRequest,
        upstream_model: str,
    ) -> ChatResponse:
        raw_choices = data.get("choices")
        if not isinstance(raw_choices, list) or not raw_choices:
            raise ValueError("upstream response has no choices")

        choices: list[ChatChoice] = []
        for raw_choice in raw_choices:
            message = raw_choice.get("message") or {}
            choices.append(
                ChatChoice(
                    index=int(raw_choice.get("index", 0)),
                    message=ChatMessage(
                        role=str(message.get("role") or "assistant"),
                        content=str(message.get("content") or ""),
                    ),
                    finish_reason=raw_choice.get("finish_reason"),
                )
            )

        prompt_tokens, completion_tokens = _extract_usage(data.get("usage"))
        if prompt_tokens is not None and completion_tokens is not None:
            usage = Usage(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                estimated=False,
            )
        else:
            usage = Usage(
                input_tokens=prompt_tokens
                if prompt_tokens is not None
                else _estimate_text_chars(
                    [message.content for message in request.messages]
                ),
                output_tokens=completion_tokens
                if completion_tokens is not None
                else _estimate_text_chars(
                    [choice.message.content for choice in choices]
                ),
                estimated=True,
            )

        return ChatResponse(
            id=str(data.get("id") or ""),
            model=str(data.get("model") or upstream_model),
            choices=choices,
            usage=usage,
        )

    async def complete(self, request: ChatRequest) -> ChatResponse:
        api_key = self._api_key()
        upstream_model = self._upstream_model(request)
        payload = self._payload(request, upstream_model, stream=False)
        headers = self._headers(api_key, "application/json")

        try:
            async with self._client() as client:
                response = await client.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc

        if response.status_code >= 400:
            raise self._status_error(response)

        try:
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("upstream response is not an object")
            return self._parse_completion(data, request, upstream_model)
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderCallError(
                "upstream returned an invalid completion response",
                code="upstream_invalid_response",
                status_code=502,
                fallbackable=True,
            ) from exc

    async def stream_complete(
        self, request: ChatRequest
    ) -> AsyncIterator[StreamEvent]:
        api_key = self._api_key()
        upstream_model = self._upstream_model(request)
        payload = self._payload(request, upstream_model, stream=True)
        headers = self._headers(api_key, "text/event-stream")

        started_at = time.perf_counter()
        first_token_at: float | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        estimated_output_chars = 0
        buffered_frames: list[str] = []
        stream_started = False
        done_seen = False
        stream_id = ""
        reported_model = upstream_model

        try:
            async with self._client() as client:
                async with client.stream(
                    "POST",
                    self.endpoint,
                    headers=headers,
                    json=payload,
                ) as response:
                    if response.status_code >= 400:
                        raise self._status_error(response)

                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data_text = line[5:].strip()
                        if not data_text:
                            continue
                        if data_text == "[DONE]":
                            done_seen = True
                            if not stream_started:
                                for frame in buffered_frames:
                                    yield StreamEvent(sse_data=frame)
                                buffered_frames.clear()
                                stream_started = True
                            yield StreamEvent(sse_data="data: [DONE]\n\n")
                            break

                        try:
                            chunk = json.loads(data_text)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, dict):
                            continue

                        stream_id = str(chunk.get("id") or stream_id)
                        reported_model = str(chunk.get("model") or reported_model)

                        chunk_prompt, chunk_completion = _extract_usage(
                            chunk.get("usage")
                        )
                        if chunk_prompt is not None:
                            prompt_tokens = chunk_prompt
                        if chunk_completion is not None:
                            completion_tokens = chunk_completion

                        token_text = ""
                        for raw_choice in chunk.get("choices") or []:
                            delta = raw_choice.get("delta") or {}
                            for field in ("content", "reasoning_content"):
                                value = delta.get(field)
                                if isinstance(value, str):
                                    token_text += value

                        if token_text:
                            estimated_output_chars += len(token_text)
                            if first_token_at is None:
                                first_token_at = time.perf_counter()

                        frame = f"data: {data_text}\n\n"
                        if token_text or stream_started or done_seen:
                            if not stream_started:
                                for buffered_frame in buffered_frames:
                                    yield StreamEvent(sse_data=buffered_frame)
                                buffered_frames.clear()
                                stream_started = True
                            yield StreamEvent(sse_data=frame)
                        else:
                            buffered_frames.append(frame)
        except ProviderCallError:
            raise
        except httpx.HTTPError as exc:
            raise self._transport_error(exc) from exc

        if not done_seen:
            raise ProviderCallError(
                "upstream stream ended before [DONE]",
                code="upstream_incomplete_stream",
                status_code=502,
                fallbackable=True,
            )

        usage_estimated = prompt_tokens is None or completion_tokens is None
        input_tokens = (
            prompt_tokens
            if prompt_tokens is not None
            else _estimate_text_chars(
                [message.content for message in request.messages]
            )
        )
        output_tokens = (
            completion_tokens
            if completion_tokens is not None
            else estimated_output_chars
        )
        first_token_at = first_token_at or None
        ttft_ms = (
            (first_token_at - started_at) * 1000
            if first_token_at is not None
            else None
        )
        latency_ms = (time.perf_counter() - started_at) * 1000
        yield StreamEvent(
            usage_record=UsageRecord(
                request_id=stream_id or "stream",
                tenant_id=str(request.metadata.get("tenant_id", "")),
                logical_model=request.model,
                provider=self.provider_name,
                upstream_model=reported_model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=None,
                latency_ms=latency_ms,
                ttft_ms=ttft_ms,
                cache_hit=False,
                estimated=usage_estimated,
            )
        )


def _health_failure_reason(error: ProviderCallError) -> str | None:
    """Only upstream-health failures feed the circuit breaker."""
    if error.code in {"provider_api_key_missing", "model_not_mapped"}:
        return None
    if error.status_code == 429 or (
        error.status_code is not None and 500 <= error.status_code < 600
    ):
        return error.code
    if error.status_code is None and error.code in {
        "upstream_timeout",
        "upstream_transport_error",
    }:
        return error.code
    return None


class ProviderChain:
    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        health_registry: ProviderHealthRegistry | None = None,
    ) -> None:
        if len(providers) < 2:
            raise ValueError("ProviderChain requires at least two candidates")
        self._providers = tuple(providers)
        self._health_registry = health_registry or ProviderHealthRegistry()

    @property
    def providers(self) -> tuple[Provider, ...]:
        return self._providers

    @property
    def health_registry(self) -> ProviderHealthRegistry:
        return self._health_registry

    def _ordered_providers(
        self,
        providers: Sequence[Provider] | None,
    ) -> tuple[Provider, ...]:
        if providers is None:
            return self._providers
        return tuple(providers)

    def _record_skipped(
        self,
        provider: Provider,
        skipped_log: list[dict[str, str]] | None,
    ) -> None:
        if skipped_log is None:
            return
        name = getattr(provider, "provider_name", type(provider).__name__)
        reason = (
            "half_open_probe_busy"
            if self._health_registry.get_state(name) is CircuitState.HALF_OPEN
            else "circuit_open"
        )
        skipped_log.append({"provider": name, "reason": reason})

    def _settle_failure(self, permit: CircuitPermit, error: ProviderCallError) -> None:
        reason = _health_failure_reason(error)
        if reason is None:
            self._health_registry.release(permit)
        else:
            self._health_registry.record_failure(permit, reason)

    async def complete_with_provider(
        self,
        request: ChatRequest,
        *,
        providers: Sequence[Provider] | None = None,
        attempt_log: list[str] | None = None,
        skipped_log: list[dict[str, str]] | None = None,
        probe_log: list[str] | None = None,
    ) -> tuple[ChatResponse, Provider]:
        last_error: ProviderCallError | None = None
        skipped_any = False
        for provider in self._ordered_providers(providers):
            name = getattr(provider, "provider_name", type(provider).__name__)
            permit = self._health_registry.try_acquire(name)
            if permit is None:
                skipped_any = True
                self._record_skipped(provider, skipped_log)
                continue
            if permit.probe and probe_log is not None:
                probe_log.append(name)
            if attempt_log is not None:
                attempt_log.append(name)
            try:
                response = await provider.complete(request)
            except ProviderCallError as exc:
                self._settle_failure(permit, exc)
                if not exc.fallbackable:
                    raise
                last_error = exc
                continue
            except BaseException:
                self._health_registry.release(permit)
                raise
            self._health_registry.record_success(permit)
            return response, provider
        if last_error is not None:
            raise last_error
        if skipped_any:
            raise ProviderCallError(
                "all upstream candidates are unavailable due to open circuits",
                code="no_route_available",
                status_code=503,
            )
        raise ProviderCallError(
            "all upstream candidates failed",
            code="all_candidates_failed",
            status_code=502,
        )

    async def complete(self, request: ChatRequest) -> ChatResponse:
        response, _ = await self.complete_with_provider(request)
        return response

    async def stream_complete(
        self,
        request: ChatRequest,
        *,
        providers: Sequence[Provider] | None = None,
        attempt_log: list[str] | None = None,
        skipped_log: list[dict[str, str]] | None = None,
        probe_log: list[str] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        last_error: ProviderCallError | None = None
        skipped_any = False
        for provider in self._ordered_providers(providers):
            name = getattr(provider, "provider_name", type(provider).__name__)
            permit = self._health_registry.try_acquire(name)
            if permit is None:
                skipped_any = True
                self._record_skipped(provider, skipped_log)
                continue
            if permit.probe and probe_log is not None:
                probe_log.append(name)
            if attempt_log is not None:
                attempt_log.append(name)
            committed = False
            try:
                async with aclosing(provider.stream_complete(request)) as stream:
                    async for event in stream:
                        committed = True
                        yield event
            except ProviderCallError as exc:
                if committed:
                    self._health_registry.release(permit)
                    raise
                self._settle_failure(permit, exc)
                if not exc.fallbackable:
                    raise
                last_error = exc
                continue
            except BaseException:
                self._health_registry.release(permit)
                raise
            if committed:
                self._health_registry.record_success(permit)
                return
            empty_error = ProviderCallError(
                "upstream returned an empty stream",
                code="upstream_empty_stream",
                status_code=502,
                fallbackable=True,
            )
            self._settle_failure(permit, empty_error)
            last_error = empty_error
        if last_error is not None:
            raise last_error
        if skipped_any:
            raise ProviderCallError(
                "all upstream candidates are unavailable due to open circuits",
                code="no_route_available",
                status_code=503,
            )
        raise ProviderCallError(
            "all upstream candidates failed",
            code="all_candidates_failed",
            status_code=502,
        )

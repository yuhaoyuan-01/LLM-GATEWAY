from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.metering import router as metering_router
from app.api.traces import router as trace_router
from app.cache import ExactResponseCache
from app.core.config import GatewaySettings, load_gateway_settings
from app.limiting.dependencies import tenant_limit_exceeded_handler
from app.limiting.quota import MonthlyQuotaChecker
from app.limiting.rate_limit import InMemoryTokenBucket
from app.limiting.service import TenantLimitExceeded, TenantRequestLimiter
from app.metering.service import MeteringService
from app.metering.store import MeteringStore
from app.providers.health import ProviderHealthRegistry
from app.providers.openai_compatible import OpenAICompatibleProvider, ProviderChain
from app.routing import RoutingCandidateSpec, RoutingEngine
from app.tracing import TraceStore


def build_provider_chain(settings: GatewaySettings) -> ProviderChain:
    providers = [
        OpenAICompatibleProvider(
            candidate,
            connect_timeout=settings.connect_timeout_seconds,
            read_timeout=settings.read_timeout_seconds,
        )
        for candidate in settings.candidates
    ]
    return ProviderChain(providers)


def create_app(settings: GatewaySettings | None = None) -> FastAPI:
    gateway_settings = settings or load_gateway_settings()
    application = FastAPI(title="LLM Inference Gateway", version="0.7.0")
    provider_chain = build_provider_chain(gateway_settings)
    application.state.provider_chain = provider_chain
    application.state.trace_store = TraceStore(gateway_settings.metering_db_path)
    application.state.cache = ExactResponseCache(
        max_temperature=gateway_settings.cache_max_temperature
    )
    metering = MeteringService(
        store=MeteringStore(gateway_settings.metering_db_path),
        pricing=gateway_settings.model_pricing,
    )
    application.state.metering = metering
    health_registry = ProviderHealthRegistry()
    routing = RoutingEngine(
        [
            RoutingCandidateSpec(
                provider=provider.provider_name,
                provider_index=index,
                upstream_model_map=provider.config.upstream_model_map,
                capabilities=provider.config.capabilities,
            )
            for index, provider in enumerate(provider_chain.providers)
        ],
        pricing=gateway_settings.model_pricing,
        latency_tracker=metering.latency_tracker,
        health_registry=health_registry,
        weights=gateway_settings.routing_weights,
        score_threshold=gateway_settings.routing_score_threshold,
    )
    application.state.provider_health = health_registry
    application.state.routing = routing
    application.state.limiter = TenantRequestLimiter(
        rate_limiter=InMemoryTokenBucket(
            capacity=gateway_settings.rate_limit_capacity,
            refill_rate_per_second=(
                gateway_settings.rate_limit_refill_per_second
            ),
        ),
        quota_checker=MonthlyQuotaChecker(
            metering=metering,
            monthly_token_limit=gateway_settings.monthly_token_quota,
        ),
    )
    application.add_exception_handler(
        TenantLimitExceeded,
        tenant_limit_exceeded_handler,
    )
    application.include_router(chat_router)
    application.include_router(metering_router)
    application.include_router(trace_router)
    return application


app = create_app()

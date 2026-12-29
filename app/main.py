from contextlib import asynccontextmanager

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
from app.storage import MySQLConnectionPool
from app.tracing import TraceStore


def build_provider_chain(
    settings: GatewaySettings,
    *,
    health_registry: ProviderHealthRegistry | None = None,
) -> ProviderChain:
    providers = [
        OpenAICompatibleProvider(
            candidate,
            connect_timeout=settings.connect_timeout_seconds,
            read_timeout=settings.read_timeout_seconds,
        )
        for candidate in settings.candidates
    ]
    return ProviderChain(providers, health_registry=health_registry)


def create_app(settings: GatewaySettings | None = None) -> FastAPI:
    gateway_settings = settings or load_gateway_settings()
    mysql_pool = MySQLConnectionPool(gateway_settings.mysql)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            mysql_pool.close()

    application = FastAPI(
        title="LLM Inference Gateway",
        version="0.9.0",
        lifespan=lifespan,
    )
    application.state.mysql_pool = mysql_pool
    health_registry = ProviderHealthRegistry(
        failure_threshold=gateway_settings.circuit_failure_threshold,
        open_seconds=gateway_settings.circuit_open_seconds,
        half_open_max_probes=gateway_settings.circuit_half_open_max_probes,
    )
    provider_chain = build_provider_chain(
        gateway_settings,
        health_registry=health_registry,
    )
    application.state.provider_chain = provider_chain
    application.state.trace_store = TraceStore(mysql_pool)
    application.state.cache = ExactResponseCache(
        max_temperature=gateway_settings.cache_max_temperature
    )
    metering = MeteringService(
        store=MeteringStore(mysql_pool),
        pricing=gateway_settings.model_pricing,
    )
    application.state.metering = metering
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

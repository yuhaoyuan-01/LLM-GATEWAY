from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.metering import router as metering_router
from app.core.config import GatewaySettings, load_gateway_settings
from app.metering.service import MeteringService
from app.metering.store import MeteringStore
from app.providers.openai_compatible import OpenAICompatibleProvider, ProviderChain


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
    application = FastAPI(title="LLM Inference Gateway", version="0.3.0")
    application.state.provider_chain = build_provider_chain(gateway_settings)
    application.state.metering = MeteringService(
        store=MeteringStore(gateway_settings.metering_db_path),
        pricing=gateway_settings.model_pricing,
    )
    application.include_router(chat_router)
    application.include_router(metering_router)
    return application


app = create_app()

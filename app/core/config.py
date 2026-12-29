from collections.abc import Mapping
import json
import os

from pydantic import BaseModel, Field

from app.metering.pricing import ModelPricing
from app.providers.base import ModelCapabilities, ProviderConfig
from app.routing.models import RoutingWeights
from app.storage.mysql import MySQLSettings

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL_MAP = {
    "deepseek-chat": "deepseek-chat",
    "deepseek-reasoner": "deepseek-reasoner",
}


class GatewaySettings(BaseModel):
    candidates: list[ProviderConfig] = Field(..., min_length=2)
    connect_timeout_seconds: float = Field(default=5.0, gt=0)
    read_timeout_seconds: float = Field(default=60.0, gt=0)
    model_pricing: dict[str, ModelPricing] = Field(default_factory=dict)
    mysql: MySQLSettings
    rate_limit_capacity: int = Field(default=60, ge=1)
    rate_limit_refill_per_second: float = Field(default=1.0, gt=0)
    monthly_token_quota: int = Field(default=1_000_000, ge=0)
    cache_max_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    routing_weights: RoutingWeights = Field(default_factory=RoutingWeights)
    routing_score_threshold: float = Field(default=0.0, ge=0.0)
    routing_latency_ewma_alpha: float = Field(default=0.2, gt=0.0, le=1.0)
    circuit_failure_threshold: int = Field(default=5, ge=1)
    circuit_open_seconds: float = Field(default=30.0, gt=0.0)
    circuit_half_open_max_probes: int = Field(default=1, ge=1)


def _parse_model_pricing(raw: str | None) -> dict[str, ModelPricing]:
    if raw is None or not raw.strip():
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(
            "GATEWAY_MODEL_PRICING must be a JSON object keyed by upstream model"
        )
    pricing: dict[str, ModelPricing] = {}
    for model, raw_price in value.items():
        if not isinstance(model, str) or not model:
            raise ValueError("GATEWAY_MODEL_PRICING keys must be non-empty strings")
        pricing[model] = ModelPricing.model_validate(raw_price)
    return pricing


def _parse_model_map(raw: str | None) -> dict[str, str]:
    if raw is None or not raw.strip():
        return dict(DEFAULT_DEEPSEEK_MODEL_MAP)
    value = json.loads(raw)
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    ):
        raise ValueError("DEEPSEEK_UPSTREAM_MODEL_MAP must be a JSON object of strings")
    return value


def load_gateway_settings(
    env: Mapping[str, str] | None = None,
) -> GatewaySettings:
    source = os.environ if env is None else env

    raw_candidates = source.get("GATEWAY_CANDIDATES")
    if raw_candidates:
        candidates = [
            ProviderConfig.model_validate(item)
            for item in json.loads(raw_candidates)
        ]
    else:
        base_url = source.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL)
        fallback_base_url = source.get("DEEPSEEK_FALLBACK_BASE_URL", base_url)
        model_map = _parse_model_map(source.get("DEEPSEEK_UPSTREAM_MODEL_MAP"))
        default_capabilities = ModelCapabilities(
            context_window_tokens=128_000,
            supports_tools=True,
            supports_json=True,
        )
        candidates = [
            ProviderConfig(
                name="deepseek-primary",
                base_url=base_url,
                api_key_env="DEEPSEEK_API_KEY",
                upstream_model_map=model_map,
                capabilities=default_capabilities,
            ),
            ProviderConfig(
                name="deepseek-fallback",
                base_url=fallback_base_url,
                api_key_env="DEEPSEEK_API_KEY",
                upstream_model_map=model_map,
                capabilities=default_capabilities,
            ),
        ]

    mysql_password = source.get("GATEWAY_MYSQL_PASSWORD")
    if not mysql_password:
        raise ValueError("GATEWAY_MYSQL_PASSWORD must be set to a non-empty value")
    mysql_settings = MySQLSettings(
        host=source.get("GATEWAY_MYSQL_HOST", "127.0.0.1"),
        port=int(source.get("GATEWAY_MYSQL_PORT", "3306")),
        user=source.get("GATEWAY_MYSQL_USER", "gateway"),
        password=mysql_password,
        database=source.get("GATEWAY_MYSQL_DATABASE", "llm_gateway"),
        pool_size=int(source.get("GATEWAY_MYSQL_POOL_SIZE", "10")),
        pool_timeout_seconds=float(
            source.get("GATEWAY_MYSQL_POOL_TIMEOUT_SECONDS", "5")
        ),
        pool_recycle_seconds=float(
            source.get("GATEWAY_MYSQL_POOL_RECYCLE_SECONDS", "1800")
        ),
        connect_timeout_seconds=float(
            source.get("GATEWAY_MYSQL_CONNECT_TIMEOUT_SECONDS", "5")
        ),
    )

    return GatewaySettings(
        candidates=candidates,
        connect_timeout_seconds=float(
            source.get("GATEWAY_CONNECT_TIMEOUT_SECONDS", "5")
        ),
        read_timeout_seconds=float(source.get("GATEWAY_READ_TIMEOUT_SECONDS", "60")),
        model_pricing=_parse_model_pricing(source.get("GATEWAY_MODEL_PRICING")),
        mysql=mysql_settings,
        rate_limit_capacity=int(
            source.get("GATEWAY_RATE_LIMIT_CAPACITY", "60")
        ),
        rate_limit_refill_per_second=float(
            source.get("GATEWAY_RATE_LIMIT_REFILL_PER_SECOND", "1")
        ),
        monthly_token_quota=int(
            source.get("GATEWAY_MONTHLY_TOKEN_QUOTA", "1000000")
        ),
        cache_max_temperature=float(
            source.get("GATEWAY_CACHE_MAX_TEMPERATURE", "0.2")
        ),
        routing_weights=RoutingWeights(
            cost=float(source.get("GATEWAY_ROUTING_COST_WEIGHT", "0.4")),
            latency=float(
                source.get("GATEWAY_ROUTING_LATENCY_WEIGHT", "0.3")
            ),
            health=float(
                source.get("GATEWAY_ROUTING_HEALTH_WEIGHT", "0.3")
            ),
        ),
        routing_score_threshold=float(
            source.get("GATEWAY_ROUTING_SCORE_THRESHOLD", "0")
        ),
        routing_latency_ewma_alpha=float(
            source.get("GATEWAY_ROUTING_LATENCY_EWMA_ALPHA", "0.2")
        ),
        circuit_failure_threshold=int(
            source.get("GATEWAY_CIRCUIT_FAILURE_THRESHOLD", "5")
        ),
        circuit_open_seconds=float(
            source.get("GATEWAY_CIRCUIT_OPEN_SECONDS", "30")
        ),
        circuit_half_open_max_probes=int(
            source.get("GATEWAY_CIRCUIT_HALF_OPEN_MAX_PROBES", "1")
        ),
    )

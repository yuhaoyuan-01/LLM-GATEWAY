from collections.abc import Mapping
import json
import os

from pydantic import BaseModel, Field

from app.metering.pricing import ModelPricing
from app.providers.base import ProviderConfig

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
    metering_db_path: str = Field(
        default_factory=lambda: os.environ.get(
            "GATEWAY_METERING_DB_PATH", "data/metering.db"
        ),
        min_length=1,
    )
    rate_limit_capacity: int = Field(default=60, ge=1)
    rate_limit_refill_per_second: float = Field(default=1.0, gt=0)
    monthly_token_quota: int = Field(default=1_000_000, ge=0)
    cache_max_temperature: float = Field(default=0.2, ge=0.0, le=2.0)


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
        candidates = [
            ProviderConfig(
                base_url=base_url,
                api_key_env="DEEPSEEK_API_KEY",
                upstream_model_map=model_map,
            ),
            ProviderConfig(
                base_url=fallback_base_url,
                api_key_env="DEEPSEEK_API_KEY",
                upstream_model_map=model_map,
            ),
        ]

    return GatewaySettings(
        candidates=candidates,
        connect_timeout_seconds=float(
            source.get("GATEWAY_CONNECT_TIMEOUT_SECONDS", "5")
        ),
        read_timeout_seconds=float(source.get("GATEWAY_READ_TIMEOUT_SECONDS", "60")),
        model_pricing=_parse_model_pricing(source.get("GATEWAY_MODEL_PRICING")),
        metering_db_path=source.get("GATEWAY_METERING_DB_PATH", "data/metering.db"),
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
    )

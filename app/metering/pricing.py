from pydantic import BaseModel, Field


class ModelPricing(BaseModel):
    """Upstream model prices in USD per one million tokens."""

    input_usd_per_million_tokens: float = Field(..., ge=0.0)
    output_usd_per_million_tokens: float = Field(..., ge=0.0)


def calculate_cost_usd(
    pricing: ModelPricing,
    *,
    input_tokens: int,
    output_tokens: int,
) -> float:
    return (
        input_tokens * pricing.input_usd_per_million_tokens
        + output_tokens * pricing.output_usd_per_million_tokens
    ) / 1_000_000

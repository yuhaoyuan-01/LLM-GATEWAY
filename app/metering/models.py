from pydantic import BaseModel, Field


class MeteringSummary(BaseModel):
    total_requests: int = Field(..., ge=0)
    total_input_tokens: int = Field(..., ge=0)
    total_output_tokens: int = Field(..., ge=0)
    total_cost_usd: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Sum of priced records. Null when any matching record has no pricing "
            "configured; 0.0 when no records match."
        ),
    )
    cache_hit_count: int = Field(..., ge=0)

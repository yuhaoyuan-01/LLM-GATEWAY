from pydantic import BaseModel, Field, model_validator

from app.providers.base import ModelCapabilities
from app.providers.health import CircuitState


class RoutingWeights(BaseModel):
    cost: float = Field(default=0.4, ge=0.0)
    latency: float = Field(default=0.3, ge=0.0)
    health: float = Field(default=0.3, ge=0.0)

    @model_validator(mode="after")
    def validate_positive_total(self) -> "RoutingWeights":
        if self.cost + self.latency + self.health <= 0.0:
            raise ValueError("at least one routing weight must be positive")
        return self


class RoutingCandidateSpec(BaseModel):
    provider: str = Field(..., min_length=1)
    provider_index: int = Field(..., ge=0)
    upstream_model_map: dict[str, str] = Field(default_factory=dict)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)


class RouteCandidate(BaseModel):
    provider: str
    upstream_model: str
    score: float
    provider_index: int
    cost_score: float
    latency_score: float
    health_score: float
    circuit_state: CircuitState = CircuitState.CLOSED
    probe_required: bool = False


class ExcludedCandidate(BaseModel):
    provider: str
    upstream_model: str | None = None
    provider_index: int
    reason: str


class RouteDecision(BaseModel):
    candidates: list[RouteCandidate]
    excluded: list[ExcludedCandidate] = Field(default_factory=list)
    routing_latency_ms: float = Field(..., ge=0.0)

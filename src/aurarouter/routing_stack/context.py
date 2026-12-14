"""Data structures and trace models for the Two-Stage RoutingPolicyStack.

AuraRouter v0.6.0 (§4)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

_INTENT_OUTPUT_TOKEN_ESTIMATES: dict[str, int] = {
    "DIRECT": 192,
    "SIMPLE_CODE": 384,
    "REVIEW": 512,
    "COMPLEX_REASONING": 1024,
    "VISION_OCR": 256,
    "VISION_EXTRACTION": 256,
}


def complexity_to_band(complexity: float | int) -> int:
    """Discretize complexity score [1..10] into 3 bandit bands: 0 (<=3), 1 (4..7), 2 (>=8)."""
    if complexity <= 3:
        return 0
    if complexity <= 7:
        return 1
    return 2


def estimate_output_tokens_for_intent(intent: str = "DIRECT", complexity_score: int = 5) -> int:
    """Estimate expected output tokens deterministically from intent and complexity."""
    key = (intent or "").strip().upper()
    if key in _INTENT_OUTPUT_TOKEN_ESTIMATES:
        return _INTENT_OUTPUT_TOKEN_ESTIMATES[key]
    c = max(1, min(10, int(complexity_score)))
    if c <= 3:
        return 192
    if c <= 7:
        return 512
    return 1024


@dataclass(frozen=True, slots=True)
class CandidateEvalContext:
    """Immutable per-request evaluation context passed through Stage 1 & Stage 2."""

    role: str
    intent: str = "DIRECT"
    complexity_score: int = 5
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    cacheable_prefix_ratio: float = 0.0
    required_capabilities: frozenset[str] = frozenset()
    effective_data_categories: frozenset[str] = frozenset()
    sovereignty_verdict_open: bool = True
    session_id: str | None = None
    last_model_id: str | None = None
    last_routed_at: float | None = None  # Unix epoch seconds (time.time())
    bypass_sovereignty: bool = False
    failover_projection_enabled: bool = True
    deterministic: bool = False
    deterministic_seed: int | None = None
    max_vram_gb: float | None = None
    quant: str = "q4_k_m"

    def effective_output_tokens(self) -> int:
        """Return explicit output token estimate or intent/complexity-derived estimate."""
        if self.estimated_output_tokens > 0:
            return self.estimated_output_tokens
        return estimate_output_tokens_for_intent(self.intent, self.complexity_score)

    def clamped_cacheable_prefix_ratio(self) -> float:
        """Return cacheable_prefix_ratio safely clamped to [0.0, 1.0]."""
        val = self.cacheable_prefix_ratio
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            return 0.0
        return min(1.0, max(0.0, float(val)))


@dataclass(frozen=True, slots=True)
class FilterVerdict:
    """Verdict emitted by a Stage 1 non-compensatory EligibilityFilter."""

    filter_name: str
    model_id: str
    passed: bool
    reason: str = ""
    is_availability_gate: bool = False
    recovery_seconds: float = 0.0
    is_daily_exhausted: bool = False


@dataclass(frozen=True, slots=True)
class FactorScore:
    """Individual factor breakdown for a candidate model in Stage 2."""

    factor_name: str
    value: float
    detail: str = ""


@dataclass(frozen=True, slots=True)
class CandidateScore:
    """Composite Stage 2 utility score for an eligible candidate model."""

    model_id: str
    utility: float
    quality_sample: float
    headroom_mult: float
    health_mult: float
    cache_mult: float
    cost_penalty: float
    raw_cost_usd: float
    original_index: int
    audit_mult: float = 1.0
    factors: tuple[FactorScore, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "utility": round(self.utility, 5),
            "quality_sample": round(self.quality_sample, 5),
            "headroom_mult": round(self.headroom_mult, 5),
            "health_mult": round(self.health_mult, 5),
            "cache_mult": round(self.cache_mult, 5),
            "audit_mult": round(self.audit_mult, 5),
            "cost_penalty": round(self.cost_penalty, 5),
            "raw_cost_usd": round(self.raw_cost_usd, 6),
            "original_index": self.original_index,
            "factors": [
                {"name": f.factor_name, "value": round(f.value, 5), "detail": f.detail}
                for f in self.factors
            ],
        }


@dataclass
class RoutingDecisionTrace:
    """Structured explanation of a Two-Stage RoutingPolicyStack decision."""

    role: str
    mode: str
    input_chain: list[str]
    ranked_chain: list[str]
    pruned: dict[str, str] = field(default_factory=dict)
    scores: list[CandidateScore] = field(default_factory=list)
    last_resort_probe: str | None = None
    elapsed_us: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "mode": self.mode,
            "input_chain": list(self.input_chain),
            "ranked_chain": list(self.ranked_chain),
            "pruned": dict(self.pruned),
            "scores": [s.to_dict() for s in self.scores],
            "last_resort_probe": self.last_resort_probe,
            "elapsed_us": round(self.elapsed_us, 2),
        }


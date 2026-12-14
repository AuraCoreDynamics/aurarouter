"""P4 regression tests for RoutingPolicyStack factor weights, cache cost, and schema guards."""

from __future__ import annotations

import math
import time

from aurarouter.config import ConfigLoader
from aurarouter.ratelimit.tracker import RateLimitTracker
from aurarouter.routing_schema import normalize_routing_stack_config, validate_v2_routing_config
from aurarouter.routing_stack.cache import PosteriorSnapshotCache
from aurarouter.routing_stack.context import CandidateEvalContext
from aurarouter.routing_stack.factors import ElasticCostPenalty
from aurarouter.routing_stack.stack import RoutingPolicyStack


def test_normalize_routing_stack_factor_weights_and_edge_clamping() -> None:
    warnings: list[str] = []
    norm = normalize_routing_stack_config(
        {
            "routing_stack": {
                "mode": "active",
                "factors": [
                    {"name": "capability", "weight": 0.50},
                    {"name": "health", "weight": 0.30},
                    {"name": "latency", "weight": 0.20},
                    {"name": "cost", "weight": 0.40},
                ],
            }
        },
        warnings=warnings,
    )
    assert warnings == []
    exponents = norm["factor_exponents"]
    for key in ("capability", "headroom", "health", "cache"):
        assert math.isfinite(exponents[key])
        assert 0.0 <= exponents[key] <= 2.0
    assert math.isfinite(norm["cost_lambda_max"])
    assert 0.0 <= norm["cost_lambda_max"] <= 10.0

    # Zero / non-finite weights degrade safely without ZeroDivisionError or NaN
    zero_warnings: list[str] = []
    zero_norm = normalize_routing_stack_config(
        {
            "routing_stack": {
                "mode": "active",
                "factors": [
                    {"name": "capability", "weight": 0.0},
                    {"name": "cost", "weight": 0.0},
                    {"name": "health", "weight": float("nan")},
                ],
            }
        },
        warnings=zero_warnings,
    )
    assert math.isfinite(zero_norm["cost_lambda_max"])
    assert zero_norm["cost_lambda_max"] == 0.0


def test_validate_v2_routing_config_accepts_full_edge_and_zero_max_cost() -> None:
    res = validate_v2_routing_config(
        {
            "routing_stack": {"mode": "active", "cost_lambda_max": 0.0, "cost_elasticity_kappa": 0.32},
            "rate_limits": {"enabled": True, "default_warning_threshold": 0.8},
            "execution": {
                "context_budget": {"enabled": True, "safety_margin_ratio": 0.15},
                "scorer": {"enabled": True, "min_accept_score": 0.7},
            },
        }
    )
    assert res.valid is True
    assert res.errors == []
    assert res.warnings == []


def test_routing_stack_cache_cost_and_empty_or_zero_token_boundaries() -> None:
    cfg = ConfigLoader(allow_missing=True)
    cfg.config = {
        "models": {
            "warm-claude": {
                "provider": "anthropic",
                "model_name": "claude-sonnet-4-20250514",
                "hosting_tier": "cloud",
                "cost_per_1m_input": 3.0,
                "cost_per_1m_output": 15.0,
                "cost_per_1m_cache_read": 0.30,
                "parameters": {"num_ctx": 32768},
            },
            "local-small": {
                "provider": "ollama",
                "model_name": "qwen2.5-coder:7b",
                "hosting_tier": "on-prem",
                "parameters": {"num_ctx": 4096},
            },
        },
        "roles": {"coding": ["warm-claude", "local-small"]},
        "routing_stack": {"mode": "active"},
    }

    stack = RoutingPolicyStack(
        config=cfg,
        posterior_cache=PosteriorSnapshotCache(),
        rate_tracker=RateLimitTracker(),
        stack_config={"mode": "active"},
    )

    # Zero-token prompt + warm cache metadata yields finite scores and ranks cleanly
    ctx = CandidateEvalContext(
        role="coding",
        intent="SIMPLE_CODE",
        complexity_score=2,
        session_id="s1",
        last_model_id="warm-claude",
        last_routed_at=time.time(),
        estimated_input_tokens=0,
        cacheable_prefix_ratio=0.8,
        deterministic=True,
        deterministic_seed=42,
    )
    trace = stack.evaluate_and_rank(["warm-claude", "local-small"], ctx)
    assert "local-small" in trace.ranked_chain
    assert all(math.isfinite(s.utility) for s in trace.scores)

    # Empty candidate chain returns cleanly with empty ranking
    empty_trace = stack.evaluate_and_rank([], ctx)
    assert empty_trace.ranked_chain == []
    assert empty_trace.scores == []

    # ElasticCostPenalty uses cache_read_per_million when warm_cache=True and guards max_chain_cost=0.0
    mcfg = cfg.config["models"]["warm-claude"]
    cold_cost = ElasticCostPenalty.estimate_raw_cost_usd(
        "warm-claude", mcfg, 10000, 256, cache_warm=False, cacheable_prefix_ratio=0.8
    )
    warm_cost = ElasticCostPenalty.estimate_raw_cost_usd(
        "warm-claude", mcfg, 10000, 256, cache_warm=True, cacheable_prefix_ratio=0.8
    )
    assert math.isfinite(cold_cost) and math.isfinite(warm_cost)
    assert warm_cost < cold_cost

    penalty_zero = ElasticCostPenalty().compute_penalty(warm_cost, max_chain_cost=0.0, complexity_score=5)
    assert math.isfinite(penalty_zero.value) and penalty_zero.value == 0.0

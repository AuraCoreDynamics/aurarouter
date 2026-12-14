"""Schema validation and normalization for AuraRouter v0.6.0 routing config sections.

Mirrors ``analyzer_schema.py``: validation is warn-only and coerces/clamps
malformed values to safe defaults so invalid YAML inputs never crash hot-path
casts inside ``ComputeFabric``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from aurarouter._logging import get_logger

logger = get_logger("AuraRouter.RoutingSchema")

VALID_ROUTING_STACK_MODES = {"off", "shadow", "active"}
VALID_ROUTE_PROFILES = {"standard", "monolithic"}
_FACTOR_NAME_ALIASES: dict[str, str] = {
    "capability": "capability",
    "headroom": "headroom",
    "latency": "headroom",
    "health": "health",
    "cache": "cache",
    "cost": "cost",
}
_NEUTRAL_FACTOR_EXPONENTS: dict[str, float] = {
    "capability": 1.0,
    "headroom": 1.0,
    "health": 1.0,
    "cache": 1.0,
}


@dataclass
class RoutingConfigValidation:
    """Aggregated validation result for v2 routing config sections."""

    valid: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _coerce_bool(val: Any, default: bool, field_path: str, warnings: list[str]) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    warnings.append(f"{field_path}={val!r} is not a bool; using default {default}")
    return default


def _coerce_float(
    val: Any,
    default: float,
    field_path: str,
    warnings: list[str],
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_positive: bool = False,
) -> float:
    if isinstance(val, bool) or val is None:
        if isinstance(val, bool):
            warnings.append(f"{field_path}={val!r} is bool, expected float; using default {default}")
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        warnings.append(f"{field_path}={val!r} is not numeric; using default {default}")
        return default

    if not math.isfinite(num):
        warnings.append(f"{field_path}={val!r} is not finite; using default {default}")
        return default

    if strict_positive and num <= 0.0:
        warnings.append(f"{field_path}={num} must be > 0; using default {default}")
        return default
    if min_val is not None and num < min_val:
        warnings.append(f"{field_path}={num} < {min_val}; clamping to {min_val}")
        num = min_val
    if max_val is not None and num > max_val:
        warnings.append(f"{field_path}={num} > {max_val}; clamping to {max_val}")
        num = max_val
    return num


def _coerce_int(
    val: Any,
    default: int | None,
    field_path: str,
    warnings: list[str],
    *,
    min_val: int = 0,
    max_val: int | None = None,
    strict_positive: bool = False,
) -> int | None:
    if val is None:
        return default
    if isinstance(val, bool):
        warnings.append(f"{field_path}={val!r} is bool, expected int; using default {default}")
        return default
    if isinstance(val, float) and not math.isfinite(val):
        warnings.append(f"{field_path}={val!r} is not finite; using default {default}")
        return default
    try:
        num = int(val)
    except (TypeError, ValueError, OverflowError):
        warnings.append(f"{field_path}={val!r} is not an integer; using default {default}")
        return default

    if strict_positive and num <= 0:
        warnings.append(f"{field_path}={num} must be > 0; ignoring invalid quota")
        return default
    if num < min_val:
        warnings.append(f"{field_path}={num} < {min_val}; clamping to {min_val}")
        return min_val
    if max_val is not None and num > max_val:
        warnings.append(f"{field_path}={num} > {max_val}; clamping to {max_val}")
        return max_val
    return num


def _normalize_quota_map(
    raw_map: Any,
    default_warn: float,
    section_path: str,
    warnings: list[str],
) -> dict[str, dict[str, Any]]:
    if raw_map is None:
        return {}
    if not isinstance(raw_map, dict):
        warnings.append(f"{section_path} must be a mapping; ignoring {type(raw_map).__name__}")
        return {}

    cleaned: dict[str, dict[str, Any]] = {}
    for name, q_raw in raw_map.items():
        if not isinstance(q_raw, dict):
            warnings.append(f"{section_path}.{name} must be a dict; ignoring")
            continue
        entry: dict[str, Any] = {}
        for q_key in ("rpm", "itpm", "otpm"):
            if q_key in q_raw and q_raw[q_key] is not None:
                val = _coerce_int(
                    q_raw[q_key],
                    None,
                    f"{section_path}.{name}.{q_key}",
                    warnings,
                    strict_positive=True,
                )
                if val is not None:
                    entry[q_key] = val
        if "tpm" in q_raw and q_raw["tpm"] is not None:
            tpm_val = _coerce_int(
                q_raw["tpm"],
                None,
                f"{section_path}.{name}.tpm",
                warnings,
                strict_positive=True,
            )
            if tpm_val is not None and "itpm" not in entry:
                entry["itpm"] = tpm_val
        if "warning_threshold" in q_raw and q_raw["warning_threshold"] is not None:
            entry["warning_threshold"] = _coerce_float(
                q_raw["warning_threshold"],
                default_warn,
                f"{section_path}.{name}.warning_threshold",
                warnings,
                min_val=0.0,
                max_val=1.0,
            )
        cleaned[str(name)] = entry
    return cleaned


def normalize_rate_limits_config(
    config_dict: dict[str, Any] | None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize ``rate_limits`` config section."""
    local_warnings: list[str] = [] if warnings is None else warnings
    raw = config_dict.get("rate_limits") if isinstance(config_dict, dict) else None
    if raw is not None and not isinstance(raw, dict):
        local_warnings.append("rate_limits must be a dict; falling back to defaults")
        raw = {}
    cfg = raw or {}

    default_warn = _coerce_float(
        cfg.get("default_warning_threshold"),
        0.80,
        "rate_limits.default_warning_threshold",
        local_warnings,
        min_val=0.0,
        max_val=1.0,
    )
    replica_count = _coerce_int(
        cfg.get("replica_count"),
        1,
        "rate_limits.replica_count",
        local_warnings,
        min_val=1,
        strict_positive=True,
    )
    per_model_quotas = _normalize_quota_map(
        cfg.get("per_model"), default_warn, "rate_limits.per_model", local_warnings
    )
    model_quotas = _normalize_quota_map(
        cfg.get("models"), default_warn, "rate_limits.models", local_warnings
    )
    merged_models: dict[str, dict[str, Any]] = dict(per_model_quotas)
    for model_id, quota_cfg in model_quotas.items():
        if model_id in merged_models:
            merged_models[model_id] = {**merged_models[model_id], **quota_cfg}
        else:
            merged_models[model_id] = quota_cfg

    raw_state_path = cfg.get("state_path")
    if raw_state_path is None:
        state_path = ""
    elif isinstance(raw_state_path, str):
        state_path = raw_state_path.strip()
    else:
        local_warnings.append(
            f"rate_limits.state_path={raw_state_path!r} is not a string; using default ''"
        )
        state_path = ""

    result = {
        "enabled": _coerce_bool(cfg.get("enabled"), True, "rate_limits.enabled", local_warnings),
        "default_warning_threshold": default_warn,
        "replica_count": replica_count or 1,
        "emit_ietf_headers": _coerce_bool(
            cfg.get("emit_ietf_headers"), False, "rate_limits.emit_ietf_headers", local_warnings
        ),
        "persist_cooldowns": _coerce_bool(
            cfg.get("persist_cooldowns"), True, "rate_limits.persist_cooldowns", local_warnings
        ),
        "state_path": state_path,
        "providers": _normalize_quota_map(
            cfg.get("providers"), default_warn, "rate_limits.providers", local_warnings
        ),
        "models": merged_models,
    }
    if warnings is None:
        for w in local_warnings:
            logger.warning("config schema warning: %s", w)
    return result


def _normalize_routing_factor_exponents(
    raw_factors: Any,
    warnings: list[str],
) -> tuple[dict[str, float], float | None]:
    """Normalize ``routing_stack.factors`` list into clamped multiplicative exponents."""
    if raw_factors is None:
        return dict(_NEUTRAL_FACTOR_EXPONENTS), None
    if not isinstance(raw_factors, list):
        warnings.append(
            f"routing_stack.factors must be a list; ignoring {type(raw_factors).__name__}"
        )
        return dict(_NEUTRAL_FACTOR_EXPONENTS), None

    weights: dict[str, float] = {}
    for idx, item in enumerate(raw_factors):
        if not isinstance(item, dict):
            warnings.append(f"routing_stack.factors[{idx}] must be a dict; ignoring")
            continue
        raw_name = item.get("name")
        canonical = _FACTOR_NAME_ALIASES.get(str(raw_name).strip().lower()) if isinstance(raw_name, str) else None
        if canonical is None:
            warnings.append(f"routing_stack.factors[{idx}].name={raw_name!r} is unrecognized; ignoring")
            continue
        raw_weight = item.get("weight")
        if isinstance(raw_weight, bool) or raw_weight is None:
            warnings.append(
                f"routing_stack.factors[{idx}].weight={raw_weight!r} is invalid; ignoring"
            )
            continue
        try:
            w = float(raw_weight)
        except (TypeError, ValueError):
            warnings.append(
                f"routing_stack.factors[{idx}].weight={raw_weight!r} is not numeric; ignoring"
            )
            continue
        if not math.isfinite(w) or w < 0.0:
            warnings.append(
                f"routing_stack.factors[{idx}].weight={raw_weight!r} must be finite and >= 0; ignoring"
            )
            continue
        weights[canonical] = weights.get(canonical, 0.0) + w

    present_non_cost = [k for k in ("capability", "headroom", "health", "cache") if k in weights]
    non_cost_sum = sum(weights[k] for k in present_non_cost)

    exponents = dict(_NEUTRAL_FACTOR_EXPONENTS)
    if not present_non_cost or non_cost_sum <= 1e-9:
        if present_non_cost:
            warnings.append(
                "routing_stack.factors non-cost weight sum <= 1e-9; falling back to neutral exponents"
            )
    else:
        scale = float(len(present_non_cost)) / max(non_cost_sum, 1e-9)
        for key in present_non_cost:
            exponents[key] = min(2.0, max(0.0, weights[key] * scale))

    derived_lambda: float | None = None
    if "cost" in weights:
        cost_w = weights["cost"]
        total_sum = non_cost_sum + cost_w
        if total_sum <= 1e-9 or cost_w <= 1e-12:
            derived_lambda = 0.0
        else:
            derived_lambda = min(10.0, max(0.0, 1.75 * (cost_w / max(total_sum, 1e-9))))

    return exponents, derived_lambda


def normalize_routing_stack_config(
    config_dict: dict[str, Any] | None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize ``routing_stack`` config section."""
    local_warnings: list[str] = [] if warnings is None else warnings
    raw = config_dict.get("routing_stack") if isinstance(config_dict, dict) else None
    has_section = isinstance(raw, dict)
    if raw is not None and not has_section:
        local_warnings.append("routing_stack must be a dict; falling back to defaults")
        raw = {}
    cfg = raw or {}

    default_mode = "active" if has_section else "off"
    raw_mode = cfg.get("mode", default_mode)
    mode = str(raw_mode).lower() if isinstance(raw_mode, str) else ""
    if mode not in VALID_ROUTING_STACK_MODES:
        local_warnings.append(
            f"routing_stack.mode={raw_mode!r} is invalid (expected one of {sorted(VALID_ROUTING_STACK_MODES)}); "
            f"using {default_mode!r}"
        )
        mode = default_mode

    factor_exponents, derived_lambda = _normalize_routing_factor_exponents(
        cfg.get("factors"), local_warnings
    )
    default_lambda = derived_lambda if derived_lambda is not None else 0.35

    result = {
        "mode": mode,
        "audit_enabled": _coerce_bool(
            cfg.get("audit_enabled"), True, "routing_stack.audit_enabled", local_warnings
        ),
        "bandit_enabled": _coerce_bool(
            cfg.get("bandit_enabled"), True, "routing_stack.bandit_enabled", local_warnings
        ),
        "cache_affinity_enabled": _coerce_bool(
            cfg.get("cache_affinity_enabled"),
            True,
            "routing_stack.cache_affinity_enabled",
            local_warnings,
        ),
        "cost_lambda_max": _coerce_float(
            cfg.get("cost_lambda_max"),
            default_lambda,
            "routing_stack.cost_lambda_max",
            local_warnings,
            min_val=0.0,
            max_val=10.0,
        ),
        "cost_elasticity_kappa": _coerce_float(
            cfg.get("cost_elasticity_kappa"),
            0.32,
            "routing_stack.cost_elasticity_kappa",
            local_warnings,
            min_val=0.0,
            max_val=5.0,
        ),
        "factor_exponents": factor_exponents,
    }
    if warnings is None:
        for w in local_warnings:
            logger.warning("config schema warning: %s", w)
    return result


def normalize_failover_projection_config(
    config_dict: dict[str, Any] | None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize ``sessions.failover_projection`` config section."""
    local_warnings: list[str] = [] if warnings is None else warnings
    sessions_cfg = config_dict.get("sessions") if isinstance(config_dict, dict) else None
    raw = sessions_cfg.get("failover_projection") if isinstance(sessions_cfg, dict) else None
    if raw is not None and not isinstance(raw, dict):
        local_warnings.append("sessions.failover_projection must be a dict; falling back to defaults")
        raw = {}
    cfg = raw or {}

    default_head = 0.35
    default_tail = 0.45
    reduction_factor: float | None = None
    if cfg.get("context_reduction_factor") is not None:
        reduction_factor = _coerce_float(
            cfg.get("context_reduction_factor"),
            0.80,
            "sessions.failover_projection.context_reduction_factor",
            local_warnings,
            min_val=0.05,
            max_val=1.0,
        )
        scale = reduction_factor / 0.80
        default_head = min(0.95, max(0.01, round(0.35 * scale, 4)))
        default_tail = min(0.95, max(0.01, round(0.45 * scale, 4)))

    head_ratio = _coerce_float(
        cfg.get("active_turn_head_keep_ratio"),
        default_head,
        "sessions.failover_projection.active_turn_head_keep_ratio",
        local_warnings,
        min_val=0.01,
        max_val=0.95,
    )
    tail_ratio = _coerce_float(
        cfg.get("active_turn_tail_keep_ratio"),
        default_tail,
        "sessions.failover_projection.active_turn_tail_keep_ratio",
        local_warnings,
        min_val=0.01,
        max_val=0.95,
    )
    reserved_out = _coerce_int(
        cfg.get("reserved_output_tokens"),
        2048,
        "sessions.failover_projection.reserved_output_tokens",
        local_warnings,
        min_val=0,
    )
    projection_depth = _coerce_int(
        cfg.get("projection_depth"),
        None,
        "sessions.failover_projection.projection_depth",
        local_warnings,
        min_val=1,
        strict_positive=True,
    )

    result = {
        "enabled": _coerce_bool(
            cfg.get("enabled"), True, "sessions.failover_projection.enabled", local_warnings
        ),
        "safety_margin_ratio": _coerce_float(
            cfg.get("safety_margin_ratio"),
            0.08,
            "sessions.failover_projection.safety_margin_ratio",
            local_warnings,
            min_val=0.0,
            max_val=0.85,
        ),
        "reserved_output_tokens": 2048 if reserved_out is None else reserved_out,
        "active_turn_head_keep_ratio": head_ratio,
        "active_turn_tail_keep_ratio": tail_ratio,
        "projection_depth": projection_depth,
        "inject_failover_header": _coerce_bool(
            cfg.get("inject_failover_header"),
            True,
            "sessions.failover_projection.inject_failover_header",
            local_warnings,
        ),
    }
    if warnings is None:
        for w in local_warnings:
            logger.warning("config schema warning: %s", w)
    return result


def normalize_streaming_config(
    config_dict: dict[str, Any] | None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize ``streaming`` config section."""
    local_warnings: list[str] = [] if warnings is None else warnings
    raw = config_dict.get("streaming") if isinstance(config_dict, dict) else None
    if raw is not None and not isinstance(raw, dict):
        local_warnings.append("streaming must be a dict; falling back to defaults")
        raw = {}
    cfg = raw or {}

    has_ttft_seconds = "ttft_timeout_seconds" in cfg and cfg["ttft_timeout_seconds"] is not None
    raw_ttft = cfg.get("ttft_timeout_seconds") if has_ttft_seconds else cfg.get("ttft_timeout_s")
    ttft_field = (
        "streaming.ttft_timeout_seconds"
        if has_ttft_seconds or "ttft_timeout_s" not in cfg
        else "streaming.ttft_timeout_s"
    )

    has_sat_seconds = (
        "saturated_ttft_timeout_seconds" in cfg
        and cfg["saturated_ttft_timeout_seconds"] is not None
    )
    raw_sat_ttft = (
        cfg.get("saturated_ttft_timeout_seconds")
        if has_sat_seconds
        else cfg.get("saturated_ttft_timeout_s")
    )
    sat_ttft_field = (
        "streaming.saturated_ttft_timeout_seconds"
        if has_sat_seconds or "saturated_ttft_timeout_s" not in cfg
        else "streaming.saturated_ttft_timeout_s"
    )

    result = {
        "ttft_timeout_seconds": _coerce_float(
            raw_ttft,
            15.0,
            ttft_field,
            local_warnings,
            strict_positive=True,
        ),
        "saturated_ttft_timeout_seconds": _coerce_float(
            raw_sat_ttft,
            5.0,
            sat_ttft_field,
            local_warnings,
            strict_positive=True,
        ),
    }
    if warnings is None:
        for w in local_warnings:
            logger.warning("config schema warning: %s", w)
    return result


def normalize_context_budget_config(
    config_dict: dict[str, Any] | None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize ``execution.context_budget`` config section."""
    local_warnings: list[str] = [] if warnings is None else warnings
    exec_cfg = config_dict.get("execution") if isinstance(config_dict, dict) else None
    raw = exec_cfg.get("context_budget") if isinstance(exec_cfg, dict) else None
    if raw is not None and not isinstance(raw, dict):
        local_warnings.append("execution.context_budget must be a dict; falling back to defaults")
        raw = {}
    cfg = raw or {}

    raw_comp = cfg.get("compression")
    if raw_comp is not None and not isinstance(raw_comp, dict):
        local_warnings.append(
            "execution.context_budget.compression must be a dict; falling back to defaults"
        )
        raw_comp = {}
    comp_cfg = raw_comp or {}

    max_cloud = _coerce_int(
        cfg.get("max_cloud_input_tokens"),
        24000,
        "execution.context_budget.max_cloud_input_tokens",
        local_warnings,
        min_val=0,
    )
    max_local = _coerce_int(
        cfg.get("max_local_input_tokens"),
        0,
        "execution.context_budget.max_local_input_tokens",
        local_warnings,
        min_val=0,
    )
    reserved_out = _coerce_int(
        cfg.get("reserved_output_tokens"),
        2048,
        "execution.context_budget.reserved_output_tokens",
        local_warnings,
        min_val=0,
    )

    result = {
        "enabled": _coerce_bool(
            cfg.get("enabled"), True, "execution.context_budget.enabled", local_warnings
        ),
        "max_cloud_input_tokens": 24000 if max_cloud is None else max_cloud,
        "max_local_input_tokens": 0 if max_local is None else max_local,
        "reserved_output_tokens": 2048 if reserved_out is None else reserved_out,
        "safety_margin_ratio": _coerce_float(
            cfg.get("safety_margin_ratio"),
            0.08,
            "execution.context_budget.safety_margin_ratio",
            local_warnings,
            min_val=0.0,
            max_val=0.85,
        ),
        "compression": {
            "deduplicate_blocks": _coerce_bool(
                comp_cfg.get("deduplicate_blocks"),
                True,
                "execution.context_budget.compression.deduplicate_blocks",
                local_warnings,
            ),
            "ast_skeletonize_overflow": _coerce_bool(
                comp_cfg.get("ast_skeletonize_overflow"),
                True,
                "execution.context_budget.compression.ast_skeletonize_overflow",
                local_warnings,
            ),
            "compact_json_schemas": _coerce_bool(
                comp_cfg.get("compact_json_schemas"),
                True,
                "execution.context_budget.compression.compact_json_schemas",
                local_warnings,
            ),
            "fold_repeated_log_lines": _coerce_bool(
                comp_cfg.get("fold_repeated_log_lines"),
                True,
                "execution.context_budget.compression.fold_repeated_log_lines",
                local_warnings,
            ),
        },
    }
    if warnings is None:
        for w in local_warnings:
            logger.warning("config schema warning: %s", w)
    return result


def normalize_scorer_config(
    config_dict: dict[str, Any] | None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize ``execution.scorer`` config section."""
    local_warnings: list[str] = [] if warnings is None else warnings
    exec_cfg = config_dict.get("execution") if isinstance(config_dict, dict) else None
    raw = exec_cfg.get("scorer") if isinstance(exec_cfg, dict) else None
    if raw is not None and not isinstance(raw, dict):
        local_warnings.append("execution.scorer must be a dict; falling back to defaults")
        raw = {}
    cfg = raw or {}

    max_repairs = _coerce_int(
        cfg.get("max_local_micro_repairs"),
        1,
        "execution.scorer.max_local_micro_repairs",
        local_warnings,
        min_val=0,
        max_val=3,
    )

    result = {
        "enabled": _coerce_bool(
            cfg.get("enabled"), True, "execution.scorer.enabled", local_warnings
        ),
        "min_accept_score": _coerce_float(
            cfg.get("min_accept_score"),
            0.70,
            "execution.scorer.min_accept_score",
            local_warnings,
            min_val=0.0,
            max_val=1.0,
        ),
        "validate_json_schema": _coerce_bool(
            cfg.get("validate_json_schema"),
            True,
            "execution.scorer.validate_json_schema",
            local_warnings,
        ),
        "validate_code_syntax": _coerce_bool(
            cfg.get("validate_code_syntax"),
            True,
            "execution.scorer.validate_code_syntax",
            local_warnings,
        ),
        "max_local_micro_repairs": 1 if max_repairs is None else max_repairs,
    }
    if warnings is None:
        for w in local_warnings:
            logger.warning("config schema warning: %s", w)
    return result


def normalize_resilience_config(
    config_dict: dict[str, Any] | None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize ``resilience`` config section."""
    local_warnings: list[str] = [] if warnings is None else warnings
    raw = config_dict.get("resilience") if isinstance(config_dict, dict) else None
    if raw is not None and not isinstance(raw, dict):
        local_warnings.append("resilience must be a dict; falling back to defaults")
        raw = {}
    cfg = raw or {}

    failure_threshold = _coerce_int(
        cfg.get("failure_threshold"),
        5,
        "resilience.failure_threshold",
        local_warnings,
        min_val=1,
        strict_positive=True,
    )
    warmup_retries = _coerce_int(
        cfg.get("local_warmup_retry_count"),
        1,
        "resilience.local_warmup_retry_count",
        local_warnings,
        min_val=0,
        max_val=5,
    )

    result = {
        "failure_threshold": 5 if failure_threshold is None else failure_threshold,
        "reset_timeout": _coerce_float(
            cfg.get("reset_timeout"),
            60.0,
            "resilience.reset_timeout",
            local_warnings,
            strict_positive=True,
        ),
        "local_warmup_retry_count": 1 if warmup_retries is None else warmup_retries,
        "local_warmup_backoff_s": _coerce_float(
            cfg.get("local_warmup_backoff_s"),
            1.5,
            "resilience.local_warmup_backoff_s",
            local_warnings,
            min_val=0.05,
            max_val=15.0,
        ),
        "inference_health_check": _coerce_bool(
            cfg.get("inference_health_check"),
            False,
            "resilience.inference_health_check",
            local_warnings,
        ),
    }
    if warnings is None:
        for w in local_warnings:
            logger.warning("config schema warning: %s", w)
    return result


def normalize_system_guardrails_config(
    config_dict: dict[str, Any] | None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize Phase 0 ``system`` execution guardrail parameters."""
    local_warnings: list[str] = [] if warnings is None else warnings
    raw = config_dict.get("system") if isinstance(config_dict, dict) else None
    cfg = raw if isinstance(raw, dict) else {}

    trace_tokens = _coerce_int(
        cfg.get("monologue_max_trace_tokens"),
        1024,
        "system.monologue_max_trace_tokens",
        local_warnings,
        min_val=64,
    )
    digest_chars = _coerce_int(
        cfg.get("broker_digest_max_chars"),
        1200,
        "system.broker_digest_max_chars",
        local_warnings,
        min_val=128,
    )

    result = {
        "speculative_logprob_accept_threshold": _coerce_float(
            cfg.get("speculative_logprob_accept_threshold"),
            -0.35,
            "system.speculative_logprob_accept_threshold",
            local_warnings,
            min_val=-10.0,
            max_val=0.0,
        ),
        "monologue_max_trace_tokens": 1024 if trace_tokens is None else trace_tokens,
        "broker_digest_max_chars": 1200 if digest_chars is None else digest_chars,
    }
    if warnings is None:
        for w in local_warnings:
            logger.warning("config schema warning: %s", w)
    return result


def normalize_fmoe_config(
    config_dict: dict[str, Any] | None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize optional ``fmoe`` (or ``execution.fmoe``) configuration."""
    local_warnings: list[str] = [] if warnings is None else warnings
    raw = config_dict.get("fmoe") if isinstance(config_dict, dict) else None
    if raw is None and isinstance(config_dict, dict):
        exec_cfg = config_dict.get("execution")
        if isinstance(exec_cfg, dict):
            raw = exec_cfg.get("fmoe")

    if raw is not None and not isinstance(raw, dict):
        local_warnings.append("fmoe must be a dict; falling back to defaults")
        raw = {}
    cfg = raw or {}

    raw_profile = cfg.get("route_profile", "standard")
    if isinstance(raw_profile, str):
        route_profile = raw_profile.strip().lower()
    else:
        local_warnings.append(
            f"fmoe.route_profile={raw_profile!r} is not a string; using default 'standard'"
        )
        route_profile = "standard"

    if route_profile not in VALID_ROUTE_PROFILES:
        local_warnings.append(
            f"fmoe.route_profile={route_profile!r} is invalid; falling back to 'standard'"
        )
        route_profile = "standard"

    raw_role = cfg.get("default_lane_role", "coding")
    default_lane_role = (
        raw_role.strip() if isinstance(raw_role, str) and raw_role.strip() else "coding"
    )
    raw_mono_role = cfg.get("monolithic_fallback_role", default_lane_role)
    monolithic_fallback_role = (
        raw_mono_role.strip()
        if isinstance(raw_mono_role, str) and raw_mono_role.strip()
        else default_lane_role
    )

    max_parallel_lanes = _coerce_int(
        cfg.get("max_parallel_lanes"),
        1,
        "fmoe.max_parallel_lanes",
        local_warnings,
        min_val=1,
        strict_positive=True,
    )
    lane_reserved = _coerce_int(
        cfg.get("lane_reserved_output_tokens"),
        1024,
        "fmoe.lane_reserved_output_tokens",
        local_warnings,
        min_val=0,
    )
    lane_margin = _coerce_float(
        cfg.get("lane_safety_margin_ratio"),
        0.10,
        "fmoe.lane_safety_margin_ratio",
        local_warnings,
        min_val=0.0,
        max_val=0.85,
    )

    result = {
        "route_profile": route_profile,
        "default_lane_role": default_lane_role,
        "monolithic_fallback_role": monolithic_fallback_role,
        "max_parallel_lanes": max(1, 1 if max_parallel_lanes is None else max_parallel_lanes),
        "lane_reserved_output_tokens": max(0, 1024 if lane_reserved is None else lane_reserved),
        "lane_safety_margin_ratio": lane_margin,
        "prefer_local": _coerce_bool(
            cfg.get("prefer_local"), False, "fmoe.prefer_local", local_warnings
        ),
        "telemetry_enabled": _coerce_bool(
            cfg.get("telemetry_enabled"), True, "fmoe.telemetry_enabled", local_warnings
        ),
    }
    if warnings is None:
        for w in local_warnings:
            logger.warning("config schema warning: %s", w)
    return result


def validate_v2_routing_config(config_dict: dict[str, Any] | None) -> RoutingConfigValidation:
    """Validate all v2.1/v2.2 routing configuration sections (warn-only)."""
    warnings: list[str] = []
    errors: list[str] = []
    if config_dict is not None and not isinstance(config_dict, dict):
        errors.append("root configuration must be a dict")
        return RoutingConfigValidation(valid=False, warnings=warnings, errors=errors)

    normalize_rate_limits_config(config_dict, warnings=warnings)
    normalize_routing_stack_config(config_dict, warnings=warnings)
    normalize_failover_projection_config(config_dict, warnings=warnings)
    normalize_streaming_config(config_dict, warnings=warnings)
    normalize_context_budget_config(config_dict, warnings=warnings)
    normalize_scorer_config(config_dict, warnings=warnings)
    normalize_resilience_config(config_dict, warnings=warnings)
    normalize_system_guardrails_config(config_dict, warnings=warnings)
    normalize_fmoe_config(config_dict, warnings=warnings)
    return RoutingConfigValidation(
        valid=(len(errors) == 0 and len(warnings) == 0),
        warnings=warnings,
        errors=errors,
    )


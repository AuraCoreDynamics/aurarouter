"""P4 runtime tests for ComputeFabric warmup retries, all-open probe, continuations, and FMoE hooks."""

from __future__ import annotations

import math
from unittest.mock import Mock, patch

from aurarouter.config import ConfigLoader
from aurarouter.fabric import ComputeFabric
from aurarouter.savings.models import GenerateResult


def _make_fabric(max_continuations: int = 2) -> ComputeFabric:
    cfg = ConfigLoader(allow_missing=True)
    cfg.config = {
        "models": {
            "local-m": {
                "provider": "ollama",
                "model_name": "qwen2.5-coder:7b",
                "endpoint": "http://127.0.0.1:11434/api/generate",
                "hosting_tier": "on-prem",
                "parameters": {"num_ctx": 8192},
            },
            "cloud-m": {
                "provider": "openapi",
                "model_name": "gpt-4o-mini",
                "endpoint": "https://api.openai.com/v1",
                "api_key": "sk-test-key",
                "hosting_tier": "cloud",
                "context_limit": 128000,
            },
        },
        "roles": {"coding": ["local-m", "cloud-m"]},
        "resilience": {
            "failure_threshold": 1,
            "reset_timeout": 30.0,
            "local_warmup_retry_count": 1,
            "local_warmup_backoff_s": 0.05,
        },
        "execution": {
            "max_session_continuations": max_continuations,
        },
        "routing_stack": {"mode": "active"},
    }
    return ComputeFabric(cfg)


def test_local_warmup_transient_retry_succeeds_without_cloud_escalation() -> None:
    fabric = _make_fabric()
    local_prov = Mock()
    local_prov.generate_with_usage.side_effect = [
        ConnectionRefusedError("loading model"),
        GenerateResult(text="def ok(): return 1", model_id="local-m", provider="ollama"),
    ]
    cloud_prov = Mock()
    cloud_prov.generate_with_usage.side_effect = AssertionError("Cloud must not be called")

    with patch.object(
        fabric,
        "_get_provider",
        side_effect=lambda mid: local_prov if mid == "local-m" else cloud_prov,
    ):
        res = fabric.execute(
            "coding",
            "Write ok()",
            options={"complexity_score": 2, "intent": "SIMPLE_CODE"},
            lane_context={"lane": "tg18"},
        )

    assert res is not None
    assert res.text == "def ok(): return 1"
    assert local_prov.generate_with_usage.call_count == 2
    assert cloud_prov.generate_with_usage.call_count == 0
    fabric.close()


def test_all_circuits_open_probing_recovers_and_returns_finite_telemetry() -> None:
    fabric = _make_fabric()
    cb_local = fabric.circuit_breakers.get_or_create("local-m")
    cb_cloud = fabric.circuit_breakers.get_or_create("cloud-m")
    cb_local.record_failure()
    cb_cloud.record_failure()
    assert not cb_local.is_available() and not cb_cloud.is_available()
    # Advance local-m past reset_timeout so it probes half_open -> closed
    cb_local._last_failure_time = (cb_local._last_failure_time or 0.0) - 60.0

    local_prov = Mock()
    local_prov.generate_with_usage.return_value = GenerateResult(
        text="recovered", model_id="local-m", provider="ollama"
    )
    with patch.object(fabric, "_get_provider", return_value=local_prov):
        res = fabric.execute("coding", "Ping")

    assert res is not None and res.text == "recovered"
    telem = fabric.get_fabric_telemetry()
    assert isinstance(telem, dict)
    for val in telem.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            assert math.isfinite(val) and val >= 0
    fabric.close()


def test_negotiate_budget_bounds_and_session_continuation_cap() -> None:
    fabric = _make_fabric(max_continuations=1)
    budget = fabric.negotiate_budget(
        role="coding",
        requested_input_tokens=100,
        reserved_output_tokens=1024,
        safety_margin_ratio=0.15,
    )
    assert isinstance(budget, dict)
    for val in budget.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            assert math.isfinite(val) and val >= 0

    # Session continuation terminates cleanly at max_session_continuations=1
    local_prov = Mock()
    local_prov.generate_with_history.side_effect = [
        GenerateResult(text="part1 ", finish_reason="length", model_id="local-m"),
        GenerateResult(text="part2", finish_reason="length", model_id="local-m"),
        GenerateResult(text="should_not_run", finish_reason="stop", model_id="local-m"),
    ]
    with patch.object(fabric, "_get_provider", return_value=local_prov):
        res = fabric.execute_session(
            "coding",
            [{"role": "user", "content": "Generate long output"}],
        )

    assert res is not None
    assert "part1" in res.text and "part2" in res.text
    assert "should_not_run" not in res.text
    assert local_prov.generate_with_history.call_count == 2
    fabric.close()

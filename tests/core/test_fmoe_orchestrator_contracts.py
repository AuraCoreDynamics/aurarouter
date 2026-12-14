"""FMoE Orchestrator Contracts & monolithic route-profile verification suite (FMOE-6)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from unittest.mock import Mock, patch

from aurarouter.analyzer_protocol import RoutingContext
from aurarouter.api import APIConfig, AuraRouterAPI
from aurarouter.budgeter import PreDispatchBudgeter, compute_lane_budget
from aurarouter.config import ConfigLoader
from aurarouter.fabric import ComputeFabric
from aurarouter.mcp_tools import fabric_telemetry as mcp_fabric_telemetry
from aurarouter.mcp_tools import negotiate_budget as mcp_negotiate_budget
from aurarouter.routing_schema import normalize_fmoe_config, validate_v2_routing_config
from aurarouter.savings.models import GenerateResult, UsageRecord
from aurarouter.savings.usage_store import UsageStore
from aurarouter.server import create_mcp_server
from aurarouter.sessions.manager import ExtractiveCompactionStrategy, SessionManager
from aurarouter.sessions.models import Message, Session, TokenStats
from aurarouter.sessions.store import SessionStore
from aurarouter.trace_logger import TraceLogger


def _make_config(route_profile: str = "standard") -> ConfigLoader:
    cfg = ConfigLoader(allow_missing=True)
    cfg.config = {
        "models": {
            "local-fast": {
                "provider": "ollama",
                "model_name": "qwen2.5-coder:7b",
                "endpoint": "http://127.0.0.1:11434/api/generate",
                "hosting_tier": "on-prem",
                "parameters": {"num_ctx": 8192},
            },
            "cloud-fallback": {
                "provider": "openapi",
                "model_name": "gpt-4o-mini",
                "endpoint": "https://api.openai.com/v1",
                "api_key": "sk-test-key",
                "hosting_tier": "cloud",
                "context_limit": 32768,
            },
        },
        "roles": {
            "coding": ["local-fast", "cloud-fallback"],
            "reasoning": ["cloud-fallback", "local-fast"],
            "router": ["local-fast"],
        },
        "fmoe": {
            "route_profile": route_profile,
            "default_lane_role": "coding",
            "monolithic_fallback_role": "coding",
            "max_parallel_lanes": 4,
            "lane_reserved_output_tokens": 1024,
            "lane_safety_margin_ratio": 0.10,
            "prefer_local": True,
            "telemetry_enabled": True,
        },
    }
    return cfg


def test_monolithic_route_profile_schema_and_chain_resolution() -> None:
    cfg = _make_config(route_profile="monolithic")
    val = validate_v2_routing_config(cfg.config)
    assert val.valid is True
    assert val.warnings == []

    assert cfg.get_route_profile() == "monolithic"
    assert cfg.get_route_profile("standard") == "standard"
    assert cfg.resolve_monolithic_chain("coding") == ["local-fast"]
    assert cfg.resolve_monolithic_chain("unknown_role") == ["local-fast"]

    # Invalid profile / negative values clamp safely
    warnings: list[str] = []
    norm = normalize_fmoe_config(
        {
            "fmoe": {
                "route_profile": "invalid_mode",
                "max_parallel_lanes": -3,
                "lane_reserved_output_tokens": -50,
                "lane_safety_margin_ratio": float("nan"),
            }
        },
        warnings=warnings,
    )
    assert norm["route_profile"] == "standard"
    assert norm["max_parallel_lanes"] >= 1
    assert norm["lane_reserved_output_tokens"] >= 0
    assert math.isfinite(norm["lane_safety_margin_ratio"])
    assert 0.0 <= norm["lane_safety_margin_ratio"] <= 0.85


def test_compute_lane_budget_and_fabric_hooks_clamping() -> None:
    alloc = PreDispatchBudgeter.allocate_lane_budget(
        lane_id="lane-a",
        model_cfg={"parameters": {"num_ctx": 8192}},
        requested_input_tokens=500,
        reserved_output_tokens=1024,
        safety_margin_ratio=0.10,
        parallel_lanes=4,
        route_profile="monolithic",
    )
    assert alloc.parallel_lanes == 1
    assert alloc.per_lane_input_budget >= 0
    assert alloc.remaining_input_headroom >= 0

    edge_alloc = compute_lane_budget(
        lane_id="edge",
        model_cfg={"context_limit": 100},
        requested_input_tokens=999999,
        reserved_output_tokens=5000,
        safety_margin_ratio=float("nan"),
        parallel_lanes=-10,
    )
    assert edge_alloc.remaining_input_headroom == 0
    assert edge_alloc.per_lane_input_budget == 0
    assert edge_alloc.parallel_lanes >= 1

    fabric = ComputeFabric(_make_config())
    budget = fabric.negotiate_budget(
        role="coding",
        requested_input_tokens=-100,
        reserved_output_tokens=-50,
        safety_margin_ratio=-0.5,
        parallel_lanes=-2,
    )
    for val in budget.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            assert math.isfinite(val) and val >= 0

    telem = fabric.get_fabric_telemetry()
    for val in telem.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            assert math.isfinite(val) and val >= 0
    fabric.close()


def test_fabric_execute_preserves_routing_context_keys_with_lane_context() -> None:
    fabric = ComputeFabric(_make_config())
    rc = RoutingContext(
        strategy="analyzer_pipeline",
        confidence_score=0.92,
        complexity_score=3,
        selected_route="coding",
        analyzer_chain=["keyword_fastpath"],
        intent="SIMPLE_CODE",
        hard_routed=False,
        simulated_cost_avoided=0.0,
        metadata={"existing_key": "preserved"},
    )
    expected_keys = {
        "strategy",
        "confidence_score",
        "complexity_score",
        "selected_route",
        "analyzer_chain",
        "intent",
        "hard_routed",
        "simulated_cost_avoided",
        "metadata",
    }

    mock_prov = Mock()
    mock_prov.generate_with_usage.return_value = GenerateResult(
        text="ok", model_id="local-fast", provider="ollama"
    )
    with patch.object(fabric, "_get_provider", return_value=mock_prov):
        res = fabric.execute(
            "coding",
            "Write a helper",
            routing_context=rc,
            lane_context={"lane_id": "lane-1", "route_profile": "monolithic"},
        )

    assert res is not None and res.text == "ok"
    for key in expected_keys:
        assert hasattr(rc, key)
    assert rc.metadata["existing_key"] == "preserved"
    assert rc.metadata["lane_context"]["lane_id"] == "lane-1"
    fabric.close()


def test_api_and_mcp_server_fmoe_surface(tmp_path) -> None:
    cfg_path = tmp_path / "auraconfig.yaml"
    cfg_path.write_text(
        "models:\n"
        "  local-fast:\n"
        "    provider: ollama\n"
        "    model_name: qwen2.5-coder:7b\n"
        "    endpoint: http://127.0.0.1:11434/api/generate\n"
        "    parameters:\n"
        "      num_ctx: 8192\n"
        "roles:\n"
        "  coding: [local-fast]\n"
        "  router: [local-fast]\n"
        "fmoe:\n"
        "  route_profile: monolithic\n"
        "  max_parallel_lanes: 4\n",
        encoding="utf-8",
    )

    with AuraRouterAPI(
        APIConfig(config_path=str(cfg_path), enable_savings=False, enable_privacy=False)
    ) as api:
        assert api.get_route_profile() == "monolithic"
        neg = api.negotiate_budget(role="coding", requested_input_tokens=200, parallel_lanes=4)
        assert neg["route_profile"] == "monolithic"
        assert all(
            math.isfinite(v) and v >= 0
            for v in neg.values()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        )
        tel = api.get_fabric_telemetry()
        assert tel["route_profile"] == "monolithic"

        with patch.object(
            api._fabric,
            "execute",
            return_value=GenerateResult(text="mono_ok", model_id="local-fast", provider="ollama"),
        ) as mock_exec:
            out = api.execute_direct("coding", "Ping", lane_context={"lane_id": "api-1"})
            assert out.text == "mono_ok"
            assert mock_exec.call_args.kwargs["lane_context"] == {"lane_id": "api-1"}
            assert mock_exec.call_args.kwargs["chain_override"] == ["local-fast"]

    cfg = _make_config(route_profile="monolithic")
    fabric = ComputeFabric(cfg)
    mcp_neg = json.loads(mcp_negotiate_budget(fabric, role="coding", parallel_lanes=4))
    assert mcp_neg["route_profile"] == "monolithic"
    mcp_tel = json.loads(mcp_fabric_telemetry(fabric))
    assert mcp_tel["route_profile"] == "monolithic"
    fabric.close()

    srv = create_mcp_server(cfg)
    tool_names = {t.name for t in srv._tool_manager.list_tools()}
    assert "aurarouter.fmoe.negotiate_budget" in tool_names
    assert "aurarouter.fmoe.telemetry" in tool_names


def test_trace_logger_usage_store_and_extractive_compaction(tmp_path) -> None:
    tl = TraceLogger(trace_dir=tmp_path / "traces")
    sid = tl.log_fmoe_telemetry(
        "sess-1",
        {"available_slots": -5, "bad_float": float("nan"), "headroom": 100},
        lane_context={"lane_id": "l-1", "tokens": -10},
        route_profile="monolithic",
    )
    assert sid == "sess-1"
    records = tl.read_trace("sess-1")
    assert len(records) == 1
    assert records[0]["route_profile"] == "monolithic"
    assert records[0]["payload"]["available_slots"] == 0
    assert records[0]["payload"]["bad_float"] == 0.0
    assert records[0]["lane_context"]["tokens"] == 0

    store = UsageStore(db_path=tmp_path / "usage.db")
    rec = UsageRecord(
        timestamp="2026-12-14T00:00:00Z",
        model_id="local-fast",
        provider="ollama",
        role="coding",
        intent="SIMPLE_CODE",
        input_tokens=100,
        output_tokens=20,
        elapsed_s=0.1,
        success=True,
        is_cloud=False,
    )
    rc = RoutingContext(
        strategy="fmoe",
        confidence_score=1.0,
        complexity_score=2,
        selected_route="coding",
        analyzer_chain=["keyword_fastpath"],
        intent="SIMPLE_CODE",
        metadata={
            "lane_context": {
                "lane_id": "lane-u1",
                "route_profile": "monolithic",
                "lane_budget_tokens": -25,
                "lane_headroom_tokens": 512,
            }
        },
    )
    store.record(rec, routing_context=rc)
    with store._lock:
        row = store._conn.execute(
            "SELECT lane_id, route_profile, lane_budget_tokens, lane_headroom_tokens FROM usage"
        ).fetchone()
    assert row == ("lane-u1", "monolithic", 0, 512)
    store.close()

    s_store = SessionStore(db_path=tmp_path / "sessions.db")
    mgr = SessionManager(
        store=s_store,
        compaction_strategy=ExtractiveCompactionStrategy(keep_recent=2, max_summary_chars=400),
        condensation_threshold=0.80,
        generate_fn=None,
    )
    sess = Session(
        session_id="s-fmoe",
        token_stats=TokenStats(input_tokens=0, output_tokens=20, context_limit=1000),
    )
    for i in range(6):
        sess.add_message(
            Message(role="user" if i % 2 == 0 else "assistant", content=f"msg {i} " + ("x " * 35), tokens=140)
        )
    s_store.save(sess)
    mock_fab = Mock()
    mock_fab.execute_session.return_value = GenerateResult(text="done", input_tokens=15, output_tokens=5)
    mgr.send_message(sess, "next", mock_fab)
    loaded = s_store.load("s-fmoe")
    assert loaded is not None and loaded.token_stats.input_tokens < 840


def test_zero_auracode_imports_across_src_aurarouter() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src" / "aurarouter"
    assert src_root.is_dir()
    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("auracode"), f"Forbidden auracode import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("auracode"), f"Forbidden auracode import in {py_file}"

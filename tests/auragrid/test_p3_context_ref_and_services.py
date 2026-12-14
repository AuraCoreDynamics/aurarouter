"""P3/P4/P8 tests for AuraGrid ContextRef handoffs, JSON-serializable services, 5-MAS host, and lifecycle."""

from __future__ import annotations

import asyncio
import hashlib
import json
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from aurarouter.auragrid.context_ref import ContextRef, clear_context_ref_cache, resolve_context_payload
from aurarouter.auragrid.events import EventBridge, compute_bounded_backoff
from aurarouter.auragrid.lifecycle import LifecycleCallbacks
from aurarouter.auragrid.mas_host import AuraRouterMasHost
from aurarouter.auragrid.services import (
    AuraCatalogService,
    CodingService,
    ReasoningService,
    RouterService,
    UnifiedRouterService,
)
from aurarouter.config import ConfigLoader
from aurarouter.fabric import ComputeFabric
from aurarouter.routing import TriageResult
from aurarouter.savings.models import GenerateResult


def _make_config() -> ConfigLoader:
    cfg = ConfigLoader(allow_missing=True)
    cfg.config = {
        "models": {
            "local-m": {
                "provider": "openapi",
                "endpoint": "https://api.example.com/v1",
                "api_key": "sk-test-key",
            }
        },
        "roles": {"coding": ["local-m"], "reasoning": ["local-m"], "router": ["local-m"]},
    }
    return cfg


def test_context_ref_slicing_cas_lru_and_mismatch_guard(tmp_path) -> None:
    clear_context_ref_cache()
    clamped = ContextRef(file_path="x.py", start_line=-10, end_line=0)
    assert clamped.start_line == 1 and clamped.end_line == 1

    py_file = tmp_path / "mod.py"
    py_file.write_text(
        "def skip_me():\n    x = 111\n    return x\n\ndef focus_fn():\n    keep_var = 222\n    return keep_var\n",
        encoding="utf-8",
    )
    resolved_py, focus = asyncio.run(
        resolve_context_payload(context_ref={"file_path": str(py_file), "symbol": "focus_fn"})
    )
    assert focus == frozenset({"focus_fn"})
    assert "keep_var = 222" in resolved_py and "x = 111" not in resolved_py

    blob = b"l1\nl2\nl3\n"
    sha = hashlib.sha256(blob).hexdigest()
    storage = Mock()
    storage.read = AsyncMock(return_value=blob)

    out1, _ = asyncio.run(
        resolve_context_payload(
            context_ref=ContextRef(storage_uri="cas://b1", sha256=sha, start_line=2, end_line=2),
            storage_client=storage,
        )
    )
    out2, _ = asyncio.run(
        resolve_context_payload(
            context_ref=ContextRef(storage_uri="cas://b1", sha256=sha, start_line=2, end_line=2),
            storage_client=storage,
        )
    )
    assert out1.strip() == "l2" and out2 == out1
    assert storage.read.await_count == 1

    bad_storage = Mock()
    bad_storage.read = AsyncMock(return_value=b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        asyncio.run(
            resolve_context_payload(
                context_ref={"storage_uri": "cas://b2", "sha256": "0" * 64},
                storage_client=bad_storage,
            )
        )


def test_services_json_serializable_and_unified_simple_code_path() -> None:
    fabric = ComputeFabric(_make_config())
    with patch("aurarouter.auragrid.services.analyze_intent", return_value=TriageResult(intent="SIMPLE_CODE", complexity=2)), \
         patch("aurarouter.auragrid.services.generate_plan") as mock_plan, \
         patch.object(fabric, "execute", return_value=GenerateResult(text="def f(): pass", model_id="local-m")) as mock_exec:
        unified = UnifiedRouterService(fabric)
        out = asyncio.run(unified.intelligent_code_gen("Add function"))
        assert out == "def f(): pass"
        mock_plan.assert_not_called()
        assert mock_exec.call_args.kwargs["options"]["intent"] == "SIMPLE_CODE"

        r_res = asyncio.run(RouterService(fabric).classify_intent("Add function"))
        json.dumps(r_res)
        assert r_res["classification"] == "SIMPLE_CODE" and r_res["success"] is True

    with patch("aurarouter.auragrid.services.generate_plan", return_value=["s1"]), \
         patch.object(fabric, "execute", return_value=GenerateResult(text="ok", model_id="local-m")):
        p_res = asyncio.run(ReasoningService(fabric).generate_plan("Build"))
        c_res = asyncio.run(CodingService(fabric).generate_code("s1"))
        json.dumps(p_res)
        json.dumps(c_res)
        assert p_res["steps"] == ["s1"] and c_res["code"] == "ok"
    fabric.close()


def test_mas_host_5_services_backoff_guard_and_zero_token_lifecycle() -> None:
    assert compute_bounded_backoff(30.0, 50_000, 120.0) == 120.0
    assert LifecycleCallbacks.compute_health_backoff(30, 50_000, 120) == 120

    eb = EventBridge()
    req = eb.create_routing_request("Task", context_ref=ContextRef(file_path="a.py", start_line=1, end_line=5))
    assert req["context_ref"] == {"file_path": "a.py", "start_line": 1, "end_line": 5}

    cfg = _make_config()
    fabric = ComputeFabric(cfg)
    host = AuraRouterMasHost()
    host.lifecycle = Mock(fabric=fabric, config_loader=cfg)
    fake_ctx = MagicMock()
    fake_ctx.__aenter__ = AsyncMock(return_value=fake_ctx)
    fake_ctx.storage = Mock()
    fake_ctx.events = Mock()
    fake_ctx.node_id = "n1"
    fake_ctx.mas_id = "m1"

    with patch("aurarouter.auragrid.mas_host.AsyncGridContext", return_value=fake_ctx) as mock_ctx_cls, \
         patch("aurarouter.auragrid.mas_host.IpcOptions", return_value=Mock()):
        asyncio.run(host._setup_grid_context(eb, {}))
        instances = mock_ctx_cls.call_args.kwargs["service_instances"]
        assert {type(s) for s in instances} == {
            RouterService,
            ReasoningService,
            CodingService,
            UnifiedRouterService,
            AuraCatalogService,
        }
    fabric.close()

    lc = LifecycleCallbacks(_make_config(), health_check_ttl_seconds=0)
    with patch.object(LifecycleCallbacks, "_full_inference_check", new_callable=AsyncMock) as mock_inf:
        asyncio.run(lc.startup())
        assert lc.is_healthy is True
        mock_inf.assert_not_awaited()
        assert asyncio.run(lc.health_check()) is True
        mock_inf.assert_not_awaited()
        asyncio.run(lc.shutdown())

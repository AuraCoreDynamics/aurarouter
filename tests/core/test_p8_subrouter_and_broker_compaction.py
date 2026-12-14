"""P8 tests for SpeculativeOrchestrator fastpath, Monologue 2-call loop, and Broker compaction."""

from __future__ import annotations

import asyncio
import math
from unittest.mock import AsyncMock, patch

from aurarouter.broker import _compact_prompt_for_bid, broadcast_to_analyzers
from aurarouter.config import ConfigLoader
from aurarouter.fabric import ComputeFabric
from aurarouter.monologue import MonologueOrchestrator
from aurarouter.savings.models import GenerateResult
from aurarouter.speculative import SpeculativeOrchestrator


def _make_config() -> ConfigLoader:
    cfg = ConfigLoader(allow_missing=True)
    cfg.config = {
        "models": {
            "drafter": {"provider": "ollama", "model_name": "d", "endpoint": "http://x"},
            "verifier": {"provider": "ollama", "model_name": "v", "endpoint": "http://x"},
            "critic": {"provider": "ollama", "model_name": "c", "endpoint": "http://x"},
        },
        "roles": {
            "coding": ["drafter"],
            "reasoning": ["verifier"],
            "reviewer": ["critic"],
            "router": ["drafter"],
        },
        "system": {
            "speculative_decoding": True,
            "speculative_logprob_accept_threshold": -0.35,
            "monologue": True,
            "monologue_max_trace_tokens": 256,
        },
    }
    return cfg


def test_speculative_fastpath_accepts_high_logprob_and_fast_rejects_broken_draft() -> None:
    fabric = ComputeFabric(_make_config())
    orch = SpeculativeOrchestrator(fabric=fabric, mcp_registry=None, sovereignty_gate=None, triage_router=None)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}

    calls_1: list[str] = []
    with patch.object(
        fabric,
        "execute",
        side_effect=lambda role, prompt, **kw: (
            calls_1.append(role)
            or GenerateResult(text='{"ok": true}', model_id="drafter", tokens=[1, 2], logprobs=[-0.1, float("nan"), -0.2])
        ),
    ):
        res1 = asyncio.run(orch.execute_speculative("Return JSON", response_schema=schema))

    assert res1 is not None and res1["verified"] is True
    assert math.isfinite(res1["acceptance_rate"])
    assert calls_1 == ["coding"]

    calls_2: list[tuple[str, str]] = []

    def exec_broken(role: str, prompt: str, **kw):
        calls_2.append((role, prompt))
        if role == "coding":
            return GenerateResult(text='{"ok": ', model_id="drafter", tokens=[1], logprobs=[-0.05])
        return GenerateResult(text='{"ok": true}', model_id="verifier")

    with patch.object(fabric, "execute", side_effect=exec_broken):
        res2 = asyncio.run(orch.execute_speculative("Return JSON", response_schema=schema))

    assert res2 is not None and res2["fallback"] is True
    assert len(calls_2) == 2
    assert "output exactly 'ACCEPT'" not in calls_2[1][1]
    fabric.close()


def test_monologue_parses_fenced_json_and_runs_2_call_iter2() -> None:
    fabric = ComputeFabric(_make_config())
    orch = MonologueOrchestrator(fabric=fabric, mcp_registry=None, sovereignty_gate=None, rag_pipeline=None)

    score, fb, _ = MonologueOrchestrator._parse_critic_json('```json\n{"score": 0.91, "feedback": "LGTM"}\n```')
    assert abs(score - 0.91) < 1e-9 and fb == "LGTM"
    clamped_hi, _, _ = MonologueOrchestrator._parse_critic_json('{"score": 9.9}')
    assert clamped_hi == 1.0

    roles_called: list[str] = []
    scores = iter([0.4, 0.9])

    def exec_mono(role: str, prompt: str, json_mode: bool = False, chain_override=None):
        roles_called.append(role)
        if role == "reasoning":
            return GenerateResult(text="Draft 1", model_id="verifier")
        if role == "reviewer":
            return GenerateResult(text=f'```json\n{{"score": {next(scores)}, "feedback": "refine"}}\n```', model_id="critic")
        return GenerateResult(text="Refined 1", model_id="drafter")

    with patch.object(fabric, "execute", side_effect=exec_mono):
        res = asyncio.run(orch.reason("Analyze design", max_iterations=3))

    assert res.convergence_reason == "confidence_threshold"
    assert res.total_iterations == 2
    assert roles_called == ["reasoning", "reviewer", "coding", "reviewer"]
    fabric.close()


def test_broker_compacts_large_payload_and_isolates_traces() -> None:
    huge_prompt = ("A" * 60_000) + "data:image/png;base64,AAAA" + ("B" * 60_000)
    compact, opts = _compact_prompt_for_bid(huge_prompt, {"images": ["b64blob"], "routing_hints": ["python"]})
    assert len(compact) <= 1200
    assert "data:image/" not in compact
    assert opts is not None and "images" not in opts and opts["has_images"] is True

    cfg = ConfigLoader(allow_missing=True)
    cfg.config = {
        "catalog": {
            "remote-a": {
                "kind": "analyzer",
                "analyzer_kind": "moe_ranking",
                "mcp_endpoint": "http://remote-a/mcp",
                "mcp_tool": "analyze",
            }
        }
    }
    trace_1: list[str] = []
    trace_2: list[str] = []
    fake_bid = {"confidence": 0.9, "claimed_files": ["a.py"], "proposed_tasks": [], "role": "coding"}
    with patch("aurarouter.broker._call_single_analyzer", new=AsyncMock(return_value=fake_bid)):
        b1 = asyncio.run(broadcast_to_analyzers(cfg, huge_prompt, trace_out=trace_1))
        b2 = asyncio.run(broadcast_to_analyzers(cfg, "short", trace_out=trace_2))

    assert len(b1) == 1 and len(b2) == 1
    assert len(trace_1) == len(trace_2) and trace_1 is not trace_2

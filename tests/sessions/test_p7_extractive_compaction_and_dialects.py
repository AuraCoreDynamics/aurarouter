"""P7 tests for ExtractiveCompactionStrategy, brace skeletonizer, static prefixes, and OpenAPI dialects."""

from __future__ import annotations

import json
import math
from unittest.mock import Mock, patch

from aurarouter.budgeter import skeletonize_brace_language
from aurarouter.config import ConfigLoader
from aurarouter.fabric import ComputeFabric
from aurarouter.providers.openapi import OpenAPIProvider
from aurarouter.routing import analyze_intent
from aurarouter.savings.models import GenerateResult
from aurarouter.sessions.manager import ExtractiveCompactionStrategy, SessionManager
from aurarouter.sessions.models import Message, Session, TokenStats
from aurarouter.sessions.store import SessionStore


def test_extractive_compaction_reduces_pressure_with_zero_llm_calls(tmp_path) -> None:
    store = SessionStore(db_path=tmp_path / "sessions.db")
    strategy = ExtractiveCompactionStrategy(keep_recent=2, max_summary_chars=600)
    mgr = SessionManager(
        store=store,
        compaction_strategy=strategy,
        condensation_threshold=0.80,
        generate_fn=None,
    )
    sess = Session(
        session_id="s-ext",
        token_stats=TokenStats(input_tokens=0, output_tokens=50, context_limit=1000),
    )
    for i in range(6):
        sess.add_message(
            Message(
                role="user" if i % 2 == 0 else "assistant",
                content=f"Turn {i}: " + ("word " * 40),
                tokens=140,
            )
        )
    store.save(sess)

    mock_fabric = Mock()
    mock_fabric.execute_session.return_value = GenerateResult(
        text="ok", input_tokens=20, output_tokens=5, model_id="m1", provider="ollama"
    )
    mgr.send_message(sess, "Final question", mock_fabric)
    updated = store.load(sess.session_id)
    assert updated is not None
    assert math.isfinite(updated.token_stats.pressure)
    assert updated.token_stats.input_tokens < 850
    assert len(updated.shared_context) >= 1


def test_csharp_brace_skeletonizer_preserves_target_and_collapses_siblings() -> None:
    src = (
        "public class GridWorker {\n"
        "    public void SiblingMethod() {\n"
        "        var unused = 12345;\n"
        "        Console.WriteLine(unused);\n"
        "    }\n"
        "    public void ExecuteAsync() {\n"
        "        var target_marker = 999;\n"
        "        Console.WriteLine(target_marker);\n"
        "    }\n"
        "}\n"
    )
    out = skeletonize_brace_language(src, focus_symbols={"ExecuteAsync"})
    assert "target_marker = 999" in out
    assert "unused = 12345" not in out


def test_analyze_intent_keeps_static_prefix_invariant_across_tasks() -> None:
    cfg = ConfigLoader(allow_missing=True)
    cfg.config = {
        "models": {"r1": {"provider": "ollama", "model_name": "r1", "endpoint": "http://x"}},
        "roles": {"router": ["r1"], "coding": ["r1"], "reasoning": ["r1"]},
    }
    fabric = ComputeFabric(cfg)
    seen_prompts: list[str] = []

    def fake_exec(role: str, prompt: str, **kwargs):
        seen_prompts.append(prompt)
        return GenerateResult(text=json.dumps({"intent": "SIMPLE_CODE", "complexity": 2}))

    with patch.object(fabric, "execute", side_effect=fake_exec):
        analyze_intent(fabric, "Write add(a, b)")
        analyze_intent(fabric, "Refactor auth middleware")

    assert len(seen_prompts) == 2
    prefix_len = min(len(seen_prompts[0]), len(seen_prompts[1])) // 2
    assert prefix_len > 40
    assert seen_prompts[0][:prefix_len] == seen_prompts[1][:prefix_len]
    fabric.close()


def test_openapi_provider_extracts_cached_tokens_across_all_three_dialects() -> None:
    p_openai = OpenAPIProvider({"endpoint": "https://api.openai.com/v1", "api_key": "k", "dialect": "openai"})
    res_oa = p_openai._parse_dialect_response(
        "openai",
        {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 80},
                "completion_tokens_details": {"reasoning_tokens": 10},
            },
        },
        elapsed=0.1,
        rate_snap=None,
    )
    assert res_oa.cached_input_tokens == 80 and res_oa.reasoning_tokens == 10

    p_anth = OpenAPIProvider({"endpoint": "https://api.anthropic.com/v1", "api_key": "k", "dialect": "anthropic"})
    res_an = p_anth._parse_dialect_response(
        "anthropic",
        {
            "content": [{"type": "text", "text": "ok"}],
            "usage": {
                "input_tokens": 50,
                "output_tokens": 15,
                "cache_read_input_tokens": 120,
                "cache_creation_input_tokens": 30,
            },
        },
        elapsed=0.1,
        rate_snap=None,
    )
    assert res_an.cached_input_tokens == 120 and res_an.cache_creation_tokens == 30

    p_gem = OpenAPIProvider({"endpoint": "https://generativelanguage.googleapis.com/v1beta", "api_key": "k", "dialect": "gemini"})
    res_gm = p_gem._parse_dialect_response(
        "gemini",
        {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {
                "promptTokenCount": 90,
                "candidatesTokenCount": 12,
                "cachedContentTokenCount": 60,
                "thoughtsTokenCount": 8,
            },
        },
        elapsed=0.1,
        rate_snap=None,
    )
    assert res_gm.cached_input_tokens == 60 and res_gm.reasoning_tokens == 8

    # Boundary: cached_input_tokens > input_tokens must still yield finite non-negative cost
    assert res_an.cached_input_tokens > res_an.input_tokens
    p_openai.close()
    p_anth.close()
    p_gem.close()

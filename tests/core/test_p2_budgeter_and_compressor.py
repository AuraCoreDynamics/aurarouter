"""Wave 1 Verification (TG-9 / P2): Pre-dispatch context budgeter & AST/brace compressor."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError

import pytest

from aurarouter.budgeter import (
    BudgetedPrompt,
    PreDispatchBudgeter,
    build_prefix_stable_prompt,
    compact_json_schema,
    resolve_effective_context_limit,
    skeletonize_brace_language,
    skeletonize_python_ast,
)


class TestContextLimitAndPrefixHelpers:
    """Verify context window resolution, schema compaction, and prefix-stable formatting."""

    def test_resolve_effective_context_limit_precedence_and_guards(self) -> None:
        assert resolve_effective_context_limit(None) == 0
        assert resolve_effective_context_limit({}) == 0
        assert resolve_effective_context_limit({"context_limit": True}) == 0
        assert resolve_effective_context_limit({"context_limit": False, "context_window": 16384}) == 16384
        assert resolve_effective_context_limit({"context_limit": -500}) == 0
        assert resolve_effective_context_limit({"context_limit": float("nan"), "parameters": {"n_ctx": 8192}}) == 8192
        assert resolve_effective_context_limit({"context_limit": float("inf"), "parameters": {"num_ctx": "32768"}}) == 32768

    def test_compact_json_schema_canonical_ordering(self) -> None:
        schema = {
            "type": "object",
            "required": ["b", "a"],
            "properties": {
                "z": {"type": "integer"},
                "a": {"type": "string"},
            },
        }
        compacted = compact_json_schema(schema)
        assert compacted == (
            '{"properties":{"a":{"type":"string"},"z":{"type":"integer"}},'
            '"required":["b","a"],"type":"object"}'
        )
        assert compact_json_schema(compacted) == compacted

    def test_build_prefix_stable_prompt_ordering_and_static_length(self) -> None:
        prompt, static_len = build_prefix_stable_prompt(
            role_instruction="ROLE: Staff Engineer",
            static_context="REPO: aurarouter",
            prior_step_digest="STEP 1: schema locked",
            dynamic_task="TASK: implement budgeter",
            output_directive="OUTPUT: python only",
        )
        expected_static = "ROLE: Staff Engineer\n\nREPO: aurarouter"
        assert static_len == len(expected_static)
        assert prompt.startswith(expected_static)
        assert prompt.index("STEP 1:") > prompt.index("REPO:")
        assert prompt.index("TASK:") > prompt.index("STEP 1:")
        assert prompt.endswith("OUTPUT: python only")


class TestMultiLanguageSkeletonizers:
    """Verify Python AST and brace-language skeletonizers preserve focused symbols and syntax safety."""

    def test_skeletonize_python_ast_preserves_focus_and_parses(self) -> None:
        src = (
            "class Router:\n"
            "    def unfocused_helper(self, x: int) -> int:\n"
            "        a = x + 1\n"
            "        b = a * 2\n"
            "        return b\n\n"
            "    def target_method(self, y: int) -> int:\n"
            "        step = y * 10\n"
            "        return step + 5\n"
        )
        skel = skeletonize_python_ast(src, focus_symbols={"Router.target_method"})
        ast.parse(skel)
        assert "..." in skel
        assert "a = x + 1" not in skel
        assert "step = y * 10" in skel

    def test_skeletonize_python_ast_returns_unmodified_on_syntax_error(self) -> None:
        broken = "def broken(:\n    x = 1\n"
        assert skeletonize_python_ast(broken) == broken

    def test_skeletonize_brace_language_ignores_strings_and_comments(self) -> None:
        ts_code = (
            "export class Service {\n"
            "  helper(a: string): string {\n"
            '    const fakeBrace = "} still inside string {";\n'
            "    // unbalanced brace in comment }\n"
            "    /* block comment { */ return a + fakeBrace;\n"
            "  }\n"
            "  focusedMethod(b: number): number {\n"
            "    const doubled = b * 2;\n"
            "    return doubled;\n"
            "  }\n"
            "}\n"
        )
        skel = skeletonize_brace_language(ts_code, focus_symbols={"focusedMethod"})
        assert "{ /* ... */ }" in skel
        assert "fakeBrace" not in skel
        assert "const doubled = b * 2;" in skel

    def test_skeletonize_brace_language_returns_unmodified_on_unbalanced_braces(self) -> None:
        malformed = "function broken() {\n  if (true) {\n    return 1;\n}\n"
        assert skeletonize_brace_language(malformed) == malformed


class TestPreDispatchBudgeter:
    """Verify block dedup, log folding, overflow skeletonization, middle-out elision, and zero-div guards."""

    def test_empty_prompt_zero_division_guard_and_frozen_dataclass(self) -> None:
        budgeter = PreDispatchBudgeter()
        res = budgeter.enforce_prompt_budget("", system_prefix="static system")
        assert isinstance(res, BudgetedPrompt)
        assert res.raw_tokens == 0
        assert res.final_tokens == 0
        assert res.cacheable_prefix_ratio == 0.0
        assert res.was_compressed is False
        assert res.was_elided is False
        with pytest.raises(FrozenInstanceError):
            setattr(res, "prompt", "mutated")

    def test_deduplication_log_folding_ast_overflow_and_elision(self) -> None:
        repeated_block = "A" * 220
        repeated_logs = "\n".join(
            f"2026-12-13T05:00:0{i}Z ERROR Connection refused on worker pool"
            for i in range(7)
        )
        big_python = (
            "```python\n"
            + "\n".join(
                f"def func_{i}(x):\n"
                + "\n".join(f"    v_{j} = x + {j} * {i}" for j in range(15))
                + "\n    return v_14\n"
                for i in range(12)
            )
            + "\n```"
        )
        raw_prompt = f"{repeated_block}\n\n{repeated_block}\n\n{repeated_logs}\n\n{big_python}"

        budgeter = PreDispatchBudgeter()
        res = budgeter.enforce_prompt_budget(
            prompt=raw_prompt,
            system_prefix="You are a careful coding model.",
            model_cfg={"context_limit": 512},
            budget_cfg={
                "enabled": True,
                "max_cloud_input_tokens": 512,
                "reserved_output_tokens": 128,
                "safety_margin_ratio": 0.08,
            },
            is_cloud=True,
            static_prefix_chars=120,
        )
        assert res.was_compressed is True
        assert res.tokens_saved_compression > 0
        assert res.final_tokens < res.raw_tokens
        assert res.final_tokens <= 400
        assert 0.0 <= res.cacheable_prefix_ratio <= 1.0

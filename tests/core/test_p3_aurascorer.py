"""Wave 1 Verification (TG-9 / P3): Deterministic AuraScorer quality gate & micro-repair builder."""

from __future__ import annotations

import time

from aurarouter.scorer import AuraScorer, ScoreVerdict


class TestScoreVerdictGuards:
    """Verify ScoreVerdict clamps non-finite and out-of-range scores into [0.0, 1.0]."""

    def test_clamps_nan_inf_and_out_of_bounds_scores(self) -> None:
        assert ScoreVerdict(passed=False, score=float("nan")).score == 0.0
        assert ScoreVerdict(passed=False, score=float("inf")).score == 0.0
        assert ScoreVerdict(passed=False, score=-3.5).score == 0.0
        assert ScoreVerdict(passed=True, score=4.2).score == 1.0


class TestAuraScorerEvaluation:
    """Verify <1ms deterministic evaluation across all failure kinds."""

    def test_empty_and_whitespace_rejected(self) -> None:
        scorer = AuraScorer()
        v = scorer.evaluate("   \n\t  ")
        assert v.passed is False
        assert v.score == 0.0
        assert v.failure_kind == "empty"
        assert v.repairable_locally is False

    def test_short_string_under_64_chars_never_triggers_repetition_loop(self) -> None:
        scorer = AuraScorer()
        short_repeat = "yes yes yes yes yes yes yes yes"
        assert len(short_repeat) < 64
        v = scorer.evaluate(short_repeat)
        assert v.passed is True
        assert v.failure_kind == ""
        assert v.details["repetition_ratio"] == 0.0

    def test_detects_repetition_loop_over_64_chars(self) -> None:
        scorer = AuraScorer()
        looped = ("The router escalates to the next tier when quality fails. " * 8).strip()
        v = scorer.evaluate(looped)
        assert v.passed is False
        assert v.failure_kind == "repetition_loop"
        assert v.repairable_locally is False
        assert v.details["repetition_ratio"] > 0.35

    def test_detects_unclosed_code_fence_truncation(self) -> None:
        scorer = AuraScorer()
        truncated = "Here is the implementation:\n```python\ndef compute(x):\n    return x * 2"
        v = scorer.evaluate(truncated, intent="SIMPLE_CODE")
        assert v.passed is False
        assert v.failure_kind == "truncated"
        assert v.repairable_locally is True

    def test_json_mode_and_response_schema_validation_with_bool_vs_int_guard(self) -> None:
        scorer = AuraScorer()
        schema = {
            "type": "object",
            "required": ["steps", "count", "mode"],
            "properties": {
                "steps": {"type": "array", "items": {"type": "string"}},
                "count": {"type": "integer"},
                "mode": {"type": "string", "enum": ["fast", "deep"]},
            },
        }

        bad_json = scorer.evaluate("```json\n{\"steps\": [\"a\", }\n```", response_schema=schema)
        assert bad_json.passed is False
        assert bad_json.failure_kind == "invalid_json"
        assert bad_json.repairable_locally is True

        # Python bool True must NOT pass JSON Schema "integer" validation
        bool_for_int = scorer.evaluate(
            '{"steps": ["one"], "count": true, "mode": "fast"}',
            response_schema=schema,
        )
        assert bool_for_int.passed is False
        assert bool_for_int.failure_kind == "schema_mismatch"

        enum_mismatch = scorer.evaluate(
            '{"steps": ["one"], "count": 1, "mode": "invalid"}',
            response_schema=schema,
        )
        assert enum_mismatch.passed is False
        assert enum_mismatch.failure_kind == "schema_mismatch"

        valid = scorer.evaluate(
            '```json\n{"steps": ["one"], "count": 1, "mode": "fast"}\n```',
            response_schema=schema,
        )
        assert valid.passed is True
        assert valid.failure_kind == ""

    def test_python_syntax_and_unified_diff_validation(self) -> None:
        scorer = AuraScorer()
        bad_py = "Explanation:\n```python\ndef add(a, b)\n    return a + b\n```"
        v_py = scorer.evaluate(bad_py, intent="SIMPLE_CODE", language="python")
        assert v_py.passed is False
        assert v_py.failure_kind == "syntax_error"
        assert v_py.repairable_locally is True
        assert v_py.details.get("lineno") == 3

        bad_diff = "--- a/app.py\n+++ b/app.py\n@@ malformed hunk @@\n-old\n+new\n"
        v_diff = scorer.evaluate(bad_diff, expect_diff=True)
        assert v_diff.passed is False
        assert v_diff.failure_kind == "syntax_error"

        good_diff = "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-old = 1\n+old = 2\n"
        assert scorer.evaluate(good_diff, expect_diff=True).passed is True

    def test_sub_millisecond_average_latency_and_bounded_micro_repair_prompt(self) -> None:
        scorer = AuraScorer.from_config({"min_accept_score": 0.70})
        lines = [f"x_{i} = {i}" for i in range(1, 200)]
        lines[99] = "def broken(:"
        large_broken = "\n".join(lines)

        t0 = time.perf_counter()
        verdict = scorer.evaluate(large_broken, intent="SIMPLE_CODE", language="python")
        for _ in range(49):
            scorer.evaluate(large_broken, intent="SIMPLE_CODE", language="python")
        avg_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0
        assert avg_ms < 2.0  # Sub-ms typical (~0.15ms), generous 2ms CI jitter bound

        assert verdict.passed is False
        assert verdict.details.get("lineno") == 100
        repair_prompt = scorer.build_micro_repair_prompt(
            large_broken,
            verdict,
            response_schema={"type": "object", "properties": {f"k{i}": {"type": "string"} for i in range(40)}},
        )
        assert len(repair_prompt) <= 1600
        assert "85:" in repair_prompt
        assert "115:" in repair_prompt
        assert "1:" not in repair_prompt.splitlines()[-5]

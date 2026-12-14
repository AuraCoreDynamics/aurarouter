"""Deterministic quality gate and local micro-repair prompt builder for AuraRouter."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

_CODE_INTENTS = frozenset({"SIMPLE_CODE", "COMPLEX_REASONING", "coding"})
_FENCE_BLOCK_RE = re.compile(
    r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)
_FENCE_LINE_RE = re.compile(r"^[ \t]*```", re.MULTILINE)
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_MAX_REPAIR_PROMPT_CHARS = 1600
_REPETITION_MIN_CHARS = 64
_REPETITION_WINDOW_CHARS = 32
_REPETITION_INSPECT_LIMIT = 8192
_REPETITION_FAIL_THRESHOLD = 0.35

_JSON_TYPE_MAP: dict[str, tuple[type[Any], ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "null": (type(None),),
}


def _clamp_score(value: float) -> float:
    """Clamp a score into [0.0, 1.0] and guard against non-finite floats."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


@dataclass(frozen=True)
class ScoreVerdict:
    """Deterministic quality-gate verdict for a candidate model response."""

    passed: bool
    score: float
    failure_kind: str = ""
    diagnostic: str = ""
    repairable_locally: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "score", _clamp_score(self.score))


def _compute_repetition_ratio(text: str) -> float:
    """Compute bounded sliding-window repetition ratio in [0.0, 1.0].

    Strings shorter than 64 characters always return 0.0 to avoid false positives
    on short valid answers.
    """
    stripped = text.strip()
    if len(stripped) < _REPETITION_MIN_CHARS:
        return 0.0

    sample = stripped[:_REPETITION_INSPECT_LIMIT]
    total_char_windows = len(sample) - _REPETITION_WINDOW_CHARS + 1
    char_ratio = 0.0
    if total_char_windows > 0:
        seen_windows: set[str] = set()
        repeated_windows = 0
        for idx in range(total_char_windows):
            window = sample[idx : idx + _REPETITION_WINDOW_CHARS]
            if window in seen_windows:
                repeated_windows += 1
            else:
                seen_windows.add(window)
        char_ratio = repeated_windows / max(1, total_char_windows)

    words = sample.split()
    ngram_ratio = 0.0
    if len(words) >= 8:
        total_ngrams = len(words) - 3
        seen_ngrams: set[tuple[str, str, str, str]] = set()
        repeated_ngrams = 0
        for idx in range(total_ngrams):
            gram = (words[idx], words[idx + 1], words[idx + 2], words[idx + 3])
            if gram in seen_ngrams:
                repeated_ngrams += 1
            else:
                seen_ngrams.add(gram)
        ngram_ratio = repeated_ngrams / max(1, total_ngrams)

    return _clamp_score(max(char_ratio, ngram_ratio))


def _extract_json_candidate(text: str) -> tuple[str, int]:
    """Extract JSON text from markdown fences if present, returning (candidate, start_line)."""
    for match in _FENCE_BLOCK_RE.finditer(text):
        lang = match.group(1).strip().lower()
        if lang in ("json", ""):
            start_line = text[: match.start(2)].count("\n") + 1
            return match.group(2).strip(), start_line
    return text.strip(), 1


def _matches_json_type(value: Any, expected_type: str) -> bool:
    """Check JSON Schema primitive/container type with bool-vs-int guard."""
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    expected_classes = _JSON_TYPE_MAP.get(expected_type)
    if expected_classes is None:
        return True
    return isinstance(value, expected_classes)


def _validate_schema(
    value: Any,
    schema: dict[str, Any],
    path: str = "$",
    depth: int = 0,
) -> list[str]:
    """Validate parsed JSON against a lightweight subset of JSON Schema."""
    if depth > 16 or not isinstance(schema, dict):
        return []

    violations: list[str] = []
    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_json_type(value, expected_type):
            violations.append(
                f"{path}: expected type '{expected_type}', got '{type(value).__name__}'"
            )
            return violations
    elif isinstance(expected_type, list):
        if not any(_matches_json_type(value, t) for t in expected_type if isinstance(t, str)):
            violations.append(f"{path}: value does not match any allowed type {expected_type}")
            return violations

    enum_values = schema.get("enum")
    if isinstance(enum_values, list) and value not in enum_values:
        violations.append(f"{path}: value {value!r} not in enum {enum_values!r}")

    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if isinstance(key, str) and key not in value:
                    violations.append(f"{path}: missing required key '{key}'")
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for prop_name, prop_schema in properties.items():
                if prop_name in value and isinstance(prop_schema, dict):
                    violations.extend(
                        _validate_schema(
                            value[prop_name],
                            prop_schema,
                            path=f"{path}.{prop_name}",
                            depth=depth + 1,
                        )
                    )

    if isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value[:32]):
                violations.extend(
                    _validate_schema(
                        item,
                        items_schema,
                        path=f"{path}[{idx}]",
                        depth=depth + 1,
                    )
                )

    return violations


def _has_diff_markers(text: str) -> bool:
    """Return True if text appears to contain unified diff markers."""
    return bool(
        re.search(r"^(?:diff --git |--- |\+\+\+ |@@ )", text, re.MULTILINE)
    )


def _validate_unified_diff(text: str) -> tuple[str, str, int | None] | None:
    """Validate unified diff hunk headers.

    Returns (failure_kind, diagnostic, lineno) on error, or None if valid.
    """
    lines = text.splitlines()
    hunk_count = 0
    for idx, line in enumerate(lines, start=1):
        if line.startswith("@@"):
            if not _HUNK_HEADER_RE.match(line):
                return (
                    "syntax_error",
                    f"Malformed unified diff hunk header at line {idx}: {line[:80]}",
                    idx,
                )
            hunk_count += 1
            if idx == len(lines):
                return (
                    "truncated",
                    f"Truncated unified diff: hunk header at line {idx} has no body.",
                    idx,
                )
    if hunk_count == 0:
        return (
            "syntax_error",
            "Expected unified diff hunk header '@@ -l,s +l,s @@' but none was found.",
            1,
        )
    return None


class AuraScorer:
    """Deterministic sub-millisecond quality gate for model outputs."""

    def __init__(
        self,
        min_accept_score: float = 0.70,
        validate_json_schema: bool = True,
        validate_code_syntax: bool = True,
        max_local_micro_repairs: int = 1,
    ) -> None:
        self.min_accept_score = _clamp_score(min_accept_score)
        self.validate_json_schema = bool(validate_json_schema)
        self.validate_code_syntax = bool(validate_code_syntax)
        self.max_local_micro_repairs = max(0, int(max_local_micro_repairs))

    @classmethod
    def from_config(cls, scorer_cfg: dict[str, Any] | None) -> AuraScorer:
        """Construct an AuraScorer from a configuration dictionary."""
        cfg = scorer_cfg if isinstance(scorer_cfg, dict) else {}
        return cls(
            min_accept_score=float(cfg.get("min_accept_score", 0.70)),
            validate_json_schema=bool(cfg.get("validate_json_schema", True)),
            validate_code_syntax=bool(cfg.get("validate_code_syntax", True)),
            max_local_micro_repairs=int(cfg.get("max_local_micro_repairs", 1)),
        )

    def _verdict(
        self,
        *,
        passed: bool,
        score: float,
        failure_kind: str = "",
        diagnostic: str = "",
        repairable_locally: bool = False,
        details: dict[str, Any] | None = None,
    ) -> ScoreVerdict:
        clamped = _clamp_score(score)
        return ScoreVerdict(
            passed=passed and clamped >= self.min_accept_score,
            score=clamped,
            failure_kind=failure_kind,
            diagnostic=diagnostic,
            repairable_locally=repairable_locally,
            details=details if details is not None else {},
        )

    def evaluate(
        self,
        text: str,
        *,
        intent: str = "",
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        language: str = "python",
        expect_diff: bool = False,
    ) -> ScoreVerdict:
        """Evaluate model output deterministically using stdlib-only checks."""
        if not isinstance(text, str) or not text.strip():
            return ScoreVerdict(
                passed=False,
                score=0.0,
                failure_kind="empty",
                diagnostic="Response is empty or whitespace-only.",
                repairable_locally=False,
                details={"length": len(text) if isinstance(text, str) else 0},
            )

        repetition_ratio = _compute_repetition_ratio(text)
        if repetition_ratio > _REPETITION_FAIL_THRESHOLD:
            return self._verdict(
                passed=False,
                score=max(0.0, 1.0 - repetition_ratio),
                failure_kind="repetition_loop",
                diagnostic=(
                    f"Detected repetition loop (ratio={repetition_ratio:.2f} > "
                    f"{_REPETITION_FAIL_THRESHOLD:.2f})."
                ),
                repairable_locally=False,
                details={"repetition_ratio": round(repetition_ratio, 4)},
            )

        fence_count = len(_FENCE_LINE_RE.findall(text))
        if fence_count % 2 == 1:
            last_line = max(1, text.count("\n") + 1)
            return self._verdict(
                passed=False,
                score=0.35,
                failure_kind="truncated",
                diagnostic="Unclosed markdown code fence indicates truncated output.",
                repairable_locally=True,
                details={"lineno": last_line, "fence_count": fence_count},
            )

        if json_mode or response_schema is not None:
            candidate, start_line = _extract_json_candidate(text)
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError as exc:
                err_line = start_line + exc.lineno - 1
                return self._verdict(
                    passed=False,
                    score=0.20,
                    failure_kind="invalid_json",
                    diagnostic=f"Invalid JSON: {exc.msg} (line {err_line}, col {exc.colno}).",
                    repairable_locally=True,
                    details={
                        "lineno": err_line,
                        "colno": exc.colno,
                        "pos": exc.pos,
                    },
                )

            if self.validate_json_schema and response_schema is not None:
                violations = _validate_schema(parsed, response_schema)
                if violations:
                    return self._verdict(
                        passed=False,
                        score=0.40,
                        failure_kind="schema_mismatch",
                        diagnostic="; ".join(violations[:3]),
                        repairable_locally=True,
                        details={"violations": violations, "lineno": start_line},
                    )

        if expect_diff or _has_diff_markers(text):
            diff_err = _validate_unified_diff(text)
            if diff_err is not None:
                kind, diag, lineno = diff_err
                return self._verdict(
                    passed=False,
                    score=0.25,
                    failure_kind=kind,
                    diagnostic=diag,
                    repairable_locally=True,
                    details={"lineno": lineno} if lineno is not None else {},
                )

        if self.validate_code_syntax and language.lower() == "python":
            py_blocks: list[tuple[str, int]] = []
            for match in _FENCE_BLOCK_RE.finditer(text):
                fence_lang = match.group(1).strip().lower()
                if fence_lang in ("python", "py"):
                    block_start = text[: match.start(2)].count("\n") + 1
                    py_blocks.append((match.group(2), block_start))

            if not py_blocks and intent in _CODE_INTENTS and not (json_mode or response_schema):
                if not expect_diff and not _has_diff_markers(text):
                    py_blocks.append((text, 1))

            for code_src, block_start in py_blocks:
                try:
                    ast.parse(code_src)
                except SyntaxError as exc:
                    err_line = block_start + (exc.lineno or 1) - 1
                    return self._verdict(
                        passed=False,
                        score=0.25,
                        failure_kind="syntax_error",
                        diagnostic=f"Python SyntaxError: {exc.msg} (line {err_line}).",
                        repairable_locally=True,
                        details={
                            "lineno": err_line,
                            "offset": exc.offset,
                            "msg": exc.msg,
                        },
                    )

        final_score = _clamp_score(1.0 - (repetition_ratio * 0.5))
        return self._verdict(
            passed=final_score >= self.min_accept_score,
            score=final_score,
            failure_kind="",
            diagnostic="Passed quality gate.",
            repairable_locally=False,
            details={"repetition_ratio": round(repetition_ratio, 4)},
        )

    def build_micro_repair_prompt(
        self,
        original_output: str,
        verdict: ScoreVerdict,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        """Build a bounded micro-repair prompt (<= 1,600 chars) around the failure site."""
        lines = original_output.splitlines()
        total_lines = len(lines)
        raw_lineno = verdict.details.get("lineno")
        if isinstance(raw_lineno, int) and raw_lineno >= 1:
            center = min(raw_lineno, max(1, total_lines))
        elif verdict.failure_kind == "truncated":
            center = max(1, total_lines)
        else:
            center = 1

        start_idx = max(0, center - 1 - 15)
        end_idx = min(total_lines, center + 15)
        snippet_lines = [
            f"{idx}: {lines[idx - 1]}"
            for idx in range(start_idx + 1, end_idx + 1)
        ]
        snippet = "\n".join(snippet_lines)

        schema_section = ""
        if response_schema is not None and verdict.failure_kind in (
            "invalid_json",
            "schema_mismatch",
        ):
            compact_schema = json.dumps(response_schema, separators=(",", ":"))
            if len(compact_schema) > 320:
                compact_schema = compact_schema[:317] + "..."
            schema_section = f"\nExpected JSON schema: {compact_schema}\n"

        header = (
            f"Fix the {verdict.failure_kind or 'output'} error in your previous response.\n"
            f"Diagnostic: {verdict.diagnostic}\n"
            f"{schema_section}"
            f"Relevant lines ({start_idx + 1}-{end_idx} of {total_lines}):\n"
        )
        footer = "\nReturn ONLY the corrected output."

        budget_for_snippet = max(
            120,
            _MAX_REPAIR_PROMPT_CHARS - len(header) - len(footer),
        )
        if len(snippet) > budget_for_snippet:
            snippet = snippet[: budget_for_snippet - 3] + "..."

        prompt = f"{header}{snippet}{footer}"
        if len(prompt) > _MAX_REPAIR_PROMPT_CHARS:
            prompt = prompt[: _MAX_REPAIR_PROMPT_CHARS - 3] + "..."
        return prompt

"""Pre-dispatch context budgeter, multi-language AST/brace compressor, and prefix formatter.

Zero-LLM deterministic prompt budgeting and compression before model dispatch.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

try:
    from aurarouter.sessions.projector import (
        SessionProjector as _ProjectorCls,
        _fast_estimate_tokens as _projector_estimate_tokens,
    )
except Exception:
    _ProjectorCls = None
    _projector_estimate_tokens = None

_MIN_DEDUP_BLOCK_CHARS = 160
_MAX_REPEATED_LOG_LINES = 3

_BRACE_CONTAINER_KEYWORDS = frozenset(
    {
        "class",
        "struct",
        "interface",
        "enum",
        "namespace",
        "impl",
        "trait",
        "mod",
        "module",
        "package",
    }
)

_PYTHON_FENCE_LANGS = frozenset({"py", "python", "python3"})
_BRACE_FENCE_LANGS = frozenset(
    {
        "c",
        "cpp",
        "c++",
        "cc",
        "cxx",
        "h",
        "hpp",
        "cs",
        "csharp",
        "java",
        "js",
        "javascript",
        "jsx",
        "ts",
        "typescript",
        "tsx",
        "go",
        "golang",
        "rs",
        "rust",
        "kt",
        "kotlin",
        "swift",
        "scala",
        "php",
    }
)

_FENCED_CODE_RE = re.compile(r"(```([A-Za-z0-9_+-]*)[ \t]*\r?\n)(.*?)(\r?\n```)", re.DOTALL)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LOG_TIMESTAMP_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?|\[\d+[:.\d]*\])\s*"
)


@dataclass(frozen=True)
class BudgetedPrompt:
    """Result of pre-dispatch prompt budgeting and compression."""

    prompt: str
    system_prefix: str
    raw_tokens: int
    final_tokens: int
    tokens_saved_compression: int
    tokens_saved_elision: int
    cacheable_prefix_ratio: float
    was_compressed: bool
    was_elided: bool


@dataclass(frozen=True)
class LaneBudgetAllocation:
    """Domain-agnostic token reservation and headroom allocation for an FMoE lane."""

    lane_id: str
    model_limit: int
    reserved_output_tokens: int
    safety_margin_tokens: int
    remaining_input_headroom: int
    parallel_lanes: int
    per_lane_input_budget: int
    route_profile: str = "standard"

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_limit", max(0, int(self.model_limit)))
        object.__setattr__(
            self, "reserved_output_tokens", max(0, int(self.reserved_output_tokens))
        )
        object.__setattr__(
            self, "safety_margin_tokens", max(0, int(self.safety_margin_tokens))
        )
        object.__setattr__(
            self, "remaining_input_headroom", max(0, int(self.remaining_input_headroom))
        )
        object.__setattr__(self, "parallel_lanes", max(1, int(self.parallel_lanes)))
        object.__setattr__(
            self, "per_lane_input_budget", max(0, int(self.per_lane_input_budget))
        )
        profile = str(self.route_profile or "standard").strip().lower()
        object.__setattr__(
            self,
            "route_profile",
            profile if profile in ("standard", "monolithic") else "standard",
        )


def compute_lane_budget(
    *,
    lane_id: str = "",
    model_cfg: dict[str, Any] | None = None,
    requested_input_tokens: int = 0,
    reserved_output_tokens: int = 1024,
    safety_margin_ratio: float = 0.10,
    parallel_lanes: int = 1,
    route_profile: str = "standard",
    default_context_limit: int = 8192,
) -> LaneBudgetAllocation:
    """Compute bounded per-lane token budget and remaining input headroom.

    Enforces ``max(0, ...)`` clamping on all token/headroom counts, validates
    ``math.isfinite()`` on ratios, and forces ``parallel_lanes=1`` when
    ``route_profile == "monolithic"``.
    """
    norm_profile = str(route_profile or "standard").strip().lower()
    if norm_profile not in ("standard", "monolithic"):
        norm_profile = "standard"

    resolved_limit = resolve_effective_context_limit(model_cfg)
    if resolved_limit <= 0:
        resolved_limit = max(0, int(default_context_limit))

    req_in = max(0, int(requested_input_tokens))
    res_out = max(0, int(reserved_output_tokens))

    if isinstance(safety_margin_ratio, bool) or not isinstance(
        safety_margin_ratio, (int, float)
    ):
        margin = 0.10
    else:
        f_margin = float(safety_margin_ratio)
        margin = min(0.85, max(0.0, f_margin)) if math.isfinite(f_margin) else 0.10

    eff_lanes = 1 if norm_profile == "monolithic" else max(1, int(parallel_lanes))

    if resolved_limit <= 0:
        return LaneBudgetAllocation(
            lane_id=str(lane_id or ""),
            model_limit=0,
            reserved_output_tokens=res_out,
            safety_margin_tokens=0,
            remaining_input_headroom=0,
            parallel_lanes=eff_lanes,
            per_lane_input_budget=0,
            route_profile=norm_profile,
        )

    margin_tokens = max(0, int(resolved_limit * margin))
    usable_input = max(0, resolved_limit - res_out - margin_tokens)
    per_lane_budget = max(0, usable_input // max(1, eff_lanes))
    remaining_headroom = max(0, per_lane_budget - req_in)

    return LaneBudgetAllocation(
        lane_id=str(lane_id or ""),
        model_limit=resolved_limit,
        reserved_output_tokens=res_out,
        safety_margin_tokens=margin_tokens,
        remaining_input_headroom=remaining_headroom,
        parallel_lanes=eff_lanes,
        per_lane_input_budget=per_lane_budget,
        route_profile=norm_profile,
    )


def _estimate_tokens(text: str, model_id: str = "") -> int:
    """Estimate token count using SessionProjector's estimator or deterministic fallback."""
    if not text:
        return 0
    if _projector_estimate_tokens is not None:
        return _projector_estimate_tokens(text, model_id=model_id)
    if len(text) > 8192:
        return max(1, int(len(text) / 3.5))
    words = len(text.split())
    chars = len(text)
    return max(1, int(max(words * 1.3, chars / 4)))


def _parse_nonneg_int(val: Any) -> int | None:
    """Parse a non-boolean integer value, clamping negatives to 0."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return max(0, val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return max(0, int(val))
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return None
        try:
            return max(0, int(stripped))
        except ValueError:
            return None
    return None


def resolve_effective_context_limit(model_cfg: dict[str, Any] | None) -> int:
    """Resolve context window limit from model config, rejecting booleans and negatives."""
    if not isinstance(model_cfg, dict):
        return 0

    for key in ("context_limit", "context_window"):
        parsed = _parse_nonneg_int(model_cfg.get(key))
        if parsed is not None:
            return parsed

    params = model_cfg.get("parameters")
    if isinstance(params, dict):
        for key in ("n_ctx", "num_ctx"):
            parsed = _parse_nonneg_int(params.get(key))
            if parsed is not None:
                return parsed

    return 0


def compact_json_schema(schema: dict[str, Any] | Any) -> str:
    """Serialize a JSON schema canonically with sorted keys and minimal separators."""
    target = schema
    if isinstance(schema, str):
        try:
            target = json.loads(schema)
        except Exception:
            return schema
    return json.dumps(target, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def build_prefix_stable_prompt(
    role_instruction: str = "",
    static_context: str = "",
    prior_step_digest: str = "",
    dynamic_task: str = "",
    output_directive: str = "",
) -> tuple[str, int]:
    """Assemble prompt sections in cache-friendly prefix order and return static prefix length."""
    ordered = (
        role_instruction,
        static_context,
        prior_step_digest,
        dynamic_task,
        output_directive,
    )
    parts = [p for p in ordered if p]
    prompt = "\n\n".join(parts)

    static_parts = [p for p in (role_instruction, static_context) if p]
    static_prefix = "\n\n".join(static_parts)
    return prompt, len(static_prefix)


def skeletonize_python_ast(source: str, focus_symbols: set[str] | None = None) -> str:
    """Collapse non-focused Python function/method bodies to `...`, returning source on anomaly."""
    if not source or not source.strip():
        return source

    focus = focus_symbols or set()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError, TypeError):
        return source

    lines = source.splitlines(keepends=True)
    replacements: list[tuple[int, int, str]] = []

    def _visit(node: ast.AST, class_stack: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                _visit(child, [*class_stack, child.name])
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = ".".join([*class_stack, child.name]) if class_stack else child.name
                is_focused = (
                    child.name in focus
                    or qualname in focus
                    or any(cls_name in focus for cls_name in class_stack)
                )
                if is_focused:
                    _visit(child, class_stack)
                    continue

                if not child.body:
                    continue
                first_stmt = child.body[0]
                last_stmt = child.body[-1]
                start_line = first_stmt.lineno
                end_line = getattr(child, "end_lineno", None) or getattr(
                    last_stmt, "end_lineno", None
                )
                if (
                    end_line is None
                    or start_line <= child.lineno
                    or end_line < start_line
                    or start_line > len(lines)
                ):
                    continue

                # Skip bodies that are already a single `...` or `pass` statement.
                if (
                    len(child.body) == 1
                    and isinstance(first_stmt, ast.Expr)
                    and isinstance(first_stmt.value, ast.Constant)
                    and first_stmt.value.value is Ellipsis
                ):
                    continue

                body_line = lines[start_line - 1]
                indent = body_line[: len(body_line) - len(body_line.lstrip(" \t"))]
                if not indent:
                    indent = " " * max(1, first_stmt.col_offset)
                line_ending = "\n"
                if lines[min(end_line, len(lines)) - 1].endswith("\r\n"):
                    line_ending = "\r\n"
                replacements.append((start_line, min(end_line, len(lines)), f"{indent}...{line_ending}"))

    _visit(tree, [])
    if not replacements:
        return source

    replacements.sort(key=lambda item: item[0], reverse=True)
    new_lines = list(lines)
    for start_line, end_line, stub in replacements:
        new_lines[start_line - 1 : end_line] = [stub]

    result = "".join(new_lines)
    try:
        ast.parse(result)
    except (SyntaxError, ValueError, RecursionError, MemoryError, TypeError):
        return source
    return result


def skeletonize_brace_language(source: str, focus_symbols: set[str] | None = None) -> str:
    """Collapse non-focused brace-language bodies, returning source on any brace/parse anomaly."""
    if not source or not source.strip():
        return source

    focus = focus_symbols or set()
    n = len(source)
    depth = 0
    state = "NORMAL"
    collapse_spans: list[tuple[int, int]] = []
    active_collapse_depth: int | None = None
    active_collapse_start: int = -1
    last_boundary = 0

    i = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if state == "LINE_COMMENT":
            if ch == "\n":
                state = "NORMAL"
                last_boundary = i + 1
            i += 1
            continue

        if state == "BLOCK_COMMENT":
            if ch == "*" and nxt == "/":
                state = "NORMAL"
                i += 2
                continue
            i += 1
            continue

        if state in ("STRING_DQ", "STRING_SQ", "STRING_BT"):
            if ch == "\\":
                i += 2
                continue
            quote = '"' if state == "STRING_DQ" else ("'" if state == "STRING_SQ" else "`")
            if ch == quote:
                state = "NORMAL"
            i += 1
            continue

        # NORMAL state
        if ch == "/" and nxt == "/":
            state = "LINE_COMMENT"
            i += 2
            continue
        if ch == "/" and nxt == "*":
            state = "BLOCK_COMMENT"
            i += 2
            continue
        if ch == '"':
            state = "STRING_DQ"
            i += 1
            continue
        if ch == "'":
            state = "STRING_SQ"
            i += 1
            continue
        if ch == "`":
            state = "STRING_BT"
            i += 1
            continue

        if ch in (";", "\n") and active_collapse_depth is None:
            if ch == ";":
                last_boundary = i + 1
        elif ch == "{":
            if active_collapse_depth is None and depth in (0, 1):
                header = source[last_boundary:i]
                idents = _IDENT_RE.findall(header)
                is_container = any(tok in _BRACE_CONTAINER_KEYWORDS for tok in idents)
                is_focused = bool(focus and any(tok in focus for tok in idents))
                if not is_container and not is_focused and idents:
                    active_collapse_depth = depth + 1
                    active_collapse_start = i
            depth += 1
            if active_collapse_depth is None:
                last_boundary = i + 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return source
            if active_collapse_depth is not None and depth == active_collapse_depth - 1:
                body = source[active_collapse_start + 1 : i]
                if "\n" in body or len(body.strip()) > 24:
                    collapse_spans.append((active_collapse_start, i))
                active_collapse_depth = None
                active_collapse_start = -1
            if active_collapse_depth is None:
                last_boundary = i + 1

        i += 1

    if depth != 0 or state in ("STRING_DQ", "STRING_SQ", "BLOCK_COMMENT"):
        return source

    if not collapse_spans:
        return source

    parts: list[str] = []
    cursor = 0
    for start_idx, end_idx in collapse_spans:
        parts.append(source[cursor:start_idx])
        parts.append("{ /* ... */ }")
        cursor = end_idx + 1
    parts.append(source[cursor:])
    return "".join(parts)


def _deduplicate_blocks(text: str, min_chars: int = _MIN_DEDUP_BLOCK_CHARS) -> str:
    """Replace repeated paragraph/code blocks >= min_chars with a compact reference."""
    blocks = text.split("\n\n")
    if len(blocks) < 2:
        return text

    seen: dict[str, int] = {}
    out: list[str] = []
    changed = False
    for idx, block in enumerate(blocks):
        normalized = block.strip()
        if len(normalized) >= min_chars:
            digest = hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()[:8]
            if digest in seen:
                out.append(f"[Duplicate block omitted (hash: {digest}, {len(normalized)} chars)]")
                changed = True
                continue
            seen[digest] = idx
        out.append(block)
    return "\n\n".join(out) if changed else text


def _fold_repeated_log_lines(text: str, max_keep: int = _MAX_REPEATED_LOG_LINES) -> str:
    """Fold runs of >3 identical or timestamp-equivalent traceback/log lines."""
    lines = text.splitlines(keepends=True)
    if len(lines) <= max_keep:
        return text

    def _normalize_line(line: str) -> str:
        stripped = line.rstrip("\r\n")
        return _LOG_TIMESTAMP_RE.sub("", stripped).strip()

    out: list[str] = []
    run_lines: list[str] = []
    run_key: str | None = None
    changed = False

    def _flush_run() -> None:
        nonlocal changed
        if not run_lines:
            return
        if len(run_lines) > max_keep:
            out.extend(run_lines[:max_keep])
            folded = len(run_lines) - max_keep
            ending = "\n"
            if run_lines[-1].endswith("\r\n"):
                ending = "\r\n"
            out.append(f"... [{folded} repeated log/traceback lines folded] ...{ending}")
            changed = True
        else:
            out.extend(run_lines)

    for ln in lines:
        key = _normalize_line(ln)
        if key and key == run_key:
            run_lines.append(ln)
        else:
            _flush_run()
            run_lines = [ln]
            run_key = key if key else None
    _flush_run()

    return "".join(out) if changed else text


def _skeletonize_prompt_code(text: str, focus_symbols: set[str] | None = None) -> str:
    """Skeletonize fenced code blocks or raw source code in a prompt."""
    changed = False

    def _replace_fence(match: re.Match[str]) -> str:
        nonlocal changed
        open_fence, lang, body, close_fence = match.groups()
        lang_norm = lang.strip().lower()
        if lang_norm in _PYTHON_FENCE_LANGS:
            skel = skeletonize_python_ast(body, focus_symbols=focus_symbols)
        elif lang_norm in _BRACE_FENCE_LANGS:
            skel = skeletonize_brace_language(body, focus_symbols=focus_symbols)
        else:
            skel = body
        if skel != body:
            changed = True
        return f"{open_fence}{skel}{close_fence}"

    updated = _FENCED_CODE_RE.sub(_replace_fence, text)
    if changed:
        return updated

    # Fallback: if the prompt itself is raw Python or brace-language code
    if "def " in text or "class " in text:
        py_skel = skeletonize_python_ast(text, focus_symbols=focus_symbols)
        if py_skel != text:
            return py_skel
    if "{" in text and "}" in text:
        brace_skel = skeletonize_brace_language(text, focus_symbols=focus_symbols)
        if brace_skel != text:
            return brace_skel
    return text


def _fallback_elide_middle_out(text: str, max_tokens: int, model_id: str = "") -> tuple[str, int]:
    """Deterministic middle-out elision when SessionProjector is unavailable or needs hard clamp."""
    orig_tokens = _estimate_tokens(text, model_id=model_id)
    if max_tokens <= 0 or orig_tokens <= max_tokens:
        return text, orig_tokens

    usable_tokens = max(8, max_tokens - 16)
    char_budget = max(32, int(usable_tokens * 3.0))
    head_len = max(16, int(char_budget * 0.45))
    tail_len = max(16, char_budget - head_len)

    marker = "\n... [middle omitted to fit context budget] ...\n"
    if len(text) <= head_len + tail_len:
        head_len = max(8, len(text) // 3)
        tail_len = max(8, len(text) // 3)

    combined = f"{text[:head_len]}{marker}{text[-tail_len:]}"
    est = _estimate_tokens(combined, model_id=model_id)
    while est > max_tokens and (head_len > 8 or tail_len > 8):
        head_len = max(8, int(head_len * 0.7))
        tail_len = max(8, int(tail_len * 0.7))
        combined = f"{text[:head_len]}{marker}{text[-tail_len:]}"
        est = _estimate_tokens(combined, model_id=model_id)

    if est > max_tokens:
        hard_chars = max(1, int(max_tokens * 2.5))
        combined = text[:hard_chars]
        est = _estimate_tokens(combined, model_id=model_id)
    return combined, est


class PreDispatchBudgeter:
    """Applies deterministic compression and context-budget elision before model dispatch."""

    def __init__(self, projector: Any | None = None) -> None:
        if projector is not None:
            self._projector = projector
        elif _ProjectorCls is not None:
            self._projector = _ProjectorCls()
        else:
            self._projector = None

    def enforce_prompt_budget(
        self,
        prompt: str,
        system_prefix: str = "",
        model_cfg: dict[str, Any] | None = None,
        budget_cfg: dict[str, Any] | None = None,
        is_cloud: bool = False,
        focus_symbols: set[str] | None = None,
        model_id: str = "",
        static_prefix_chars: int | None = None,
    ) -> BudgetedPrompt:
        """Compress and elide prompt to fit within the resolved context budget."""
        if not prompt:
            return BudgetedPrompt(
                prompt="",
                system_prefix=system_prefix,
                raw_tokens=0,
                final_tokens=0,
                tokens_saved_compression=0,
                tokens_saved_elision=0,
                cacheable_prefix_ratio=0.0,
                was_compressed=False,
                was_elided=False,
            )

        raw_tokens = _estimate_tokens(prompt, model_id=model_id)
        cfg = budget_cfg if isinstance(budget_cfg, dict) else {}
        enabled = bool(cfg.get("enabled", True))
        comp_cfg = cfg.get("compression") if isinstance(cfg.get("compression"), dict) else {}

        effective_budget = self._compute_effective_budget(
            model_cfg=model_cfg,
            budget_cfg=cfg,
            is_cloud=is_cloud,
            enabled=enabled,
        )
        sys_tokens = _estimate_tokens(system_prefix, model_id=model_id) if system_prefix else 0
        prompt_budget = max(16, effective_budget - sys_tokens) if effective_budget > 0 else 0

        working = prompt
        if enabled:
            if comp_cfg.get("deduplicate_blocks", True):
                working = _deduplicate_blocks(working)
            if comp_cfg.get("fold_repeated_log_lines", True):
                working = _fold_repeated_log_lines(working)

            post_basic_tokens = _estimate_tokens(working, model_id=model_id)
            if (
                comp_cfg.get("ast_skeletonize_overflow", True)
                and prompt_budget > 0
                and post_basic_tokens > prompt_budget
            ):
                working = _skeletonize_prompt_code(working, focus_symbols=focus_symbols)

        tokens_after_compression = _estimate_tokens(working, model_id=model_id)
        tokens_saved_compression = max(0, raw_tokens - tokens_after_compression)
        was_compressed = working != prompt and tokens_saved_compression > 0

        was_elided = False
        final_prompt = working
        final_tokens = tokens_after_compression

        if enabled and prompt_budget > 0 and tokens_after_compression > prompt_budget:
            if self._projector is not None:
                final_prompt, final_tokens = self._projector.elide_middle_out(
                    working, prompt_budget, model_id=model_id
                )
            else:
                final_prompt, final_tokens = _fallback_elide_middle_out(
                    working, prompt_budget, model_id=model_id
                )
            measured = _estimate_tokens(final_prompt, model_id=model_id)
            if measured > prompt_budget:
                final_prompt, final_tokens = _fallback_elide_middle_out(
                    final_prompt, prompt_budget, model_id=model_id
                )
            else:
                final_tokens = measured
            was_elided = final_prompt != working

        tokens_saved_elision = max(0, tokens_after_compression - final_tokens)

        static_chars = (
            max(0, int(static_prefix_chars))
            if static_prefix_chars is not None
            else len(system_prefix)
        )
        cacheable_prefix_ratio = min(
            1.0,
            max(0.0, float(static_chars) / max(1.0, float(len(final_prompt)))),
        )

        return BudgetedPrompt(
            prompt=final_prompt,
            system_prefix=system_prefix,
            raw_tokens=raw_tokens,
            final_tokens=final_tokens,
            tokens_saved_compression=tokens_saved_compression,
            tokens_saved_elision=tokens_saved_elision,
            cacheable_prefix_ratio=cacheable_prefix_ratio,
            was_compressed=was_compressed,
            was_elided=was_elided,
        )

    @staticmethod
    def _compute_effective_budget(
        model_cfg: dict[str, Any] | None,
        budget_cfg: dict[str, Any],
        is_cloud: bool,
        enabled: bool,
    ) -> int:
        if not enabled:
            return 0

        model_limit = resolve_effective_context_limit(model_cfg)
        cap_key = "max_cloud_input_tokens" if is_cloud else "max_local_input_tokens"
        default_cap = 24000 if is_cloud else 0
        raw_cap = _parse_nonneg_int(budget_cfg.get(cap_key))
        cap = default_cap if raw_cap is None else raw_cap

        if model_limit > 0 and cap > 0:
            total_limit = min(model_limit, cap)
        else:
            total_limit = model_limit or cap

        if total_limit <= 0:
            return 0

        raw_reserved = _parse_nonneg_int(budget_cfg.get("reserved_output_tokens"))
        reserved = 2048 if raw_reserved is None else raw_reserved

        raw_margin = budget_cfg.get("safety_margin_ratio", 0.08)
        if isinstance(raw_margin, bool) or not isinstance(raw_margin, (int, float)):
            safety_margin = 0.08
        else:
            safety_margin = min(0.85, max(0.0, float(raw_margin)))

        effective_reserved = min(reserved, int(total_limit * 0.35))
        usable = int(total_limit * (1.0 - safety_margin)) - effective_reserved
        return max(64, usable)

    @staticmethod
    def allocate_lane_budget(
        *,
        lane_id: str = "",
        model_cfg: dict[str, Any] | None = None,
        requested_input_tokens: int = 0,
        reserved_output_tokens: int = 1024,
        safety_margin_ratio: float = 0.10,
        parallel_lanes: int = 1,
        route_profile: str = "standard",
        default_context_limit: int = 8192,
    ) -> LaneBudgetAllocation:
        """Convenience wrapper around :func:`compute_lane_budget`."""
        return compute_lane_budget(
            lane_id=lane_id,
            model_cfg=model_cfg,
            requested_input_tokens=requested_input_tokens,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin_ratio=safety_margin_ratio,
            parallel_lanes=parallel_lanes,
            route_profile=route_profile,
            default_context_limit=default_context_limit,
        )

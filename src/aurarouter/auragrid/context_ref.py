"""Compact structured context pointers for cross-node AuraGrid MAS handoffs.

Replaces multi-kilobyte raw source text in AuraGrid RPCs and WAL-replicated
events with compact pointers (`file_path`, `storage_uri` + `sha256`, 1-based
`start_line`/`end_line` slices, AST/brace `symbol` focus, or unified `diff_patch`).
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import inspect
import logging
from pathlib import Path
import threading
from typing import Any, Mapping

from aurarouter.budgeter import skeletonize_brace_language, skeletonize_python_ast

logger = logging.getLogger(__name__)

_PYTHON_EXTS = frozenset({".py", ".pyi", ".pyw"})
_BRACE_EXTS = frozenset(
    {
        ".cs",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".java",
        ".go",
        ".rs",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hpp",
        ".kt",
        ".swift",
    }
)

_CAS_CACHE_MAX_ENTRIES = 128
_CAS_CACHE_MAX_ITEM_BYTES = 512 * 1024
_cas_lru_cache: OrderedDict[str, str] = OrderedDict()
_cas_lru_lock = threading.Lock()


def _parse_optional_pos_int(val: Any) -> int | None:
    """Coerce an optional 1-based line number, clamping <= 0 to 1 and rejecting bools."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return max(1, val)
    if isinstance(val, float):
        if val != val or val in (float("inf"), float("-inf")):
            return None
        return max(1, int(val))
    if isinstance(val, str) and val.strip():
        try:
            return max(1, int(val.strip()))
        except ValueError:
            return None
    return None


def _cache_get(sha256_hex: str) -> str | None:
    key = sha256_hex.strip().lower()
    if not key:
        return None
    with _cas_lru_lock:
        val = _cas_lru_cache.get(key)
        if val is not None:
            _cas_lru_cache.move_to_end(key)
        return val


def _cache_put(sha256_hex: str, text: str) -> None:
    key = sha256_hex.strip().lower()
    if not key or len(text.encode("utf-8", errors="replace")) > _CAS_CACHE_MAX_ITEM_BYTES:
        return
    with _cas_lru_lock:
        _cas_lru_cache[key] = text
        _cas_lru_cache.move_to_end(key)
        while len(_cas_lru_cache) > _CAS_CACHE_MAX_ENTRIES:
            _cas_lru_cache.popitem(last=False)


def clear_context_ref_cache() -> None:
    """Clear the in-process SHA-256 context payload LRU cache."""
    with _cas_lru_lock:
        _cas_lru_cache.clear()


@dataclass(frozen=True)
class ContextRef:
    """Compact cross-node / inter-agent artifact pointer (~40-80 tokens vs 10k+ raw text)."""

    file_path: str = ""
    storage_uri: str = ""
    sha256: str = ""
    start_line: int | None = None
    end_line: int | None = None
    symbol: str = ""
    diff_patch: str = ""

    def __post_init__(self) -> None:
        s_line = _parse_optional_pos_int(self.start_line)
        e_line = _parse_optional_pos_int(self.end_line)
        if s_line is not None and e_line is not None and e_line < s_line:
            e_line = s_line
        object.__setattr__(self, "start_line", s_line)
        object.__setattr__(self, "end_line", e_line)
        object.__setattr__(self, "file_path", str(self.file_path or ""))
        object.__setattr__(self, "storage_uri", str(self.storage_uri or ""))
        object.__setattr__(self, "sha256", str(self.sha256 or "").strip().lower())
        object.__setattr__(self, "symbol", str(self.symbol or "").strip())
        object.__setattr__(self, "diff_patch", str(self.diff_patch or ""))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | "ContextRef") -> "ContextRef":
        """Construct a validated ContextRef from a mapping or existing ContextRef."""
        if isinstance(data, ContextRef):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected ContextRef or mapping, got {type(data).__name__}")
        return cls(
            file_path=str(data.get("file_path", "") or ""),
            storage_uri=str(data.get("storage_uri", "") or ""),
            sha256=str(data.get("sha256", "") or ""),
            start_line=_parse_optional_pos_int(data.get("start_line")),
            end_line=_parse_optional_pos_int(data.get("end_line")),
            symbol=str(data.get("symbol", "") or ""),
            diff_patch=str(data.get("diff_patch", "") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize non-empty fields to a compact JSON-ready dictionary."""
        out: dict[str, Any] = {}
        if self.file_path:
            out["file_path"] = self.file_path
        if self.storage_uri:
            out["storage_uri"] = self.storage_uri
        if self.sha256:
            out["sha256"] = self.sha256
        if self.start_line is not None:
            out["start_line"] = self.start_line
        if self.end_line is not None:
            out["end_line"] = self.end_line
        if self.symbol:
            out["symbol"] = self.symbol
        if self.diff_patch:
            out["diff_patch"] = self.diff_patch
        return out


def _verify_and_decode_bytes(raw_data: bytes | str, expected_sha256: str, source_label: str) -> str:
    """Verify SHA-256 digest when provided and decode raw bytes/text safely."""
    if isinstance(raw_data, str):
        raw_bytes = raw_data.encode("utf-8")
        decoded = raw_data
    else:
        raw_bytes = bytes(raw_data)
        decoded = raw_bytes.decode("utf-8", errors="replace")

    actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
    if expected_sha256:
        expected_norm = expected_sha256.strip().lower()
        if actual_sha != expected_norm:
            raise ValueError(
                f"ContextRef SHA-256 mismatch for {source_label}: "
                f"expected {expected_norm}, got {actual_sha}"
            )
    _cache_put(actual_sha, decoded)
    return decoded


def _apply_slice_and_symbol(source_text: str, ref: ContextRef) -> str:
    """Apply clamped 1-based line slicing and optional AST/brace symbol skeletonization."""
    if not source_text:
        return ""

    working = source_text
    if ref.start_line is not None or ref.end_line is not None:
        lines = working.splitlines(keepends=True)
        if lines:
            start_idx = max(1, ref.start_line if ref.start_line is not None else 1)
            end_idx = max(start_idx, ref.end_line if ref.end_line is not None else len(lines))
            clamped_start = min(start_idx, len(lines))
            clamped_end = min(end_idx, len(lines))
            working = "".join(lines[clamped_start - 1 : clamped_end])

    if ref.symbol:
        focus_set = {ref.symbol}
        ext = Path(ref.file_path).suffix.lower() if ref.file_path else ""
        if ext in _PYTHON_EXTS:
            working = skeletonize_python_ast(working, focus_symbols=focus_set)
        elif ext in _BRACE_EXTS:
            working = skeletonize_brace_language(working, focus_symbols=focus_set)
        else:
            py_skel = skeletonize_python_ast(working, focus_symbols=focus_set)
            if py_skel != working:
                working = py_skel
            elif "{" in working and "}" in working:
                working = skeletonize_brace_language(working, focus_symbols=focus_set)

    return working


async def resolve_context_payload(
    file_context: str = "",
    context_ref: Mapping[str, Any] | ContextRef | None = None,
    storage_client: Any | None = None,
) -> tuple[str, frozenset[str]]:
    """Resolve inline `file_context` or a structured `ContextRef` into `(resolved_text, focus_symbols)`.

    - Checks the bounded SHA-256 LRU cache before hitting AuraGrid CAS IPC or disk.
    - Verifies `sha256` integrity (raising `ValueError` on mismatch).
    - On missing/unreachable `storage_uri` or `file_path` in DDIL/split-brain mode,
      falls back to non-empty `file_context` if provided, or raises `FileNotFoundError`.
    """
    if context_ref is None:
        return (file_context or "", frozenset())

    ref = ContextRef.from_mapping(context_ref)
    focus_symbols: frozenset[str] = frozenset({ref.symbol}) if ref.symbol else frozenset()

    raw_text: str | None = None
    if ref.sha256 and (ref.storage_uri or ref.file_path):
        raw_text = _cache_get(ref.sha256)

    if raw_text is None and ref.storage_uri:
        if storage_client is None:
            if file_context:
                logger.warning(
                    "Grid storage_client unavailable for %s; falling back to inline file_context",
                    ref.storage_uri,
                )
                raw_text = file_context
            else:
                raise FileNotFoundError(
                    f"Grid storage_client is required to resolve storage_uri: {ref.storage_uri}"
                )
        else:
            try:
                read_call = storage_client.read(ref.storage_uri)
                raw_blob = await read_call if inspect.isawaitable(read_call) else read_call
            except Exception as exc:
                if file_context:
                    logger.warning(
                        "Failed reading CAS blob %s (%s); falling back to inline file_context",
                        ref.storage_uri,
                        exc,
                    )
                    raw_text = file_context
                else:
                    raise FileNotFoundError(
                        f"Grid CAS blob unreachable at {ref.storage_uri}: {exc}"
                    ) from exc
            else:
                if raw_blob is None:
                    if file_context:
                        raw_text = file_context
                    else:
                        raise FileNotFoundError(f"Grid blob not found at {ref.storage_uri}")
                else:
                    raw_text = _verify_and_decode_bytes(raw_blob, ref.sha256, ref.storage_uri)

    if raw_text is None and ref.file_path:
        path_obj = Path(ref.file_path)
        try:
            raw_bytes = await asyncio.to_thread(path_obj.read_bytes)
        except OSError as exc:
            if file_context:
                logger.warning(
                    "ContextRef file %s unavailable (%s); falling back to inline file_context",
                    ref.file_path,
                    exc,
                )
                raw_text = file_context
            else:
                raise FileNotFoundError(f"ContextRef file not found: {ref.file_path}") from exc
        else:
            raw_text = _verify_and_decode_bytes(raw_bytes, ref.sha256, ref.file_path)

    sliced = _apply_slice_and_symbol(raw_text, ref) if raw_text is not None else ""

    if ref.diff_patch:
        if sliced:
            resolved = f"{sliced.rstrip()}\n\nDIFF PATCH:\n{ref.diff_patch}"
        elif file_context:
            resolved = f"{file_context.rstrip()}\n\nDIFF PATCH:\n{ref.diff_patch}"
        else:
            resolved = ref.diff_patch
    elif raw_text is not None:
        resolved = sliced
    else:
        resolved = file_context or ""

    return (resolved, focus_symbols)

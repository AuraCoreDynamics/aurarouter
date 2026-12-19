"""Shared base class and helpers for native in-process cloud providers."""

from __future__ import annotations

import base64
import math
import re
from collections.abc import Mapping
from typing import Any

from aurarouter.providers.base import BaseProvider
from aurarouter.ratelimit.models import RateLimitSnapshot
from aurarouter.ratelimit.parsers import parse_rate_limit_headers

_RATELIMIT_HEADER_PREFIXES = (
    "x-ratelimit-",
    "anthropic-ratelimit-",
    "ratelimit",
    "retry-after",
)

_DATA_URI_RE = re.compile(
    r"^data:(?P<media_type>[^;,]+)?(?:;base64)?,(?P<data>.*)$",
    re.DOTALL | re.IGNORECASE,
)


def clamp_non_negative_int(value: Any) -> int:
    """Coerce a numeric value to a non-negative integer, returning ``0`` on failure."""
    if value is None or isinstance(value, bool):
        return 0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(numeric):
        return 0
    return max(0, int(numeric))


def guard_retry_after(value: Any) -> float | None:
    """Return a finite non-negative float duration in seconds, or ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return max(0.0, numeric)


def filter_ratelimit_headers(headers: Mapping[str, Any] | None) -> dict[str, str]:
    """Extract lowercase rate-limit and retry headers from an HTTP response mapping."""
    if not headers:
        return {}
    filtered: dict[str, str] = {}
    for key, value in headers.items():
        if key is None or value is None:
            continue
        key_lower = str(key).lower().strip()
        if any(key_lower.startswith(prefix) for prefix in _RATELIMIT_HEADER_PREFIXES):
            filtered[key_lower] = str(value).strip()
    return filtered


def normalize_image_blocks(
    images: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Normalize image dicts into ``{"data": str, "media_type": str}`` base64 blocks.

    Accepts dicts containing any of:
    - ``data`` (raw base64 string, bytes, or ``data:<mime>;base64,...`` URI)
    - ``url`` (``data:<mime>;base64,...`` URI; remote URLs are preserved under ``url``)
    - ``media_type`` / ``mime_type`` (defaults to ``image/png`` when omitted)
    """
    if not images:
        return []

    normalized: list[dict[str, Any]] = []
    for item in images:
        if not isinstance(item, Mapping):
            continue

        media_type = str(
            item.get("media_type") or item.get("mime_type") or "image/png"
        ).strip() or "image/png"

        raw_data = item.get("data")
        if isinstance(raw_data, (bytes, bytearray)):
            encoded = base64.b64encode(bytes(raw_data)).decode("ascii")
            normalized.append({"data": encoded, "media_type": media_type})
            continue

        if isinstance(raw_data, str) and raw_data.strip():
            text = raw_data.strip()
            match = _DATA_URI_RE.match(text)
            if match:
                parsed_mime = (match.group("media_type") or "").strip()
                if parsed_mime:
                    media_type = parsed_mime
                text = match.group("data").strip()
            normalized.append({"data": text, "media_type": media_type})
            continue

        raw_url = item.get("url")
        if isinstance(raw_url, str) and raw_url.strip():
            url_text = raw_url.strip()
            match = _DATA_URI_RE.match(url_text)
            if match:
                parsed_mime = (match.group("media_type") or "").strip()
                if parsed_mime:
                    media_type = parsed_mime
                normalized.append(
                    {"data": match.group("data").strip(), "media_type": media_type}
                )
            else:
                normalized.append({"url": url_text, "media_type": media_type})

    return normalized


class CloudProviderBase(BaseProvider):
    """Base class for native in-process first-party cloud LLM providers."""

    provider_name: str = ""
    install_extra: str = ""

    def __init__(self, model_config: dict[str, Any]):
        super().__init__(model_config)
        self.model_name: str = str(model_config.get("model_name", ""))
        self.timeout: float = self._resolve_timeout(model_config.get("timeout", 120.0))

    @staticmethod
    def _resolve_timeout(value: Any, default: float = 120.0) -> float:
        guarded = guard_retry_after(value)
        if guarded is None or guarded <= 0.0:
            return default
        return guarded

    def _require_sdk(self, module_name: str, extra: str | None = None) -> Any:
        """Lazily import a vendor SDK module or raise a clear ``ImportError``."""
        import importlib

        target_extra = extra or self.install_extra or self.provider_name or module_name
        try:
            return importlib.import_module(module_name)
        except ImportError as exc:
            raise ImportError(
                f"{self.__class__.__name__} requires the optional dependency "
                f"'{module_name}'. Install it with: pip install aurarouter[{target_extra}]"
            ) from exc

    def _resolve_prompt_cache_key(self, prompt_cache_key: str | None = None) -> str | None:
        if prompt_cache_key is not None:
            cleaned = str(prompt_cache_key).strip()
            return cleaned or None
        cfg_key = self.config.get("prompt_cache_key")
        if cfg_key is not None:
            cleaned = str(cfg_key).strip()
            return cleaned or None
        return None

    def _build_rate_limit_snapshot(
        self,
        headers: Mapping[str, Any] | None,
        error_body: dict[str, Any] | str | None = None,
    ) -> RateLimitSnapshot | None:
        filtered = filter_ratelimit_headers(headers)
        if not filtered and not error_body:
            return None
        snapshot = parse_rate_limit_headers(
            filtered,
            error_body=error_body,
            provider=self.provider_name,
        )
        # Ensure any parsed durations are finite and non-negative.
        return RateLimitSnapshot(
            rpm_limit=snapshot.rpm_limit,
            rpm_remaining=snapshot.rpm_remaining,
            rpm_reset_s=guard_retry_after(snapshot.rpm_reset_s),
            itpm_limit=snapshot.itpm_limit,
            itpm_remaining=snapshot.itpm_remaining,
            itpm_reset_s=guard_retry_after(snapshot.itpm_reset_s),
            otpm_limit=snapshot.otpm_limit,
            otpm_remaining=snapshot.otpm_remaining,
            otpm_reset_s=guard_retry_after(snapshot.otpm_reset_s),
            retry_after_s=guard_retry_after(snapshot.retry_after_s),
            is_daily_quota=snapshot.is_daily_quota,
            slot_utilization=snapshot.slot_utilization,
            kv_cache_utilization=snapshot.kv_cache_utilization,
            requests_waiting=snapshot.requests_waiting,
        )

    @staticmethod
    def filter_ratelimit_headers(headers: Mapping[str, Any] | None) -> dict[str, str]:
        return filter_ratelimit_headers(headers)

    @staticmethod
    def normalize_image_blocks(
        images: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        return normalize_image_blocks(images)

    @staticmethod
    def clamp_non_negative_int(value: Any) -> int:
        return clamp_non_negative_int(value)

    @staticmethod
    def guard_retry_after(value: Any) -> float | None:
        return guard_retry_after(value)

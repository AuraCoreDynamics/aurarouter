"""Native in-process Google Gemini provider."""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

from aurarouter.errors import (
    ContextLengthExceededError,
    ProviderTransientError,
    RateLimitExceededError,
)
from aurarouter.providers.base import resolve_secret_value
from aurarouter.providers.cloud_base import (
    CloudProviderBase,
    clamp_non_negative_int,
    filter_ratelimit_headers,
    guard_retry_after,
    normalize_image_blocks,
)
from aurarouter.ratelimit.models import RateLimitSnapshot
from aurarouter.ratelimit.parsers import parse_duration_string, parse_gemini_error_details
from aurarouter.savings.models import GenerateResult

_DEFAULT_MODEL = "gemini-2.5-flash"

_GEMINI_CTX_KEYWORDS = (
    "exceeds the maximum number of tokens",
    "input token count",
    "token count exceeds",
    "too many tokens",
    "context length",
    "input token limit",
)

_GEMINI_QUOTA_SIGNALS = (
    "QUOTAFAILURE",
    "RATELIMITEXCEEDED",
    "RATE_LIMIT_EXCEEDED",
    "USER_RATE_LIMIT_EXCEEDED",
    "QUOTA EXCEEDED",
    "QUOTA_EXCEEDED",
)

_RETRY_DELAY_SEARCH_RE = re.compile(
    r"retryDelay['\"]?\s*:\s*['\"]([^'\"]+)['\"]"
)


def _has_quota_detail_signal(details: Any) -> bool:
    if details is None:
        return False
    detail_str = str(details).upper()
    return any(sig in detail_str for sig in _GEMINI_QUOTA_SIGNALS)


def _extract_gemini_parts(
    content: Any, images: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    extra_images: list[dict[str, Any]] = list(images) if images else []

    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                parts.append({"text": str(block)})
                continue
            btype = block.get("type")
            if btype == "text":
                text_val = str(block.get("text", ""))
                if text_val:
                    parts.append({"text": text_val})
            elif btype in ("image_url", "input_image"):
                url_obj = block.get("image_url", {})
                url_str = (
                    url_obj.get("url", "")
                    if isinstance(url_obj, dict)
                    else str(url_obj)
                )
                if url_str:
                    extra_images.append({"url": url_str})
    else:
        text_val = str(content or "")
        if text_val or not extra_images:
            parts.append({"text": text_val})

    for block in normalize_image_blocks(extra_images):
        b64 = block.get("data")
        if b64:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": block.get("media_type", "image/png"),
                        "data": str(b64),
                    }
                }
            )

    return parts or [{"text": ""}]


def _extract_system_text(content: Any) -> str:
    if isinstance(content, list):
        chunks: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_val = str(block.get("text", ""))
                    if text_val:
                        chunks.append(text_val)
            else:
                chunks.append(str(block))
        return "\n".join(chunks)
    return str(content or "")


def _build_generation_config(
    json_mode: bool = False,
    response_schema: dict[str, Any] | None = None,
    system_instruction: str = "",
) -> dict[str, Any] | None:
    config: dict[str, Any] = {}
    if system_instruction:
        config["system_instruction"] = system_instruction
    if response_schema is not None:
        config["response_mime_type"] = "application/json"
        config["response_json_schema"] = response_schema
    elif json_mode:
        config["response_mime_type"] = "application/json"
    return config if config else None


def _extract_sdk_headers(response: Any) -> dict[str, str]:
    sdk_resp = getattr(response, "sdk_http_response", None)
    return filter_ratelimit_headers(getattr(sdk_resp, "headers", None))


def _extract_finish_reason(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return None
    first = candidates[0]
    reason = getattr(first, "finish_reason", None)
    if reason is None:
        return None
    return str(reason)


class GeminiProvider(CloudProviderBase):
    """Native in-process provider backed by the lazy-imported ``google.genai`` SDK."""

    provider_name = "gemini"
    install_extra = "gemini"

    def __init__(self, model_config: dict[str, Any]):
        super().__init__(model_config)
        if not self.model_name:
            self.model_name = _DEFAULT_MODEL
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        genai_mod = self._require_sdk("google.genai", extra="gemini")
        api_key = (
            self.resolve_api_key()
            or resolve_secret_value("GEMINI_API_KEY")
            or resolve_secret_value("GOOGLE_API_KEY")
        )
        if not api_key:
            raise ValueError(
                "Gemini API key is required. Set api_key/env_key in model config "
                "or set GEMINI_API_KEY / GOOGLE_API_KEY."
            )

        self._client = genai_mod.Client(api_key=api_key)
        return self._client

    def _extract_rate_snapshot(self, exc: Exception) -> RateLimitSnapshot | None:
        resp = getattr(exc, "response", None)
        headers = filter_ratelimit_headers(getattr(resp, "headers", None))
        details = getattr(exc, "details", None)
        parsed: dict[str, Any] = {}

        if isinstance(details, dict):
            parsed.update(parse_gemini_error_details(details))
        elif isinstance(details, list):
            parsed.update(parse_gemini_error_details({"error": {"details": details}}))

        msg = str(exc)
        is_daily = bool(parsed.get("is_daily_quota", False))
        retry_after_s = guard_retry_after(parsed.get("retry_after_s"))

        if not is_daily and ("PerDay" in msg or "per_day" in msg.lower()):
            is_daily = True
        if retry_after_s is None:
            match = _RETRY_DELAY_SEARCH_RE.search(msg)
            if match:
                retry_after_s = guard_retry_after(parse_duration_string(match.group(1)))
        if is_daily and retry_after_s is None:
            retry_after_s = 3600.0

        base_snapshot = self._build_rate_limit_snapshot(
            headers,
            error_body=details if isinstance(details, dict) else None,
        )
        if base_snapshot is None and retry_after_s is None and not is_daily:
            return None

        return RateLimitSnapshot(
            rpm_limit=base_snapshot.rpm_limit if base_snapshot else None,
            rpm_remaining=base_snapshot.rpm_remaining if base_snapshot else None,
            rpm_reset_s=base_snapshot.rpm_reset_s if base_snapshot else None,
            itpm_limit=base_snapshot.itpm_limit if base_snapshot else None,
            itpm_remaining=base_snapshot.itpm_remaining if base_snapshot else None,
            itpm_reset_s=base_snapshot.itpm_reset_s if base_snapshot else None,
            otpm_limit=base_snapshot.otpm_limit if base_snapshot else None,
            otpm_remaining=base_snapshot.otpm_remaining if base_snapshot else None,
            otpm_reset_s=base_snapshot.otpm_reset_s if base_snapshot else None,
            retry_after_s=(
                retry_after_s
                if retry_after_s is not None
                else (base_snapshot.retry_after_s if base_snapshot else None)
            ),
            is_daily_quota=is_daily or bool(base_snapshot and base_snapshot.is_daily_quota),
        )

    def _map_sdk_error(self, exc: Exception) -> Exception:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        status_str = str(getattr(exc, "status", "") or "").upper()
        details = getattr(exc, "details", None)
        msg = str(exc)
        upper = msg.upper()

        if (
            code == 429
            or "RESOURCE_EXHAUSTED" in status_str
            or "RESOURCE_EXHAUSTED" in upper
            or any(sig in upper for sig in _GEMINI_QUOTA_SIGNALS)
            or _has_quota_detail_signal(details)
        ):
            snapshot = self._extract_rate_snapshot(exc)
            return RateLimitExceededError(
                msg,
                snapshot=snapshot,
                provider=self.provider_name,
                model_id=self.model_name,
                retry_after_s=snapshot.retry_after_s if snapshot else None,
            )

        if code in (400, 413) or "INVALID_ARGUMENT" in status_str:
            lower = msg.lower()
            if any(kw in lower for kw in _GEMINI_CTX_KEYWORDS):
                return ContextLengthExceededError(
                    msg,
                    provider=self.provider_name,
                    model_id=self.model_name,
                )

        if (
            (isinstance(code, int) and code >= 500)
            or "UNAVAILABLE" in status_str
            or "INTERNAL" in status_str
        ):
            return ProviderTransientError(
                msg,
                status_code=code if isinstance(code, int) else 503,
                provider=self.provider_name,
                model_id=self.model_name,
            )

        return exc

    def _build_result(
        self,
        response: Any,
        elapsed: float,
        raw_headers: dict[str, str],
        text_override: str | None = None,
    ) -> GenerateResult:
        usage_meta = getattr(response, "usage_metadata", None)
        text = (getattr(response, "text", None) or "") if text_override is None else text_override
        snapshot = self._build_rate_limit_snapshot(raw_headers)
        return GenerateResult(
            text=text,
            input_tokens=clamp_non_negative_int(
                getattr(usage_meta, "prompt_token_count", 0)
            ),
            output_tokens=clamp_non_negative_int(
                getattr(usage_meta, "candidates_token_count", 0)
            ),
            cached_input_tokens=clamp_non_negative_int(
                getattr(usage_meta, "cached_content_token_count", 0)
            ),
            cache_creation_tokens=0,
            reasoning_tokens=clamp_non_negative_int(
                getattr(usage_meta, "thoughts_token_count", 0)
            ),
            model_id=self.model_name,
            provider=self.provider_name,
            context_limit=self.get_context_limit(),
            finish_reason=_extract_finish_reason(response),
            rate_limit=snapshot,
            ttft_s=guard_retry_after(elapsed),
        )

    def _invoke(
        self,
        contents: Any,
        generation_config: dict[str, Any] | None,
    ) -> GenerateResult:
        client = self._get_client()
        t0 = time.monotonic()
        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=generation_config,
            )
        except Exception as exc:
            mapped = self._map_sdk_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc
        elapsed = time.monotonic() - t0
        return self._build_result(response, elapsed, _extract_sdk_headers(response))

    def generate(
        self,
        prompt: str,
        json_mode: bool = False,
        response_schema: dict | None = None,
        return_tokens: bool = False,
        images: list[dict] | None = None,
        prompt_cache_key: str | None = None,
    ) -> str:
        result = self.generate_with_usage(
            prompt,
            json_mode=json_mode,
            response_schema=response_schema,
            return_tokens=return_tokens,
            images=images,
            prompt_cache_key=prompt_cache_key,
        )
        return result.text

    def generate_with_usage(
        self,
        prompt: str,
        json_mode: bool = False,
        response_schema: dict | None = None,
        return_tokens: bool = False,
        images: list[dict] | None = None,
        prompt_cache_key: str | None = None,
    ) -> GenerateResult:
        _ = (return_tokens, self._resolve_prompt_cache_key(prompt_cache_key))
        generation_config = _build_generation_config(
            json_mode=json_mode,
            response_schema=response_schema,
        )
        contents: Any = (
            [{"role": "user", "parts": _extract_gemini_parts(prompt, images)}]
            if images
            else prompt
        )
        return self._invoke(contents, generation_config)

    def generate_with_history(
        self,
        messages: list[dict],
        system_prompt: str = "",
        json_mode: bool = False,
        return_tokens: bool = False,
        response_schema: dict | None = None,
        prompt_cache_key: str | None = None,
    ) -> GenerateResult:
        _ = (return_tokens, self._resolve_prompt_cache_key(prompt_cache_key))
        system_parts: list[str] = []
        if system_prompt:
            system_parts.append(system_prompt)

        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                sys_text = _extract_system_text(msg.get("content", ""))
                if sys_text:
                    system_parts.append(sys_text)
                continue
            if role == "assistant":
                role = "model"

            raw_content = msg.get("content", "")
            msg_images = msg.get("images")
            if msg_images or isinstance(raw_content, list):
                parts = _extract_gemini_parts(raw_content, msg_images)
            else:
                parts = [{"text": str(raw_content or "")}]

            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": list(parts)})

        generation_config = _build_generation_config(
            json_mode=json_mode,
            response_schema=response_schema,
            system_instruction="\n\n".join(system_parts),
        )
        return self._invoke(contents, generation_config)

    def generate_stream_sync(
        self,
        prompt: str,
        json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
        prompt_cache_key: str | None = None,
    ) -> Iterator[str]:
        _ = self._resolve_prompt_cache_key(prompt_cache_key)
        client = self._get_client()
        generation_config = _build_generation_config(
            json_mode=json_mode,
            response_schema=response_schema,
        )
        contents: Any = (
            [{"role": "user", "parts": _extract_gemini_parts(prompt, images)}]
            if images
            else prompt
        )
        t0 = time.monotonic()
        ttft_s: float | None = None
        chunks: list[str] = []
        last_chunk: Any | None = None

        try:
            stream = client.models.generate_content_stream(
                model=self.model_name,
                contents=contents,
                config=generation_config,
            )
            for chunk in stream:
                last_chunk = chunk
                piece = getattr(chunk, "text", None) or ""
                if not piece:
                    continue
                if ttft_s is None:
                    ttft_s = time.monotonic() - t0
                chunks.append(piece)
                yield piece
        except Exception as exc:
            mapped = self._map_sdk_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc

        elapsed = time.monotonic() - t0 if ttft_s is None else ttft_s
        if last_chunk is not None:
            result = self._build_result(
                last_chunk,
                elapsed,
                _extract_sdk_headers(last_chunk),
                text_override="".join(chunks),
            )
        else:
            result = GenerateResult(
                text="".join(chunks),
                model_id=self.model_name,
                provider=self.provider_name,
                context_limit=self.get_context_limit(),
                ttft_s=guard_retry_after(elapsed),
            )
        self._record_stream_result(result, simulated_stream=False)

    async def generate_stream(
        self,
        prompt: str,
        json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
        prompt_cache_key: str | None = None,
    ) -> AsyncIterator[str]:
        for chunk in self.generate_stream_sync(
            prompt,
            json_mode=json_mode,
            response_schema=response_schema,
            images=images,
            prompt_cache_key=prompt_cache_key,
        ):
            yield chunk

    def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()
        super().close()

"""Native in-process Anthropic Claude provider."""

from __future__ import annotations

import json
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
from aurarouter.savings.models import GenerateResult

_CACHE_CONTROL_CHAR_THRESHOLD = 4096

_CLAUDE_CTX_KEYWORDS = (
    "prompt is too long",
    "too many tokens",
    "context_length",
    "maximum context",
    "context window",
)

_DEFAULT_MODEL = "claude-sonnet-4-20250514"
_DEFAULT_MAX_TOKENS = 4096


def _extract_claude_image(img: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a normalized or raw image dict into an Anthropic ``image`` block."""
    normalized = normalize_image_blocks([img])
    if not normalized:
        return None
    block = normalized[0]
    b64_data = block.get("data")
    if not b64_data:
        return None
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": block.get("media_type", "image/png"),
            "data": str(b64_data),
        },
    }


def _format_claude_content(
    content: Any, images: list[dict[str, Any]] | None = None
) -> Any:
    """Return a plain string for text-only input or Anthropic content blocks."""
    if not images and not isinstance(content, list):
        return "" if content is None else str(content)

    blocks: list[dict[str, Any]] = []
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                blocks.append({"type": "text", "text": str(item)})
                continue
            itype = item.get("type")
            if itype == "text":
                blocks.append({"type": "text", "text": str(item.get("text", ""))})
            elif itype in ("image_url", "input_image"):
                url_obj = item.get("image_url", {})
                url_str = (
                    url_obj.get("url", "")
                    if isinstance(url_obj, dict)
                    else str(url_obj)
                )
                img_block = _extract_claude_image({"url": url_str})
                if img_block is not None:
                    blocks.append(img_block)
            elif itype == "image":
                blocks.append(item)
    elif content:
        blocks.append({"type": "text", "text": str(content)})

    for img in images or []:
        if isinstance(img, dict):
            img_block = _extract_claude_image(img)
            if img_block is not None:
                blocks.append(img_block)

    return blocks if blocks else ""


def _build_system_param(system_text: str) -> str | list[dict[str, Any]]:
    """Apply ephemeral prompt caching on system prompts >= 4,096 chars."""
    if len(system_text) >= _CACHE_CONTROL_CHAR_THRESHOLD:
        return [
            {
                "type": "text",
                "text": system_text,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    return system_text


def _extract_reasoning_tokens(usage: Any) -> int:
    """Extract non-negative reasoning/thinking token counts when present."""
    if usage is None:
        return 0
    direct = getattr(usage, "reasoning_tokens", None)
    if direct is not None:
        return clamp_non_negative_int(direct)
    thinking = getattr(usage, "thinking_tokens", None)
    if thinking is not None:
        return clamp_non_negative_int(thinking)
    details = getattr(usage, "output_tokens_details", None)
    if details is not None:
        return clamp_non_negative_int(getattr(details, "reasoning_tokens", 0))
    return 0


def _extract_text(response: Any) -> str:
    """Concatenate text blocks from an Anthropic message response."""
    parts: list[str] = []
    for block in getattr(response, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(str(text))
    return "".join(parts)


class ClaudeProvider(CloudProviderBase):
    """Native in-process provider backed by the lazy-imported ``anthropic`` SDK."""

    provider_name = "claude"
    install_extra = "claude"

    def __init__(self, model_config: dict[str, Any]):
        super().__init__(model_config)
        if not self.model_name:
            self.model_name = _DEFAULT_MODEL
        self._max_tokens = clamp_non_negative_int(
            model_config.get("max_tokens", _DEFAULT_MAX_TOKENS)
        ) or _DEFAULT_MAX_TOKENS
        self._sdk: Any | None = None
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        anthropic_mod = self._require_sdk("anthropic", extra="claude")
        api_key = self.resolve_api_key() or resolve_secret_value("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "No Anthropic API key provided. Set api_key/env_key in model config "
                "or set the ANTHROPIC_API_KEY environment variable."
            )

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.timeout,
        }
        base_url = self.config.get("endpoint") or self.config.get("base_url")
        if base_url:
            client_kwargs["base_url"] = str(base_url).rstrip("/")

        self._sdk = anthropic_mod
        self._client = anthropic_mod.Anthropic(**client_kwargs)
        return self._client

    def _build_system_prompt(
        self,
        system_prompt: str = "",
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        parts: list[str] = []
        if system_prompt:
            parts.append(system_prompt)
        if response_schema is not None:
            parts.append(
                "Respond in valid JSON strictly conforming to this JSON Schema:\n"
                + json.dumps(response_schema, sort_keys=True, separators=(",", ":"))
            )
        elif json_mode:
            parts.append("Respond in valid JSON.")
        return "\n".join(parts)

    def _build_request_kwargs(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        prompt_cache_key: str | None = None,
    ) -> dict[str, Any]:
        _ = self._resolve_prompt_cache_key(prompt_cache_key)
        system_parts: list[str] = []
        if system_prompt:
            system_parts.append(system_prompt)

        sanitized: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                sys_txt = str(msg.get("content", ""))
                if sys_txt:
                    system_parts.append(sys_txt)
                continue
            sanitized.append(
                {
                    "role": role,
                    "content": _format_claude_content(
                        msg.get("content", ""), msg.get("images")
                    ),
                }
            )

        combined_system = self._build_system_prompt(
            "\n".join(system_parts),
            json_mode=json_mode,
            response_schema=response_schema,
        )

        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self._max_tokens,
            "messages": sanitized,
        }
        if combined_system:
            kwargs["system"] = _build_system_param(combined_system)
        return kwargs

    def _map_sdk_error(self, exc: Exception) -> Exception:
        sdk = self._sdk
        if sdk is None:
            return exc

        resp = getattr(exc, "response", None)
        raw_headers = filter_ratelimit_headers(getattr(resp, "headers", None))
        snapshot = self._build_rate_limit_snapshot(raw_headers)
        lower = str(exc).lower()

        rate_limit_cls = getattr(sdk, "RateLimitError", ())
        if rate_limit_cls and isinstance(exc, rate_limit_cls):
            return RateLimitExceededError(
                str(exc),
                snapshot=snapshot,
                provider=self.provider_name,
                model_id=self.model_name,
                retry_after_s=snapshot.retry_after_s if snapshot else None,
            )

        bad_request_cls = getattr(sdk, "BadRequestError", ())
        if bad_request_cls and isinstance(exc, bad_request_cls):
            if any(kw in lower for kw in _CLAUDE_CTX_KEYWORDS):
                return ContextLengthExceededError(
                    str(exc),
                    provider=self.provider_name,
                    model_id=self.model_name,
                )
            return exc

        status_cls = getattr(sdk, "APIStatusError", ())
        if status_cls and isinstance(exc, status_cls):
            code = getattr(exc, "status_code", None)
            if code == 429:
                return RateLimitExceededError(
                    str(exc),
                    snapshot=snapshot,
                    provider=self.provider_name,
                    model_id=self.model_name,
                    retry_after_s=snapshot.retry_after_s if snapshot else None,
                )
            if code == 529 or "overloaded" in lower:
                return ProviderTransientError(
                    str(exc),
                    status_code=529 if code is None else int(code),
                    provider=self.provider_name,
                    model_id=self.model_name,
                )
            if code in (400, 413, 422) and any(
                kw in lower for kw in _CLAUDE_CTX_KEYWORDS
            ):
                return ContextLengthExceededError(
                    str(exc),
                    provider=self.provider_name,
                    model_id=self.model_name,
                )
            if isinstance(code, int) and code >= 500:
                return ProviderTransientError(
                    str(exc),
                    status_code=code,
                    provider=self.provider_name,
                    model_id=self.model_name,
                )
            return exc

        conn_cls = getattr(sdk, "APIConnectionError", ())
        if conn_cls and isinstance(exc, conn_cls):
            return ProviderTransientError(
                str(exc),
                status_code=503,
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
        usage = getattr(response, "usage", None)
        snapshot = self._build_rate_limit_snapshot(raw_headers)
        text = _extract_text(response) if text_override is None else text_override
        return GenerateResult(
            text=text,
            input_tokens=clamp_non_negative_int(getattr(usage, "input_tokens", 0)),
            output_tokens=clamp_non_negative_int(getattr(usage, "output_tokens", 0)),
            cached_input_tokens=clamp_non_negative_int(
                getattr(usage, "cache_read_input_tokens", 0)
            ),
            cache_creation_tokens=clamp_non_negative_int(
                getattr(usage, "cache_creation_input_tokens", 0)
            ),
            reasoning_tokens=_extract_reasoning_tokens(usage),
            model_id=self.model_name,
            provider=self.provider_name,
            context_limit=self.get_context_limit(),
            finish_reason=getattr(response, "stop_reason", None),
            rate_limit=snapshot,
            ttft_s=guard_retry_after(elapsed),
        )

    def _invoke_messages(self, kwargs: dict[str, Any]) -> GenerateResult:
        client = self._get_client()
        t0 = time.monotonic()
        try:
            messages_api = client.messages
            with_raw = getattr(messages_api, "with_raw_response", None)
            if with_raw is not None and callable(getattr(with_raw, "create", None)):
                raw = with_raw.create(**kwargs)
                elapsed = time.monotonic() - t0
                response = raw.parse()
                headers = filter_ratelimit_headers(getattr(raw, "headers", None))
            else:
                response = messages_api.create(**kwargs)
                elapsed = time.monotonic() - t0
                mock_hdrs = getattr(response, "_raw_headers", None)
                headers = (
                    filter_ratelimit_headers(mock_hdrs)
                    if isinstance(mock_hdrs, dict)
                    else {}
                )
        except Exception as exc:
            mapped = self._map_sdk_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc

        return self._build_result(response, elapsed, headers)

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
        _ = return_tokens
        kwargs = self._build_request_kwargs(
            [{"role": "user", "content": prompt, "images": images}],
            json_mode=json_mode,
            response_schema=response_schema,
            prompt_cache_key=prompt_cache_key,
        )
        return self._invoke_messages(kwargs)

    def generate_with_history(
        self,
        messages: list[dict],
        system_prompt: str = "",
        json_mode: bool = False,
        return_tokens: bool = False,
        response_schema: dict | None = None,
        prompt_cache_key: str | None = None,
    ) -> GenerateResult:
        _ = return_tokens
        kwargs = self._build_request_kwargs(
            messages,
            system_prompt=system_prompt,
            json_mode=json_mode,
            response_schema=response_schema,
            prompt_cache_key=prompt_cache_key,
        )
        return self._invoke_messages(kwargs)

    def generate_stream_sync(
        self,
        prompt: str,
        json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
        prompt_cache_key: str | None = None,
    ) -> Iterator[str]:
        client = self._get_client()
        kwargs = self._build_request_kwargs(
            [{"role": "user", "content": prompt, "images": images}],
            json_mode=json_mode,
            response_schema=response_schema,
            prompt_cache_key=prompt_cache_key,
        )
        t0 = time.monotonic()
        ttft_s: float | None = None
        chunks: list[str] = []
        final_message: Any | None = None
        headers: dict[str, str] = {}

        try:
            with client.messages.stream(**kwargs) as stream:
                raw_resp = getattr(stream, "response", None)
                headers = filter_ratelimit_headers(getattr(raw_resp, "headers", None))
                for text in stream.text_stream:
                    if not text:
                        continue
                    if ttft_s is None:
                        ttft_s = time.monotonic() - t0
                    chunks.append(text)
                    yield text
                get_final = getattr(stream, "get_final_message", None)
                if callable(get_final):
                    final_message = get_final()
        except Exception as exc:
            mapped = self._map_sdk_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc

        elapsed = time.monotonic() - t0 if ttft_s is None else ttft_s
        if final_message is not None:
            result = self._build_result(
                final_message, elapsed, headers, text_override="".join(chunks)
            )
        else:
            result = GenerateResult(
                text="".join(chunks),
                model_id=self.model_name,
                provider=self.provider_name,
                context_limit=self.get_context_limit(),
                rate_limit=self._build_rate_limit_snapshot(headers),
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

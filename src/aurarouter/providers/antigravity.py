"""Native in-process Google Antigravity provider."""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import re
import time
from collections.abc import AsyncIterator, Callable, Iterator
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
)
from aurarouter.ratelimit.models import RateLimitSnapshot
from aurarouter.ratelimit.parsers import parse_duration_string, parse_gemini_error_details
from aurarouter.savings.models import GenerateResult

_DEFAULT_MODEL = "gemini-2.5-flash"

_ANTIGRAVITY_CTX_KEYWORDS = (
    "exceeds the maximum number of tokens",
    "input token count",
    "token count exceeds",
    "too many tokens",
    "context length",
    "input token limit",
    "context_window_exceeded",
)

_ANTIGRAVITY_QUOTA_SIGNALS = (
    "QUOTAFAILURE",
    "RATELIMITEXCEEDED",
    "RATE_LIMIT_EXCEEDED",
    "USER_RATE_LIMIT_EXCEEDED",
    "QUOTA EXCEEDED",
    "QUOTA_EXCEEDED",
    "RESOURCE_EXHAUSTED",
)

_RETRY_DELAY_SEARCH_RE = re.compile(
    r"retryDelay['\"]?\s*:\s*['\"]([^'\"]+)['\"]"
)


def _run_sync(coro_fn: Callable[[], Any]) -> Any:
    """Execute an async coroutine safely from synchronous code."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(lambda: asyncio.run(coro_fn()))
            return future.result()
    return asyncio.run(coro_fn())


def _build_capabilities_config(sdk: Any, agent_behavior: str) -> Any | None:
    caps_cls = getattr(sdk, "CapabilitiesConfig", None)
    if caps_cls is None:
        return None
    try:
        return caps_cls(agent_behavior=agent_behavior)
    except TypeError:
        try:
            return caps_cls()
        except TypeError:
            return None


def _build_agent_config(sdk: Any, config_kwargs: dict[str, Any]) -> Any:
    cfg_cls = getattr(sdk, "LocalAgentConfig", None)
    if cfg_cls is None:
        return dict(config_kwargs)
    try:
        return cfg_cls(**config_kwargs)
    except TypeError:
        reduced = dict(config_kwargs)
        for optional_key in (
            "capabilities",
            "response_schema",
            "app_data_dir",
            "location",
            "project",
            "vertex",
        ):
            if optional_key in reduced:
                reduced.pop(optional_key)
                try:
                    return cfg_cls(**reduced)
                except TypeError:
                    continue
        raise


def _fold_history(
    messages: list[dict[str, Any]], system_prompt: str = ""
) -> tuple[str, str]:
    """Fold system messages into ``system_instructions`` and flatten history."""
    system_parts: list[str] = []
    if system_prompt:
        system_parts.append(system_prompt)

    dialogue_msgs: list[dict[str, Any]] = []
    for msg in messages:
        raw_role = str(msg.get("role") or "").strip().lower()
        if raw_role == "system":
            content = msg.get("content", "")
            if content:
                system_parts.append(str(content))
        else:
            dialogue_msgs.append(msg)

    folded_system = "\n\n".join(part for part in system_parts if part)
    if not dialogue_msgs:
        return "", folded_system

    history_lines: list[str] = []
    for msg in dialogue_msgs[:-1]:
        raw_role = str(msg.get("role") or "").strip().lower()
        role = "User" if raw_role in ("user", "human") else "Assistant"
        history_lines.append(f"{role}: {msg.get('content', '')}")

    active_prompt = str(dialogue_msgs[-1].get("content", ""))
    if history_lines:
        prompt = (
            "Previous conversation history:\n"
            + "\n".join(history_lines)
            + "\n\nCurrent User Message:\n"
            + active_prompt
        )
        return prompt, folded_system
    return active_prompt, folded_system


class AntigravityProvider(CloudProviderBase):
    """Native in-process provider backed by the lazy-imported ``google.antigravity`` SDK."""

    provider_name = "antigravity"
    install_extra = "antigravity"

    def __init__(self, model_config: dict[str, Any]):
        super().__init__(model_config)
        if not self.model_name:
            self.model_name = _DEFAULT_MODEL
        self._app_data_dir: str = str(
            model_config.get("app_data_dir")
            or os.environ.get("ANTIGRAVITY_APP_DATA_DIR")
            or os.path.expanduser("~/.gemini/antigravity")
        )
        self._vertex: bool | None = model_config.get("vertex")
        self._project: str | None = model_config.get("project")
        self._location: str | None = model_config.get("location")
        self._agent_behavior: str = str(
            model_config.get("agent_behavior")
            or os.environ.get("ANTIGRAVITY_AGENT_BEHAVIOR")
            or "autonomous"
        )
        self._sdk: Any | None = None

    def _get_sdk(self) -> Any:
        if self._sdk is not None:
            return self._sdk
        self._sdk = self._require_sdk("google.antigravity", extra="antigravity")
        return self._sdk

    def _resolve_key(self) -> str | None:
        return (
            self.resolve_api_key()
            or resolve_secret_value("GEMINI_API_KEY")
            or resolve_secret_value("GOOGLE_API_KEY")
        )

    def _build_config(
        self,
        sdk: Any,
        *,
        system_instructions: str = "",
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
    ) -> Any:
        schema_cfg = response_schema
        if json_mode and not schema_cfg:
            schema_cfg = {"type": "object"}

        config_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "system_instructions": (
                system_instructions or "You are an expert AI assistant."
            ),
        }
        capabilities_cfg = _build_capabilities_config(sdk, self._agent_behavior)
        if capabilities_cfg is not None:
            config_kwargs["capabilities"] = capabilities_cfg
        api_key = self._resolve_key()
        if api_key:
            config_kwargs["api_key"] = api_key
        if self._app_data_dir and os.path.exists(self._app_data_dir):
            config_kwargs["app_data_dir"] = self._app_data_dir
        if schema_cfg:
            config_kwargs["response_schema"] = schema_cfg
        if self._vertex:
            config_kwargs["vertex"] = True
            if self._project:
                config_kwargs["project"] = self._project
            if self._location:
                config_kwargs["location"] = self._location

        return _build_agent_config(sdk, config_kwargs)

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

        base = self._build_rate_limit_snapshot(
            headers,
            error_body=details if isinstance(details, dict) else None,
        )
        if base is None and retry_after_s is None and not is_daily:
            return None

        return RateLimitSnapshot(
            rpm_limit=base.rpm_limit if base else None,
            rpm_remaining=base.rpm_remaining if base else None,
            rpm_reset_s=base.rpm_reset_s if base else None,
            itpm_limit=base.itpm_limit if base else None,
            itpm_remaining=base.itpm_remaining if base else None,
            itpm_reset_s=base.itpm_reset_s if base else None,
            otpm_limit=base.otpm_limit if base else None,
            otpm_remaining=base.otpm_remaining if base else None,
            otpm_reset_s=base.otpm_reset_s if base else None,
            retry_after_s=(
                retry_after_s
                if retry_after_s is not None
                else (base.retry_after_s if base else None)
            ),
            is_daily_quota=is_daily or bool(base and base.is_daily_quota),
        )

    def _map_sdk_error(self, exc: Exception) -> Exception:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        status_str = str(getattr(exc, "status", "") or "").upper()
        msg = str(exc)
        upper = msg.upper()

        if (
            code == 429
            or "RESOURCE_EXHAUSTED" in status_str
            or "RESOURCE_EXHAUSTED" in upper
            or any(sig in upper for sig in _ANTIGRAVITY_QUOTA_SIGNALS)
        ):
            snapshot = self._extract_rate_snapshot(exc)
            return RateLimitExceededError(
                msg,
                snapshot=snapshot,
                provider=self.provider_name,
                model_id=self.model_name,
                retry_after_s=snapshot.retry_after_s if snapshot else None,
            )

        lower = msg.lower()
        if (
            code in (400, 413)
            or "INVALID_ARGUMENT" in status_str
            or "INVALID_ARGUMENT" in upper
            or "INVALIDARGUMENT" in upper
            or any(kw in lower for kw in _ANTIGRAVITY_CTX_KEYWORDS)
        ):
            if any(kw in lower for kw in _ANTIGRAVITY_CTX_KEYWORDS):
                return ContextLengthExceededError(
                    msg,
                    provider=self.provider_name,
                    model_id=self.model_name,
                )

        if (
            (isinstance(code, int) and code >= 500)
            or "UNAVAILABLE" in status_str
            or "UNAVAILABLE" in upper
            or "INTERNAL" in status_str
            or "INTERNAL" in upper
            or "DEADLINE_EXCEEDED" in upper
            or "TIMEOUT" in upper
        ):
            return ProviderTransientError(
                msg,
                status_code=code if isinstance(code, int) else 503,
                provider=self.provider_name,
                model_id=self.model_name,
            )

        return exc

    def _extract_result(
        self,
        resp: Any,
        text: str,
        elapsed: float,
        ttft_s: float | None,
    ) -> GenerateResult:
        usage = getattr(resp, "usage_metadata", None)
        return GenerateResult(
            text=text,
            input_tokens=clamp_non_negative_int(
                getattr(usage, "prompt_token_count", 0)
            ),
            output_tokens=clamp_non_negative_int(
                getattr(usage, "candidates_token_count", 0)
            ),
            cached_input_tokens=clamp_non_negative_int(
                getattr(usage, "cached_content_token_count", 0)
            ),
            cache_creation_tokens=0,
            reasoning_tokens=clamp_non_negative_int(
                getattr(usage, "thoughts_token_count", 0)
            ),
            model_id=self.model_name,
            provider=self.provider_name,
            context_limit=self.get_context_limit(),
            ttft_s=guard_retry_after(ttft_s if ttft_s is not None else elapsed),
        )

    async def _generate_async(
        self,
        prompt: str,
        *,
        system_instructions: str = "",
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        prompt_cache_key: str | None = None,
    ) -> GenerateResult:
        _ = self._resolve_prompt_cache_key(prompt_cache_key)
        sdk = self._get_sdk()
        agent_cls = getattr(sdk, "Agent", None)
        if agent_cls is None:
            raise ImportError(
                "AntigravityProvider requires 'google.antigravity.Agent'. "
                "Install it with: pip install aurarouter[antigravity]"
            )

        config = self._build_config(
            sdk,
            system_instructions=system_instructions,
            json_mode=json_mode,
            response_schema=response_schema,
        )
        t0 = time.monotonic()
        ttft_s: float | None = None
        chunks: list[str] = []

        try:
            async with agent_cls(config) as agent:
                resp = await agent.chat(prompt)
                async for chunk in resp:
                    if not chunk:
                        continue
                    if ttft_s is None:
                        ttft_s = time.monotonic() - t0
                    chunks.append(chunk)
                full_text = "".join(chunks)
                if not full_text:
                    full_text = await resp.text()
                elapsed = time.monotonic() - t0
                return self._extract_result(resp, full_text, elapsed, ttft_s)
        except Exception as exc:
            mapped = self._map_sdk_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc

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
        _ = (return_tokens, images)
        return _run_sync(
            lambda: self._generate_async(
                prompt,
                json_mode=json_mode,
                response_schema=response_schema,
                prompt_cache_key=prompt_cache_key,
            )
        )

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
        prompt, folded_system = _fold_history(messages, system_prompt=system_prompt)
        return _run_sync(
            lambda: self._generate_async(
                prompt,
                system_instructions=folded_system,
                json_mode=json_mode,
                response_schema=response_schema,
                prompt_cache_key=prompt_cache_key,
            )
        )

    async def generate_stream(
        self,
        prompt: str,
        json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
        prompt_cache_key: str | None = None,
    ) -> AsyncIterator[str]:
        _ = (images, self._resolve_prompt_cache_key(prompt_cache_key))
        sdk = self._get_sdk()
        agent_cls = getattr(sdk, "Agent", None)
        if agent_cls is None:
            raise ImportError(
                "AntigravityProvider requires 'google.antigravity.Agent'. "
                "Install it with: pip install aurarouter[antigravity]"
            )

        config = self._build_config(
            sdk,
            json_mode=json_mode,
            response_schema=response_schema,
        )
        t0 = time.monotonic()
        ttft_s: float | None = None
        chunks: list[str] = []

        try:
            async with agent_cls(config) as agent:
                resp = await agent.chat(prompt)
                async for chunk in resp:
                    if not chunk:
                        continue
                    if ttft_s is None:
                        ttft_s = time.monotonic() - t0
                    chunks.append(chunk)
                    yield chunk
                elapsed = time.monotonic() - t0
                result = self._extract_result(resp, "".join(chunks), elapsed, ttft_s)
                self._record_stream_result(result, simulated_stream=False)
        except Exception as exc:
            mapped = self._map_sdk_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc

    def generate_stream_sync(
        self,
        prompt: str,
        json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
        prompt_cache_key: str | None = None,
    ) -> Iterator[str]:
        result = self.generate_with_usage(
            prompt,
            json_mode=json_mode,
            response_schema=response_schema,
            images=images,
            prompt_cache_key=prompt_cache_key,
        )
        self._record_stream_result(result, simulated_stream=True)
        yield result.text

    def close(self) -> None:
        self._sdk = None
        super().close()

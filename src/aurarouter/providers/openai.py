"""Native in-process OpenAI and Azure OpenAI provider."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx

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
from aurarouter.savings.models import GenerateResult

_DEFAULT_MODEL = "gpt-4o"
_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_AZURE_API_VERSION = "2025-01-01-preview"
_DEFAULT_MAX_TOKENS = 4096

_REASONING_PREFIX_RE = re.compile(r"^(?:o1|o3|o4|gpt-5)(?:[-_]|$)", re.IGNORECASE)

_OPENAI_CTX_KEYWORDS = (
    "context_length_exceeded",
    "maximum context length",
    "too many tokens",
    "prompt is too long",
    "context window",
    "reduce the length of the messages",
)


def is_reasoning_model(model_id: str) -> bool:
    """Return True if *model_id* uses OpenAI's reasoning parameter dialect."""
    if not model_id:
        return False
    leaf = model_id.split("/")[-1].strip()
    return bool(_REASONING_PREFIX_RE.match(leaf))


def _contains_json_keyword(texts: list[str]) -> bool:
    return any("json" in (text or "").lower() for text in texts)


def _extract_img_url(img: Any) -> str:
    if isinstance(img, dict):
        if img.get("data_uri"):
            return str(img["data_uri"])
        if img.get("url"):
            return str(img["url"])
        b64 = img.get("data") or img.get("base64") or img.get("b64_json")
        if b64:
            mime = img.get("mime_type") or img.get("media_type") or "image/png"
            return f"data:{mime};base64,{b64}"
    elif isinstance(img, str):
        if img.startswith("data:") or img.startswith("http"):
            return img
        return f"data:image/png;base64,{img}"
    return ""


def _format_chat_content(
    raw_content: Any, images: list[dict[str, Any]] | None
) -> tuple[Any, str]:
    if not images and not isinstance(raw_content, list):
        text = "" if raw_content is None else str(raw_content)
        return text, text

    blocks: list[dict[str, Any]] = []
    texts: list[str] = []
    if isinstance(raw_content, list):
        for item in raw_content:
            if isinstance(item, dict):
                blocks.append(item)
                if item.get("type") == "text":
                    texts.append(str(item.get("text", "")))
            else:
                text_str = str(item)
                texts.append(text_str)
                blocks.append({"type": "text", "text": text_str})
    elif raw_content:
        text_str = str(raw_content)
        texts.append(text_str)
        blocks.append({"type": "text", "text": text_str})

    for img in images or []:
        url = _extract_img_url(img)
        if url:
            blocks.append({"type": "image_url", "image_url": {"url": url}})

    return blocks, "\n".join(texts)


def _format_responses_content(
    raw_content: Any, images: list[dict[str, Any]] | None
) -> tuple[Any, str]:
    if not images and not isinstance(raw_content, list):
        text = "" if raw_content is None else str(raw_content)
        return text, text

    blocks: list[dict[str, Any]] = []
    texts: list[str] = []
    if isinstance(raw_content, list):
        for item in raw_content:
            if not isinstance(item, dict):
                text_str = str(item)
                texts.append(text_str)
                blocks.append({"type": "input_text", "text": text_str})
                continue
            itype = item.get("type")
            if itype in ("text", "input_text"):
                text_str = str(item.get("text", ""))
                texts.append(text_str)
                blocks.append({"type": "input_text", "text": text_str})
            elif itype == "image_url":
                img_obj = item.get("image_url", {})
                url = (
                    img_obj.get("url", "")
                    if isinstance(img_obj, dict)
                    else str(img_obj)
                )
                if url:
                    blocks.append({"type": "input_image", "image_url": url})
            elif itype == "input_image":
                blocks.append(item)
    elif raw_content:
        text_str = str(raw_content)
        texts.append(text_str)
        blocks.append({"type": "input_text", "text": text_str})

    for img in images or []:
        url = _extract_img_url(img)
        if url:
            blocks.append({"type": "input_image", "image_url": url})

    return blocks, "\n".join(texts)


class OpenAIProvider(CloudProviderBase):
    """Native in-process provider for OpenAI Platform and Azure OpenAI APIs."""

    provider_name = "openai"
    install_extra = "openai"

    def __init__(self, model_config: dict[str, Any]):
        super().__init__(model_config)
        if not self.model_name:
            self.model_name = _DEFAULT_MODEL

        self._azure_endpoint: str = str(
            model_config.get("azure_endpoint")
            or os.environ.get("AZURE_OPENAI_ENDPOINT")
            or os.environ.get("OPENAI_AZURE_ENDPOINT")
            or ""
        ).rstrip("/")
        self._azure_ad_token: str = str(
            model_config.get("azure_ad_token")
            or os.environ.get("AZURE_OPENAI_AD_TOKEN")
            or ""
        )
        self._base_url: str = str(
            model_config.get("endpoint")
            or model_config.get("base_url")
            or os.environ.get("OPENAI_BASE_URL")
            or _DEFAULT_OPENAI_BASE_URL
        ).rstrip("/")
        self._organization: str = str(
            model_config.get("organization")
            or os.environ.get("OPENAI_ORG_ID")
            or ""
        )
        self._project: str = str(
            model_config.get("project")
            or os.environ.get("OPENAI_PROJECT_ID")
            or ""
        )
        self._api_version: str = str(
            model_config.get("api_version")
            or os.environ.get("OPENAI_API_VERSION")
            or _DEFAULT_AZURE_API_VERSION
        )
        api_mode = str(model_config.get("api_mode") or "chat_completions")
        if api_mode not in ("chat_completions", "responses"):
            raise ValueError(
                f"Invalid api_mode '{api_mode}'. Must be 'chat_completions' or 'responses'."
            )
        self._api_mode = api_mode
        self._max_tokens = (
            clamp_non_negative_int(model_config.get("max_tokens", _DEFAULT_MAX_TOKENS))
            or _DEFAULT_MAX_TOKENS
        )
        raw_temp = model_config.get("temperature")
        self._temperature: float | None = None if raw_temp is None else float(raw_temp)
        self._reasoning_effort: str = str(model_config.get("reasoning_effort") or "")
        self._use_httpx_fallback: bool = bool(
            model_config.get("use_httpx_fallback", True)
        )
        self._sdk: Any | None = None
        self._client: Any | None = None
        self._sdk_unavailable: bool = False

    @property
    def is_azure(self) -> bool:
        return bool(self._azure_endpoint)

    @property
    def api_mode(self) -> str:
        return self._api_mode

    def _resolve_credentials(self) -> tuple[str, str]:
        api_key = (
            self.resolve_api_key()
            or resolve_secret_value("OPENAI_API_KEY")
            or resolve_secret_value("AZURE_OPENAI_API_KEY")
            or ""
        )
        return str(api_key), self._azure_ad_token

    def _ensure_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if self._sdk_unavailable:
            return None

        api_key, ad_token = self._resolve_credentials()
        if not api_key and not ad_token:
            raise ValueError(
                "No OpenAI credentials provided. Set api_key/env_key in model config "
                "or set OPENAI_API_KEY / AZURE_OPENAI_API_KEY / AZURE_OPENAI_AD_TOKEN."
            )

        try:
            openai_mod = self._require_sdk("openai", extra="openai")
        except ImportError:
            if not self._use_httpx_fallback:
                raise
            self._sdk_unavailable = True
            return None

        self._sdk = openai_mod
        if self.is_azure:
            az_kwargs: dict[str, Any] = {
                "azure_endpoint": self._azure_endpoint,
                "api_version": self._api_version,
                "timeout": self.timeout,
                "max_retries": 0,
            }
            if ad_token:
                az_kwargs["azure_ad_token"] = ad_token
            else:
                az_kwargs["api_key"] = api_key
            self._client = openai_mod.AzureOpenAI(**az_kwargs)
        else:
            oa_kwargs: dict[str, Any] = {
                "api_key": api_key,
                "base_url": self._base_url,
                "timeout": self.timeout,
                "max_retries": 0,
            }
            if self._organization:
                oa_kwargs["organization"] = self._organization
            if self._project:
                oa_kwargs["project"] = self._project
            self._client = openai_mod.OpenAI(**oa_kwargs)
        return self._client

    def _build_chat_payload(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        prompt_cache_key: str | None = None,
    ) -> dict[str, Any]:
        reasoning = is_reasoning_model(self.model_name)
        instruction_role = "developer" if reasoning else "system"
        formatted_msgs: list[dict[str, Any]] = []
        all_texts: list[str] = []
        sys_parts: list[str] = [system_prompt] if system_prompt else []

        for msg in messages:
            role = str(msg.get("role", "user"))
            formatted_content, plain_text = _format_chat_content(
                msg.get("content", ""), msg.get("images")
            )
            all_texts.append(plain_text)
            if role in ("system", "developer"):
                if plain_text:
                    sys_parts.append(plain_text)
                continue
            formatted_msgs.append({"role": role, "content": formatted_content})

        if json_mode and response_schema is None:
            if not _contains_json_keyword(sys_parts + all_texts):
                sys_parts.append("Respond in valid JSON.")

        if sys_parts:
            formatted_msgs.insert(
                0, {"role": instruction_role, "content": "\n".join(sys_parts)}
            )

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": formatted_msgs,
        }

        if reasoning:
            payload["max_completion_tokens"] = self._max_tokens
            if self._reasoning_effort:
                payload["reasoning_effort"] = self._reasoning_effort
            if self._temperature == 1.0:
                payload["temperature"] = 1.0
        else:
            payload["max_tokens"] = self._max_tokens
            payload["temperature"] = (
                0.7 if self._temperature is None else float(self._temperature)
            )

        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "aurarouter_response",
                    "strict": True,
                    "schema": response_schema,
                },
            }
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}

        cache_key = self._resolve_prompt_cache_key(prompt_cache_key)
        if cache_key:
            payload["prompt_cache_key"] = cache_key

        return payload

    def _build_responses_payload(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        prompt_cache_key: str | None = None,
    ) -> dict[str, Any]:
        reasoning = is_reasoning_model(self.model_name)
        instructions_parts: list[str] = [system_prompt] if system_prompt else []
        input_items: list[dict[str, Any]] = []
        all_texts: list[str] = []

        for msg in messages:
            role = str(msg.get("role", "user"))
            formatted_content, plain_text = _format_responses_content(
                msg.get("content", ""), msg.get("images")
            )
            all_texts.append(plain_text)
            if role in ("system", "developer"):
                if plain_text:
                    instructions_parts.append(plain_text)
                continue
            input_items.append({"role": role, "content": formatted_content})

        if json_mode and response_schema is None:
            if not _contains_json_keyword(instructions_parts + all_texts):
                instructions_parts.append("Respond in valid JSON.")

        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": input_items,
            "max_output_tokens": self._max_tokens,
        }
        if instructions_parts:
            payload["instructions"] = "\n".join(instructions_parts)

        if reasoning:
            if self._reasoning_effort:
                payload["reasoning"] = {"effort": self._reasoning_effort}
        elif self._temperature is not None:
            payload["temperature"] = float(self._temperature)

        if response_schema is not None:
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "aurarouter_response",
                    "strict": True,
                    "schema": response_schema,
                }
            }
        elif json_mode:
            payload["text"] = {"format": {"type": "json_object"}}

        cache_key = self._resolve_prompt_cache_key(prompt_cache_key)
        if cache_key:
            payload["prompt_cache_key"] = cache_key

        return payload

    def _build_http_headers(self) -> dict[str, str]:
        api_key, ad_token = self._resolve_credentials()
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.is_azure:
            if ad_token:
                headers["Authorization"] = f"Bearer {ad_token}"
            elif api_key:
                headers["api-key"] = api_key
        else:
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            if self._organization:
                headers["OpenAI-Organization"] = self._organization
            if self._project:
                headers["OpenAI-Project"] = self._project
        return headers

    def _build_http_url(self, path: str) -> tuple[str, dict[str, str]]:
        if self.is_azure:
            deployment = self.model_name.split("/")[-1]
            url = f"{self._azure_endpoint}/openai/deployments/{deployment}{path}"
            return url, {"api-version": self._api_version}
        return f"{self._base_url}{path}", {}

    def _build_rate_limit_error(
        self,
        message: str,
        raw_headers: dict[str, str],
        *,
        is_daily: bool = False,
        fallback_retry_s: float | None = None,
    ) -> RateLimitExceededError:
        base = self._build_rate_limit_snapshot(raw_headers)
        retry_after_s = (
            guard_retry_after(fallback_retry_s)
            if fallback_retry_s is not None
            else (base.retry_after_s if base else None)
        )
        snapshot = RateLimitSnapshot(
            rpm_limit=base.rpm_limit if base else None,
            rpm_remaining=base.rpm_remaining if base else None,
            rpm_reset_s=base.rpm_reset_s if base else None,
            itpm_limit=base.itpm_limit if base else None,
            itpm_remaining=base.itpm_remaining if base else None,
            itpm_reset_s=base.itpm_reset_s if base else None,
            otpm_limit=base.otpm_limit if base else None,
            otpm_remaining=base.otpm_remaining if base else None,
            otpm_reset_s=base.otpm_reset_s if base else None,
            retry_after_s=retry_after_s,
            is_daily_quota=is_daily or bool(base and base.is_daily_quota),
        )
        return RateLimitExceededError(
            message,
            snapshot=snapshot,
            provider=self.provider_name,
            model_id=self.model_name,
            retry_after_s=snapshot.retry_after_s,
        )

    def _raise_from_http_error(
        self, resp: httpx.Response, rl_headers: dict[str, str]
    ) -> None:
        status = resp.status_code
        body_text = resp.text or ""
        err_code = ""
        try:
            parsed = json.loads(body_text)
            if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                err_code = str(parsed["error"].get("code") or "")
        except ValueError:
            err_code = ""

        msg = f"HTTP {status}: {body_text[:500]}" if body_text else f"HTTP {status}"
        err_code_l = err_code.lower()

        if status in (429, 529) or err_code_l in (
            "rate_limit_exceeded",
            "insufficient_quota",
        ):
            is_daily = err_code_l == "insufficient_quota"
            fallback_retry: float | None = None
            if is_daily:
                fallback_retry = 3600.0
            elif status == 529 and not any(
                k.lower().startswith("retry-after") for k in rl_headers
            ):
                fallback_retry = 5.0
            raise self._build_rate_limit_error(
                msg,
                rl_headers,
                is_daily=is_daily,
                fallback_retry_s=fallback_retry,
            )

        if status in (400, 413, 422):
            combined = f"{err_code} {body_text}".lower()
            if any(kw in combined for kw in _OPENAI_CTX_KEYWORDS):
                raise ContextLengthExceededError(
                    msg,
                    provider=self.provider_name,
                    model_id=self.model_name,
                )

        if status >= 500:
            raise ProviderTransientError(
                msg,
                status_code=status,
                provider=self.provider_name,
                model_id=self.model_name,
            )

        resp.raise_for_status()

    def _map_sdk_error(self, exc: Exception) -> Exception:
        cls_name = type(exc).__name__
        status = getattr(exc, "status_code", None)
        resp = getattr(exc, "response", None)
        hdrs = filter_ratelimit_headers(getattr(resp, "headers", None))
        err_code = str(getattr(exc, "code", "") or "")
        err_code_l = err_code.lower()

        if (
            cls_name == "RateLimitError"
            or status in (429, 529)
            or err_code_l in ("rate_limit_exceeded", "insufficient_quota")
        ):
            is_daily = err_code_l == "insufficient_quota"
            fallback_retry: float | None = None
            if is_daily:
                fallback_retry = 3600.0
            elif status == 529 and not any(
                k.lower().startswith("retry-after") for k in hdrs
            ):
                fallback_retry = 5.0
            return self._build_rate_limit_error(
                str(exc),
                hdrs,
                is_daily=is_daily,
                fallback_retry_s=fallback_retry,
            )

        lower = f"{err_code} {exc}".lower()
        if cls_name == "BadRequestError" or status in (400, 413, 422):
            if any(kw in lower for kw in _OPENAI_CTX_KEYWORDS):
                return ContextLengthExceededError(
                    str(exc),
                    provider=self.provider_name,
                    model_id=self.model_name,
                )

        if cls_name in (
            "InternalServerError",
            "APIConnectionError",
            "APITimeoutError",
        ) or (isinstance(status, int) and status >= 500):
            return ProviderTransientError(
                str(exc),
                status_code=status if isinstance(status, int) else 503,
                provider=self.provider_name,
                model_id=self.model_name,
            )

        return exc

    def _invoke_sdk(
        self, resource: Any, payload: dict[str, Any]
    ) -> tuple[Any, dict[str, str], float]:
        t0 = time.monotonic()
        try:
            with_raw = getattr(resource, "with_raw_response", None)
            if with_raw is not None and callable(getattr(with_raw, "create", None)):
                raw = with_raw.create(**payload)
                elapsed = time.monotonic() - t0
                parsed = raw.parse()
                headers = filter_ratelimit_headers(getattr(raw, "headers", None))
                return parsed, headers, elapsed

            response = resource.create(**payload)
            elapsed = time.monotonic() - t0
            mock_hdrs = getattr(response, "_raw_headers", None)
            headers = (
                filter_ratelimit_headers(mock_hdrs)
                if isinstance(mock_hdrs, dict)
                else {}
            )
            return response, headers, elapsed
        except Exception as exc:
            mapped = self._map_sdk_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc

    def _invoke_httpx(
        self, path: str, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, str], float]:
        url, query_params = self._build_http_url(path)
        headers = self._build_http_headers()
        req_body = dict(payload)
        if self.is_azure and path != "/responses":
            req_body.pop("model", None)

        t0 = time.monotonic()
        try:
            with self._http_client(self.timeout) as http_client:
                resp = http_client.post(
                    url,
                    params=query_params or None,
                    json=req_body,
                    headers=headers,
                )
                elapsed = time.monotonic() - t0
                rl_headers = filter_ratelimit_headers(resp.headers)
                if resp.status_code >= 400:
                    self._raise_from_http_error(resp, rl_headers)
                return resp.json(), rl_headers, elapsed
        except (
            RateLimitExceededError,
            ContextLengthExceededError,
            ProviderTransientError,
        ):
            raise
        except httpx.TimeoutException as exc:
            raise ProviderTransientError(
                f"OpenAI request timed out: {exc}",
                status_code=504,
                provider=self.provider_name,
                model_id=self.model_name,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderTransientError(
                f"OpenAI connection error: {exc}",
                status_code=503,
                provider=self.provider_name,
                model_id=self.model_name,
            ) from exc

    def _parse_chat_output(
        self, data: Any, elapsed: float, rl_headers: dict[str, str]
    ) -> GenerateResult:
        if isinstance(data, dict):
            choices = data.get("choices") or []
            msg = (choices[0].get("message") or {}) if choices else {}
            finish_reason = choices[0].get("finish_reason") if choices else None
            text = msg.get("content") or ""
            usage = data.get("usage") or {}
            in_tok = clamp_non_negative_int(usage.get("prompt_tokens", 0))
            out_tok = clamp_non_negative_int(usage.get("completion_tokens", 0))
            p_det = usage.get("prompt_tokens_details") or {}
            c_det = usage.get("completion_tokens_details") or {}
            cached_tok = clamp_non_negative_int(p_det.get("cached_tokens", 0))
            reasoning_tok = clamp_non_negative_int(c_det.get("reasoning_tokens", 0))
            resolved_model = str(data.get("model") or self.model_name)
        else:
            choices = getattr(data, "choices", None) or []
            first = choices[0] if choices else None
            first_msg = getattr(first, "message", None) if first else None
            finish_reason = getattr(first, "finish_reason", None) if first else None
            text = getattr(first_msg, "content", "") or ""
            usage = getattr(data, "usage", None)
            in_tok = clamp_non_negative_int(getattr(usage, "prompt_tokens", 0))
            out_tok = clamp_non_negative_int(getattr(usage, "completion_tokens", 0))
            p_det = getattr(usage, "prompt_tokens_details", None)
            c_det = getattr(usage, "completion_tokens_details", None)
            cached_tok = clamp_non_negative_int(getattr(p_det, "cached_tokens", 0))
            reasoning_tok = clamp_non_negative_int(
                getattr(c_det, "reasoning_tokens", 0)
            )
            resolved_model = str(getattr(data, "model", None) or self.model_name)

        return GenerateResult(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_input_tokens=cached_tok,
            cache_creation_tokens=0,
            reasoning_tokens=reasoning_tok,
            model_id=resolved_model,
            provider=self.provider_name,
            context_limit=self.get_context_limit(),
            finish_reason=finish_reason,
            rate_limit=self._build_rate_limit_snapshot(rl_headers),
            ttft_s=guard_retry_after(elapsed),
        )

    def _parse_responses_output(
        self, data: Any, elapsed: float, rl_headers: dict[str, str]
    ) -> GenerateResult:
        if isinstance(data, dict):
            text = data.get("output_text") or ""
            if not text:
                parts: list[str] = []
                for item in data.get("output") or []:
                    if isinstance(item, dict):
                        for blk in item.get("content") or []:
                            if isinstance(blk, dict) and blk.get("text"):
                                parts.append(str(blk["text"]))
                text = "".join(parts)
            usage = data.get("usage") or {}
            in_tok = clamp_non_negative_int(usage.get("input_tokens", 0))
            out_tok = clamp_non_negative_int(usage.get("output_tokens", 0))
            in_det = usage.get("input_tokens_details") or {}
            out_det = usage.get("output_tokens_details") or {}
            cached_tok = clamp_non_negative_int(in_det.get("cached_tokens", 0))
            reasoning_tok = clamp_non_negative_int(out_det.get("reasoning_tokens", 0))
            resolved_model = str(data.get("model") or self.model_name)
            finish_reason = data.get("status")
        else:
            text = getattr(data, "output_text", "") or ""
            usage = getattr(data, "usage", None)
            in_tok = clamp_non_negative_int(getattr(usage, "input_tokens", 0))
            out_tok = clamp_non_negative_int(getattr(usage, "output_tokens", 0))
            in_det = getattr(usage, "input_tokens_details", None)
            out_det = getattr(usage, "output_tokens_details", None)
            cached_tok = clamp_non_negative_int(getattr(in_det, "cached_tokens", 0))
            reasoning_tok = clamp_non_negative_int(
                getattr(out_det, "reasoning_tokens", 0)
            )
            resolved_model = str(getattr(data, "model", None) or self.model_name)
            finish_reason = getattr(data, "status", None)

        return GenerateResult(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_input_tokens=cached_tok,
            cache_creation_tokens=0,
            reasoning_tokens=reasoning_tok,
            model_id=resolved_model,
            provider=self.provider_name,
            context_limit=self.get_context_limit(),
            finish_reason=finish_reason,
            rate_limit=self._build_rate_limit_snapshot(rl_headers),
            ttft_s=guard_retry_after(elapsed),
        )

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
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = images
        return self.generate_with_history(
            [user_msg],
            system_prompt="",
            json_mode=json_mode,
            return_tokens=return_tokens,
            response_schema=response_schema,
            prompt_cache_key=prompt_cache_key,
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
        client = self._ensure_client()

        if self._api_mode == "responses":
            payload = self._build_responses_payload(
                messages,
                system_prompt=system_prompt,
                json_mode=json_mode,
                response_schema=response_schema,
                prompt_cache_key=prompt_cache_key,
            )
            if client is not None and hasattr(client, "responses"):
                data, rl_headers, elapsed = self._invoke_sdk(client.responses, payload)
            else:
                data, rl_headers, elapsed = self._invoke_httpx("/responses", payload)
            return self._parse_responses_output(data, elapsed, rl_headers)

        payload = self._build_chat_payload(
            messages,
            system_prompt=system_prompt,
            json_mode=json_mode,
            response_schema=response_schema,
            prompt_cache_key=prompt_cache_key,
        )
        if client is not None:
            data, rl_headers, elapsed = self._invoke_sdk(
                client.chat.completions, payload
            )
        else:
            data, rl_headers, elapsed = self._invoke_httpx("/chat/completions", payload)
        return self._parse_chat_output(data, elapsed, rl_headers)

    def generate_stream_sync(
        self,
        prompt: str,
        json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
        prompt_cache_key: str | None = None,
    ) -> Iterator[str]:
        client = self._ensure_client()
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = images

        if self._api_mode == "responses" or client is None:
            result = self.generate_with_history(
                [user_msg],
                json_mode=json_mode,
                response_schema=response_schema,
                prompt_cache_key=prompt_cache_key,
            )
            self._record_stream_result(result, simulated_stream=True)
            yield result.text
            return

        payload = self._build_chat_payload(
            [user_msg],
            json_mode=json_mode,
            response_schema=response_schema,
            prompt_cache_key=prompt_cache_key,
        )
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

        t0 = time.monotonic()
        ttft_s: float | None = None
        chunks: list[str] = []
        usage: Any | None = None
        finish_reason: str | None = None

        try:
            stream = client.chat.completions.create(**payload)
            for event in stream:
                event_usage = getattr(event, "usage", None)
                if event_usage is not None:
                    usage = event_usage
                choices = getattr(event, "choices", None) or []
                if not choices:
                    continue
                first = choices[0]
                if getattr(first, "finish_reason", None):
                    finish_reason = str(first.finish_reason)
                delta = getattr(first, "delta", None)
                piece = getattr(delta, "content", None) or ""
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
        p_det = getattr(usage, "prompt_tokens_details", None) if usage else None
        c_det = getattr(usage, "completion_tokens_details", None) if usage else None
        result = GenerateResult(
            text="".join(chunks),
            input_tokens=clamp_non_negative_int(getattr(usage, "prompt_tokens", 0)),
            output_tokens=clamp_non_negative_int(getattr(usage, "completion_tokens", 0)),
            cached_input_tokens=clamp_non_negative_int(
                getattr(p_det, "cached_tokens", 0)
            ),
            cache_creation_tokens=0,
            reasoning_tokens=clamp_non_negative_int(
                getattr(c_det, "reasoning_tokens", 0)
            ),
            model_id=self.model_name,
            provider=self.provider_name,
            context_limit=self.get_context_limit(),
            finish_reason=finish_reason,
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

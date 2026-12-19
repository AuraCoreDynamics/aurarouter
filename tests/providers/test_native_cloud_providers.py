"""Unit tests for the native in-process cloud providers (Wave 2)."""

from __future__ import annotations

import importlib
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from aurarouter.errors import ProviderTransientError, RateLimitExceededError
from aurarouter.providers import (
    AntigravityProvider,
    ClaudeProvider,
    CloudProviderBase,
    GeminiProvider,
    OpenAIProvider,
    get_provider,
)
from aurarouter.providers.antigravity import _fold_history
from aurarouter.providers.claude import _CACHE_CONTROL_CHAR_THRESHOLD, _build_system_param
from aurarouter.providers.cloud_base import (
    clamp_non_negative_int,
    filter_ratelimit_headers,
    guard_retry_after,
    normalize_image_blocks,
)
from aurarouter.providers.openai import is_reasoning_model
from aurarouter.savings.models import GenerateResult


# ---------------------------------------------------------------------------
# 1. Registry Wiring & Lazy Import Errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected_cls"),
    [
        ("claude", ClaudeProvider),
        ("gemini", GeminiProvider),
        ("openai", OpenAIProvider),
        ("antigravity", AntigravityProvider),
    ],
)
def test_get_provider_resolves_native_cloud_providers(
    name: str, expected_cls: type[CloudProviderBase]
) -> None:
    provider = get_provider(name, {"model_name": f"test-{name}"})
    assert isinstance(provider, expected_cls)
    assert isinstance(provider, CloudProviderBase)
    provider.close()


@pytest.mark.parametrize(
    ("provider_name", "module_name", "extra", "config"),
    [
        ("claude", "anthropic", "claude", {"api_key": "sk-test", "model_name": "claude-sonnet-4"}),
        ("gemini", "google.genai", "gemini", {"api_key": "g-test", "model_name": "gemini-2.5-flash"}),
        (
            "openai",
            "openai",
            "openai",
            {"api_key": "oa-test", "model_name": "gpt-4o", "use_httpx_fallback": False},
        ),
        (
            "antigravity",
            "google.antigravity",
            "antigravity",
            {"api_key": "ag-test", "model_name": "gemini-2.5-flash"},
        ),
    ],
)
def test_missing_vendor_sdk_raises_import_error_with_extra(
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    module_name: str,
    extra: str,
    config: dict,
) -> None:
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None):
        if name == module_name:
            raise ImportError(f"No module named '{module_name}'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    provider = get_provider(provider_name, config)

    with pytest.raises(ImportError, match=rf"pip install aurarouter\[{extra}\]"):
        provider.generate("hello")


# ---------------------------------------------------------------------------
# 2. CloudProviderBase Helpers
# ---------------------------------------------------------------------------


def test_filter_ratelimit_headers() -> None:
    raw = {
        "Content-Type": "application/json",
        "X-RateLimit-Remaining-Requests": "42",
        "Anthropic-RateLimit-Input-Tokens-Limit": "100000",
        "RateLimit-Policy": '"rpm";q=60;w=60',
        "Retry-After": "12",
        "X-Request-Id": "req-123",
    }
    filtered = filter_ratelimit_headers(raw)
    assert filtered == {
        "x-ratelimit-remaining-requests": "42",
        "anthropic-ratelimit-input-tokens-limit": "100000",
        "ratelimit-policy": '"rpm";q=60;w=60',
        "retry-after": "12",
    }


def test_normalize_image_blocks_variants() -> None:
    blocks = normalize_image_blocks(
        [
            {"data": b"rawbytes", "mime_type": "image/jpeg"},
            {"data": "data:image/webp;base64,YWJj"},
            {"url": "data:image/gif;base64,ZGVm"},
            {"url": "https://example.com/pic.png", "media_type": "image/png"},
        ]
    )
    assert blocks[0] == {"data": "cmF3Ynl0ZXM=", "media_type": "image/jpeg"}
    assert blocks[1] == {"data": "YWJj", "media_type": "image/webp"}
    assert blocks[2] == {"data": "ZGVm", "media_type": "image/gif"}
    assert blocks[3] == {"url": "https://example.com/pic.png", "media_type": "image/png"}


def test_clamp_non_negative_int_and_guard_retry_after() -> None:
    assert clamp_non_negative_int(15) == 15
    assert clamp_non_negative_int(-7) == 0
    assert clamp_non_negative_int("bad") == 0
    assert clamp_non_negative_int(None) == 0
    assert clamp_non_negative_int(True) == 0
    assert clamp_non_negative_int(float("nan")) == 0
    assert clamp_non_negative_int(float("inf")) == 0

    assert guard_retry_after(3.5) == 3.5
    assert guard_retry_after(-2.0) == 0.0
    assert guard_retry_after(math.nan) is None
    assert guard_retry_after(math.inf) is None
    assert guard_retry_after(-math.inf) is None
    assert guard_retry_after(None) is None
    assert guard_retry_after("nope") is None


# ---------------------------------------------------------------------------
# 3. ClaudeProvider Wire Invariants
# ---------------------------------------------------------------------------


def test_claude_system_cache_control_threshold() -> None:
    short = "x" * (_CACHE_CONTROL_CHAR_THRESHOLD - 1)
    assert _build_system_param(short) == short

    long_prompt = "y" * _CACHE_CONTROL_CHAR_THRESHOLD
    cached = _build_system_param(long_prompt)
    assert isinstance(cached, list)
    assert cached[0] == {
        "type": "text",
        "text": long_prompt,
        "cache_control": {"type": "ephemeral"},
    }


def test_claude_maps_529_and_429_errors() -> None:
    class FakeRateLimitError(Exception):
        def __init__(self, msg: str, headers: dict[str, str]):
            super().__init__(msg)
            self.response = SimpleNamespace(headers=headers)

    class FakeAPIStatusError(Exception):
        def __init__(self, msg: str, status_code: int, headers: dict[str, str]):
            super().__init__(msg)
            self.status_code = status_code
            self.response = SimpleNamespace(headers=headers)

    provider = ClaudeProvider({"model_name": "claude-sonnet-4", "api_key": "sk-test"})
    provider._sdk = SimpleNamespace(
        RateLimitError=FakeRateLimitError,
        BadRequestError=(),
        APIStatusError=FakeAPIStatusError,
        APIConnectionError=(),
    )

    err_529 = provider._map_sdk_error(FakeAPIStatusError("Overloaded", 529, {"Retry-After": "4"}))
    assert isinstance(err_529, ProviderTransientError)
    assert err_529.status_code == 529

    err_429 = provider._map_sdk_error(
        FakeRateLimitError("Too many requests", {"Retry-After": "9"})
    )
    assert isinstance(err_429, RateLimitExceededError)
    assert err_429.retry_after_s == 9.0


# ---------------------------------------------------------------------------
# 4. GeminiProvider Wire Invariants
# ---------------------------------------------------------------------------


def test_gemini_system_instruction_and_role_coalescing() -> None:
    captured: dict = {}

    def fake_generate_content(*, model: str, contents, config):
        captured["model"] = model
        captured["contents"] = contents
        captured["config"] = config
        return SimpleNamespace(
            text="ok",
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
                cached_content_token_count=-3,
                thoughts_token_count=7,
            ),
            candidates=[SimpleNamespace(finish_reason="STOP")],
            sdk_http_response=SimpleNamespace(headers={}),
        )

    provider = GeminiProvider({"model_name": "gemini-2.5-flash", "api_key": "g-test"})
    provider._client = SimpleNamespace(
        models=SimpleNamespace(generate_content=fake_generate_content)
    )

    result = provider.generate_with_history(
        [
            {"role": "system", "content": "sys-inline"},
            {"role": "user", "content": "part1"},
            {"role": "user", "content": "part2"},
            {"role": "assistant", "content": "reply1"},
        ],
        system_prompt="sys-top",
    )

    assert captured["config"]["system_instruction"] == "sys-top\n\nsys-inline"
    assert len(captured["contents"]) == 2
    assert captured["contents"][0]["role"] == "user"
    assert captured["contents"][0]["parts"] == [{"text": "part1"}, {"text": "part2"}]
    assert captured["contents"][1]["role"] == "model"
    assert result.cached_input_tokens == 0
    assert result.reasoning_tokens == 7


def test_gemini_quota_failure_and_retry_info_mapping() -> None:
    class FakeQuotaError(Exception):
        def __init__(self, msg: str):
            super().__init__(msg)
            self.code = 429
            self.status = "RESOURCE_EXHAUSTED"
            self.details = {
                "error": {
                    "details": [
                        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12.5s"},
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [{"quotaId": "GenerateRequestsPerDayPerProject"}],
                        },
                    ]
                }
            }

    provider = GeminiProvider({"model_name": "gemini-2.5-flash", "api_key": "g-test"})
    mapped = provider._map_sdk_error(FakeQuotaError("Quota exceeded"))
    assert isinstance(mapped, RateLimitExceededError)
    assert mapped.retry_after_s == 12.5
    assert mapped.snapshot is not None
    assert mapped.snapshot.is_daily_quota is True


# ---------------------------------------------------------------------------
# 5. OpenAIProvider Wire Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_id", ["o1", "o3-mini", "o4-mini", "gpt-5", "openai/gpt-5-mini"])
def test_openai_reasoning_dialect(model_id: str) -> None:
    assert is_reasoning_model(model_id) is True
    provider = OpenAIProvider(
        {"model_name": model_id, "api_key": "oa-test", "temperature": 0.2, "max_tokens": 512}
    )
    payload = provider._build_chat_payload(
        [{"role": "user", "content": "think"}],
        system_prompt="Be concise.",
    )
    assert payload["max_completion_tokens"] == 512
    assert "max_tokens" not in payload
    assert "temperature" not in payload
    assert payload["messages"][0]["role"] == "developer"


def test_openai_responses_azure_url_and_pooled_httpx_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append({"url": str(request.url), "headers": dict(request.headers)})
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "output_text": "hello from responses",
                "status": "completed",
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 4,
                    "input_tokens_details": {"cached_tokens": 3},
                    "output_tokens_details": {"reasoning_tokens": 2},
                },
            },
            headers={"x-ratelimit-remaining-requests": "99"},
        )

    transport = httpx.MockTransport(handler)
    mock_client = httpx.Client(transport=transport)

    provider = OpenAIProvider(
        {
            "model_name": "gpt-4o",
            "api_key": "az-test",
            "azure_endpoint": "https://example.openai.azure.com",
            "api_version": "2025-01-01-preview",
            "api_mode": "responses",
            "use_httpx_fallback": True,
        }
    )
    provider._sdk_unavailable = True

    class _FakeCtx:
        def __enter__(self):
            return mock_client

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(provider, "_http_client", lambda timeout: _FakeCtx())

    result = provider.generate_with_usage("ping", prompt_cache_key="cache-1")
    mock_client.close()

    assert result.text == "hello from responses"
    assert result.input_tokens == 11
    assert result.output_tokens == 4
    assert result.cached_input_tokens == 3
    assert result.reasoning_tokens == 2
    assert len(calls) == 1
    assert (
        calls[0]["url"]
        == "https://example.openai.azure.com/openai/deployments/gpt-4o/responses?api-version=2025-01-01-preview"
    )
    assert calls[0]["headers"]["api-key"] == "az-test"


# ---------------------------------------------------------------------------
# 6. AntigravityProvider Wire Invariants
# ---------------------------------------------------------------------------


def test_antigravity_system_folding_and_token_clamping() -> None:
    prompt, folded = _fold_history(
        [
            {"role": "system", "content": "rule-2"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "follow-up"},
        ],
        system_prompt="rule-1",
    )
    assert folded == "rule-1\n\nrule-2"
    assert "User: first" in prompt
    assert "Assistant: answer" in prompt
    assert "follow-up" in prompt

    provider = AntigravityProvider({"model_name": "gemini-2.5-flash", "api_key": "ag-test"})
    fake_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=20,
            candidates_token_count=8,
            cached_content_token_count=-5,
            thoughts_token_count=6,
        )
    )
    result = provider._extract_result(fake_resp, "done", elapsed=0.25, ttft_s=0.1)
    assert isinstance(result, GenerateResult)
    assert result.input_tokens == 20
    assert result.output_tokens == 8
    assert result.cached_input_tokens == 0
    assert result.reasoning_tokens == 6
    assert result.ttft_s == 0.1


def test_antigravity_generate_with_mocked_sdk() -> None:
    class FakeResp:
        def __init__(self) -> None:
            self.usage_metadata = SimpleNamespace(
                prompt_token_count=9,
                candidates_token_count=3,
                cached_content_token_count=4,
                thoughts_token_count=2,
            )

        def __aiter__(self):
            async def _gen():
                yield "hi "
                yield "there"

            return _gen()

        async def text(self) -> str:
            return "hi there"

    class FakeAgent:
        def __init__(self, config) -> None:
            self.config = config

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def chat(self, prompt: str):
            assert prompt == "hello"
            return FakeResp()

    provider = AntigravityProvider({"model_name": "gemini-2.5-flash", "api_key": "ag-test"})
    provider._sdk = SimpleNamespace(
        Agent=FakeAgent,
        LocalAgentConfig=MagicMock(side_effect=lambda **kw: kw),
        CapabilitiesConfig=MagicMock(side_effect=lambda **kw: kw),
    )

    result = provider.generate_with_usage("hello")
    assert result.text == "hi there"
    assert result.cached_input_tokens == 4
    assert result.reasoning_tokens == 2

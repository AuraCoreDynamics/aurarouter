import json
import time
from collections.abc import AsyncIterator

import httpx

from aurarouter._logging import get_logger
from aurarouter.errors import (
    ContextLengthExceededError,
    ProviderTransientError,
    RateLimitExceededError,
)
from aurarouter.media import format_openai_content, format_openai_messages
from aurarouter.providers.base import BaseProvider
from aurarouter.ratelimit.models import RateLimitSnapshot
from aurarouter.ratelimit.parsers import parse_rate_limit_headers
from aurarouter.savings.models import GenerateResult

logger = get_logger("AuraRouter.LlamaCppServer")

_LLAMACPP_CTX_KEYWORDS = (
    "exceed_context_size",
    "exceeds the available context size",
    "context_length_exceeded",
    "n_ctx",
    "too many tokens",
    "prompt is too long",
)


def _classify_llamacpp_error(exc: httpx.HTTPStatusError) -> Exception:
    resp = exc.response
    status = getattr(resp, "status_code", 0)
    raw_headers = getattr(resp, "headers", None)
    hdr_dict = dict(raw_headers) if isinstance(raw_headers, (dict, httpx.Headers)) else {}
    try:
        body_text = resp.text if isinstance(resp.text, str) else ""
    except Exception:
        body_text = ""
    lower = body_text.lower()

    if status == 429:
        snap = parse_rate_limit_headers(hdr_dict, error_body=body_text)
        return RateLimitExceededError(str(exc), snapshot=snap)

    if status in (400, 413, 422) and any(kw in lower for kw in _LLAMACPP_CTX_KEYWORDS):
        return ContextLengthExceededError(str(exc))

    if status == 503 and ("slot" in lower or "loading model" not in lower and "busy" in lower):
        snap = RateLimitSnapshot(slot_utilization=1.0, retry_after_s=1.0)
        return RateLimitExceededError(str(exc), snapshot=snap)

    if status >= 500:
        return ProviderTransientError(str(exc), status_code=status)

    return exc


class LlamaCppServerProvider(BaseProvider):
    """HTTP provider for llama-server (llama.cpp's built-in HTTP server).

    Talks to a running ``llama-server`` instance over HTTP via the
    ``/completion`` endpoint.  This requires zero native Python dependencies
    — only ``httpx`` (already a core dependency).

    Expected config in auraconfig.yaml::

        local_llama_server:
          provider: llamacpp-server
          endpoint: http://localhost:8080
          parameters:
            temperature: 0.1
            n_predict: 2048
    """

    def generate(self, prompt: str, json_mode: bool = False,
                 response_schema: dict | None = None, return_tokens: bool = False,
                 images: list[dict] | None = None) -> str:
        return self.generate_with_usage(prompt, json_mode=json_mode,
                                        response_schema=response_schema, return_tokens=return_tokens,
                                        images=images).text

    def generate_with_usage(
        self, prompt: str, json_mode: bool = False,
        response_schema: dict | None = None, return_tokens: bool = False,
        images: list[dict] | None = None,
    ) -> GenerateResult:
        if images:
            return self.generate_with_history(
                [{"role": "user", "content": prompt, "images": images}],
                json_mode=json_mode,
                return_tokens=return_tokens,
                response_schema=response_schema,
            )
        endpoint = self.config.get("endpoint", "http://localhost:8080")
        url = endpoint.rstrip("/") + "/completion"
        params = self.config.get("parameters", {})
        timeout = self.config.get("timeout", 120.0)

        payload: dict = {
            "prompt": prompt,
            "temperature": params.get("temperature", 0.8),
            "top_p": params.get("top_p", 0.95),
            "top_k": params.get("top_k", 40),
            "repeat_penalty": params.get("repeat_penalty", 1.1),
            "n_predict": params.get("n_predict", 2048),
            "cache_prompt": bool(params.get("cache_prompt", True)),
            "stream": False,
        }

        if return_tokens:
            payload["n_probs"] = 1
            payload["cache_prompt"] = True

        if response_schema is not None:
            payload["response_format"] = {"type": "json_object", "schema": response_schema}
        elif json_mode:
            payload["json_schema"] = {
                "type": "object",
                "properties": {},
                "additionalProperties": True,
            }

        t0 = time.monotonic()
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, json=payload)
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise _classify_llamacpp_error(exc) from exc
            elapsed = time.monotonic() - t0
            data = resp.json()

            timings = data.get("timings") if isinstance(data, dict) else None
            prompt_ms = timings.get("prompt_ms") if isinstance(timings, dict) else None
            ttft_s = (float(prompt_ms) / 1000.0) if prompt_ms is not None else elapsed

            tokens_out = None
            logprobs_out = None
            if return_tokens:
                import math
                tokens_out = []
                logprobs_out = []
                probs = data.get("completion_probabilities", [])
                for p in probs:
                    top = p.get("probs", [{}])[0]
                    tokens_out.append(top.get("tok_id", 0))
                    prob_val = top.get("prob", 1.0)
                    logprobs_out.append(
                        math.log(max(float(prob_val), 1e-30))
                        if isinstance(prob_val, (int, float))
                        and not isinstance(prob_val, bool)
                        and math.isfinite(prob_val)
                        and prob_val > 0
                        else -100.0
                    )

            return GenerateResult(
                text=data.get("content", ""),
                input_tokens=data.get("tokens_evaluated", 0) or 0,
                output_tokens=data.get("tokens_predicted", 0) or 0,
                tokens=tokens_out,
                logprobs=logprobs_out,
                ttft_s=ttft_s,
            )

    def generate_with_history(
        self,
        messages: list[dict],
        system_prompt: str = "",
        json_mode: bool = False,
        return_tokens: bool = False,
        response_schema: dict | None = None,
    ) -> GenerateResult:
        """Multi-turn generation via llama.cpp server /v1/chat/completions."""
        all_messages = []
        if system_prompt:
            all_messages.append({"role": "system", "content": system_prompt})
        all_messages.extend(format_openai_messages(messages))

        endpoint = self.config.get("endpoint", "http://localhost:8080")
        url = f"{endpoint.rstrip('/')}/v1/chat/completions"

        params = self.config.get("parameters", {})
        payload = {
            "messages": all_messages,
            "temperature": params.get("temperature", 0.7),
            "n_predict": params.get("n_predict", 4096),
            "cache_prompt": bool(params.get("cache_prompt", True)),
            "stream": False,
        }
        if return_tokens:
            payload["n_probs"] = 1
            payload["cache_prompt"] = True

        if response_schema is not None:
            payload["response_format"] = {"type": "json_object", "schema": response_schema}
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}

        timeout = self.config.get("timeout", 120.0)
        try:
            t0 = time.monotonic()
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, json=payload)
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise _classify_llamacpp_error(exc) from exc
                elapsed = time.monotonic() - t0
                data = resp.json()

            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            choice = data["choices"][0]
            timings = data.get("timings") if isinstance(data, dict) else None
            prompt_ms = timings.get("prompt_ms") if isinstance(timings, dict) else None
            ttft_s = (float(prompt_ms) / 1000.0) if prompt_ms is not None else elapsed

            tokens_out = None
            logprobs_out = None
            if return_tokens:
                import math
                tokens_out = []
                logprobs_out = []
                lp_data = choice.get("logprobs") or {}
                content_lps = lp_data.get("content")
                if content_lps:
                    for item in content_lps:
                        tokens_out.append(item.get("token_id", 0))
                        prob_val = item.get("prob", item.get("logprob", -100.0))
                        if "logprob" in item:
                            logprobs_out.append(item["logprob"])
                        else:
                            logprobs_out.append(
                                math.log(max(float(prob_val), 1e-30))
                                if isinstance(prob_val, (int, float))
                                and not isinstance(prob_val, bool)
                                and math.isfinite(prob_val)
                                and prob_val > 0
                                else -100.0
                            )

            return GenerateResult(
                text=text,
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                model_id=self.config.get("model_name", ""),
                provider="llamacpp-server",
                context_limit=self.get_context_limit(),
                tokens=tokens_out,
                logprobs=logprobs_out,
                ttft_s=ttft_s,
            )
        except httpx.ConnectError:
            return super().generate_with_history(messages, system_prompt, json_mode, return_tokens=return_tokens)

    def generate_stream_sync(
        self, prompt: str, json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
    ):
        """Synchronous generator yielding response tokens via llama.cpp SSE."""
        endpoint = self.config.get("endpoint", "http://localhost:8080")
        params = self.config.get("parameters", {})
        timeout = self.config.get("timeout", 120.0)

        if images:
            url = f"{endpoint.rstrip('/')}/v1/chat/completions"
            payload: dict = {
                "messages": [{"role": "user", "content": format_openai_content(prompt, images)}],
                "temperature": params.get("temperature", 0.7),
                "n_predict": params.get("n_predict", 4096),
                "cache_prompt": bool(params.get("cache_prompt", True)),
                "stream": True,
            }
            if response_schema is not None:
                payload["response_format"] = {"type": "json_object", "schema": response_schema}
            elif json_mode:
                payload["response_format"] = {"type": "json_object"}
            with httpx.Client(timeout=timeout) as client:
                with client.stream("POST", url, json=payload) as resp:
                    if getattr(resp, "status_code", 200) >= 400:
                        resp.read()
                    try:
                        resp.raise_for_status()
                    except httpx.HTTPStatusError as exc:
                        raise _classify_llamacpp_error(exc) from exc
                    for line in resp.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[len("data: "):]
                        if data_str.strip() == "[DONE]":
                            return
                        chunk = json.loads(data_str)
                        token = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                        if token:
                            yield token
            return

        url = endpoint.rstrip("/") + "/completion"

        payload: dict = {
            "prompt": prompt,
            "temperature": params.get("temperature", 0.8),
            "top_p": params.get("top_p", 0.95),
            "top_k": params.get("top_k", 40),
            "repeat_penalty": params.get("repeat_penalty", 1.1),
            "n_predict": params.get("n_predict", 2048),
            "cache_prompt": bool(params.get("cache_prompt", True)),
            "stream": True,
        }
        if response_schema is not None:
            payload["response_format"] = {"type": "json_object", "schema": response_schema}
        elif json_mode:
            payload["json_schema"] = {
                "type": "object",
                "properties": {},
                "additionalProperties": True,
            }

        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", url, json=payload) as resp:
                if getattr(resp, "status_code", 200) >= 400:
                    resp.read()
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise _classify_llamacpp_error(exc) from exc
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[len("data: "):]
                    if data_str.strip() == "[DONE]":
                        return
                    chunk = json.loads(data_str)
                    token = chunk.get("content", "")
                    if token:
                        yield token
                    if chunk.get("stop"):
                        return

    async def generate_stream(
        self, prompt: str, json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """Stream tokens from llama.cpp /completion (or /v1/chat/completions for multimodal) via SSE."""
        if images:
            async for token in self.generate_stream_with_history(
                [{"role": "user", "content": prompt, "images": images}],
                json_mode=json_mode,
                response_schema=response_schema,
            ):
                yield token
            return
        endpoint = self.config.get("endpoint", "http://localhost:8080")
        url = endpoint.rstrip("/") + "/completion"
        params = self.config.get("parameters", {})
        timeout = self.config.get("timeout", 120.0)

        payload: dict = {
            "prompt": prompt,
            "temperature": params.get("temperature", 0.8),
            "top_p": params.get("top_p", 0.95),
            "top_k": params.get("top_k", 40),
            "repeat_penalty": params.get("repeat_penalty", 1.1),
            "n_predict": params.get("n_predict", 2048),
            "cache_prompt": bool(params.get("cache_prompt", True)),
            "stream": True,
        }
        if response_schema is not None:
            payload["response_format"] = {"type": "json_object", "schema": response_schema}
        elif json_mode:
            payload["json_schema"] = {
                "type": "object",
                "properties": {},
                "additionalProperties": True,
            }

        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if getattr(resp, "status_code", 200) >= 400:
                    await resp.aread()
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise _classify_llamacpp_error(exc) from exc
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[len("data: "):]
                    if data_str.strip() == "[DONE]":
                        return
                    chunk = json.loads(data_str)
                    token = chunk.get("content", "")
                    if token:
                        yield token
                    if chunk.get("stop"):
                        return

    async def generate_stream_with_history(
        self,
        messages: list[dict],
        system_prompt: str = "",
        json_mode: bool = False,
        response_schema: dict | None = None,
    ) -> AsyncIterator[str]:
        """Stream tokens from llama.cpp /v1/chat/completions via SSE."""
        all_messages = []
        if system_prompt:
            all_messages.append({"role": "system", "content": system_prompt})
        all_messages.extend(format_openai_messages(messages))

        endpoint = self.config.get("endpoint", "http://localhost:8080")
        url = f"{endpoint.rstrip('/')}/v1/chat/completions"

        params = self.config.get("parameters", {})
        payload: dict = {
            "messages": all_messages,
            "temperature": params.get("temperature", 0.7),
            "n_predict": params.get("n_predict", 4096),
            "cache_prompt": bool(params.get("cache_prompt", True)),
            "stream": True,
        }
        if response_schema is not None:
            payload["response_format"] = {"type": "json_object", "schema": response_schema}
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}

        timeout = self.config.get("timeout", 120.0)

        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if getattr(resp, "status_code", 200) >= 400:
                    await resp.aread()
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise _classify_llamacpp_error(exc) from exc
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[len("data: "):]
                    if data_str.strip() == "[DONE]":
                        return
                    chunk = json.loads(data_str)
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    token = delta.get("content", "")
                    if token:
                        yield token

    def get_slot_telemetry(self) -> RateLimitSnapshot | None:
        """Query llama.cpp ``GET /slots`` for active slot utilization."""
        try:
            endpoint = self.config.get("endpoint", "http://localhost:8080")
            resp = httpx.get(f"{endpoint.rstrip('/')}/slots", timeout=1.5)
            if resp.status_code != 200:
                return None
            slots = resp.json()
            if not isinstance(slots, list) or not slots:
                return None
            busy = sum(
                1 for s in slots
                if isinstance(s, dict) and (s.get("is_processing") or s.get("state", 0) != 0)
            )
            return RateLimitSnapshot(slot_utilization=busy / len(slots))
        except Exception:
            logger.debug("providers.llamacpp_server.get_slot_telemetry_error", exc_info=True)
            return None

    def get_telemetry(self):
        """Check if the external llama-server is reachable."""
        from urllib.parse import urlparse

        try:
            from aurarouter.auragrid.contracts import ModelState, ModelTelemetry
        except ImportError:
            return None
        model_id = self.config.get("model_name", self.config.get("endpoint", "unknown"))
        slots_free: int | None = None
        vram_usage_mb: float | None = None
        endpoint = self.config.get("endpoint", "http://localhost:8080")
        try:
            resp = httpx.get(f"{endpoint.rstrip('/')}/health", timeout=2.0)
            state = ModelState.WARM if resp.status_code == 200 else ModelState.COLD
            if state == ModelState.WARM:
                try:
                    s_resp = httpx.get(f"{endpoint.rstrip('/')}/slots", timeout=1.5)
                    if s_resp.status_code == 200:
                        slots = s_resp.json()
                        if isinstance(slots, list):
                            busy = sum(
                                1 for s in slots
                                if isinstance(s, dict) and (s.get("is_processing") or s.get("state", 0) != 0)
                            )
                            slots_free = max(0, len(slots) - busy)
                except Exception:
                    pass
                host = (urlparse(endpoint).hostname or "").lower()
                if host in ("127.0.0.1", "localhost", "::1"):
                    from aurarouter.gpu import probe_gpu_vram_mb_cached

                    vram_usage_mb, _ = probe_gpu_vram_mb_cached(ttl_s=5.0)
        except Exception as ex:  # noqa: F841
            logger.debug("providers.llamacpp_server.get_telemetry_error", exc_info=True)
            state = ModelState.COLD
        return ModelTelemetry(
            model_id=model_id,
            provider_name=self.__class__.__name__,
            state=state,
            context_slots_free=slots_free,
            vram_usage_mb=vram_usage_mb,
        )

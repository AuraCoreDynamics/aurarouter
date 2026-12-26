import logging
import os
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional

import httpx

from aurarouter.savings.models import GenerateResult

_REAL_HTTPX_CLIENT = httpx.Client
_LOGGER = logging.getLogger("AuraRouter.Providers")
_HOST_SECRET_RESOLVER: Callable[[str], Optional[str]] | None = None


def set_host_secret_resolver(fn: Callable[[str], Optional[str]] | None) -> None:
    """Register (or clear) a host-injected secret resolver (e.g. ``host.get_secret``)."""
    global _HOST_SECRET_RESOLVER
    _HOST_SECRET_RESOLVER = fn


def resolve_secret_value(env_key: str) -> Optional[str]:
    """Resolve a secret by logical name: host resolver -> AuraSprout vault -> os.environ."""
    if not env_key:
        return None

    # 1. Host-injected secret resolver (AuraSprout / AuraGrid proxy worker)
    resolver = _HOST_SECRET_RESOLVER
    if resolver is not None:
        try:
            val = resolver(env_key)
            if val:
                return str(val)
        except PermissionError:
            _LOGGER.warning(
                "Host secret resolver denied access to '%s' (check services[].requiredSecrets or services[].optionalSecrets)",
                env_key,
            )
        except Exception as exc:
            _LOGGER.debug("Host secret resolver failed for '%s': %s", env_key, type(exc).__name__)

    # 2. Standalone AuraSprout vault read-only fallback (when importable and initialized)
    try:
        from aurasprout.secrets.store import SproutSecretStore

        store = SproutSecretStore()
        if store.vault_path.exists():
            record = store.get(env_key)
            if isinstance(record, dict) and record.get("value"):
                return str(record["value"])
    except ImportError:
        pass
    except Exception as exc:
        _LOGGER.debug("AuraSprout vault lookup skipped for '%s': %s", env_key, type(exc).__name__)

    # 3. Legacy environment variable fallback
    env_val = os.environ.get(env_key)
    return env_val if env_val else None


class BaseProvider(ABC):
    """Abstract base for all LLM providers."""

    def __init__(self, model_config: dict):
        self.config = model_config
        self._last_stream_ctx: ContextVar[tuple[GenerateResult | None, bool] | None] = ContextVar(
            f"aurarouter_stream_meta_{id(self)}",
            default=None,
        )

    def _get_stream_ctx(self) -> ContextVar[tuple[GenerateResult | None, bool] | None]:
        ctx = getattr(self, "_last_stream_ctx", None)
        if ctx is None:
            ctx = ContextVar(f"aurarouter_stream_meta_{id(self)}", default=None)
            self._last_stream_ctx = ctx
        return ctx

    def _record_stream_result(
        self,
        result: GenerateResult | None,
        *,
        simulated_stream: bool = False,
    ) -> None:
        """Stash stream-level metadata (rate-limit headers, token usage, simulated flag) per task/thread."""
        self._get_stream_ctx().set((result, simulated_stream))

    def consume_last_stream_result(self) -> tuple[GenerateResult | None, bool]:
        """Consume and clear the stashed ``(GenerateResult, simulated_stream)`` for the current task/thread."""
        ctx = self._get_stream_ctx()
        val = ctx.get()
        ctx.set(None)
        if val is None:
            return None, False
        return val

    def supports_modality(self, modality: str) -> bool:
        """Return True if this provider's model config declares support for *modality*."""
        from aurarouter.media import model_supports_modality

        return model_supports_modality(self.config, modality)

    @abstractmethod
    def generate(self, prompt: str, json_mode: bool = False,
                 response_schema: dict | None = None, return_tokens: bool = False,
                 images: list[dict] | None = None) -> str:
        """Send a prompt and return the text response."""
        ...

    def generate_with_usage(
        self, prompt: str, json_mode: bool = False,
        response_schema: dict | None = None, return_tokens: bool = False,
        images: list[dict] | None = None,
    ) -> GenerateResult:
        """Generate a response with token-usage metadata.

        The default implementation delegates to ``generate()`` and returns
        zero token counts.  Providers that can report usage should override
        this method.
        """
        extra_kw: dict = {}
        if images:
            extra_kw["images"] = images
        try:
            text = self.generate(
                prompt,
                json_mode=json_mode,
                response_schema=response_schema,
                return_tokens=return_tokens,
                **extra_kw,
            )
        except TypeError as exc:
            if images:
                raise ValueError(
                    f"{type(self).__name__} does not accept image inputs."
                ) from exc
            # Backward compatibility: subclasses that haven't adopted response_schema/return_tokens yet
            text = self.generate(prompt, json_mode=json_mode)
        return GenerateResult(text=text)

    def generate_with_history(
        self,
        messages: list[dict],
        system_prompt: str = "",
        json_mode: bool = False,
        return_tokens: bool = False,
    ) -> GenerateResult:
        """Session-aware generation with message history.

        Args:
            messages: List of {"role": "user"|"assistant"|"system", "content": str}
            system_prompt: Optional system instruction prepended to context
            json_mode: Request JSON-formatted output

        Returns:
            GenerateResult with text, token counts, and optional gist.

        Default implementation concatenates messages into a single prompt
        and calls generate_with_usage(). Providers should override for
        native multi-turn support (e.g., Ollama /api/chat).
        """
        parts = []
        if system_prompt:
            parts.append(f"[System]\n{system_prompt}\n")
        for msg in messages:
            role = msg.get("role", "user").capitalize()
            content = msg.get("content", "")
            parts.append(f"[{role}]\n{content}\n")
        combined_prompt = "\n".join(parts)
        return self.generate_with_usage(combined_prompt, json_mode=json_mode, return_tokens=return_tokens)

    async def generate_stream(
        self, prompt: str, json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """Yield response tokens. Default: yield complete response from generate_with_usage()."""
        extra_kw: dict = {}
        if images:
            extra_kw["images"] = images
        try:
            res = self.generate_with_usage(prompt, json_mode=json_mode, response_schema=response_schema, **extra_kw)
        except TypeError:
            res = self.generate_with_usage(prompt, json_mode=json_mode)
        self._record_stream_result(res, simulated_stream=True)
        yield res.text

    def generate_stream_sync(
        self, prompt: str, json_mode: bool = False,
        response_schema: dict | None = None,
        images: list[dict] | None = None,
    ):
        """Synchronous generator yielding response tokens."""
        extra_kw: dict = {}
        if images:
            extra_kw["images"] = images
        try:
            res = self.generate_with_usage(prompt, json_mode=json_mode, response_schema=response_schema, **extra_kw)
        except TypeError:
            res = self.generate_with_usage(prompt, json_mode=json_mode)
        self._record_stream_result(res, simulated_stream=True)
        yield res.text

    async def generate_stream_with_history(
        self,
        messages: list[dict],
        system_prompt: str = "",
        json_mode: bool = False,
    ) -> AsyncIterator[str]:
        """Streaming variant of generate_with_history()."""
        result = self.generate_with_history(
            messages, system_prompt, json_mode=json_mode
        )
        self._record_stream_result(result, simulated_stream=True)
        yield result.text

    def get_context_limit(self) -> int:
        """Return the model's context window size in tokens.

        Default reads from config["context_limit"]. Providers may override
        to report dynamically (e.g., from model metadata).
        Returns 0 if unknown.
        """
        return self.config.get("context_limit", 0)

    def get_telemetry(self):
        """Return current model telemetry. Override in subclasses that support state reporting."""
        try:
            from aurarouter.auragrid.contracts import ModelState, ModelTelemetry
        except ImportError:
            return None
        return ModelTelemetry(
            model_id=self.config.get("model_name", "unknown"),
            provider_name=self.__class__.__name__,
            state=ModelState.UNKNOWN,
        )

    def resolve_api_key(self) -> Optional[str]:
        """Resolve an API key from config literal, host secret resolver, vault, or env."""
        key = self.config.get("api_key")
        if key and "YOUR_PASTED_KEY" not in str(key) and "YOUR_API_KEY" not in str(key):
            return key
        env_key = self.config.get("env_key")
        if env_key:
            return resolve_secret_value(env_key)
        return None

    @contextmanager
    def _http_client(self, timeout: float, client_factory=None):
        """Yield a pooled ``httpx.Client`` for ``timeout``, or a transient mock in tests."""
        factory = client_factory or httpx.Client
        lock = getattr(self, "_http_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._http_lock = lock
        clients = getattr(self, "_http_clients", None)
        if clients is None:
            clients = {}
            self._http_clients = clients

        key = float(timeout)
        with lock:
            existing = clients.get(key)
            if existing is not None and not getattr(existing, "is_closed", False):
                client = existing
                pooled = True
            else:
                client = factory(timeout=timeout)
                pooled = isinstance(client, _REAL_HTTPX_CLIENT)
                if pooled:
                    clients[key] = client

        if pooled:
            yield client
        else:
            with client as transient:
                yield transient

    def close(self) -> None:
        """Close any pooled HTTP clients held by this provider."""
        lock = getattr(self, "_http_lock", None)
        clients = getattr(self, "_http_clients", None)
        if not clients:
            return
        if lock is not None:
            with lock:
                items = list(clients.values())
                clients.clear()
        else:
            items = list(clients.values())
            clients.clear()
        for client in items:
            try:
                client.close()
            except Exception:
                pass

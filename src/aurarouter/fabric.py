import asyncio
import contextvars
import hashlib
import importlib
import inspect
import math
import os
import queue
import random
import threading
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

import httpx

from aurarouter._logging import get_logger
from aurarouter.budgeter import PreDispatchBudgeter, resolve_effective_context_limit
from aurarouter.circuit_breaker import CircuitBreakerRegistry
from aurarouter.config import ConfigLoader
from aurarouter.errors import (
    ContextLengthExceededError,
    ProviderTransientError,
    RateLimitExceededError,
)
from aurarouter.event_reporter import EventReporter
from aurarouter.grid_discovery import start_grid_discovery
from aurarouter.media import ImageInput, normalize_images, resolve_vision_schema
from aurarouter.models.routing_context import RoutingContext
from aurarouter.providers import BaseProvider, get_provider
from aurarouter.providers.ollama import OllamaProvider
from aurarouter.ratelimit import RateLimitQuota, RateLimitTracker, RateState
from aurarouter.ratelimit.state_store import CooldownStateStore
from aurarouter.routing_schema import (
    normalize_context_budget_config,
    normalize_failover_projection_config,
    normalize_rate_limits_config,
    normalize_resilience_config,
    normalize_routing_stack_config,
    normalize_scorer_config,
    normalize_streaming_config,
)
from aurarouter.routing_stack import (
    CandidateEvalContext,
    PosteriorSnapshotCache,
    RoutingDecisionTrace,
    RoutingPolicyStack,
)
from aurarouter.savings.models import GenerateResult, UsageRecord
from aurarouter.savings.pricing import (
     PricingCatalog,
    is_cloud_tier,
    resolve_canonical_vendor,
)
from aurarouter.scorer import AuraScorer
from aurarouter.sessions.projector import (
    SessionProjector,
    TargetContextBudget,
)

logger = get_logger("AuraRouter.Fabric")

# Callback type: (role, model_id, success, elapsed_seconds[, input_tokens, output_tokens])
ModelTriedCallback = Callable[..., None]


def _consume_provider_stream_meta(provider: Any) -> tuple[GenerateResult | None, bool]:
    """Safely consume ``(GenerateResult, simulated_stream)`` from a BaseProvider (ignoring MagicMocks)."""
    fn = getattr(provider, "consume_last_stream_result", None)
    if callable(fn):
        try:
            res = fn()
            if (
                isinstance(res, tuple)
                and len(res) == 2
                and (res[0] is None or isinstance(res[0], GenerateResult))
                and isinstance(res[1], bool)
            ):
                return res
        except Exception:
            pass
    return None, False


class _SyncStreamFailure(Exception):
    """Wraps a provider exception raised inside ``_stream_sync_with_ttft_deadline``."""

    def __init__(
        self,
        cause: BaseException,
        *,
        tokens_emitted: bool,
        meta: GenerateResult | None = None,
        sim: bool = False,
    ) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.tokens_emitted = tokens_emitted
        self.meta = meta
        self.sim = sim


class _SyncStreamCallbackError(Exception):
    """Wraps an exception raised by the caller's ``on_token`` callback."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


def _stream_sync_with_ttft_deadline(
    provider: Any,
    prompt: str,
    gen_kwargs: dict[str, Any],
    on_token: Callable[[str], None],
    ttft_deadline: float,
) -> tuple[str, float | None, GenerateResult | None, bool]:
    """Execute ``provider.generate_stream_sync`` enforcing a pre-first-token TTFT deadline
    and deterministic ``gen.close()`` cleanup on error or ``on_token`` failure (QA 3.4).
    """
    q: queue.Queue[tuple[str, Any]] = queue.Queue()
    cancel = threading.Event()
    closed_evt = threading.Event()

    def _produce() -> None:
        gen = None
        try:
            gen = provider.generate_stream_sync(prompt, **gen_kwargs)
            for tok in gen:
                if cancel.is_set():
                    break
                q.put(("tok", tok))
                if cancel.is_set():
                    break
            meta, sim = _consume_provider_stream_meta(provider)
            q.put(("done", (meta, sim)))
        except BaseException as exc:
            meta, sim = _consume_provider_stream_meta(provider)
            q.put(("err", (exc, meta, sim)))
        finally:
            if gen is not None and hasattr(gen, "close"):
                try:
                    gen.close()
                except Exception:
                    pass
            closed_evt.set()

    t0 = time.monotonic()
    tokens_emitted = False
    first_ttft_s: float | None = None
    tokens: list[str] = []

    worker = threading.Thread(
        target=contextvars.copy_context().run,
        args=(_produce,),
        daemon=True,
    )
    worker.start()

    try:
        try:
            kind, payload = q.get(timeout=ttft_deadline if ttft_deadline > 0 else None)
        except queue.Empty as exc:
            cancel.set()
            raise TimeoutError(
                f"Synchronous stream exceeded TTFT deadline ({ttft_deadline:.2f}s)"
            ) from exc

        while True:
            if kind == "tok":
                if first_ttft_s is None:
                    first_ttft_s = time.monotonic() - t0
                tokens_emitted = True
                on_token(payload)
                tokens.append(payload)
                kind, payload = q.get()
            elif kind == "done":
                meta, sim = payload
                eff_ttft = (meta.ttft_s if meta is not None else None) if sim else first_ttft_s
                return "".join(tokens), eff_ttft, meta, sim
            elif kind == "err":
                exc_val, meta, sim = payload
                raise _SyncStreamFailure(
                    exc_val, tokens_emitted=tokens_emitted, meta=meta, sim=sim
                )
    except _SyncStreamFailure:
        raise
    except BaseException as caller_exc:
        cancel.set()
        closed_evt.wait(timeout=0.5)
        if tokens_emitted and not isinstance(caller_exc, TimeoutError):
            raise _SyncStreamCallbackError(caller_exc) from caller_exc
        raise
    finally:
        cancel.set()
        closed_evt.wait(timeout=0.2)


def _emit_otel_routing_attributes(
    *,
    model_id: str,
    provider: str,
    routing_mode: str,
    headroom_score: float = 1.0,
    projection_applied: bool = False,
) -> None:
    """Attach OpenTelemetry GenAI semantic attributes to the active span if present."""
    try:
        trace = importlib.import_module("opentelemetry.trace")

        span = trace.get_current_span()
        if span is not None and span.is_recording():
            span.set_attribute("gen_ai.request.model", model_id)
            span.set_attribute("gen_ai.system", provider)
            span.set_attribute("aurarouter.routing.mode", routing_mode)
            span.set_attribute("aurarouter.ratelimit.headroom", float(headroom_score))
            span.set_attribute("aurarouter.projection.applied", bool(projection_applied))
    except Exception:
        pass


def _nonneg_int(val: Any, default: int = 0) -> int:
    """Coerce an arbitrary value to a clamped non-negative integer (>= 0)."""
    if val is None or isinstance(val, bool):
        return max(0, default)
    if isinstance(val, int):
        return max(0, val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return max(0, default)
        return max(0, int(val))
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return max(0, default)
        try:
            return max(0, int(stripped))
        except ValueError:
            return max(0, default)
    return max(0, default)


def _finite_nonneg_float(val: Any, default: float = 0.0) -> float:
    """Coerce an arbitrary value to a finite non-negative float (>= 0.0)."""
    if val is None or isinstance(val, bool):
        return max(0.0, default)
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return max(0.0, default)
    if not math.isfinite(fval):
        return max(0.0, default)
    return max(0.0, fval)


def _provider_accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    """Return True only when *fn* explicitly declares *kwarg_name* in its signature."""
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters


def _attach_lane_context(
    routing_context: Any,
    lane_context: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Thread optional domain-agnostic lane_context onto routing_context non-destructively."""
    if not isinstance(lane_context, dict):
        return None
    clean_lane = dict(lane_context)
    if routing_context is None:
        return clean_lane
    if isinstance(routing_context, dict):
        existing = routing_context.get("lane_context")
        if isinstance(existing, dict):
            merged = dict(existing)
            merged.update(clean_lane)
            routing_context["lane_context"] = merged
        else:
            routing_context["lane_context"] = clean_lane
        return clean_lane

    meta = getattr(routing_context, "metadata", None)
    if isinstance(meta, dict):
        existing = meta.get("lane_context")
        if isinstance(existing, dict):
            merged = dict(existing)
            merged.update(clean_lane)
            meta["lane_context"] = merged
        else:
            meta["lane_context"] = clean_lane
    try:
        setattr(routing_context, "lane_context", clean_lane)
    except Exception:
        pass
    return clean_lane


def _build_tail_continuation_messages(
    base_messages: list[dict[str, Any]],
    accumulated_text: str,
    max_tail_chars: int = 4000,
) -> list[dict[str, Any]]:
    """Build bounded continuation history without re-sending unbounded growing output."""
    messages_with_partial = list(base_messages)
    safe_limit = max(256, int(max_tail_chars))
    if len(accumulated_text) > safe_limit:
        tail_snippet = (
            f"[... {len(accumulated_text) - safe_limit} earlier chars omitted ...]\n"
            f"{accumulated_text[-safe_limit:]}"
        )
    else:
        tail_snippet = accumulated_text
    messages_with_partial.append({"role": "assistant", "content": tail_snippet})
    messages_with_partial.append(
        {
            "role": "user",
            "content": "Continue seamlessly from the exact point where your previous output ended.",
        }
    )
    return messages_with_partial


# ---------------------------------------------------------------------------
# Internal model attempt result (used by _try_model)
# ---------------------------------------------------------------------------

@dataclass
class _ModelAttempt:
    success: bool
    result: str | None = None
    error: str | None = None
    skipped: bool = False


# ---------------------------------------------------------------------------
# Token-bucket rate limiter (TG6) — used to throttle outbound XLM calls
# ---------------------------------------------------------------------------

@dataclass
class _TokenBucketRateLimiter:
    """Thread-safe token bucket. max_per_minute=0 means unlimited."""
    max_per_minute: int
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _tokens: float = field(init=False)
    _last_refill: float = field(default_factory=time.monotonic, repr=False)

    def __post_init__(self):
        self._tokens = float(self.max_per_minute)

    def acquire(self) -> bool:
        """Try to consume one token. Returns True if allowed."""
        if self.max_per_minute <= 0:
            return True
        with self._lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self._last_refill)
            self._last_refill = now
            # Refill at rate of max_per_minute tokens per 60 seconds
            self._tokens = min(
                float(self.max_per_minute),
                self._tokens + elapsed * self.max_per_minute / 60.0,
            )
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False


# ---------------------------------------------------------------------------
# Modifications schema for structured code-editing responses (TG6)
# ---------------------------------------------------------------------------

MODIFICATIONS_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "modifications": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "modification_type": {
                        "type": "string",
                        "enum": ["full_rewrite", "unified_diff"],
                    },
                    "content": {"type": "string", "description": "The complete code or the unified diff patch"},
                    "language": {"type": "string"},
                },
                "required": ["file_path", "modification_type", "content", "language"],
            },
        },
    },
    "required": ["modifications"],
}


def compile_modifications_schema(
    file_constraints: list[dict[str, str]] | None = None,
) -> dict:
    """Compile the modifications schema, optionally restricting per-file types.

    When file_constraints from TG2 mandate "unified_diff" for a specific file_path,
    the returned schema narrows the modification_type enum for that file to ONLY
    ["unified_diff"], using JSON Schema's if/then conditional composition.
    """
    import copy
    if not file_constraints:
        return MODIFICATIONS_SCHEMA
    schema = copy.deepcopy(MODIFICATIONS_SCHEMA)
    diff_only_files = [
        fc["path"] for fc in file_constraints
        if fc.get("preferred_modification") == "unified_diff"
    ]
    if not diff_only_files:
        return schema
    items = schema["properties"]["modifications"]["items"]
    conditionals = []
    for path in diff_only_files:
        conditionals.append({
            "if": {"properties": {"file_path": {"const": path}}},
            "then": {"properties": {"modification_type": {"type": "string", "enum": ["unified_diff"]}}},
        })
    items["allOf"] = conditionals
    return schema


class ComputeFabric:
    """N-model routing with graceful degradation.

    Iterates through a role's model chain until one provider returns a
    valid response, then stops.
    """

    def __init__(self, config: ConfigLoader, ollama_discovery=None, xlm_client=None,
                 triage_router=None, feedback_store=None, **kwargs):
        self._config = config
        self._provider_cache: Dict[str, BaseProvider] = {}
        self._provider_cache_lock = threading.Lock()
        self._ollama_discovery = ollama_discovery
        self._xlm_client = xlm_client
        self._triage_router = triage_router
        self._feedback_store = feedback_store
        self._usage_store = kwargs.get("usage_store")
        self._budget_manager = kwargs.get("budget_manager")
        self._privacy_auditor = kwargs.get("privacy_auditor")
        self._privacy_store = kwargs.get("privacy_store")
        self._anonymization_pipeline = kwargs.get("anonymization_pipeline")
        self._routing_advisors = kwargs.get("routing_advisors")
        self._sovereignty_gate = kwargs.get("sovereignty_gate")
        self._rag_pipeline = kwargs.get("rag_pipeline")
        self._runtime_registry = kwargs.get("runtime_registry")
        self._cost_engine = kwargs.get("cost_engine")
        self._pricing_catalog = PricingCatalog(
            config_resolver=getattr(config, "get_model_pricing", None)
        )
        self._explicit_rate_tracker = kwargs.get("rate_limit_tracker") is not None
        self._explicit_cooldown_store: CooldownStateStore | None = kwargs.get("cooldown_state_store")
        # TG6: Rate limiters for outbound XLM calls (default 50/min aug, 200/min usage)
        xlm_rl = config.config.get("xlm_rate_limit_per_minute", 50)
        usage_rl = config.config.get("usage_rate_limit_per_minute", 200)
        self._xlm_aug_limiter = _TokenBucketRateLimiter(max_per_minute=int(xlm_rl))
        self._xlm_usage_limiter = _TokenBucketRateLimiter(max_per_minute=int(usage_rl))
        # TG6: Retry budget (seconds) for the provider fallback chain. 0 = unlimited.
        self._retry_budget_seconds: float = float(
            config.config.get("max_retry_budget_seconds", 30)
        )
        # TG2: Bounded thread pool for fire-and-forget background events.
        self._event_reporter = EventReporter(
            max_workers=int(config.config.get("event_reporter_max_workers", 8)),
            max_queue_depth=int(config.config.get("event_reporter_max_queue_depth", 256)),
        )
        from aurarouter.trace_logger import TraceLogger
        telemetry_cfg = config.config.get("telemetry", {})
        trace_stateless = bool(
            telemetry_cfg.get("trace_stateless_requests", False)
            if isinstance(telemetry_cfg, dict)
            else False
        )
        self._trace_logger = TraceLogger(
            event_reporter=self._event_reporter,
            trace_stateless_requests=trace_stateless,
        )
        self._trace_lock = threading.Lock()
        if self._budget_manager is not None and hasattr(self._budget_manager, "set_event_reporter"):
            self._budget_manager.set_event_reporter(self._event_reporter)
        # T5.3: Replica count for distributed rate-limit budget splitting.
        # Reads AURACORE_REPLICA_COUNT env-var first, then config, then defaults to 1.
        _rc_env = os.environ.get("AURACORE_REPLICA_COUNT")
        _rc_cfg = config.config.get("replica_count", 1)
        _rc_raw = int(_rc_env) if _rc_env is not None and _rc_env.strip().isdigit() else int(_rc_cfg)
        self._replica_count: int = max(1, min(100, _rc_raw))
        # T7.1: Circuit breaker registry for provider fault tolerance
        res_cfg = self._get_resilience_cfg()
        _cb_threshold = int(res_cfg.get("failure_threshold", 5))
        _cb_timeout = float(res_cfg.get("reset_timeout", 60.0))
        self._circuit_breakers = kwargs.get("circuit_breakers") or CircuitBreakerRegistry(
            failure_threshold=_cb_threshold, reset_timeout=_cb_timeout,
        )

        # v2.1 / v2.2: Lock-free posterior cache, multi-dimensional GCRA rate tracker,
        # CooldownStateStore persistence, RoutingPolicyStack, SessionProjector,
        # PreDispatchBudgeter, and AuraScorer.
        self._posterior_cache = kwargs.get("posterior_cache") or PosteriorSnapshotCache()
        if self._feedback_store is not None and not kwargs.get("posterior_cache"):
            self._posterior_cache.hydrate_async(self._feedback_store, self._event_reporter)
        self._cooldown_store: CooldownStateStore | None = None
        self._rate_limit_tracker: RateLimitTracker = kwargs.get("rate_limit_tracker") or RateLimitTracker(
            replica_count=self._replica_count
        )
        self._routing_stack: RoutingPolicyStack
        self._session_projector: SessionProjector
        self._budgeter: PreDispatchBudgeter
        self._scorer: AuraScorer
        self._last_routing_trace: RoutingDecisionTrace | None = None
        self._refresh_v2_routing_components(reset_tracker=True)

        # Phase 2: Dynamic discovery loop client
        enable_discovery = config.get_xlm_config().get("enable_grid_discovery", False) or \
                           os.environ.get("AURACORE_ENABLE_GRID_DISCOVERY") == "true"
        if enable_discovery:
            try:
                loop = asyncio.get_running_loop()
                self._discovery_task = loop.create_task(start_grid_discovery(self))
                logger.info("Successfully scheduled grid discovery task in running loop.")
            except RuntimeError:
                logger.debug("Grid discovery task not scheduled: no running event loop in thread.")

    # ------------------------------------------------------------------
    # v2.1 Safe Config Readers & Component Wiring
    # ------------------------------------------------------------------

    def _get_rl_cfg(self) -> dict[str, Any]:
        fn = getattr(self._config, "get_rate_limits_config", None)
        if callable(fn):
            res = fn()
            if isinstance(res, dict):
                return res
        return normalize_rate_limits_config(getattr(self._config, "config", None))

    def _get_stack_cfg(self) -> dict[str, Any]:
        fn = getattr(self._config, "get_routing_stack_config", None)
        if callable(fn):
            res = fn()
            if isinstance(res, dict):
                return res
        return normalize_routing_stack_config(getattr(self._config, "config", None))

    def _get_proj_cfg(self) -> dict[str, Any]:
        fn = getattr(self._config, "get_failover_projection_config", None)
        if callable(fn):
            res = fn()
            if isinstance(res, dict):
                return res
        return normalize_failover_projection_config(getattr(self._config, "config", None))

    def _get_stream_cfg(self) -> dict[str, Any]:
        fn = getattr(self._config, "get_streaming_config", None)
        if callable(fn):
            res = fn()
            if isinstance(res, dict):
                return res
        return normalize_streaming_config(getattr(self._config, "config", None))

    def _get_budget_cfg(self) -> dict[str, Any]:
        fn = getattr(self._config, "get_context_budget_config", None)
        if callable(fn):
            res = fn()
            if isinstance(res, dict):
                return res
        return normalize_context_budget_config(getattr(self._config, "config", None))

    def _get_scorer_cfg(self) -> dict[str, Any]:
        fn = getattr(self._config, "get_scorer_config", None)
        if callable(fn):
            res = fn()
            if isinstance(res, dict):
                return res
        return normalize_scorer_config(getattr(self._config, "config", None))

    def _get_resilience_cfg(self) -> dict[str, Any]:
        fn = getattr(self._config, "get_resilience_config", None)
        if callable(fn):
            res = fn()
            if isinstance(res, dict):
                return res
        return normalize_resilience_config(getattr(self._config, "config", None))

    def _resolve_cooldown_store(self, rl_cfg: dict[str, Any]) -> CooldownStateStore | None:
        """Resolve CooldownStateStore without polluting global ~/.auracore state in in-memory unit tests."""
        if self._explicit_cooldown_store is not None:
            return self._explicit_cooldown_store
        if not bool(rl_cfg.get("persist_cooldowns", True)):
            return None
        raw_rl = (getattr(self._config, "config", None) or {}).get("rate_limits")
        explicit_state_path = raw_rl.get("state_path") if isinstance(raw_rl, dict) else None
        if explicit_state_path:
            return CooldownStateStore(state_path=str(explicit_state_path))
        if getattr(self._config, "config_path", None) is not None:
            return CooldownStateStore()
        return None

    @staticmethod
    def _resolve_vendor(model_id: str, model_cfg: dict | None) -> str:
        """Resolve canonical upstream vendor for rate-limit & cost buckets (QA 2.4)."""
        return resolve_canonical_vendor(model_id, model_cfg)

    def _is_dyn_routing_enabled(self) -> bool:
        fn = getattr(self._config, "is_dynamic_routing_enabled", None)
        if callable(fn):
            val = fn()
            if isinstance(val, bool):
                return val
        return False

    def _get_allowed_data_cats(self, model_id: str) -> list[str]:
        fn = getattr(self._config, "get_model_allowed_data_categories", None)
        if callable(fn):
            val = fn(model_id)
            if isinstance(val, (list, tuple, set, frozenset)):
                return list(val)
        return []

    def _model_supports_vision(self, model_id: str) -> bool:
        """Return True if *model_id* advertises vision/multimodal support or mmproj_path."""
        from aurarouter.media import model_supports_modality

        cfg = self._config.get_model_config(model_id)
        return model_supports_modality(cfg, "vision")

    def _filter_vision_chain(self, chain: list[str], fallback_to_vision_role: bool = True) -> list[str]:
        """Prefer vision-capable models when images are attached."""
        vision_only = [mid for mid in chain if self._model_supports_vision(mid)]
        if vision_only:
            return vision_only
        if fallback_to_vision_role and hasattr(self._config, "get_role_chain"):
            vision_role = self._config.get_role_chain("vision")
            if vision_role:
                vr_only = [mid for mid in vision_role if self._model_supports_vision(mid)]
                return vr_only or list(vision_role)
        return chain

    @staticmethod
    def _prepare_images_for_model(
        images: list[ImageInput],
        model_cfg: dict | None,
        bypass_anonymization: bool,
    ) -> list[dict]:
        """Convert ImageInput list to provider dicts, stripping EXIF/metadata before cloud dispatch."""
        if not images:
            return []
        if not bypass_anonymization and model_cfg:
            from aurarouter.savings.pricing import is_cloud_tier
            if is_cloud_tier(
                model_cfg.get("hosting_tier"),
                model_cfg.get("provider", ""),
                endpoint=model_cfg.get("endpoint") or model_cfg.get("mcp_endpoint"),
            ):
                return [img.stripped_copy().to_dict() for img in images]
        return [img.to_dict() for img in images]

    @staticmethod
    def _sanitize_messages_for_model(
        messages: list[dict],
        model_cfg: dict | None,
        bypass_anonymization: bool,
    ) -> list[dict]:
        """Strip EXIF/metadata from any message-level images when targeting a cloud model."""
        if bypass_anonymization or not model_cfg:
            return messages
        if not any(m.get("images") for m in messages):
            return messages
        from aurarouter.savings.pricing import is_cloud_tier
        if not is_cloud_tier(
            model_cfg.get("hosting_tier"),
            model_cfg.get("provider", ""),
            endpoint=model_cfg.get("endpoint") or model_cfg.get("mcp_endpoint"),
        ):
            return messages
        sanitized: list[dict] = []
        for m in messages:
            if m.get("images"):
                copy_m = dict(m)
                norm = normalize_images(m["images"])
                copy_m["images"] = [img.stripped_copy().to_dict() for img in norm]
                sanitized.append(copy_m)
            else:
                sanitized.append(m)
        return sanitized

    def _refresh_v2_routing_components(self, reset_tracker: bool = False) -> None:
        rl_cfg = self._get_rl_cfg()
        warn_thresh = float(rl_cfg.get("default_warning_threshold", 0.80))
        self._cooldown_store = self._resolve_cooldown_store(rl_cfg)
        if reset_tracker and not self._explicit_rate_tracker:
            self._rate_limit_tracker = RateLimitTracker(
                replica_count=self._replica_count,
                default_warning_threshold=warn_thresh,
                state_store=self._cooldown_store,
            )
        if reset_tracker and self._cooldown_store is not None:
            self._cooldown_store.hydrate_circuit_breakers(self._circuit_breakers)

        # Seed static provider-level quotas
        providers_q = rl_cfg.get("providers")
        if isinstance(providers_q, dict):
            for prov_name, q_raw in providers_q.items():
                if isinstance(q_raw, dict):
                    self._rate_limit_tracker.configure_quota(
                        provider=str(prov_name),
                        quota=RateLimitQuota(
                            rpm=int(q_raw.get("rpm", 0) or 0),
                            itpm=int(q_raw.get("itpm", q_raw.get("tpm", 0)) or 0),
                            otpm=int(q_raw.get("otpm", 0) or 0),
                            warning_threshold=float(q_raw.get("warning_threshold", warn_thresh)),
                            header_sync_ttl_seconds=float(q_raw.get("header_sync_ttl_seconds", 60.0)),
                            replica_skew_damping=float(q_raw.get("replica_skew_damping", 0.25)),
                        ),
                    )

        # Seed model-level quotas
        raw_root = getattr(self._config, "config", None)
        models_cfg = raw_root.get("models", {}) if isinstance(raw_root, dict) else {}
        models_q = rl_cfg.get("models")
        if isinstance(models_q, dict):
            for mid, q_raw in models_q.items():
                if isinstance(q_raw, dict):
                    m_entry = models_cfg.get(mid, {}) if isinstance(models_cfg, dict) else {}
                    prov = str(q_raw.get("provider") or self._resolve_vendor(str(mid), m_entry))
                    self._rate_limit_tracker.configure_quota(
                        provider=prov,
                        model_id=str(mid),
                        quota=RateLimitQuota(
                            rpm=int(q_raw.get("rpm", 0) or 0),
                            itpm=int(q_raw.get("itpm", q_raw.get("tpm", 0)) or 0),
                            otpm=int(q_raw.get("otpm", 0) or 0),
                            warning_threshold=float(q_raw.get("warning_threshold", warn_thresh)),
                            header_sync_ttl_seconds=float(q_raw.get("header_sync_ttl_seconds", 60.0)),
                            replica_skew_damping=float(q_raw.get("replica_skew_damping", 0.25)),
                        ),
                    )

        stack_cfg = self._get_stack_cfg()
        self._routing_stack = RoutingPolicyStack(
            config=self._config,
            posterior_cache=self._posterior_cache,
            rate_tracker=self._rate_limit_tracker,
            circuit_breakers=self._circuit_breakers,
            budget_manager=self._budget_manager,
            stack_config=stack_cfg,
            runtime_registry=self._runtime_registry,
            rate_limits_enabled=bool(rl_cfg.get("enabled", True)),
        )

        proj_cfg = self._get_proj_cfg()
        self._session_projector = SessionProjector(
            safety_margin_ratio=float(proj_cfg.get("safety_margin_ratio", 0.08)),
            active_turn_head_keep_ratio=float(proj_cfg.get("active_turn_head_keep_ratio", 0.35)),
            active_turn_tail_keep_ratio=float(proj_cfg.get("active_turn_tail_keep_ratio", 0.45)),
            inject_failover_header=bool(proj_cfg.get("inject_failover_header", True)),
            preserve_system_prefix=bool(proj_cfg.get("preserve_system_prefix", False)),
        )
        self._budgeter = PreDispatchBudgeter(projector=self._session_projector)
        self._scorer = AuraScorer.from_config(self._get_scorer_cfg())
        self._pricing_catalog = PricingCatalog(
            config_resolver=getattr(self._config, "get_model_pricing", None)
        )

    @property
    def config(self) -> ConfigLoader:
        """Read-only access to the configuration."""
        return self._config

    @property
    def rate_limit_tracker(self) -> RateLimitTracker:
        """Read-only access to the central RateLimitTracker."""
        return self._rate_limit_tracker

    @property
    def routing_stack(self) -> RoutingPolicyStack:
        """Read-only access to the Two-Stage RoutingPolicyStack."""
        return self._routing_stack

    @property
    def session_projector(self) -> SessionProjector:
        """Read-only access to the ephemeral O(N) SessionProjector."""
        return self._session_projector

    @property
    def last_routing_trace(self) -> RoutingDecisionTrace | None:
        """Most recent RoutingDecisionTrace emitted in shadow or active mode."""
        with self._trace_lock:
            return self._last_routing_trace

    def set_feedback_store(self, feedback_store: Any) -> None:
        """Attach or replace the FeedbackStore and trigger async posterior hydration."""
        self._feedback_store = feedback_store
        if feedback_store is not None:
            self._posterior_cache.hydrate_async(feedback_store, self._event_reporter)

    def explain_route(
        self,
        role: str,
        prompt: str = "",
        complexity_score: int = 5,
        intent: str = "DIRECT",
        session_id: str | None = None,
        last_model_id: str | None = None,
        last_routed_at: float | None = None,
        estimated_input_tokens: int | None = None,
        failover_projection_enabled: bool = False,
        deterministic: bool = True,
        max_vram_gb: float | None = None,
        quant: str = "q4_k_m",
        data_categories: list[str] | None = None,
        images: Any = None,
        required_capabilities: Any = None,
    ) -> RoutingDecisionTrace:
        """Dry-run Stage 1 eligibility gates + Stage 2 utility scoring for explainability."""
        chain = self._config.get_role_chain(role)
        chain = self.consult_routing_advisors(role, chain, intent=intent)
        norm_images = normalize_images(images)
        eff_cats = list(data_categories) if data_categories else (self.get_effective_categories(prompt) if prompt else [])
        if norm_images and "IMAGERY" not in eff_cats:
            eff_cats.append("IMAGERY")
        sov_open = True
        if prompt and self._sovereignty_gate is not None:
            sov_res = self._sovereignty_gate.evaluate(prompt, eff_cats)
            sov_open = "OPEN" in str(getattr(sov_res, "verdict", "OPEN")).upper()

        img_tokens = sum(img.estimate_tokens() for img in norm_images)
        est_in = (
            estimated_input_tokens
            if estimated_input_tokens is not None
            else ((max(1, len(prompt) // 4) if prompt else 0) + img_tokens)
        )
        req_caps = set(required_capabilities or ())
        if norm_images or intent in ("VISION_OCR", "VISION_EXTRACTION"):
            req_caps.add("vision")
        ctx = CandidateEvalContext(
            role=role,
            intent=intent,
            complexity_score=complexity_score,
            estimated_input_tokens=est_in,
            required_capabilities=frozenset(req_caps),
            effective_data_categories=frozenset(eff_cats),
            sovereignty_verdict_open=sov_open,
            session_id=session_id,
            last_model_id=last_model_id,
            last_routed_at=last_routed_at,
            failover_projection_enabled=failover_projection_enabled,
            deterministic=deterministic,
            max_vram_gb=max_vram_gb,
            quant=quant,
        )
        return self._routing_stack.evaluate_and_rank(chain, ctx)

    def _apply_routing_stack(
        self,
        chain: list[str],
        eval_ctx: CandidateEvalContext,
    ) -> tuple[list[str], RoutingDecisionTrace | None]:
        """Run RoutingPolicyStack when mode is 'shadow' or 'active'."""
        mode = self._routing_stack.mode
        if mode not in ("shadow", "active"):
            return chain, None

        trace = self._routing_stack.evaluate_and_rank(chain, eval_ctx)
        with self._trace_lock:
            self._last_routing_trace = trace

        if eval_ctx.session_id:
            stage_name = "routing_stack_active" if mode == "active" else "routing_stack_shadow"
            self._trace_logger.log_stage(eval_ctx.session_id, stage_name, trace.to_dict())

        if mode == "active":
            return trace.ranked_chain, trace
        # Shadow mode: log counterfactual trace, preserve legacy chain execution order
        return chain, trace

    def get_effective_categories(self, prompt: str) -> list[str]:
        """Determine the effective sensitive data categories remaining in a prompt
        after potential anonymization."""
        if not self._privacy_auditor:
            return []

        head_event = self._privacy_auditor.audit(prompt, "heads", "router")
        if not head_event or not head_event.matches:
            return []

        if not self._anonymization_pipeline:
            return list(set(m.category for m in head_event.matches))

        effective_prompt, _ = self._anonymization_pipeline.anonymize(prompt, head_event.matches)
        tail_event = self._privacy_auditor.audit(effective_prompt, "tails", "router")
        if tail_event and tail_event.matches:
            return list(set(m.category for m in tail_event.matches))

        return []

    @property
    def circuit_breakers(self) -> CircuitBreakerRegistry:
        """Read-only access to the per-provider circuit breaker registry."""
        return self._circuit_breakers

    @property
    def provider_cache(self) -> "dict[str, BaseProvider]":
        """Snapshot of the currently cached provider instances (shallow copy)."""
        return dict(self._provider_cache)

    def get_max_review_iterations(self) -> int:
        """Return max review-correct iterations from config."""
        return self._config.config.get("execution", {}).get("max_review_iterations", 3)

    def get_local_chain(self, role: str) -> list[str]:
        """Return only non-cloud models from the role's chain."""
        from aurarouter.savings.pricing import is_cloud_tier
        chain = self._config.get_role_chain(role)
        local: list[str] = []
        for model_id in chain:
            model_cfg = self._config.get_model_config(model_id)
            if not model_cfg:
                continue
            hosting_tier = model_cfg.get("hosting_tier")
            provider = model_cfg.get("provider", "")
            if not is_cloud_tier(hosting_tier, provider, endpoint=model_cfg.get("endpoint") or model_cfg.get("mcp_endpoint")):
                local.append(model_id)
        return local

    def get_context_limit(self, model_id: str) -> int:
        """Return the resolved effective context limit for a specific model."""
        model_cfg = self._config.get_model_config(model_id)
        return resolve_effective_context_limit(model_cfg)

    def _is_model_runtime_available(self, model_id: str) -> bool:
        """Check serverless in-process circuit + RuntimeModelRegistry availability without probing."""
        cb = self._circuit_breakers.get_or_create(model_id)
        if not cb.is_available():
            return False
        if self._runtime_registry is not None and hasattr(self._runtime_registry, "get"):
            try:
                entry = self._runtime_registry.get(model_id)
                if entry is not None:
                    status_val = getattr(entry, "operational_state", getattr(entry, "status", None))
                    if status_val is not None and str(getattr(status_val, "value", status_val)).upper() == "OFFLINE":
                        return False
            except Exception:
                pass
        return True

    def negotiate_budget(
        self,
        role: str = "coding",
        *,
        model_id: str | None = None,
        requested_input_tokens: int = 0,
        reserved_output_tokens: int | None = None,
        safety_margin_ratio: float | None = None,
        parallel_lanes: int = 1,
        prefer_local: bool = False,
    ) -> dict[str, Any]:
        """Deterministically negotiate available token & concurrency headroom for a role or model.

        Domain-agnostic FMoE budget-negotiation helper. All returned token counts,
        headroom estimates, and concurrency slot estimates are clamped ``>= 0`` and finite.
        """
        budget_cfg = self._get_budget_cfg()
        selected_model_id = ""
        selected_cfg: dict[str, Any] | None = None

        if model_id:
            cfg = self._config.get_model_config(model_id)
            if isinstance(cfg, dict):
                selected_model_id = model_id
                selected_cfg = cfg

        if selected_cfg is None:
            candidates = (
                self.get_local_chain(role) if prefer_local else self._config.get_role_chain(role)
            )
            if not candidates and prefer_local:
                candidates = self._config.get_role_chain(role)
            for mid in candidates:
                mcfg = self._config.get_model_config(mid)
                if not isinstance(mcfg, dict):
                    continue
                if self._is_model_runtime_available(mid):
                    selected_model_id = mid
                    selected_cfg = mcfg
                    break
                if selected_cfg is None:
                    selected_model_id = mid
                    selected_cfg = mcfg

        is_cloud = False
        provider_name = ""
        if isinstance(selected_cfg, dict):
            provider_name = str(selected_cfg.get("provider", ""))
            is_cloud = is_cloud_tier(
                selected_cfg.get("hosting_tier"),
                provider_name,
                endpoint=selected_cfg.get("endpoint") or selected_cfg.get("mcp_endpoint"),
            )

        raw_margin = (
            safety_margin_ratio
            if safety_margin_ratio is not None
            else budget_cfg.get("safety_margin_ratio", 0.08)
        )
        if isinstance(raw_margin, bool) or not isinstance(raw_margin, (int, float)) or not math.isfinite(raw_margin):
            margin = 0.08
        else:
            margin = min(0.85, max(0.0, float(raw_margin)))

        safe_reserved = _nonneg_int(
            reserved_output_tokens
            if reserved_output_tokens is not None
            else budget_cfg.get("reserved_output_tokens", 2048),
            default=2048,
        )
        safe_requested_in = _nonneg_int(requested_input_tokens, default=0)
        safe_lanes = max(1, _nonneg_int(parallel_lanes, default=1))

        model_ctx_limit = resolve_effective_context_limit(selected_cfg)
        cap_key = "max_cloud_input_tokens" if is_cloud else "max_local_input_tokens"
        configured_cap = _nonneg_int(budget_cfg.get(cap_key), default=24000 if is_cloud else 0)

        if model_ctx_limit > 0 and configured_cap > 0:
            effective_limit = min(model_ctx_limit, configured_cap)
        else:
            effective_limit = model_ctx_limit or configured_cap

        unbounded = effective_limit <= 0
        if unbounded:
            effective_reserved = safe_reserved
            usable_input_budget = 0
            remaining_headroom = 0
            per_lane_budget = 0
            fits_budget = True
        else:
            effective_reserved = min(safe_reserved, max(0, int(effective_limit * 0.35)))
            usable_input_budget = max(
                0,
                int(effective_limit * (1.0 - margin)) - effective_reserved,
            )
            remaining_headroom = max(0, usable_input_budget - safe_requested_in)
            per_lane_budget = max(0, usable_input_budget // safe_lanes)
            fits_budget = safe_requested_in <= usable_input_budget

        headroom_score = 1.0
        recommended_slots = safe_lanes if selected_model_id else 0
        if selected_model_id and self._is_model_runtime_available(selected_model_id):
            prov_key = self._resolve_vendor(selected_model_id, selected_cfg)
            util = self._rate_limit_tracker.peek_utilization(
                selected_model_id,
                prov_key,
                fallback_provider=provider_name,
            )
            raw_hr = getattr(util, "headroom_score", 1.0)
            headroom_score = min(1.0, _finite_nonneg_float(raw_hr, default=1.0))
            if util.state == RateState.EXHAUSTED or headroom_score <= 0.0:
                recommended_slots = 0
            else:
                scaled_slots = int(math.floor(max(1.0, safe_lanes * headroom_score)))
                if head_wait := _nonneg_int(getattr(util, "requests_waiting", 0), default=0):
                    scaled_slots = max(1, scaled_slots - head_wait)
                recommended_slots = max(0, scaled_slots)
        elif selected_model_id:
            headroom_score = 0.0
            recommended_slots = 0

        return {
            "role": role,
            "model_id": selected_model_id,
            "provider": provider_name,
            "is_cloud": is_cloud,
            "context_limit": max(0, model_ctx_limit),
            "effective_context_limit": max(0, effective_limit),
            "unbounded": unbounded,
            "safety_margin_ratio": round(margin, 4),
            "reserved_output_tokens": max(0, effective_reserved),
            "available_input_budget": max(0, usable_input_budget),
            "requested_input_tokens": max(0, safe_requested_in),
            "remaining_input_headroom": max(0, remaining_headroom),
            "parallel_lanes": max(1, safe_lanes),
            "per_lane_input_budget": max(0, per_lane_budget),
            "headroom_score": round(min(1.0, max(0.0, headroom_score)), 4),
            "recommended_concurrency_slots": max(0, recommended_slots),
            "fits_budget": bool(fits_budget),
        }

    def get_fabric_telemetry(self) -> dict[str, Any]:
        """Return a serverless, zero-daemon telemetry snapshot of ComputeFabric health & headroom."""
        all_model_ids = (
            self._config.get_all_model_ids()
            if hasattr(self._config, "get_all_model_ids")
            else list((self._config.config.get("models") or {}).keys())
        )

        local_configured = 0
        local_available = 0
        cloud_configured = 0
        cloud_available = 0
        cb_summary: dict[str, dict[str, Any]] = {}
        rl_summary: dict[str, dict[str, Any]] = {}

        total_estimated_slots = 0
        available_estimated_slots = 0

        for mid in all_model_ids:
            mcfg = self._config.get_model_config(mid)
            if not isinstance(mcfg, dict):
                continue
            prov_name = str(mcfg.get("provider", ""))
            cloud = is_cloud_tier(
                mcfg.get("hosting_tier"),
                prov_name,
                endpoint=mcfg.get("endpoint") or mcfg.get("mcp_endpoint"),
            )
            avail = self._is_model_runtime_available(mid)
            if cloud:
                cloud_configured += 1
                if avail:
                    cloud_available += 1
            else:
                local_configured += 1
                if avail:
                    local_available += 1

            cb = self._circuit_breakers.get_or_create(mid)
            cb_state, cb_failures = cb.peek_state()
            rem_reset = _finite_nonneg_float(cb.remaining_reset_seconds(), default=0.0)
            cb_summary[mid] = {
                "state": cb_state,
                "failure_count": _nonneg_int(cb_failures),
                "remaining_reset_seconds": round(max(0.0, rem_reset), 3),
                "available": bool(avail),
            }

            prov_key = self._resolve_vendor(mid, mcfg)
            util = self._rate_limit_tracker.peek_utilization(
                mid,
                prov_key,
                fallback_provider=prov_name,
            )
            hr_score = min(1.0, _finite_nonneg_float(getattr(util, "headroom_score", 1.0), default=1.0))
            waiting = _nonneg_int(getattr(util, "requests_waiting", 0), default=0)
            reset_s = _finite_nonneg_float(getattr(util, "reset_seconds", 0.0), default=0.0)
            slot_util_raw = getattr(util, "slot_utilization", None)
            slot_util = (
                min(1.0, _finite_nonneg_float(slot_util_raw, default=0.0))
                if slot_util_raw is not None
                else None
            )

            model_total_slots = max(1, _nonneg_int((mcfg.get("parameters") or {}).get("parallel_slots", 1), default=1))
            if not avail or util.state == RateState.EXHAUSTED or hr_score <= 0.0:
                model_avail_slots = 0
            elif slot_util is not None:
                model_avail_slots = max(0, int(round(model_total_slots * (1.0 - slot_util))))
            else:
                model_avail_slots = max(0, int(math.ceil(model_total_slots * hr_score)))

            total_estimated_slots += model_total_slots
            available_estimated_slots += model_avail_slots

            rl_summary[mid] = {
                "provider": prov_key,
                "state": str(getattr(util.state, "value", util.state)),
                "headroom_score": round(max(0.0, hr_score), 4),
                "requests_waiting": max(0, waiting),
                "reset_seconds": round(max(0.0, reset_s), 3),
                "slot_utilization": round(slot_util, 4) if slot_util is not None else None,
                "available_slots": max(0, model_avail_slots),
                "total_slots": max(0, model_total_slots),
            }

        has_local_analyzer = False
        if hasattr(self._config, "is_analyzer_pipeline_enabled"):
            try:
                has_local_analyzer = bool(self._config.is_analyzer_pipeline_enabled())
            except Exception:
                has_local_analyzer = False

        busy_slots = max(0, total_estimated_slots - available_estimated_slots)
        return {
            "serverless": True,
            "routing_stack_mode": self._routing_stack.mode,
            "local_models_configured": max(0, local_configured),
            "local_models_available": max(0, local_available),
            "cloud_models_configured": max(0, cloud_configured),
            "cloud_models_available": max(0, cloud_available),
            "slm_available": bool(local_available > 0 or has_local_analyzer),
            "circuit_breakers": cb_summary,
            "rate_limits": rl_summary,
            "slots": {
                "total_slots": max(0, total_estimated_slots),
                "busy_slots": max(0, busy_slots),
                "available_slots": max(0, available_estimated_slots),
                "recommended_concurrency": max(0, available_estimated_slots),
            },
        }

    def set_routing_advisors(self, registry) -> None:
        """Set (or clear) the routing advisors registry."""
        self._routing_advisors = registry

    # ------------------------------------------------------------------
    # Routing advisor registration API
    # ------------------------------------------------------------------

    def register_routing_advisor(self, client) -> None:
        """Register an MCP client as a routing advisor. Idempotent.

        If no routing-advisors registry exists yet, one is created automatically.
        Re-registering the same client (by ``name``) is a no-op.
        """
        if self._routing_advisors is None:
            from aurarouter.mcp_client.registry import McpClientRegistry
            self._routing_advisors = McpClientRegistry()
        name = getattr(client, "name", None) or str(id(client))
        existing = self._routing_advisors.get_clients()
        if name in existing:
            logger.debug("Routing advisor '%s' already registered, skipping", name)
            return
        self._routing_advisors.register(name, client)
        logger.info("Registered routing advisor: %s", name)

    def unregister_routing_advisor(self, client_id: str) -> None:
        """Remove a routing advisor by client identifier.

        No-op if the advisor is not registered or no registry exists.
        """
        if self._routing_advisors is None:
            return
        removed = self._routing_advisors.unregister(client_id)
        if removed:
            logger.info("Unregistered routing advisor: %s", client_id)

    def list_routing_advisors(self) -> list[str]:
        """Return identifiers of all registered routing advisors."""
        if self._routing_advisors is None:
            return []
        return list(self._routing_advisors.get_clients().keys())

    def _auto_register_catalog_advisors(self) -> int:
        """Scan the catalog for services with ``routing_advisor`` capability and register them.

        Returns the number of advisors auto-registered.
        """
        results = self._config.catalog_query(
            kind="service",
            capabilities=["routing_advisor"],
        )
        count = 0
        for entry in results:
            endpoint = entry.get("mcp_endpoint") or entry.get("endpoint", "")
            artifact_id = entry.get("artifact_id", "")
            if not endpoint:
                logger.debug(
                    "Catalog advisor '%s' has no endpoint, skipping", artifact_id,
                )
                continue
            try:
                from aurarouter.mcp_client.client import GridMcpClient
                client = GridMcpClient(
                    base_url=endpoint,
                    name=artifact_id,
                    timeout=self._config.config.get("system", {}).get("default_timeout", 30.0),
                )
                self.register_routing_advisor(client)
                count += 1
                logger.info("Auto-registered catalog advisor: %s -> %s", artifact_id, endpoint)
            except Exception as ex:
                logger.error(
                    "catalog_advisor_registration_failed",
                    artifact_id=artifact_id,
                    endpoint=endpoint,
                    error=str(ex),
                    exc_info=True,
                )
        return count

    def filter_chain_by_intent(self, chain: list[str], intent: str) -> list[str]:
        """Filter model chain to only models declaring support for the given intent.

        If no models in the chain declare supported_intents, returns the full chain
        (backwards compatible -- intent filtering is additive, not restrictive).

        Parameters
        ----------
        chain:
            Ordered list of model IDs (a role chain).
        intent:
            The intent name to filter by.

        Returns
        -------
        Filtered chain containing only models whose ``supported_intents``
        includes the given intent, or the original chain if no models in
        the chain declare any ``supported_intents`` at all.
        """
        from aurarouter.catalog_model import CatalogArtifact

        any_declares = False
        filtered: list[str] = []

        for model_id in chain:
            # Check catalog first, then legacy models
            artifact_data = self._config.catalog_get(model_id)
            if artifact_data is None:
                # Model not found at all -- keep it (don't break chains)
                filtered.append(model_id)
                continue

            artifact = CatalogArtifact.from_dict(model_id, artifact_data)
            model_intents = artifact.supported_intents

            if model_intents:
                any_declares = True
                if intent in model_intents:
                    filtered.append(model_id)
            else:
                # Model doesn't declare supported_intents -- keep for now
                filtered.append(model_id)

        if not any_declares:
            # No models declare supported_intents -- return full chain
            return list(chain)

        return filtered

    def update_config(self, new_config):
        self._config = new_config
        with self._provider_cache_lock:
            self._provider_cache.clear()
        self._refresh_v2_routing_components(reset_tracker=False)

    # ------------------------------------------------------------------
    # Provider resolution
    # ------------------------------------------------------------------

    def _get_provider(self, model_id: str) -> BaseProvider | None:
        """Get or create a provider for the given model_id."""
        model_cfg = self._config.get_model_config(model_id)
        if not model_cfg:
            return None
        with self._provider_cache_lock:
            if model_id in self._provider_cache:
                provider = self._provider_cache[model_id]
            else:
                provider = None
        if provider is None:
            provider_name = model_cfg.get("provider")
            provider = get_provider(provider_name, model_cfg)
            with self._provider_cache_lock:
                self._provider_cache[model_id] = provider

        # For Ollama providers with discovery, inject discovered endpoints only when
        # the model opts in (discover: true, endpoint: "auto", or no explicit endpoint).
        if isinstance(provider, OllamaProvider) and self._ollama_discovery:
            raw_endpoint = provider.config.get("endpoint")
            endpoint_str = str(raw_endpoint).strip() if raw_endpoint is not None else ""
            discover_opt_in = (
                bool(provider.config.get("discover", False))
                or not endpoint_str
                or endpoint_str.lower() == "auto"
            )
            if discover_opt_in:
                endpoints = self._ollama_discovery.get_available_endpoints()
                if endpoints:
                    provider.config["endpoints"] = endpoints
                    logger.debug(f"Injected {len(endpoints)} discovered endpoints for {model_id}")
        return provider

    # ------------------------------------------------------------------
    # Routing advisor hooks
    # ------------------------------------------------------------------

    def consult_routing_advisors(self, role: str, chain: list[str], intent: str | None = None) -> list[str]:
        """Query registered routing advisors for chain reordering.

        Args:
            role: The role being executed (e.g., "coding", "reasoning")
            chain: Current model chain (ordered list of model IDs)
            intent: The classified intent (e.g., "SIMPLE_CODE", "sar_processing"). Advisors can
                    use this to make intent-aware reordering decisions.

        Returns:
            Reordered chain, or original chain if no advisors respond.
        """
        if self._routing_advisors is None:
            return chain
        clients = self._routing_advisors.get_clients()
        for name, client in clients.items():
            if not getattr(client, "connected", False):
                continue
            caps = client.get_capabilities()
            if "chain_reorder" not in caps:
                continue
            try:
                call_kwargs: dict = {"role": role, "chain": chain}
                if intent is not None:
                    call_kwargs["intent"] = intent
                result = client.call_tool("chain_reorder", **call_kwargs)
                if isinstance(result, dict):
                    new_chain = result.get("chain", [])
                    if new_chain:
                        return new_chain
            except Exception as ex:
                logger.error(
                    "routing_advisor_chain_reorder_failed advisor=%s role=%s error=%s",
                    name,
                    role,
                    str(ex),
                    exc_info=True,
                )
        return chain

    # ------------------------------------------------------------------
    # XLM integration hooks
    # ------------------------------------------------------------------

    def _augment_prompt(self, prompt: str, role: str) -> tuple[str, RoutingContext]:
        """Call AuraXLM's auraxlm.query tool to prepend RAG context. Fail-safe."""
        rc = RoutingContext()
        if not self._config.is_xlm_augmentation_enabled():
            return prompt, rc
        endpoint = self._config.get_xlm_endpoint()
        if not endpoint:
            return prompt, rc
        # TG6: Rate limit outbound XLM augmentation calls
        if not self._xlm_aug_limiter.acquire():
            logger.warning("XLM augmentation rate limit reached — falling back to non-augmented prompt")
            return prompt, rc
        # T5.3: Inject replica count header so AuraXLM can split its rate-limit budget.
        xlm_headers = {"X-AuraCore-Replica-Count": str(self._replica_count)}
        try:
            if self._xlm_client is not None:
                client = self._xlm_client
            else:
                from aurarouter.mcp_client.client import GridMcpClient
                client = GridMcpClient(base_url=endpoint, name="xlm-augmentation", timeout=10.0)
                if not client.connect():
                    logger.warning(
                        "AuraXLM prompt augmentation is enabled but failed to "
                        "connect to %s — falling back to non-augmented prompt",
                        endpoint,
                    )
                    return prompt, rc
            result = client.call_tool("auraxlm.query", headers=xlm_headers, prompt=prompt, role=role)
            # T5.4: Handle 2429 — back-off with jitter then retry once.
            if isinstance(result, dict) and result.get("error_code") == 2429:
                retry_after = int(
                    getattr(client, "last_response_headers", {}).get("Retry-After", 0)
                    or result.get("retry_after_seconds", 0)
                )
                if retry_after > 0:
                    jitter = random.uniform(0.1, 1.5)
                    logger.info(
                        "AuraXLM rate-limited (2429); sleeping %.1fs before retry.",
                        retry_after + jitter,
                    )
                    time.sleep(retry_after + jitter)
                    result = client.call_tool("auraxlm.query", headers=xlm_headers, prompt=prompt, role=role)
                else:
                    # No Retry-After — fall back immediately.
                    return prompt, rc
            if isinstance(result, dict):
                # TG11: Adaptive throttle — if XLM reports < 10% capacity remaining,
                # drain the local aug limiter to prevent hitting server limit
                remaining = result.get("x_ratelimit_remaining")
                limit = result.get("x_ratelimit_limit")
                if (remaining is not None and limit is not None
                        and limit > 0 and remaining / limit < 0.10):
                    logger.warning(
                        "AuraXLM rate limit low (remaining=%s/%s) — "
                        "applying adaptive back-pressure on augmentation",
                        remaining, limit,
                    )
                    self._xlm_aug_limiter._tokens = 0.0

                rc.retrieval_used = True
                if result.get("sources"):
                    rc.sources = result["sources"]
                if result.get("metadata"):
                    m = result["metadata"]
                    rc.author_id = m.get("author_id")
                    rc.project_id = m.get("project_id")

                if result.get("augmented_prompt"):
                    return self._bound_augmented_prompt(prompt, str(result["augmented_prompt"])), rc
            if isinstance(result, str) and result.strip():
                return self._bound_augmented_prompt(prompt, result), rc
        except Exception as exc:
            logger.warning(
                "AuraXLM prompt augmentation is enabled but the client failed to "
                "connect to %s: %s — falling back to non-augmented prompt",
                endpoint,
                exc,
            )
            logger.debug("XLM augmentation error details", exc_info=True)
        return prompt, rc

    def _bound_augmented_prompt(self, original_prompt: str, augmented_prompt: str) -> str:
        """Bound XLM RAG augmentation overhead to ``xlm.max_augmentation_tokens`` (default 1024)."""
        xlm_cfg = self._config.get_xlm_config() if hasattr(self._config, "get_xlm_config") else {}
        max_aug_tokens = _nonneg_int(
            xlm_cfg.get("max_augmentation_tokens", 1024) if isinstance(xlm_cfg, dict) else 1024,
            default=1024,
        )
        if max_aug_tokens <= 0 or not augmented_prompt:
            return augmented_prompt
        orig_est = max(1, len(original_prompt) // 4)
        aug_est = max(1, len(augmented_prompt) // 4)
        added_tokens = max(0, aug_est - orig_est)
        if added_tokens <= max_aug_tokens:
            return augmented_prompt
        if original_prompt and augmented_prompt.endswith(original_prompt):
            prefix = augmented_prompt[: len(augmented_prompt) - len(original_prompt)]
            bounded_prefix, _ = self._session_projector.elide_middle_out(prefix, max_aug_tokens)
            return f"{bounded_prefix}{original_prompt}"
        bounded_full, _ = self._session_projector.elide_middle_out(
            augmented_prompt, orig_est + max_aug_tokens
        )
        return bounded_full

    def _record_feedback(self, role: str, model_id: str, success: bool,
                         elapsed: float, complexity_score: float | None = None,
                         input_tokens: int = 0, output_tokens: int = 0) -> None:
        """Record routing outcome to PosteriorSnapshotCache (in-memory COW) & FeedbackStore."""
        score = complexity_score if complexity_score is not None else 5.0
        try:
            self._posterior_cache.record_outcome(
                model_id=model_id,
                role_or_intent=role,
                complexity=score,
                success=success,
            )
        except Exception:
            pass

        if self._feedback_store is None:
            return
        store = self._feedback_store

        def _write():
            try:
                store.record(
                    role=role, complexity=score, model_id=model_id,
                    success=success, latency=elapsed,
                    input_tokens=input_tokens, output_tokens=output_tokens,
                )
            except Exception as ex:
                logger.debug("feedback_store_write_failed model_id=%s role=%s error=%s", model_id, role, str(ex))
        self._event_reporter.submit(_write)

    def _report_usage(self, role: str, model_id: str, success: bool,
                      elapsed: float, input_tokens: int = 0, output_tokens: int = 0) -> None:
        """Fire-and-forget usage event to AuraXLM. Never blocks or raises."""
        if not self._config.is_xlm_usage_reporting_enabled():
            return
        # TG15: Respect global telemetry opt-out
        from aurarouter.telemetry_config import is_external_telemetry_enabled
        if not is_external_telemetry_enabled():
            return
        endpoint = self._config.get_xlm_endpoint()
        if not endpoint:
            return
        # TG6: Rate limit outbound XLM usage reporting calls
        if not self._xlm_usage_limiter.acquire():
            logger.debug("XLM usage reporting rate limit reached — skipping this report")
            return

        xlm_client = self._xlm_client
        replica_count = self._replica_count

        def _send():
            try:
                xlm_headers = {"X-AuraCore-Replica-Count": str(replica_count)}
                if xlm_client is not None:
                    client = xlm_client
                else:
                    from aurarouter.mcp_client.client import GridMcpClient
                    client = GridMcpClient(base_url=endpoint, name="xlm-usage", timeout=5.0)
                    if not client.connect():
                        return
                client.call_tool("auraxlm.record_usage",
                    headers=xlm_headers,
                    model_id=model_id, role=role, success=success,
                    elapsed_seconds=elapsed,
                    input_tokens=input_tokens, output_tokens=output_tokens)
            except Exception as ex:
                logger.debug("xlm_usage_report_failed model_id=%s role=%s error=%s", model_id, role, str(ex))
        self._event_reporter.submit(_send)

    # ------------------------------------------------------------------
    # Usage store recording
    # ------------------------------------------------------------------

    def _record_usage(
        self,
        role: str,
        model_id: str,
        provider: str,
        success: bool,
        elapsed: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        intent: str = "",
        routing_context: Any = None,
        *,
        cached_input_tokens: int = 0,
        cache_creation_tokens: int = 0,
        reasoning_tokens: int = 0,
        request_id: str = "",
        fallback_hop: int = 0,
        hard_routed: bool | None = None,
        tokens_saved_compression: int = 0,
    ) -> None:
        """Record a usage event to the UsageStore with full cache, hop, compression, and cost fields."""
        if self._usage_store is None:
            return
        model_cfg = self._config.get_model_config(model_id)
        hosting_tier = model_cfg.get("hosting_tier") if model_cfg else None
        is_cloud = is_cloud_tier(
            hosting_tier,
            provider,
            endpoint=(model_cfg.get("endpoint") or model_cfg.get("mcp_endpoint"))
            if isinstance(model_cfg, dict)
            else None,
        )

        safe_in = _nonneg_int(input_tokens)
        safe_out = _nonneg_int(output_tokens)
        safe_cached = min(safe_in, _nonneg_int(cached_input_tokens))
        safe_cache_create = _nonneg_int(cache_creation_tokens)
        safe_reasoning = _nonneg_int(reasoning_tokens)
        safe_hop = _nonneg_int(fallback_hop)
        safe_saved = _nonneg_int(tokens_saved_compression)
        safe_elapsed = _finite_nonneg_float(elapsed)
        resolved_hard_routed = (
            bool(hard_routed)
            if hard_routed is not None
            else bool(getattr(routing_context, "hard_routed", False))
        )

        actual_cost_usd = 0.0
        if is_cloud and (safe_in > 0 or safe_out > 0 or safe_cache_create > 0 or safe_reasoning > 0):
            try:
                canonical_vendor = self._resolve_vendor(model_id, model_cfg)
                lookup_name = (
                    str(model_cfg.get("model_name") or model_id)
                    if isinstance(model_cfg, dict)
                    else model_id
                )
                if self._cost_engine is not None and hasattr(self._cost_engine, "calculate_cost"):
                    raw_cost = self._cost_engine.calculate_cost(
                        safe_in,
                        safe_out,
                        lookup_name,
                        canonical_vendor,
                        cached_input_tokens=safe_cached,
                        cache_creation_tokens=safe_cache_create,
                        reasoning_tokens=safe_reasoning,
                    )
                else:
                    pricing = self._pricing_catalog.get_price(model_id, canonical_vendor)
                    if pricing.input_per_million == 0.0 and pricing.output_per_million == 0.0 and lookup_name != model_id:
                        pricing = self._pricing_catalog.get_price(lookup_name, canonical_vendor)
                    uncached_in = max(0, safe_in - safe_cached - safe_cache_create)
                    cache_rate = (
                        pricing.cache_read_per_million
                        if pricing.cache_read_per_million is not None
                        else pricing.input_per_million
                    )
                    write_rate = (
                        pricing.cache_write_per_million
                        if pricing.cache_write_per_million is not None
                        else pricing.input_per_million
                    )
                    raw_cost = (
                        (uncached_in * pricing.input_per_million)
                        + (safe_cached * cache_rate)
                        + (safe_cache_create * write_rate)
                        + (safe_out * pricing.output_per_million)
                    ) / 1_000_000.0
                if (
                    isinstance(raw_cost, (int, float))
                    and not isinstance(raw_cost, bool)
                    and math.isfinite(raw_cost)
                ):
                    actual_cost_usd = round(max(0.0, float(raw_cost)), 8)
            except Exception:
                actual_cost_usd = 0.0

        record = UsageRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            model_id=model_id,
            provider=provider,
            role=role,
            intent=intent,
            input_tokens=safe_in,
            output_tokens=safe_out,
            elapsed_s=safe_elapsed,
            success=success,
            is_cloud=is_cloud,
            cached_input_tokens=safe_cached,
            cache_creation_tokens=safe_cache_create,
            reasoning_tokens=safe_reasoning,
            request_id=str(request_id or ""),
            fallback_hop=safe_hop,
            hard_routed=resolved_hard_routed,
            tokens_saved_compression=safe_saved,
            actual_cost_usd=actual_cost_usd,
        )
        savings_cfg = (getattr(self._config, "config", None) or {}).get("savings")
        use_async = bool(
            isinstance(savings_cfg, dict)
            and savings_cfg.get("async_usage_writes", False)
            and callable(getattr(self._usage_store, "record_async", None))
        )
        if use_async:
            self._usage_store.record_async(record, routing_context=routing_context)
        else:
            self._usage_store.record(record, routing_context=routing_context)

    # ------------------------------------------------------------------
    # Callback helper
    # ------------------------------------------------------------------

    @staticmethod
    def _fire_callback(callback, role, model_id, success, elapsed,
                       input_tokens=0, output_tokens=0):
        """Fire on_model_tried callback, supporting both 4-arg and 6-arg signatures."""
        if callback is None:
            return
        try:
            sig = inspect.signature(callback)
            nparams = len(sig.parameters)
        except (ValueError, TypeError):
            nparams = 4
        if nparams >= 6:
            callback(role, model_id, success, elapsed, input_tokens, output_tokens)
        else:
            callback(role, model_id, success, elapsed)

    # ------------------------------------------------------------------
    # _try_model (low-level per-model attempt)
    # ------------------------------------------------------------------

    def _check_model_budget(self, provider_name: str, hosting_tier: str | None, model_cfg: dict):
        endpoint = model_cfg.get("endpoint") or model_cfg.get("mcp_endpoint") if isinstance(model_cfg, dict) else None
        try:
            return self._budget_manager.check_budget(provider_name, hosting_tier=hosting_tier, endpoint=endpoint)
        except TypeError:
            return self._budget_manager.check_budget(provider_name)

    def _should_retry_local_warmup(
        self,
        exc: BaseException,
        *,
        is_cloud: bool,
        retry_idx: int,
        max_retries: int,
    ) -> bool:
        """Return True when a local model raises a transient warmup/loading error worth 1 quick retry."""
        if is_cloud or max_retries <= 0 or retry_idx >= max_retries:
            return False
        if isinstance(exc, (RateLimitExceededError, ContextLengthExceededError, httpx.TimeoutException, TimeoutError)):
            return False
        if isinstance(exc, ProviderTransientError):
            return exc.status_code in (None, 502, 503, 504)
        if isinstance(exc, httpx.HTTPStatusError):
            resp = getattr(exc, "response", None)
            return getattr(resp, "status_code", None) in (502, 503, 504)
        if isinstance(exc, (ConnectionRefusedError, httpx.ConnectError, httpx.RemoteProtocolError)):
            return True
        msg = str(exc).lower()
        return any(
            marker in msg
            for marker in (
                "loading model",
                "model is loading",
                "warming up",
                "server is loading",
                "503 service unavailable",
            )
        )

    def _handle_attempt_outcome(
        self,
        *,
        role: str,
        model_id: str,
        provider_name: str,
        cb: Any,
        lease: Any,
        elapsed: float,
        est_input_tokens: int,
        complexity_val: int = 5,
        intent: str = "",
        session_id: str | None = None,
        routing_context: Any = None,
        on_model_tried: Optional[ModelTriedCallback] = None,
        success: bool = False,
        actual_input_tokens: int = 0,
        actual_output_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_creation_tokens: int = 0,
        reasoning_tokens: int = 0,
        request_id: str = "",
        fallback_hop: int = 0,
        tokens_saved_compression: int = 0,
        bandit_success: bool | None = None,
        snapshot: Any = None,
        ttft_s: float | None = None,
        exc: BaseException | None = None,
    ) -> tuple[str, str]:
        """Unified post-attempt settlement across execute, execute_session, execute_stream, and RT1 probe (QA 2.2).

        Updates RateLimitTracker, CircuitBreaker (preserving 429 & context-overflow fault isolation),
        TraceLogger, on_model_tried callback, AuraXLM usage reporter, FeedbackStore/PosteriorCache,
        and UsageStore symmetrically across every execution path.
        """
        valid_sid = session_id if isinstance(session_id, str) and session_id else None

        if success:
            cb_prev, _ = cb.peek_state()
            self._rate_limit_tracker.settle(
                lease,
                actual_input_tokens=actual_input_tokens or est_input_tokens,
                actual_output_tokens=actual_output_tokens or 0,
                snapshot=snapshot,
                ttft_s=ttft_s,
            )
            cb.record_success()
            if cb_prev != "closed" and valid_sid:
                self._trace_logger.log_stage(
                    valid_sid,
                    "circuit_breaker",
                    {
                        "model_id": model_id,
                        "provider": provider_name,
                        "from_state": cb_prev,
                        "to_state": "closed",
                        "event": "recovered",
                    },
                )
            self._fire_callback(
                on_model_tried,
                role,
                model_id,
                True,
                elapsed,
                actual_input_tokens,
                actual_output_tokens,
            )
            self._report_usage(
                role,
                model_id,
                True,
                elapsed,
                actual_input_tokens,
                actual_output_tokens,
            )
            self._record_feedback(
                role,
                model_id,
                True if bandit_success is None else bool(bandit_success),
                elapsed,
                complexity_score=complexity_val,
                input_tokens=actual_input_tokens,
                output_tokens=actual_output_tokens,
            )
            self._record_usage(
                role,
                model_id,
                provider_name,
                True,
                elapsed,
                actual_input_tokens,
                actual_output_tokens,
                intent=str(intent),
                routing_context=routing_context,
                cached_input_tokens=cached_input_tokens,
                cache_creation_tokens=cache_creation_tokens,
                reasoning_tokens=reasoning_tokens,
                request_id=request_id,
                fallback_hop=fallback_hop,
                tokens_saved_compression=tokens_saved_compression,
            )
            return "ok", ""

        if isinstance(exc, RateLimitExceededError):
            self._rate_limit_tracker.settle_rate_limited(lease, snapshot=exc.snapshot)
            err_msg = f"{model_id} rate-limited (429): {exc}"
            logger.warning(err_msg)
            if valid_sid:
                self._trace_logger.log_stage(
                    valid_sid,
                    "rate_limit_exceeded",
                    {
                        "model_id": model_id,
                        "provider": provider_name,
                        "error": str(exc),
                        "retry_after_s": getattr(exc.snapshot, "retry_after_s", None)
                        if exc.snapshot is not None
                        else None,
                    },
                )
            self._fire_callback(on_model_tried, role, model_id, False, elapsed)
            self._report_usage(role, model_id, False, elapsed)
            self._record_usage(
                role,
                model_id,
                provider_name,
                False,
                elapsed,
                intent=str(intent),
                routing_context=routing_context,
                request_id=request_id,
                fallback_hop=fallback_hop,
                tokens_saved_compression=tokens_saved_compression,
            )
            return "429_rate_limit", err_msg

        if isinstance(exc, ContextLengthExceededError):
            self._rate_limit_tracker.abort(lease)
            err_msg = f"{model_id} context length exceeded: {exc}"
            logger.warning(err_msg)
            if valid_sid:
                self._trace_logger.log_stage(
                    valid_sid,
                    "context_length_exceeded",
                    {
                        "model_id": model_id,
                        "provider": provider_name,
                        "error": str(exc),
                        "max_tokens": exc.max_tokens,
                    },
                )
            self._fire_callback(on_model_tried, role, model_id, False, elapsed)
            self._report_usage(role, model_id, False, elapsed)
            self._record_usage(
                role,
                model_id,
                provider_name,
                False,
                elapsed,
                intent=str(intent),
                routing_context=routing_context,
                request_id=request_id,
                fallback_hop=fallback_hop,
                tokens_saved_compression=tokens_saved_compression,
            )
            return "context_length_exceeded", err_msg

        cb_prev, _ = cb.peek_state()
        self._rate_limit_tracker.abort(lease)
        cb.record_failure()
        if cb.peek_state()[0] == "open" and self._cooldown_store is not None:
            self._cooldown_store.persist_circuit_breakers(self._circuit_breakers)
        cb_after, _ = cb.peek_state()
        err_msg = f"{model_id} failed: {exc}"
        logger.warning(err_msg)
        if valid_sid and (cb_after != cb_prev or cb_after == "open"):
            self._trace_logger.log_stage(
                valid_sid,
                "circuit_breaker",
                {
                    "model_id": model_id,
                    "provider": provider_name,
                    "from_state": cb_prev,
                    "to_state": cb_after,
                    "error": str(exc),
                },
            )
        self._fire_callback(on_model_tried, role, model_id, False, elapsed)
        self._report_usage(role, model_id, False, elapsed)
        self._record_feedback(role, model_id, False, elapsed, complexity_score=complexity_val)
        self._record_usage(
            role,
            model_id,
            provider_name,
            False,
            elapsed,
            intent=str(intent),
            routing_context=routing_context,
            request_id=request_id,
            fallback_hop=fallback_hop,
            tokens_saved_compression=tokens_saved_compression,
        )
        return "provider_error", err_msg

    def _try_model(
        self,
        role: str,
        model_id: str,
        generate_fn: Callable,
        *,
        on_model_tried: Optional[ModelTriedCallback] = None,
        audit_text: str = "",
        intent: str = "",
    ) -> _ModelAttempt:
        """Try executing on a single model with budget/privacy checks."""
        model_cfg = self._config.get_model_config(model_id)
        if not model_cfg:
            return _ModelAttempt(success=False, skipped=True, error="Model config not found")

        provider_name = model_cfg.get("provider", "")
        hosting_tier = model_cfg.get("hosting_tier")

        # Budget check
        if self._budget_manager is not None:
            from aurarouter.savings.pricing import is_cloud_tier
            if is_cloud_tier(hosting_tier, provider_name, endpoint=model_cfg.get("endpoint") or model_cfg.get("mcp_endpoint")):
                status = self._check_model_budget(provider_name, hosting_tier, model_cfg)
                if not status.allowed:
                    self._fire_callback(on_model_tried, role, model_id, False, 0.0)
                    return _ModelAttempt(
                        success=False, skipped=True,
                        error=f"Budget blocked: {status.reason}",
                    )

        # Privacy check
        if self._privacy_auditor is not None and audit_text:
            event = self._privacy_auditor.audit(
                audit_text, model_id, provider_name, hosting_tier=hosting_tier,
            )
            if event and event.matches:
                if self._privacy_store is not None:
                    self._privacy_store.record(event)
                self._fire_callback(on_model_tried, role, model_id, False, 0.0)
                return _ModelAttempt(
                    success=False, skipped=True,
                    error="PII detected in prompt for cloud model",
                )

        # Get provider
        provider = self._get_provider(model_id)
        if provider is None:
            return _ModelAttempt(success=False, skipped=True, error="Provider not found")

        start = time.monotonic()
        try:
            result = generate_fn(provider)
            elapsed = time.monotonic() - start

            # Extract token counts from GenerateResult if available
            input_tokens = getattr(result, "input_tokens", 0) or 0
            output_tokens = getattr(result, "output_tokens", 0) or 0

            self._fire_callback(on_model_tried, role, model_id, True, elapsed,
                                input_tokens, output_tokens)
            routing_context = getattr(result, "routing_context", None)
            self._record_usage(role, model_id, provider_name, True, elapsed,
                               input_tokens, output_tokens, intent=intent,
                               routing_context=routing_context)
            return _ModelAttempt(success=True, result=getattr(result, "text", str(result)))
        except Exception as e:
            elapsed = time.monotonic() - start
            self._fire_callback(on_model_tried, role, model_id, False, elapsed)
            self._record_usage(role, model_id, provider_name, False, elapsed,
                               0, 0, intent=intent)
            return _ModelAttempt(success=False, error=str(e))

    # ------------------------------------------------------------------
    # execute (main entry point)
    # ------------------------------------------------------------------

    def _sleep_for_warmup(self, backoff_s: float, retry_start: float) -> None:
        """Sleep for bounded local warmup backoff while respecting remaining retry budget."""
        delay = min(15.0, max(0.0, _finite_nonneg_float(backoff_s, default=1.5)))
        if self._retry_budget_seconds > 0:
            remaining = max(0.0, self._retry_budget_seconds - max(0.0, time.monotonic() - retry_start))
            delay = min(delay, remaining * 0.5)
        if delay > 0.0:
            time.sleep(delay)

    def execute(
        self,
        role: str,
        prompt: str,
        json_mode: bool = False,
        on_model_tried: Optional[ModelTriedCallback] = None,
        on_token: Optional[Callable[[str], None]] = None,
        options: dict | None = None,
        chain_override: list[str] | None = None,
        routing_context=None,  # RoutingContext | None — TG4, avoided circular import
        return_tokens: bool = False,
        images: Any = None,
        *,
        lane_context: dict[str, Any] | None = None,
    ) -> Optional[GenerateResult]:
        """Execute a prompt through the role's model chain.

        Returns a GenerateResult on success, or None if all models fail.
        If no models are defined for the role, returns a GenerateResult
        with an ERROR message.
        """
        opts = options or {}
        effective_lane = (
            lane_context
            if isinstance(lane_context, dict)
            else (opts.get("lane_context") if isinstance(opts.get("lane_context"), dict) else None)
        )
        request_id = str(
            opts.get("request_id")
            or (effective_lane.get("request_id") if isinstance(effective_lane, dict) else "")
            or uuid.uuid4().hex[:16]
        )
        raw_images = images if images is not None else opts.get("images")
        norm_images = normalize_images(raw_images)
        # Intent-aware schema enforcement (TG6) + Vision schemas
        intent = opts.get("intent", "chat")
        actionable = intent in ("edit_code", "generate_code")
        custom_or_preset = resolve_vision_schema(
            opts.get("response_schema"),
            intent=str(intent),
        )
        if actionable:
            json_mode = True
            file_constraints = opts.get("file_constraints")
            response_schema = compile_modifications_schema(file_constraints)
        elif custom_or_preset is not None:
            json_mode = True
            response_schema = custom_or_preset
        else:
            response_schema = None

        chain = chain_override if chain_override is not None else self._config.get_role_chain(role)
        if not chain:
            return GenerateResult(text=f"ERROR: No models defined for role '{role}' in YAML.")

        # TG1: Legacy Dynamic Routing Optimizer (superseded when RoutingPolicyStack is active)
        dyn_enabled = self._is_dyn_routing_enabled() and self._routing_stack.mode != "active"
        strategy = "static"
        if dyn_enabled:
            from aurarouter.metrics import DefaultCostOptimizer, DynamicPricingProvider, LowestLatencyOptimizer
            strategy = self._config.get_optimizer_strategy()
            metrics_provider = DynamicPricingProvider(self._config)

            if strategy == "cheapest_valid":
                optimizer = DefaultCostOptimizer()
            elif strategy == "lowest_latency":
                optimizer = LowestLatencyOptimizer()
            else:
                optimizer = DefaultCostOptimizer()

            chain = optimizer.rank_models(chain, metrics_provider)
        elif self._routing_stack.mode == "active":
            strategy = "routing_stack_v2"

        # Trace intent_classification
        session_id = opts.get(
            "session_id",
            getattr(
                routing_context,
                "session_id",
                effective_lane.get("session_id") if isinstance(effective_lane, dict) else None,
            ),
        )
        if session_id:
            trace_payload: dict[str, Any] = {
                "role": role,
                "intent": intent,
                "actionable": actionable,
                "chain": chain,
                "strategy": strategy,
                "request_id": request_id,
            }
            if effective_lane is not None:
                trace_payload["lane_context"] = dict(effective_lane)
            self._trace_logger.log_stage(session_id, "intent_classification", trace_payload)

        # Consult routing advisors for potential chain reordering
        chain = self.consult_routing_advisors(role, chain, intent=intent)
        if norm_images:
            chain = self._filter_vision_chain(chain, fallback_to_vision_role=(chain_override is None))

        bypass_anonymization = opts.get("bypass_anonymization", False)

        # T4: Pluggable Sovereign Data Anonymization Pipeline (Heads)
        effective_categories: list[str] = []
        effective_prompt = prompt
        mapping: dict[str, str] = {}
        stream_supported = True
        head_event = None

        if not bypass_anonymization and self._privacy_auditor is not None:
            head_event = self._privacy_auditor.audit(prompt, "heads", "router")
            if head_event and head_event.matches:
                if self._anonymization_pipeline is not None:
                    effective_prompt, mapping = self._anonymization_pipeline.anonymize(prompt, head_event.matches)
                    tail_event = self._privacy_auditor.audit(effective_prompt, "tails", "router")
                    if tail_event and tail_event.matches:
                        effective_categories = list(set(m.category for m in tail_event.matches))

                    if not self._privacy_auditor.supports_streaming or not self._anonymization_pipeline.supports_streaming:
                        stream_supported = False
                else:
                    effective_categories = list(set(m.category for m in head_event.matches))

        if not effective_categories and opts.get("data_categories"):
            effective_categories = list(opts.get("data_categories"))
        if norm_images and not bypass_anonymization and "IMAGERY" not in effective_categories:
            effective_categories.append("IMAGERY")

        # Update RoutingContext with ephemeral MCP Gatekeeping
        effective_prompt, rc = self._augment_prompt(effective_prompt, role)
        if routing_context is None:
            routing_context = rc
        elif hasattr(routing_context, 'retrieval_used'):
            routing_context.retrieval_used = routing_context.retrieval_used or rc.retrieval_used
            if rc.sources:
                routing_context.sources.extend(rc.sources)
            routing_context.author_id = routing_context.author_id or rc.author_id
            routing_context.project_id = routing_context.project_id or rc.project_id

        clean_lane_ctx = _attach_lane_context(routing_context, effective_lane)

        # Calculate allowed MCPs based on effective_categories
        if hasattr(routing_context, 'allowed_mcps'):
            if not bypass_anonymization and effective_categories:
                allowed_mcps = []
                if self._routing_advisors:
                    get_clients_fn = getattr(self._routing_advisors, "get_clients", None)
                    clients_map = get_clients_fn() if callable(get_clients_fn) else {}
                    for mcp_name, _client in clients_map.items():
                        allowed_cats = set(
                            self._config.get_mcp_tool_allowed_data_categories(mcp_name)
                            if hasattr(self._config, "get_mcp_tool_allowed_data_categories")
                            else []
                        )
                        if allowed_cats and (
                            "*" in allowed_cats or set(effective_categories).issubset(allowed_cats)
                        ):
                            allowed_mcps.append(mcp_name)
                    routing_context.allowed_mcps = allowed_mcps
                else:
                    routing_context.allowed_mcps = []
            else:
                routing_context.allowed_mcps = None

        # Sovereignty gate: evaluate effective_prompt (and optional visual preflight) and filter chain
        sovereignty_result = None
        sovereignty_verdict_open = True
        if not bypass_anonymization and self._sovereignty_gate is not None:
            eval_cats = (
                effective_categories
                if (self._privacy_auditor is not None or effective_categories)
                else None
            )
            sovereignty_result = self._sovereignty_gate.evaluate(effective_prompt, eval_cats)
            sovereignty_verdict_open = "OPEN" in str(getattr(sovereignty_result, "verdict", "OPEN")).upper()

            # Opt-in pre-dispatch local vision/OCR triage for untagged images
            sys_cfg = self._config.config.get("system", {})
            if (
                norm_images
                and sovereignty_verdict_open
                and not opts.get("_skip_vision_preflight")
                and sys_cfg.get("vision_sovereignty_preflight", False)
                and self._sovereignty_gate.is_enabled()
            ):
                sovereignty_result = self._run_vision_sovereignty_preflight(
                    norm_images, sovereignty_result, sys_cfg, session_id=session_id
                )
                if getattr(sovereignty_result, "verdict", None) is not None and "BLOCKED" in str(sovereignty_result.verdict).upper():
                    return GenerateResult(
                        text=f"ERROR: Vision sovereignty preflight blocked request. {sovereignty_result.reason}"
                    )
                sovereignty_verdict_open = "OPEN" in str(getattr(sovereignty_result, "verdict", "OPEN")).upper()

            try:
                chain = self._sovereignty_gate.enforce(chain, self._config, sovereignty_result)
            except Exception as ex:
                return GenerateResult(
                    text=f"ERROR: Sovereignty gate filtered all models. {ex}"
                )
            if not chain:
                return GenerateResult(
                    text="ERROR: Sovereignty gate filtered all models. "
                    "No models available for sensitive content."
                )

        # RAG enrichment: inject retrieved context into prompt
        if self._rag_pipeline is not None and self._rag_pipeline.is_enabled():
            try:
                loop = asyncio.get_event_loop()
                # Use ephemeral context to filter tools during enrichment
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        enriched = pool.submit(
                            asyncio.run, self._rag_pipeline.enrich(effective_prompt, routing_context=routing_context)
                        ).result(timeout=6.0)
                else:
                    enriched = loop.run_until_complete(self._rag_pipeline.enrich(effective_prompt, routing_context=routing_context))
                effective_prompt = self._rag_pipeline.build_enriched_prompt(effective_prompt, enriched)
            except Exception as exc:
                logger.warning("RAG enrichment failed in execute: %s", exc)

        # Streaming fallback
        stream_fallback_reason = None
        if on_token and not stream_supported:
            logger.info("Falling back to blocking execution because anonymization pipeline does not support streaming.")
            stream_fallback_reason = "Anonymization pipeline does not support streaming"
            on_token = None

        # v2.1 / v2.2: Pre-dispatch context budget & RoutingPolicyStack evaluation
        budget_cfg = self._get_budget_cfg()
        scorer_cfg = self._get_scorer_cfg()
        resilience_cfg = self._get_resilience_cfg()
        warmup_max_retries = _nonneg_int(resilience_cfg.get("local_warmup_retry_count", 1), default=1)
        warmup_backoff_s = _finite_nonneg_float(resilience_cfg.get("local_warmup_backoff_s", 1.5), default=1.5)
        scorer_enabled = bool(scorer_cfg.get("enabled", True)) and not bool(opts.get("disable_scorer", False))
        strict_scorer = bool(opts.get("strict_scorer", False))
        max_micro_repairs = _nonneg_int(scorer_cfg.get("max_local_micro_repairs", 1), default=1)

        system_prefix = str(opts.get("system_prefix", "") or "")
        raw_focus = opts.get("focus_symbols")
        focus_symbols = (
            {str(s) for s in raw_focus if s}
            if isinstance(raw_focus, (list, tuple, set, frozenset))
            else None
        )
        static_prefix_chars = opts.get("static_prefix_chars")
        if opts.get("cacheable_prefix_ratio") is not None:
            pre_cache_ratio = min(1.0, _finite_nonneg_float(opts.get("cacheable_prefix_ratio"), default=0.0))
        elif static_prefix_chars is not None or system_prefix:
            st_chars = _nonneg_int(static_prefix_chars, default=len(system_prefix))
            pre_cache_ratio = min(
                1.0,
                max(0.0, float(st_chars) / max(1.0, float(len(effective_prompt)))),
            )
        else:
            pre_cache_ratio = 0.0

        prompt_cache_key = opts.get("prompt_cache_key")
        if not prompt_cache_key and system_prefix and len(system_prefix) >= 256:
            prefix_digest = hashlib.sha256(system_prefix.encode("utf-8", errors="replace")).hexdigest()[:16]
            prompt_cache_key = f"ar:{role}:{prefix_digest}"

        raw_cplx = opts.get(
            "complexity_score",
            getattr(
                routing_context,
                "complexity_score",
                (effective_lane.get("complexity_score", 5) if isinstance(effective_lane, dict) else 5),
            ),
        )
        complexity_val = int(raw_cplx) if isinstance(raw_cplx, (int, float)) else 5
        img_tokens_total = sum(img.estimate_tokens() for img in norm_images)
        est_input_tokens = max(1, len(effective_prompt) // 4) + img_tokens_total
        est_output_tokens = int(opts.get("max_tokens", 0))
        req_caps_set = set(opts.get("required_capabilities", ()))
        if norm_images or intent in ("VISION_OCR", "VISION_EXTRACTION"):
            req_caps_set.add("vision")
        req_caps = frozenset(req_caps_set)

        eval_ctx = CandidateEvalContext(
            role=role,
            intent=str(intent),
            complexity_score=complexity_val,
            estimated_input_tokens=est_input_tokens,
            estimated_output_tokens=est_output_tokens,
            cacheable_prefix_ratio=pre_cache_ratio,
            required_capabilities=req_caps,
            effective_data_categories=frozenset(effective_categories),
            sovereignty_verdict_open=sovereignty_verdict_open,
            session_id=session_id if isinstance(session_id, str) else None,
            last_model_id=opts.get("last_model_id"),
            last_routed_at=opts.get("last_routed_at"),
            bypass_sovereignty=bool(bypass_anonymization),
            failover_projection_enabled=False,
            deterministic=bool(
                opts.get(
                    "deterministic",
                    effective_lane.get("deterministic", False) if isinstance(effective_lane, dict) else False,
                )
            ),
            deterministic_seed=opts.get("deterministic_seed"),
            max_vram_gb=float(opts["max_vram_gb"]) if opts.get("max_vram_gb") is not None else None,
            quant=str(opts.get("quant", "q4_k_m")),
        )
        chain, stack_trace = self._apply_routing_stack(chain, eval_ctx)
        if stack_trace is not None and not chain and stack_trace.pruned:
            if all("BudgetCapFilter" in r for r in stack_trace.pruned.values()):
                for pruned_mid in stack_trace.pruned:
                    self._fire_callback(on_model_tried, role, pruned_mid, False, 0.0)
                return GenerateResult(
                    text="BUDGET_EXCEEDED: All cloud models blocked by budget limits. "
                         "Configure local models as fallback."
                )

        errors: list[str] = []
        budget_skipped: list[str] = []
        best_unverified_result: GenerateResult | None = None
        best_unverified_score: float = -1.0
        # TG6: Retry budget tracking
        _retry_start = time.monotonic()
        _models_tried = 0
        _total_models = len(chain)
        # RT1: Track models skipped solely due to open circuit breakers
        _circuit_only_skips: list[str] = []
        _any_generate_attempted = False
        lease_est_output = est_output_tokens if est_output_tokens > 0 else 512

        for cand_idx, model_id in enumerate(chain):
            model_cfg = self._config.get_model_config(model_id)
            if not model_cfg:
                continue

            # TG6: Enforce retry budget — abort chain if time budget exceeded
            if self._retry_budget_seconds > 0 and _models_tried > 0:
                _elapsed_so_far = max(0.0, time.monotonic() - _retry_start)
                if _elapsed_so_far >= self._retry_budget_seconds:
                    logger.warning(
                        "Retry budget exhausted after %.1fs, %d/%d providers attempted",
                        _elapsed_so_far, _models_tried, _total_models,
                    )
                    break
            _models_tried += 1

            provider_name = model_cfg.get("provider", "")
            hosting_tier = model_cfg.get("hosting_tier")
            cand_is_cloud = is_cloud_tier(
                hosting_tier,
                provider_name,
                endpoint=model_cfg.get("endpoint") or model_cfg.get("mcp_endpoint"),
            )

            # T7.1: Circuit breaker — skip providers with open circuits
            cb = self._circuit_breakers.get_or_create(model_id)
            if not cb.is_available():
                logger.warning("[%s] Skipping %s — circuit breaker open", role.upper(), model_id)
                errors.append(f"{model_id}: circuit breaker open")
                _circuit_only_skips.append(model_id)
                self._fire_callback(on_model_tried, role, model_id, False, 0.0)
                continue

            logger.info(f"[{role.upper()}] Routing to: {model_id} ({provider_name})")

            # Budget check for cloud models
            if self._budget_manager is not None and cand_is_cloud:
                status = self._check_model_budget(provider_name, hosting_tier, model_cfg)
                if not status.allowed:
                    budget_skipped.append(model_id)
                    self._fire_callback(on_model_tried, role, model_id, False, 0.0)
                    continue

            # Privacy audit for cloud-bound prompts (legacy recording)
            if head_event and head_event.matches:
                if self._privacy_store is not None:
                    head_event.model_id = model_id
                    head_event.provider = provider_name
                    head_event.effective_categories = effective_categories
                    self._privacy_store.record(head_event)

            # Model Gatekeeping based on Data Categories
            model_categories = self._get_allowed_data_cats(model_id)
            if effective_categories and "*" not in model_categories and not all(cat in model_categories for cat in effective_categories):
                logger.warning("[%s] Skipping %s — unauthorized for categories %s", role.upper(), model_id, effective_categories)
                errors.append(f"{model_id}: unauthorized for {effective_categories}")
                self._fire_callback(on_model_tried, role, model_id, False, 0.0)
                continue

            provider = self._get_provider(model_id)
            if provider is None:
                continue

            budgeted = self._budgeter.enforce_prompt_budget(
                effective_prompt,
                system_prefix=system_prefix,
                model_cfg=model_cfg,
                budget_cfg=budget_cfg,
                is_cloud=cand_is_cloud,
                focus_symbols=focus_symbols,
                model_id=model_id,
                static_prefix_chars=_nonneg_int(static_prefix_chars)
                if static_prefix_chars is not None
                else None,
            )
            candidate_prompt = budgeted.prompt
            cand_est_input = max(1, budgeted.final_tokens) + img_tokens_total
            cand_tokens_saved = _nonneg_int(budgeted.tokens_saved_compression) + _nonneg_int(
                budgeted.tokens_saved_elision
            )
            if (budgeted.was_compressed or budgeted.was_elided) and isinstance(session_id, str) and session_id:
                self._trace_logger.log_stage(
                    session_id,
                    "pre_dispatch_budget",
                    {
                        "model_id": model_id,
                        "raw_tokens": budgeted.raw_tokens,
                        "final_tokens": budgeted.final_tokens,
                        "tokens_saved_compression": budgeted.tokens_saved_compression,
                        "tokens_saved_elision": budgeted.tokens_saved_elision,
                        "was_compressed": budgeted.was_compressed,
                        "was_elided": budgeted.was_elided,
                    },
                )

            _any_generate_attempted = True
            prov_key = self._resolve_vendor(model_id, model_cfg)
            cb_prev_state, _ = cb.peek_state()
            lease = self._rate_limit_tracker.reserve(
                model_id,
                prov_key,
                est_input_tokens=cand_est_input,
                est_output_tokens=lease_est_output,
            )
            util = self._rate_limit_tracker.peek_utilization(
                model_id, prov_key, fallback_provider=provider_name
            )
            _emit_otel_routing_attributes(
                model_id=model_id,
                provider=prov_key,
                routing_mode=self._routing_stack.mode,
                headroom_score=util.headroom_score,
                projection_applied=bool(budgeted.was_compressed or budgeted.was_elided),
            )

            start = time.monotonic()
            try:
                gen_kwargs: dict = {"json_mode": json_mode}
                if response_schema is not None:
                    gen_kwargs["response_schema"] = response_schema
                if return_tokens:
                    gen_kwargs["return_tokens"] = True
                prep_images = self._prepare_images_for_model(norm_images, model_cfg, bool(bypass_anonymization))
                if prep_images:
                    gen_kwargs["images"] = prep_images
                target_gen_fn = provider.generate_stream_sync if on_token else provider.generate_with_usage
                if prompt_cache_key and _provider_accepts_kwarg(target_gen_fn, "prompt_cache_key"):
                    gen_kwargs["prompt_cache_key"] = str(prompt_cache_key)

                warmup_idx = 0
                while True:
                    try:
                        if on_token:
                            stream_cfg = self._get_stream_cfg()
                            if util.state == RateState.NEARING_SATURATION or cb_prev_state == "half_open":
                                ttft_deadline = float(stream_cfg.get("saturated_ttft_timeout_seconds", 5.0))
                            else:
                                ttft_deadline = float(stream_cfg.get("ttft_timeout_seconds", 15.0))
                            text, sync_ttft_s, stream_meta, _ = _stream_sync_with_ttft_deadline(
                                provider,
                                candidate_prompt,
                                gen_kwargs,
                                on_token,
                                ttft_deadline,
                            )
                            result = GenerateResult(
                                text=text,
                                input_tokens=(
                                    stream_meta.input_tokens
                                    if stream_meta is not None and stream_meta.input_tokens > 0
                                    else cand_est_input
                                ),
                                output_tokens=(
                                    stream_meta.output_tokens
                                    if stream_meta is not None and stream_meta.output_tokens > 0
                                    else (max(1, len(text) // 4) if text else 0)
                                ),
                                model_id=stream_meta.model_id if stream_meta is not None else "",
                                context_limit=stream_meta.context_limit if stream_meta is not None else 0,
                                rate_limit=stream_meta.rate_limit if stream_meta is not None else None,
                                ttft_s=sync_ttft_s,
                                cached_input_tokens=_nonneg_int(
                                    getattr(stream_meta, "cached_input_tokens", 0)
                                ),
                                cache_creation_tokens=_nonneg_int(
                                    getattr(stream_meta, "cache_creation_tokens", 0)
                                ),
                                reasoning_tokens=_nonneg_int(
                                    getattr(stream_meta, "reasoning_tokens", 0)
                                ),
                            )
                        else:
                            result = provider.generate_with_usage(candidate_prompt, **gen_kwargs)
                        break
                    except _SyncStreamFailure as sf_warmup:
                        if not sf_warmup.tokens_emitted and self._should_retry_local_warmup(
                            sf_warmup.cause,
                            is_cloud=cand_is_cloud,
                            retry_idx=warmup_idx,
                            max_retries=warmup_max_retries,
                        ):
                            warmup_idx += 1
                            logger.info(
                                "[%s] Local warmup retry %d/%d for %s after %s",
                                role.upper(),
                                warmup_idx,
                                warmup_max_retries,
                                model_id,
                                sf_warmup.cause,
                            )
                            self._sleep_for_warmup(warmup_backoff_s, _retry_start)
                            continue
                        raise
                    except _SyncStreamCallbackError:
                        raise
                    except Exception as warmup_exc:
                        if self._should_retry_local_warmup(
                            warmup_exc,
                            is_cloud=cand_is_cloud,
                            retry_idx=warmup_idx,
                            max_retries=warmup_max_retries,
                        ):
                            warmup_idx += 1
                            logger.info(
                                "[%s] Local warmup retry %d/%d for %s after %s",
                                role.upper(),
                                warmup_idx,
                                warmup_max_retries,
                                model_id,
                                warmup_exc,
                            )
                            self._sleep_for_warmup(warmup_backoff_s, _retry_start)
                            continue
                        raise

                # Deanonymize
                if mapping and self._anonymization_pipeline and result and result.text:
                    result.text = self._anonymization_pipeline.deanonymize(result.text, mapping)
                    if getattr(result, "metadata", None) is None:
                        result.metadata = {}
                    result.metadata["anonymized"] = True

                if stream_fallback_reason and result is not None:
                    if getattr(result, "metadata", None) is None:
                        result.metadata = {}
                    result.metadata["stream_fallback_reason"] = stream_fallback_reason

                if clean_lane_ctx is not None and result is not None:
                    if getattr(result, "metadata", None) is None:
                        result.metadata = {}
                    result.metadata["lane_context"] = dict(clean_lane_ctx)

                elapsed = max(0.0, time.monotonic() - start)

                if result and result.text and result.text.strip():
                    result.model_id = result.model_id or model_id
                    result.provider = result.provider or provider_name
                    result.routing_context = routing_context  # TG4

                    bandit_ok = True
                    if scorer_enabled and not on_token:
                        verdict = self._scorer.evaluate(
                            result.text,
                            intent=str(intent),
                            json_mode=json_mode,
                            response_schema=response_schema,
                            language=str(opts.get("language", "python")),
                            expect_diff=bool(opts.get("expect_diff", False)),
                        )
                        if (
                            not verdict.passed
                            and not cand_is_cloud
                            and verdict.repairable_locally
                            and max_micro_repairs > 0
                        ):
                            for rep_idx in range(max_micro_repairs):
                                if (
                                    self._retry_budget_seconds > 0
                                    and max(0.0, time.monotonic() - _retry_start) >= self._retry_budget_seconds
                                ):
                                    break
                                repair_prompt = self._scorer.build_micro_repair_prompt(
                                    result.text,
                                    verdict,
                                    response_schema=response_schema,
                                )
                                repair_res = provider.generate_with_usage(repair_prompt, **gen_kwargs)
                                if not repair_res or not repair_res.text or not repair_res.text.strip():
                                    break
                                rep_text = repair_res.text
                                if mapping and self._anonymization_pipeline:
                                    rep_text = self._anonymization_pipeline.deanonymize(rep_text, mapping)
                                result.text = rep_text
                                result.input_tokens = _nonneg_int(result.input_tokens) + _nonneg_int(
                                    repair_res.input_tokens
                                )
                                result.output_tokens = _nonneg_int(result.output_tokens) + _nonneg_int(
                                    repair_res.output_tokens
                                )
                                result.cached_input_tokens = _nonneg_int(
                                    getattr(result, "cached_input_tokens", 0)
                                ) + _nonneg_int(getattr(repair_res, "cached_input_tokens", 0))
                                result.cache_creation_tokens = _nonneg_int(
                                    getattr(result, "cache_creation_tokens", 0)
                                ) + _nonneg_int(getattr(repair_res, "cache_creation_tokens", 0))
                                result.reasoning_tokens = _nonneg_int(
                                    getattr(result, "reasoning_tokens", 0)
                                ) + _nonneg_int(getattr(repair_res, "reasoning_tokens", 0))
                                verdict = self._scorer.evaluate(
                                    result.text,
                                    intent=str(intent),
                                    json_mode=json_mode,
                                    response_schema=response_schema,
                                    language=str(opts.get("language", "python")),
                                    expect_diff=bool(opts.get("expect_diff", False)),
                                )
                                if getattr(result, "metadata", None) is None:
                                    result.metadata = {}
                                result.metadata["scorer_micro_repairs"] = rep_idx + 1
                                if verdict.passed:
                                    result.metadata["scorer_repaired"] = True
                                    break
                            elapsed = max(0.0, time.monotonic() - start)

                        if getattr(result, "metadata", None) is None:
                            result.metadata = {}
                        result.metadata["scorer_passed"] = verdict.passed
                        result.metadata["scorer_score"] = verdict.score

                        if not verdict.passed:
                            result.metadata["scorer_failure_kind"] = verdict.failure_kind
                            bandit_ok = False
                            has_more_candidates = cand_idx < (len(chain) - 1)
                            if isinstance(session_id, str) and session_id:
                                self._trace_logger.log_stage(
                                    session_id,
                                    "scorer_rejected",
                                    {
                                        "model_id": model_id,
                                        "failure_kind": verdict.failure_kind,
                                        "score": verdict.score,
                                        "diagnostic": verdict.diagnostic,
                                        "escalating": bool(has_more_candidates or strict_scorer),
                                    },
                                )
                            if has_more_candidates or strict_scorer:
                                # Quality failure: settle token lease & penalize bandit WITHOUT tripping CircuitBreaker
                                self._rate_limit_tracker.settle(
                                    lease,
                                    actual_input_tokens=result.input_tokens or cand_est_input,
                                    actual_output_tokens=result.output_tokens or 0,
                                    snapshot=getattr(result, "rate_limit", None),
                                    ttft_s=getattr(result, "ttft_s", None),
                                )
                                self._fire_callback(
                                    on_model_tried,
                                    role,
                                    model_id,
                                    False,
                                    elapsed,
                                    result.input_tokens,
                                    result.output_tokens,
                                )
                                self._report_usage(
                                    role,
                                    model_id,
                                    False,
                                    elapsed,
                                    result.input_tokens,
                                    result.output_tokens,
                                )
                                self._record_feedback(
                                    role,
                                    model_id,
                                    False,
                                    elapsed,
                                    complexity_score=complexity_val,
                                    input_tokens=result.input_tokens,
                                    output_tokens=result.output_tokens,
                                )
                                self._record_usage(
                                    role,
                                    model_id,
                                    provider_name,
                                    False,
                                    elapsed,
                                    result.input_tokens,
                                    result.output_tokens,
                                    intent=str(intent),
                                    routing_context=routing_context,
                                    cached_input_tokens=_nonneg_int(
                                        getattr(result, "cached_input_tokens", 0)
                                    ),
                                    cache_creation_tokens=_nonneg_int(
                                        getattr(result, "cache_creation_tokens", 0)
                                    ),
                                    reasoning_tokens=_nonneg_int(
                                        getattr(result, "reasoning_tokens", 0)
                                    ),
                                    request_id=request_id,
                                    fallback_hop=cand_idx,
                                    tokens_saved_compression=cand_tokens_saved,
                                )
                                errors.append(
                                    f"{model_id}: quality gate failed ({verdict.failure_kind}: {verdict.diagnostic})"
                                )
                                if not strict_scorer and verdict.score > best_unverified_score:
                                    best_unverified_score = verdict.score
                                    best_unverified_result = result
                                continue

                    logger.info(f"[{role.upper()}] Success from {model_id}.")
                    self._handle_attempt_outcome(
                        role=role,
                        model_id=model_id,
                        provider_name=provider_name,
                        cb=cb,
                        lease=lease,
                        elapsed=elapsed,
                        est_input_tokens=cand_est_input,
                        complexity_val=complexity_val,
                        intent=str(intent),
                        session_id=session_id if isinstance(session_id, str) else None,
                        routing_context=routing_context,
                        on_model_tried=on_model_tried,
                        success=True,
                        actual_input_tokens=result.input_tokens,
                        actual_output_tokens=result.output_tokens,
                        cached_input_tokens=_nonneg_int(getattr(result, "cached_input_tokens", 0)),
                        cache_creation_tokens=_nonneg_int(getattr(result, "cache_creation_tokens", 0)),
                        reasoning_tokens=_nonneg_int(getattr(result, "reasoning_tokens", 0)),
                        request_id=request_id,
                        fallback_hop=cand_idx,
                        tokens_saved_compression=cand_tokens_saved,
                        bandit_success=bandit_ok,
                        snapshot=getattr(result, "rate_limit", None),
                        ttft_s=getattr(result, "ttft_s", None),
                    )
                    return result
                else:
                    raise ValueError("Response was empty or invalid.")

            except _SyncStreamCallbackError as cb_err:
                elapsed = max(0.0, time.monotonic() - start)
                self._rate_limit_tracker.abort(lease)
                raise cb_err.cause from None
            except _SyncStreamFailure as sf_err:
                elapsed = max(0.0, time.monotonic() - start)
                _, err_msg = self._handle_attempt_outcome(
                    role=role,
                    model_id=model_id,
                    provider_name=provider_name,
                    cb=cb,
                    lease=lease,
                    elapsed=elapsed,
                    est_input_tokens=cand_est_input,
                    complexity_val=complexity_val,
                    intent=str(intent),
                    session_id=session_id if isinstance(session_id, str) else None,
                    routing_context=routing_context,
                    on_model_tried=on_model_tried,
                    success=False,
                    request_id=request_id,
                    fallback_hop=cand_idx,
                    tokens_saved_compression=cand_tokens_saved,
                    exc=sf_err.cause,
                )
                errors.append(err_msg)
                if sf_err.tokens_emitted:
                    # Never concatenate a fallback model's response onto already-emitted partial stream tokens!
                    raise sf_err.cause from None
                continue
            except Exception as e:
                elapsed = max(0.0, time.monotonic() - start)
                _, err_msg = self._handle_attempt_outcome(
                    role=role,
                    model_id=model_id,
                    provider_name=provider_name,
                    cb=cb,
                    lease=lease,
                    elapsed=elapsed,
                    est_input_tokens=cand_est_input,
                    complexity_val=complexity_val,
                    intent=str(intent),
                    session_id=session_id if isinstance(session_id, str) else None,
                    routing_context=routing_context,
                    on_model_tried=on_model_tried,
                    success=False,
                    request_id=request_id,
                    fallback_hop=cand_idx,
                    tokens_saved_compression=cand_tokens_saved,
                    exc=e,
                )
                errors.append(err_msg)
                continue
            finally:
                if not lease.settled:
                    self._rate_limit_tracker.abort(lease)

        # RT1: Last-resort probe when all skips were circuit-breaker-only
        if _circuit_only_skips and not _any_generate_attempted:
            # Find the candidate with the most seconds elapsed since last failure —
            # it is nearest to its reset_timeout and most likely to half_open.
            best_model_id = max(
                _circuit_only_skips,
                key=lambda mid: self._circuit_breakers.get_or_create(mid).seconds_since_last_failure() or 0.0,
            )
            probe_cb = self._circuit_breakers.get_or_create(best_model_id)
            if probe_cb.is_available():  # triggers open → half_open if reset_timeout elapsed
                logger.warning(
                    "[%s] All circuits open — probing least-recently-failed: %s",
                    role.upper(), best_model_id,
                )
                probe_model_cfg = self._config.get_model_config(best_model_id)
                if probe_model_cfg:
                    probe_prov_name = probe_model_cfg.get("provider", "")
                    probe_tier = probe_model_cfg.get("hosting_tier")
                    probe_allowed = True
                    probe_is_cloud = is_cloud_tier(
                        probe_tier,
                        probe_prov_name,
                        endpoint=probe_model_cfg.get("endpoint") or probe_model_cfg.get("mcp_endpoint"),
                    )
                    if self._budget_manager is not None and probe_is_cloud:
                        b_status = self._check_model_budget(probe_prov_name, probe_tier, probe_model_cfg)
                        if not b_status.allowed:
                            probe_allowed = False
                            budget_skipped.append(best_model_id)
                    probe_cats = self._get_allowed_data_cats(best_model_id)
                    if effective_categories and "*" not in probe_cats and not all(cat in probe_cats for cat in effective_categories):
                        probe_allowed = False

                    probe_provider = self._get_provider(best_model_id) if probe_allowed else None
                    if probe_provider is not None:
                        probe_budgeted = self._budgeter.enforce_prompt_budget(
                            effective_prompt,
                            system_prefix=system_prefix,
                            model_cfg=probe_model_cfg,
                            budget_cfg=budget_cfg,
                            is_cloud=probe_is_cloud,
                            focus_symbols=focus_symbols,
                            model_id=best_model_id,
                        )
                        probe_tokens_saved = _nonneg_int(
                            probe_budgeted.tokens_saved_compression
                        ) + _nonneg_int(probe_budgeted.tokens_saved_elision)
                        gen_kwargs = {"json_mode": json_mode}
                        if response_schema is not None:
                            gen_kwargs["response_schema"] = response_schema
                        prep_probe_imgs = self._prepare_images_for_model(norm_images, probe_model_cfg, bool(bypass_anonymization))
                        if prep_probe_imgs:
                            gen_kwargs["images"] = prep_probe_imgs
                        if prompt_cache_key and _provider_accepts_kwarg(
                            probe_provider.generate_with_usage, "prompt_cache_key"
                        ):
                            gen_kwargs["prompt_cache_key"] = str(prompt_cache_key)
                        probe_vendor = self._resolve_vendor(best_model_id, probe_model_cfg)
                        probe_est_in = max(1, probe_budgeted.final_tokens) + img_tokens_total
                        probe_lease = self._rate_limit_tracker.reserve(
                            best_model_id,
                            probe_vendor,
                            est_input_tokens=probe_est_in,
                            est_output_tokens=lease_est_output,
                        )
                        probe_start = time.monotonic()
                        try:
                            probe_result = probe_provider.generate_with_usage(probe_budgeted.prompt, **gen_kwargs)
                            probe_elapsed = max(0.0, time.monotonic() - probe_start)

                            # Deanonymize
                            if mapping and self._anonymization_pipeline and probe_result and probe_result.text:
                                probe_result.text = self._anonymization_pipeline.deanonymize(probe_result.text, mapping)
                                if getattr(probe_result, "metadata", None) is None:
                                    probe_result.metadata = {}
                                probe_result.metadata["anonymized"] = True

                            if clean_lane_ctx is not None and probe_result is not None:
                                if getattr(probe_result, "metadata", None) is None:
                                    probe_result.metadata = {}
                                probe_result.metadata["lane_context"] = dict(clean_lane_ctx)

                            if probe_result and probe_result.text and probe_result.text.strip():
                                probe_result.model_id = probe_result.model_id or best_model_id
                                probe_result.provider = probe_result.provider or probe_prov_name
                                probe_result.routing_context = routing_context
                                logger.info("[%s] Last-resort probe succeeded: %s", role.upper(), best_model_id)
                                self._handle_attempt_outcome(
                                    role=role,
                                    model_id=best_model_id,
                                    provider_name=probe_prov_name,
                                    cb=probe_cb,
                                    lease=probe_lease,
                                    elapsed=probe_elapsed,
                                    est_input_tokens=probe_est_in,
                                    complexity_val=complexity_val,
                                    intent=str(intent),
                                    session_id=session_id if isinstance(session_id, str) else None,
                                    routing_context=routing_context,
                                    on_model_tried=on_model_tried,
                                    success=True,
                                    actual_input_tokens=probe_result.input_tokens,
                                    actual_output_tokens=probe_result.output_tokens,
                                    cached_input_tokens=_nonneg_int(
                                        getattr(probe_result, "cached_input_tokens", 0)
                                    ),
                                    cache_creation_tokens=_nonneg_int(
                                        getattr(probe_result, "cache_creation_tokens", 0)
                                    ),
                                    reasoning_tokens=_nonneg_int(
                                        getattr(probe_result, "reasoning_tokens", 0)
                                    ),
                                    request_id=request_id,
                                    fallback_hop=len(chain),
                                    tokens_saved_compression=probe_tokens_saved,
                                    snapshot=getattr(probe_result, "rate_limit", None),
                                    ttft_s=getattr(probe_result, "ttft_s", None),
                                )
                                return probe_result
                            else:
                                raise ValueError("Probe response was empty.")
                        except Exception as probe_exc:
                            probe_elapsed = max(0.0, time.monotonic() - probe_start)
                            _, p_err = self._handle_attempt_outcome(
                                role=role,
                                model_id=best_model_id,
                                provider_name=probe_prov_name,
                                cb=probe_cb,
                                lease=probe_lease,
                                elapsed=probe_elapsed,
                                est_input_tokens=probe_est_in,
                                complexity_val=complexity_val,
                                intent=str(intent),
                                session_id=session_id if isinstance(session_id, str) else None,
                                routing_context=routing_context,
                                on_model_tried=on_model_tried,
                                success=False,
                                request_id=request_id,
                                fallback_hop=len(chain),
                                tokens_saved_compression=probe_tokens_saved,
                                exc=probe_exc,
                            )
                            errors.append(p_err)
                        finally:
                            if not probe_lease.settled:
                                self._rate_limit_tracker.abort(probe_lease)

        if best_unverified_result is not None and not strict_scorer:
            return best_unverified_result

        # All models failed
        if budget_skipped and not errors:
            # All models were budget-blocked
            return GenerateResult(
                text="BUDGET_EXCEEDED: All cloud models blocked by budget limits. "
                     "Configure local models as fallback."
            )

        logger.critical(
            f"All nodes failed for role '{role}'. Errors: {errors}"
        )
        return None

    # ------------------------------------------------------------------
    # execute_all (compare models)
    # ------------------------------------------------------------------

    def execute_all(
        self,
        role: str,
        prompt: str,
        model_ids: list[str] | None = None,
        json_mode: bool = False,
        images: Any = None,
        response_schema: dict | str | None = None,
    ) -> list[dict]:
        """Execute a prompt across all models in a role chain and collect results."""
        chain = model_ids if model_ids is not None else self._config.get_role_chain(role)
        norm_images = normalize_images(images)
        resolved_schema = resolve_vision_schema(response_schema)
        if resolved_schema is not None:
            json_mode = True
        results: list[dict] = []

        for model_id in chain:
            model_cfg = self._config.get_model_config(model_id)
            if not model_cfg:
                continue

            provider_name = model_cfg.get("provider", "")
            start = time.monotonic()
            try:
                provider = self._get_provider(model_id)
                if provider is None:
                    continue
                gen_kwargs: dict[str, Any] = {"json_mode": json_mode}
                if resolved_schema is not None:
                    gen_kwargs["response_schema"] = resolved_schema
                prep_imgs = self._prepare_images_for_model(norm_images, model_cfg, bypass_anonymization=False)
                if prep_imgs:
                    gen_kwargs["images"] = prep_imgs
                gen_result = provider.generate_with_usage(prompt, **gen_kwargs)
                elapsed = time.monotonic() - start
                results.append({
                    "model_id": model_id,
                    "provider": provider_name,
                    "success": True,
                    "text": gen_result.text,
                    "input_tokens": gen_result.input_tokens,
                    "output_tokens": gen_result.output_tokens,
                    "elapsed_s": round(elapsed, 3),
                })
            except Exception as e:
                elapsed = time.monotonic() - start
                results.append({
                    "model_id": model_id,
                    "provider": provider_name,
                    "success": False,
                    "text": f"ERROR: {e}",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "elapsed_s": round(elapsed, 3),
                })

        return results

    # ------------------------------------------------------------------
    # execute_session (session-aware execution)
    # ------------------------------------------------------------------

    def execute_session(
        self,
        role: str,
        messages: list[dict],
        system_prompt: str = "",
        json_mode: bool = False,
        return_tokens: bool = False,
        options: dict | None = None,
    ) -> GenerateResult:
        """Execute a session-aware request through the role's model chain.

        Uses provider.generate_with_history() for multi-turn support,
        enforces SovereigntyGate / CircuitBreaker / BudgetManager / RateLimitTracker,
        and ephemerally projects oversized histories via SessionProjector on failover
        without mutating caller inputs.

        Returns a GenerateResult (never None -- errors return error text).
        """
        from aurarouter.sessions.gisting import extract_gist

        opts = options or {}
        chain = self._config.get_role_chain(role)
        if not chain:
            return GenerateResult(
                text=f"ERROR: No models defined for role '{role}' in YAML."
            )

        intent = opts.get("intent", "chat")
        has_msg_images = any(bool(m.get("images")) for m in messages)
        chain = self.consult_routing_advisors(role, chain, intent=intent)
        if has_msg_images:
            chain = self._filter_vision_chain(chain)
        bypass_anonymization = opts.get("bypass_anonymization", False)
        session_schema = resolve_vision_schema(opts.get("response_schema"), intent=str(intent))
        if session_schema is not None:
            json_mode = True

        # T4: Pluggable Sovereign Data Anonymization Pipeline (Heads)
        effective_categories: list[str] = []
        effective_messages = [dict(m) for m in messages]
        effective_system_prompt = system_prompt
        mapping: dict[str, str] = {}
        all_head_matches = []

        if not bypass_anonymization and self._privacy_auditor is not None:
            if system_prompt:
                ev = self._privacy_auditor.audit(system_prompt, "heads", "router")
                if ev and ev.matches:
                    all_head_matches.extend(ev.matches)
            for msg in messages:
                ev = self._privacy_auditor.audit(msg.get("content", ""), "heads", "router")
                if ev and ev.matches:
                    all_head_matches.extend(ev.matches)

            if all_head_matches:
                if self._anonymization_pipeline:
                    if system_prompt:
                        effective_system_prompt, map_sys = self._anonymization_pipeline.anonymize(system_prompt, all_head_matches)
                        mapping.update(map_sys)
                    effective_messages = []
                    for msg in messages:
                        new_msg = dict(msg)
                        if new_msg.get("content"):
                            new_content, map_msg = self._anonymization_pipeline.anonymize(new_msg["content"], all_head_matches)
                            mapping.update(map_msg)
                            new_msg["content"] = new_content
                        effective_messages.append(new_msg)

                    tail_matches = []
                    if effective_system_prompt:
                        tev = self._privacy_auditor.audit(effective_system_prompt, "tails", "router")
                        if tev and tev.matches:
                            tail_matches.extend(tev.matches)
                    for msg in effective_messages:
                        tev = self._privacy_auditor.audit(msg.get("content", ""), "tails", "router")
                        if tev and tev.matches:
                            tail_matches.extend(tev.matches)

                    if tail_matches:
                        effective_categories = list(set(m.category for m in tail_matches))
                else:
                    effective_categories = list(set(m.category for m in all_head_matches))

        if not effective_categories and opts.get("data_categories"):
            effective_categories = list(opts.get("data_categories"))
        if has_msg_images and not bypass_anonymization and "IMAGERY" not in effective_categories:
            effective_categories.append("IMAGERY")

        # v2.1: SovereigntyGate enforcement parity on multi-turn sessions
        sovereignty_verdict_open = True
        if not bypass_anonymization and self._sovereignty_gate is not None:
            combined_text = "\n".join(
                ([effective_system_prompt] if effective_system_prompt else [])
                + [str(m.get("content", "")) for m in effective_messages]
            )
            sovereignty_result = self._sovereignty_gate.evaluate(combined_text, effective_categories)
            sys_cfg = self._config.config.get("system", {})
            if (
                has_msg_images
                and not opts.get("_skip_vision_preflight")
                and sys_cfg.get("vision_sovereignty_preflight", False)
            ):
                msg_imgs = [
                    img
                    for m in effective_messages
                    for img in normalize_images(m.get("images"))
                ]
                sovereignty_result = self._run_vision_sovereignty_preflight(
                    msg_imgs,
                    sovereignty_result,
                    sys_cfg,
                    session_id=opts.get("session_id") if isinstance(opts.get("session_id"), str) else None,
                )
            sovereignty_verdict_open = "OPEN" in str(getattr(sovereignty_result, "verdict", "OPEN")).upper()
            try:
                chain = self._sovereignty_gate.enforce(chain, self._config, sovereignty_result)
            except Exception as ex:
                return GenerateResult(
                    text=f"ERROR: Sovereignty gate filtered all models. {ex}"
                )
            if not chain:
                return GenerateResult(
                    text="ERROR: Sovereignty gate filtered all models. "
                         "No models available for sensitive content."
                )

        proj_cfg = self._get_proj_cfg()
        proj_enabled = bool(proj_cfg.get("enabled", True))
        reserved_out_tokens = int(proj_cfg.get("reserved_output_tokens", 2048))
        safety_margin = float(proj_cfg.get("safety_margin_ratio", 0.08))

        img_tok_sum = (
            sum(
                img.estimate_tokens()
                for m in effective_messages
                for img in normalize_images(m.get("images"))
            )
            if has_msg_images
            else 0
        )
        raw_est_input = max(
            1,
            (
                len(effective_system_prompt)
                + sum(len(str(m.get("content", ""))) for m in effective_messages)
            )
            // 4
            + img_tok_sum,
        )
        session_id = opts.get("session_id")
        session_req_id = str(opts.get("request_id") or uuid.uuid4().hex[:16])
        raw_cplx = opts.get("complexity_score", 5)
        complexity_val = int(raw_cplx) if isinstance(raw_cplx, (int, float)) else 5
        req_caps_set = set(opts.get("required_capabilities", ()))
        if has_msg_images or intent in ("VISION_OCR", "VISION_EXTRACTION"):
            req_caps_set.add("vision")
        total_msg_chars = len(effective_system_prompt) + sum(
            len(str(m.get("content", ""))) for m in effective_messages
        )
        sess_cache_ratio = min(
            1.0,
            max(0.0, float(len(effective_system_prompt)) / max(1.0, float(total_msg_chars))),
        )

        eval_ctx = CandidateEvalContext(
            role=role,
            intent=str(intent),
            complexity_score=complexity_val,
            estimated_input_tokens=raw_est_input,
            estimated_output_tokens=reserved_out_tokens,
            cacheable_prefix_ratio=sess_cache_ratio,
            required_capabilities=frozenset(req_caps_set),
            effective_data_categories=frozenset(effective_categories),
            sovereignty_verdict_open=sovereignty_verdict_open,
            session_id=session_id if isinstance(session_id, str) else None,
            last_model_id=opts.get("last_model_id"),
            last_routed_at=opts.get("last_routed_at"),
            bypass_sovereignty=bool(bypass_anonymization),
            failover_projection_enabled=proj_enabled,
            deterministic=bool(opts.get("deterministic", False)),
            deterministic_seed=opts.get("deterministic_seed"),
            max_vram_gb=float(opts["max_vram_gb"]) if opts.get("max_vram_gb") is not None else None,
            quant=str(opts.get("quant", "q4_k_m")),
        )
        original_first_model = chain[0] if chain else None
        chain, stack_trace = self._apply_routing_stack(chain, eval_ctx)
        if stack_trace is not None and not chain and stack_trace.pruned:
            if all("BudgetCapFilter" in r for r in stack_trace.pruned.values()):
                return GenerateResult(
                    text="BUDGET_EXCEEDED: All cloud models blocked by budget limits. "
                         "Configure local models as fallback."
                )

        first_failed_model: str | None = None
        first_fail_reason: str = ""
        if (
            stack_trace is not None
            and original_first_model
            and original_first_model in stack_trace.pruned
        ):
            first_failed_model = original_first_model
            first_fail_reason = stack_trace.pruned[original_first_model]

        errors: list[str] = []
        budget_skipped: list[str] = []
        session_obj = opts.get("session")

        # Pre-populate cached token counts once before the candidate loop when session is absent
        # so SessionProjector never re-runs count_tokens() on every fallback candidate (QA 1.6).
        if proj_enabled and session_obj is None and effective_messages:
            from aurarouter.sessions.gisting import GIST_INSTRUCTION as _GIST_INST
            from aurarouter.sessions.projector import _fast_estimate_tokens as _fast_est_tok

            enriched_messages: list[dict] = []
            for idx_m, m_item in enumerate(effective_messages):
                m_copy = dict(m_item)
                c_str = str(m_copy.get("content", ""))
                if not m_copy.get("tokens") and not (
                    idx_m == len(effective_messages) - 1
                    and _GIST_INST
                    and c_str.endswith(_GIST_INST)
                ):
                    m_copy["tokens"] = _fast_est_tok(c_str)
                enriched_messages.append(m_copy)
            effective_messages = enriched_messages

        _sess_retry_start = time.monotonic()
        _sess_models_tried = 0
        _sess_total_models = len(chain)
        _sess_circuit_skips: list[str] = []
        _sess_any_attempted = False
        max_continuations = (
            self._config.get_max_session_continuations()
            if hasattr(self._config, "get_max_session_continuations")
            else 2
        )

        for cand_idx, model_id in enumerate(chain):
            model_cfg = self._config.get_model_config(model_id)
            if not model_cfg:
                continue

            if self._retry_budget_seconds > 0 and _sess_models_tried > 0:
                _sess_elapsed = max(0.0, time.monotonic() - _sess_retry_start)
                if _sess_elapsed >= self._retry_budget_seconds:
                    logger.warning(
                        "Session retry budget exhausted after %.1fs, %d/%d providers attempted",
                        _sess_elapsed,
                        _sess_models_tried,
                        _sess_total_models,
                    )
                    break
            _sess_models_tried += 1

            provider_name = model_cfg.get("provider", "")
            hosting_tier = model_cfg.get("hosting_tier")

            # Circuit breaker check
            cb = self._circuit_breakers.get_or_create(model_id)
            if not cb.is_available():
                logger.warning("[%s] Skipping %s in session — circuit breaker open", role.upper(), model_id)
                errors.append(f"{model_id}: circuit breaker open")
                _sess_circuit_skips.append(model_id)
                if first_failed_model is None:
                    first_failed_model = model_id
                    first_fail_reason = "circuit_open"
                continue

            # Budget check for cloud models
            if self._budget_manager is not None:
                if is_cloud_tier(hosting_tier, provider_name, endpoint=model_cfg.get("endpoint") or model_cfg.get("mcp_endpoint")):
                    status = self._check_model_budget(provider_name, hosting_tier, model_cfg)
                    if not status.allowed:
                        budget_skipped.append(model_id)
                        if first_failed_model is None:
                            first_failed_model = model_id
                            first_fail_reason = "budget_exceeded"
                        continue

            # Gatekeeping
            model_categories = self._get_allowed_data_cats(model_id)
            if effective_categories and "*" not in model_categories and not all(cat in model_categories for cat in effective_categories):
                logger.warning("[%s] Skipping %s — unauthorized for categories %s", role.upper(), model_id, effective_categories)
                errors.append(f"{model_id}: unauthorized for {effective_categories}")
                if first_failed_model is None:
                    first_failed_model = model_id
                    first_fail_reason = "sovereignty_gatekeeping"
                continue

            provider = self._get_provider(model_id)
            if provider is None:
                continue

            _sess_any_attempted = True
            # v2.1 / v2.2: Ephemeral O(N) context projection with resolve_effective_context_limit
            target_ctx_limit = resolve_effective_context_limit(model_cfg)
            projected = None
            was_projected = False
            sess_tokens_saved = 0
            if proj_enabled and target_ctx_limit > 0:
                projected = self._session_projector.project(
                    messages=effective_messages,
                    system_prompt=effective_system_prompt,
                    budget=TargetContextBudget(
                        model_id=model_id,
                        total_context_limit=target_ctx_limit,
                        reserved_output_tokens=reserved_out_tokens,
                        safety_margin_ratio=safety_margin,
                    ),
                    session=session_obj,
                    failover_from=first_failed_model,
                    failover_reason=first_fail_reason,
                )
                candidate_messages = projected.messages
                candidate_sys_prompt = projected.system_prompt
                est_input = max(1, projected.estimated_input_tokens)
                was_projected = projected.was_projected
                if was_projected:
                    sess_tokens_saved = max(0, raw_est_input - est_input)
                if was_projected and isinstance(session_id, str) and session_id:
                    self._trace_logger.log_stage(session_id, "failover_context_projection", {
                        "model_id": model_id,
                        "failover_from": first_failed_model,
                        "target_context_limit": target_ctx_limit,
                        "estimated_input_tokens": projected.estimated_input_tokens,
                        "turns_kept_full": projected.turns_kept_full,
                        "turns_gisted": projected.turns_gisted,
                        "turns_dropped": projected.turns_dropped,
                        "active_turn_truncated": projected.active_turn_truncated,
                    })
            else:
                candidate_messages = []
                for m in effective_messages:
                    entry: dict = {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                    if m.get("images"):
                        entry["images"] = m["images"]
                    candidate_messages.append(entry)
                candidate_sys_prompt = effective_system_prompt
                est_input = raw_est_input

            candidate_messages = self._sanitize_messages_for_model(
                candidate_messages, model_cfg, bool(bypass_anonymization)
            )

            prov_key = self._resolve_vendor(model_id, model_cfg)
            lease = self._rate_limit_tracker.reserve(
                model_id,
                prov_key,
                est_input_tokens=est_input,
                est_output_tokens=min(512, reserved_out_tokens),
            )
            util = self._rate_limit_tracker.peek_utilization(
                model_id, prov_key, fallback_provider=provider_name
            )
            _emit_otel_routing_attributes(
                model_id=model_id,
                provider=prov_key,
                routing_mode=self._routing_stack.mode,
                headroom_score=util.headroom_score,
                projection_applied=was_projected,
            )

            start = time.monotonic()
            try:
                gen_kwargs: dict = {"json_mode": json_mode}
                if return_tokens:
                    gen_kwargs["return_tokens"] = True
                if session_schema is not None:
                    gen_kwargs["response_schema"] = session_schema
                result = provider.generate_with_history(
                    candidate_messages, system_prompt=candidate_sys_prompt, **gen_kwargs
                )

                # Bounded auto-continuation loop using tail-bounded partial response
                continuations = 0
                while result and result.finish_reason == "length" and continuations < max_continuations:
                    if (
                        self._retry_budget_seconds > 0
                        and max(0.0, time.monotonic() - _sess_retry_start) >= self._retry_budget_seconds
                    ):
                        break
                    logger.info(
                        "[%s] Response truncated (length), auto-continuing... (%d/%d)",
                        role.upper(),
                        continuations + 1,
                        max_continuations,
                    )
                    messages_with_partial = _build_tail_continuation_messages(
                        candidate_messages,
                        result.text,
                    )
                    next_result = provider.generate_with_history(
                        messages_with_partial, system_prompt=candidate_sys_prompt, **gen_kwargs
                    )

                    if not next_result or not next_result.text:
                        break

                    result.text += next_result.text
                    result.input_tokens = _nonneg_int(result.input_tokens) + _nonneg_int(next_result.input_tokens)
                    result.output_tokens = _nonneg_int(result.output_tokens) + _nonneg_int(next_result.output_tokens)
                    result.cached_input_tokens = _nonneg_int(
                        getattr(result, "cached_input_tokens", 0)
                    ) + _nonneg_int(getattr(next_result, "cached_input_tokens", 0))
                    result.cache_creation_tokens = _nonneg_int(
                        getattr(result, "cache_creation_tokens", 0)
                    ) + _nonneg_int(getattr(next_result, "cache_creation_tokens", 0))
                    result.reasoning_tokens = _nonneg_int(
                        getattr(result, "reasoning_tokens", 0)
                    ) + _nonneg_int(getattr(next_result, "reasoning_tokens", 0))
                    result.finish_reason = next_result.finish_reason
                    continuations += 1

                # Deanonymize the full response
                if mapping and self._anonymization_pipeline and result and result.text:
                    result.text = self._anonymization_pipeline.deanonymize(result.text, mapping)
                    if getattr(result, "metadata", None) is None:
                        result.metadata = {}
                    result.metadata["anonymized"] = True

                elapsed = max(0.0, time.monotonic() - start)

                if result and result.text and result.text.strip():
                    result.model_id = result.model_id or model_id
                    result.provider = result.provider or provider_name
                    if was_projected and projected is not None:
                        if getattr(result, "metadata", None) is None:
                            result.metadata = {}
                        result.metadata["context_projected"] = True
                        result.metadata["turns_kept_full"] = projected.turns_kept_full
                        result.metadata["turns_gisted"] = projected.turns_gisted
                        result.metadata["turns_dropped"] = projected.turns_dropped
                        result.metadata["active_turn_truncated"] = projected.active_turn_truncated

                    # Extract gist from response
                    clean_text, gist_text = extract_gist(result.text)
                    result.text = clean_text
                    if gist_text:
                        result.gist = gist_text

                    self._handle_attempt_outcome(
                        role=role,
                        model_id=model_id,
                        provider_name=provider_name,
                        cb=cb,
                        lease=lease,
                        elapsed=elapsed,
                        est_input_tokens=est_input,
                        complexity_val=complexity_val,
                        intent=str(intent),
                        session_id=session_id if isinstance(session_id, str) else None,
                        success=True,
                        actual_input_tokens=result.input_tokens,
                        actual_output_tokens=result.output_tokens,
                        cached_input_tokens=_nonneg_int(getattr(result, "cached_input_tokens", 0)),
                        cache_creation_tokens=_nonneg_int(getattr(result, "cache_creation_tokens", 0)),
                        reasoning_tokens=_nonneg_int(getattr(result, "reasoning_tokens", 0)),
                        request_id=session_req_id,
                        fallback_hop=cand_idx,
                        tokens_saved_compression=sess_tokens_saved,
                        snapshot=getattr(result, "rate_limit", None),
                        ttft_s=getattr(result, "ttft_s", None),
                    )
                    return result
                else:
                    raise ValueError("Empty response")
            except Exception as e:
                elapsed = max(0.0, time.monotonic() - start)
                reason_code, err_msg = self._handle_attempt_outcome(
                    role=role,
                    model_id=model_id,
                    provider_name=provider_name,
                    cb=cb,
                    lease=lease,
                    elapsed=elapsed,
                    est_input_tokens=est_input,
                    complexity_val=complexity_val,
                    intent=str(intent),
                    session_id=session_id if isinstance(session_id, str) else None,
                    success=False,
                    request_id=session_req_id,
                    fallback_hop=cand_idx,
                    tokens_saved_compression=sess_tokens_saved,
                    exc=e,
                )
                errors.append(err_msg)
                if first_failed_model is None:
                    first_failed_model = model_id
                    first_fail_reason = reason_code
                continue
            finally:
                if not lease.settled:
                    self._rate_limit_tracker.abort(lease)

        # RT1: Last-resort probe in execute_session when all skips were circuit-breaker-only
        if _sess_circuit_skips and not _sess_any_attempted:
            best_mid = max(
                _sess_circuit_skips,
                key=lambda mid: self._circuit_breakers.get_or_create(mid).seconds_since_last_failure() or 0.0,
            )
            probe_cb = self._circuit_breakers.get_or_create(best_mid)
            if probe_cb.is_available():
                probe_cfg = self._config.get_model_config(best_mid)
                probe_prov = self._get_provider(best_mid) if probe_cfg else None
                if probe_cfg and probe_prov is not None:
                    probe_prov_name = probe_cfg.get("provider", "")
                    probe_vendor = self._resolve_vendor(best_mid, probe_cfg)
                    probe_msgs = self._sanitize_messages_for_model(
                        [dict(m) for m in effective_messages], probe_cfg, bool(bypass_anonymization)
                    )
                    probe_lease = self._rate_limit_tracker.reserve(
                        best_mid,
                        probe_vendor,
                        est_input_tokens=raw_est_input,
                        est_output_tokens=min(512, reserved_out_tokens),
                    )
                    p_start = time.monotonic()
                    try:
                        p_kwargs: dict = {"json_mode": json_mode}
                        if return_tokens:
                            p_kwargs["return_tokens"] = True
                        if session_schema is not None:
                            p_kwargs["response_schema"] = session_schema
                        p_res = probe_prov.generate_with_history(
                            probe_msgs, system_prompt=effective_system_prompt, **p_kwargs
                        )
                        p_elapsed = max(0.0, time.monotonic() - p_start)
                        if mapping and self._anonymization_pipeline and p_res and p_res.text:
                            p_res.text = self._anonymization_pipeline.deanonymize(p_res.text, mapping)
                        if p_res and p_res.text and p_res.text.strip():
                            p_res.model_id = p_res.model_id or best_mid
                            p_res.provider = p_res.provider or probe_prov_name
                            clean_p, gist_p = extract_gist(p_res.text)
                            p_res.text = clean_p
                            if gist_p:
                                p_res.gist = gist_p
                            self._handle_attempt_outcome(
                                role=role,
                                model_id=best_mid,
                                provider_name=probe_prov_name,
                                cb=probe_cb,
                                lease=probe_lease,
                                elapsed=p_elapsed,
                                est_input_tokens=raw_est_input,
                                complexity_val=complexity_val,
                                intent=str(intent),
                                session_id=session_id if isinstance(session_id, str) else None,
                                success=True,
                                actual_input_tokens=p_res.input_tokens,
                                actual_output_tokens=p_res.output_tokens,
                                cached_input_tokens=_nonneg_int(getattr(p_res, "cached_input_tokens", 0)),
                                cache_creation_tokens=_nonneg_int(getattr(p_res, "cache_creation_tokens", 0)),
                                reasoning_tokens=_nonneg_int(getattr(p_res, "reasoning_tokens", 0)),
                                request_id=session_req_id,
                                fallback_hop=len(chain),
                                snapshot=getattr(p_res, "rate_limit", None),
                                ttft_s=getattr(p_res, "ttft_s", None),
                            )
                            return p_res
                        raise ValueError("Empty probe response")
                    except Exception as p_exc:
                        p_elapsed = max(0.0, time.monotonic() - p_start)
                        _, p_err = self._handle_attempt_outcome(
                            role=role,
                            model_id=best_mid,
                            provider_name=probe_prov_name,
                            cb=probe_cb,
                            lease=probe_lease,
                            elapsed=p_elapsed,
                            est_input_tokens=raw_est_input,
                            complexity_val=complexity_val,
                            intent=str(intent),
                            session_id=session_id if isinstance(session_id, str) else None,
                            success=False,
                            request_id=session_req_id,
                            fallback_hop=len(chain),
                            exc=p_exc,
                        )
                        errors.append(p_err)
                    finally:
                        if not probe_lease.settled:
                            self._rate_limit_tracker.abort(probe_lease)

        if budget_skipped and not errors:
            return GenerateResult(
                text="BUDGET_EXCEEDED: All cloud models blocked by budget limits. "
                     "Configure local models as fallback."
            )

        return GenerateResult(text=f"ERROR: All models failed for role '{role}'.")

    # ------------------------------------------------------------------
    # execute_stream
    # ------------------------------------------------------------------

    async def execute_stream(
        self,
        role: str,
        prompt: str,
        json_mode: bool = False,
        on_model_tried: Optional[ModelTriedCallback] = None,
        options: dict | None = None,
        chain_override: list[str] | None = None,
        routing_context=None,
        images: Any = None,
    ) -> AsyncIterator[str]:
        """Streaming variant of :meth:`execute` with fallback chain and pre-TTFT deadline.

        Iterates through the role's model chain. For each model, attempts
        to stream tokens within ``ttft_timeout_seconds`` (or
        ``saturated_ttft_timeout_seconds`` when saturated / half_open).
        If a failure or TTFT stall occurs before any tokens are yielded,
        falls back cleanly to the next model. If tokens have already been
        yielded, the error is raised (no partial-then-retry).
        """
        opts = options or {}
        norm_images = normalize_images(images if images is not None else opts.get("images"))

        # Intent-aware schema enforcement (TG6) + Vision schemas
        intent = opts.get("intent", "chat")
        actionable = intent in ("edit_code", "generate_code")
        custom_or_preset = resolve_vision_schema(opts.get("response_schema"), intent=str(intent))
        if actionable:
            json_mode = True
            file_constraints = opts.get("file_constraints")
            response_schema = compile_modifications_schema(file_constraints)
        elif custom_or_preset is not None:
            json_mode = True
            response_schema = custom_or_preset
        else:
            response_schema = None

        # Task 3.1: Support monologue/speculative modes in streaming
        execution_mode = opts.get("_execution_policy", {}).get("mode", "standard")
        permissions = opts.get("permissions")

        if execution_mode == "monologue":
            # Stream monologue events (Task 3.2)
            import queue
            q = queue.Queue()

            def _callback(event: str):
                q.put(event)

            async def _run():
                try:
                    await self.execute_monologue(
                        task=prompt,
                        permissions=permissions,
                        event_callback=_callback,
                        images=norm_images or None,
                        response_schema=response_schema,
                    )
                except Exception as exc:
                    logger.warning("Streaming monologue execution failed: %s", exc, exc_info=True)
                    q.put(f"[MONOLOGUE ERROR] {exc}")
                finally:
                    q.put(None)  # Sentinel

            threading.Thread(target=lambda: asyncio.run(_run()), daemon=True).start()

            while True:
                try:
                    event = await asyncio.to_thread(q.get, timeout=300)
                    if event is None:
                        break
                    yield event + "\n"
                except queue.Empty:
                    break
            return

        if execution_mode == "speculative":
            spec_res = await self.execute_speculative(
                task=prompt,
                images=norm_images or None,
                response_schema=response_schema,
            )
            if spec_res and getattr(spec_res, "text", None):
                yield spec_res.text
            return

        chain = chain_override if chain_override is not None else self._config.get_role_chain(role)
        if not chain:
            yield f"ERROR: No models defined for role '{role}' in YAML."
            return

        chain = self.consult_routing_advisors(role, chain, intent=intent)
        if norm_images:
            chain = self._filter_vision_chain(chain)
        bypass_anonymization = opts.get("bypass_anonymization", False)
        effective_categories = self.get_effective_categories(prompt) if not bypass_anonymization else []
        if not effective_categories and opts.get("data_categories"):
            effective_categories = list(opts.get("data_categories"))
        if norm_images and not bypass_anonymization and "IMAGERY" not in effective_categories:
            effective_categories.append("IMAGERY")

        prompt, rc = self._augment_prompt(prompt, role)
        if routing_context is None:
            routing_context = rc
        elif hasattr(routing_context, "retrieval_used"):
            routing_context.retrieval_used = routing_context.retrieval_used or rc.retrieval_used
            if rc.sources:
                routing_context.sources.extend(rc.sources)
            routing_context.author_id = routing_context.author_id or rc.author_id
            routing_context.project_id = routing_context.project_id or rc.project_id

        sovereignty_verdict_open = True
        if not bypass_anonymization and self._sovereignty_gate is not None:
            sovereignty_result = self._sovereignty_gate.evaluate(prompt, effective_categories)
            sys_cfg = self._config.config.get("system", {})
            if (
                norm_images
                and not opts.get("_skip_vision_preflight")
                and sys_cfg.get("vision_sovereignty_preflight", False)
            ):
                sovereignty_result = self._run_vision_sovereignty_preflight(
                    norm_images,
                    sovereignty_result,
                    sys_cfg,
                    session_id=(
                        opts.get("session_id")
                        if isinstance(opts.get("session_id"), str)
                        else getattr(routing_context, "session_id", None)
                    ),
                )
            sovereignty_verdict_open = "OPEN" in str(getattr(sovereignty_result, "verdict", "OPEN")).upper()
            try:
                chain = self._sovereignty_gate.enforce(chain, self._config, sovereignty_result)
            except Exception as ex:
                yield f"ERROR: Sovereignty gate filtered all models. {ex}"
                return
            if not chain:
                yield (
                    "ERROR: Sovereignty gate filtered all models. "
                    "No models available for sensitive content."
                )
                return

        session_id = opts.get("session_id", getattr(routing_context, "session_id", None))
        stream_req_id = str(opts.get("request_id") or uuid.uuid4().hex[:16])
        budget_cfg = self._get_budget_cfg()
        stream_sys_prefix = str(opts.get("system_prefix", "") or "")
        raw_focus = opts.get("focus_symbols")
        stream_focus = (
            {str(s) for s in raw_focus if s}
            if isinstance(raw_focus, (list, tuple, set, frozenset))
            else None
        )
        if opts.get("cacheable_prefix_ratio") is not None:
            stream_cache_ratio = min(1.0, _finite_nonneg_float(opts.get("cacheable_prefix_ratio"), default=0.0))
        elif stream_sys_prefix:
            stream_cache_ratio = min(
                1.0,
                max(0.0, float(len(stream_sys_prefix)) / max(1.0, float(len(prompt)))),
            )
        else:
            stream_cache_ratio = 0.0

        raw_cplx = opts.get("complexity_score", getattr(routing_context, "complexity_score", 5))
        complexity_val = int(raw_cplx) if isinstance(raw_cplx, (int, float)) else 5
        stream_img_toks = sum(img.estimate_tokens() for img in norm_images)
        est_input = max(1, len(prompt) // 4) + stream_img_toks
        est_output = int(opts.get("max_tokens", 0))
        lease_stream_out = est_output if est_output > 0 else 512
        stream_req_caps = set(opts.get("required_capabilities", ()))
        if norm_images or intent in ("VISION_OCR", "VISION_EXTRACTION"):
            stream_req_caps.add("vision")

        eval_ctx = CandidateEvalContext(
            role=role,
            intent=str(intent),
            complexity_score=complexity_val,
            estimated_input_tokens=est_input,
            estimated_output_tokens=est_output,
            cacheable_prefix_ratio=stream_cache_ratio,
            required_capabilities=frozenset(stream_req_caps),
            effective_data_categories=frozenset(effective_categories),
            sovereignty_verdict_open=sovereignty_verdict_open,
            session_id=session_id if isinstance(session_id, str) else None,
            last_model_id=opts.get("last_model_id"),
            last_routed_at=opts.get("last_routed_at"),
            bypass_sovereignty=bool(bypass_anonymization),
            failover_projection_enabled=False,
            deterministic=bool(opts.get("deterministic", False)),
            deterministic_seed=opts.get("deterministic_seed"),
            max_vram_gb=float(opts["max_vram_gb"]) if opts.get("max_vram_gb") is not None else None,
            quant=str(opts.get("quant", "q4_k_m")),
        )
        chain, _ = self._apply_routing_stack(chain, eval_ctx)
        stream_cfg = self._get_stream_cfg()
        _stream_retry_start = time.monotonic()
        _stream_models_tried = 0
        _stream_circuit_skips: list[str] = []
        _stream_any_attempted = False

        for cand_idx, model_id in enumerate(chain):
            model_cfg = self._config.get_model_config(model_id)
            if not model_cfg or not isinstance(model_cfg, dict):
                continue

            if self._retry_budget_seconds > 0 and _stream_models_tried > 0:
                if max(0.0, time.monotonic() - _stream_retry_start) >= self._retry_budget_seconds:
                    break
            _stream_models_tried += 1

            provider_name = model_cfg.get("provider", "")
            hosting_tier = model_cfg.get("hosting_tier")
            cand_is_cloud = is_cloud_tier(
                hosting_tier,
                provider_name,
                endpoint=model_cfg.get("endpoint") or model_cfg.get("mcp_endpoint"),
            )

            cb = self._circuit_breakers.get_or_create(model_id)
            cb_prev_state, _ = cb.peek_state()
            if not cb.is_available():
                logger.warning("[%s] Skipping %s in stream — circuit breaker open", role.upper(), model_id)
                _stream_circuit_skips.append(model_id)
                self._fire_callback(on_model_tried, role, model_id, False, 0.0)
                continue

            if self._budget_manager is not None and cand_is_cloud:
                status = self._check_model_budget(provider_name, hosting_tier, model_cfg)
                if not status.allowed:
                    self._fire_callback(on_model_tried, role, model_id, False, 0.0)
                    continue

            model_categories = self._get_allowed_data_cats(model_id)
            if effective_categories and "*" not in model_categories and not all(cat in model_categories for cat in effective_categories):
                self._fire_callback(on_model_tried, role, model_id, False, 0.0)
                continue

            logger.info(f"[{role.upper()}] Streaming from: {model_id} ({provider_name})")

            provider = self._get_provider(model_id)
            if provider is None:
                continue

            _stream_any_attempted = True
            stream_budgeted = self._budgeter.enforce_prompt_budget(
                prompt,
                system_prefix=stream_sys_prefix,
                model_cfg=model_cfg,
                budget_cfg=budget_cfg,
                is_cloud=cand_is_cloud,
                focus_symbols=stream_focus,
                model_id=model_id,
            )
            cand_stream_prompt = stream_budgeted.prompt
            cand_stream_est_in = max(1, stream_budgeted.final_tokens) + stream_img_toks
            cand_stream_saved = _nonneg_int(
                stream_budgeted.tokens_saved_compression
            ) + _nonneg_int(stream_budgeted.tokens_saved_elision)

            prov_key = self._resolve_vendor(model_id, model_cfg)
            lease = self._rate_limit_tracker.reserve(
                model_id,
                prov_key,
                est_input_tokens=cand_stream_est_in,
                est_output_tokens=lease_stream_out,
            )
            util = self._rate_limit_tracker.peek_utilization(
                model_id, prov_key, fallback_provider=provider_name
            )
            _emit_otel_routing_attributes(
                model_id=model_id,
                provider=prov_key,
                routing_mode=self._routing_stack.mode,
                headroom_score=util.headroom_score,
                projection_applied=bool(stream_budgeted.was_compressed or stream_budgeted.was_elided),
            )

            if util.state == RateState.NEARING_SATURATION or cb_prev_state == "half_open":
                ttft_deadline = float(stream_cfg.get("saturated_ttft_timeout_seconds", 5.0))
            else:
                ttft_deadline = float(stream_cfg.get("ttft_timeout_seconds", 15.0))

            tokens_yielded = False
            start_stream = time.monotonic()
            out_chars = 0
            agen = None
            try:
                stream_kwargs: dict = {"json_mode": json_mode}
                if response_schema is not None:
                    stream_kwargs["response_schema"] = response_schema
                prep_stream_imgs = self._prepare_images_for_model(norm_images, model_cfg, bool(bypass_anonymization))
                if prep_stream_imgs:
                    stream_kwargs["images"] = prep_stream_imgs

                agen = provider.generate_stream(cand_stream_prompt, **stream_kwargs).__aiter__()
                try:
                    if ttft_deadline > 0:
                        first_token = await asyncio.wait_for(agen.__anext__(), timeout=ttft_deadline)
                    else:
                        first_token = await agen.__anext__()
                except StopAsyncIteration:
                    raise ValueError("Empty stream response")

                ttft_s = max(0.0, time.monotonic() - start_stream)
                tokens_yielded = True
                out_chars += len(first_token)
                yield first_token

                async for token in agen:
                    out_chars += len(token)
                    yield token

                elapsed_stream = max(0.0, time.monotonic() - start_stream)
                stream_meta, simulated = _consume_provider_stream_meta(provider)
                actual_in = (
                    stream_meta.input_tokens
                    if stream_meta is not None and stream_meta.input_tokens > 0
                    else cand_stream_est_in
                )
                actual_out = (
                    stream_meta.output_tokens
                    if stream_meta is not None and stream_meta.output_tokens > 0
                    else max(1, out_chars // 4)
                )
                eff_ttft = (stream_meta.ttft_s if stream_meta is not None else None) if simulated else ttft_s
                self._handle_attempt_outcome(
                    role=role,
                    model_id=model_id,
                    provider_name=provider_name,
                    cb=cb,
                    lease=lease,
                    elapsed=elapsed_stream,
                    est_input_tokens=cand_stream_est_in,
                    complexity_val=complexity_val,
                    intent=str(intent),
                    session_id=session_id if isinstance(session_id, str) else None,
                    routing_context=routing_context,
                    on_model_tried=on_model_tried,
                    success=True,
                    actual_input_tokens=actual_in,
                    actual_output_tokens=actual_out,
                    cached_input_tokens=_nonneg_int(
                        getattr(stream_meta, "cached_input_tokens", 0)
                    ),
                    cache_creation_tokens=_nonneg_int(
                        getattr(stream_meta, "cache_creation_tokens", 0)
                    ),
                    reasoning_tokens=_nonneg_int(
                        getattr(stream_meta, "reasoning_tokens", 0)
                    ),
                    request_id=stream_req_id,
                    fallback_hop=cand_idx,
                    tokens_saved_compression=cand_stream_saved,
                    snapshot=stream_meta.rate_limit if stream_meta is not None else None,
                    ttft_s=eff_ttft,
                )
                return
            except Exception as e:
                elapsed_stream = max(0.0, time.monotonic() - start_stream)
                _consume_provider_stream_meta(provider)
                self._handle_attempt_outcome(
                    role=role,
                    model_id=model_id,
                    provider_name=provider_name,
                    cb=cb,
                    lease=lease,
                    elapsed=elapsed_stream,
                    est_input_tokens=cand_stream_est_in,
                    complexity_val=complexity_val,
                    intent=str(intent),
                    session_id=session_id if isinstance(session_id, str) else None,
                    routing_context=routing_context,
                    on_model_tried=on_model_tried if not tokens_yielded else None,
                    success=False,
                    request_id=stream_req_id,
                    fallback_hop=cand_idx,
                    tokens_saved_compression=cand_stream_saved,
                    exc=e,
                )
                if tokens_yielded:
                    raise
                continue
            finally:
                if not lease.settled:
                    self._rate_limit_tracker.abort(lease)
                if agen is not None and hasattr(agen, "aclose"):
                    try:
                        await agen.aclose()
                    except Exception:
                        pass

        # RT1: Last-resort probe in execute_stream when all skips were circuit-breaker-only
        if _stream_circuit_skips and not _stream_any_attempted:
            best_mid = max(
                _stream_circuit_skips,
                key=lambda mid: self._circuit_breakers.get_or_create(mid).seconds_since_last_failure() or 0.0,
            )
            probe_cb = self._circuit_breakers.get_or_create(best_mid)
            if probe_cb.is_available():
                p_cfg = self._config.get_model_config(best_mid)
                p_prov = self._get_provider(best_mid) if p_cfg else None
                if p_cfg and p_prov is not None:
                    p_prov_name = p_cfg.get("provider", "")
                    p_vendor = self._resolve_vendor(best_mid, p_cfg)
                    p_lease = self._rate_limit_tracker.reserve(
                        best_mid,
                        p_vendor,
                        est_input_tokens=est_input,
                        est_output_tokens=lease_stream_out,
                    )
                    p_tokens_yielded = False
                    p_start = time.monotonic()
                    p_chars = 0
                    p_agen = None
                    try:
                        p_kwargs: dict = {"json_mode": json_mode}
                        if response_schema is not None:
                            p_kwargs["response_schema"] = response_schema
                        p_imgs = self._prepare_images_for_model(norm_images, p_cfg, bool(bypass_anonymization))
                        if p_imgs:
                            p_kwargs["images"] = p_imgs
                        p_deadline = float(stream_cfg.get("saturated_ttft_timeout_seconds", 5.0))
                        p_agen = p_prov.generate_stream(prompt, **p_kwargs).__aiter__()
                        try:
                            first_tok = (
                                await asyncio.wait_for(p_agen.__anext__(), timeout=p_deadline)
                                if p_deadline > 0
                                else await p_agen.__anext__()
                            )
                        except StopAsyncIteration:
                            raise ValueError("Empty probe stream response")
                        p_ttft = max(0.0, time.monotonic() - p_start)
                        p_tokens_yielded = True
                        p_chars += len(first_tok)
                        yield first_tok
                        async for tok in p_agen:
                            p_chars += len(tok)
                            yield tok
                        p_elapsed = max(0.0, time.monotonic() - p_start)
                        p_meta, p_sim = _consume_provider_stream_meta(p_prov)
                        self._handle_attempt_outcome(
                            role=role,
                            model_id=best_mid,
                            provider_name=p_prov_name,
                            cb=probe_cb,
                            lease=p_lease,
                            elapsed=p_elapsed,
                            est_input_tokens=est_input,
                            complexity_val=complexity_val,
                            intent=str(intent),
                            session_id=session_id if isinstance(session_id, str) else None,
                            routing_context=routing_context,
                            on_model_tried=on_model_tried,
                            success=True,
                            actual_input_tokens=(
                                p_meta.input_tokens
                                if p_meta is not None and p_meta.input_tokens > 0
                                else est_input
                            ),
                            actual_output_tokens=(
                                p_meta.output_tokens
                                if p_meta is not None and p_meta.output_tokens > 0
                                else max(1, p_chars // 4)
                            ),
                            request_id=stream_req_id,
                            fallback_hop=len(chain),
                            snapshot=p_meta.rate_limit if p_meta is not None else None,
                            ttft_s=(p_meta.ttft_s if p_meta is not None else None) if p_sim else p_ttft,
                        )
                        return
                    except Exception as p_exc:
                        p_elapsed = max(0.0, time.monotonic() - p_start)
                        _consume_provider_stream_meta(p_prov)
                        self._handle_attempt_outcome(
                            role=role,
                            model_id=best_mid,
                            provider_name=p_prov_name,
                            cb=probe_cb,
                            lease=p_lease,
                            elapsed=p_elapsed,
                            est_input_tokens=est_input,
                            complexity_val=complexity_val,
                            intent=str(intent),
                            session_id=session_id if isinstance(session_id, str) else None,
                            routing_context=routing_context,
                            on_model_tried=on_model_tried if not p_tokens_yielded else None,
                            success=False,
                            request_id=stream_req_id,
                            fallback_hop=len(chain),
                            exc=p_exc,
                        )
                        if p_tokens_yielded:
                            raise
                    finally:
                        if not p_lease.settled:
                            self._rate_limit_tracker.abort(p_lease)
                        if p_agen is not None and hasattr(p_agen, "aclose"):
                            try:
                                await p_agen.aclose()
                            except Exception:
                                pass

        yield ""

    # -------------------------------------------------------------------
    # TG7: Speculative decoding execution
    # -------------------------------------------------------------------

    def _run_vision_sovereignty_preflight(
        self,
        norm_images: list[ImageInput],
        current_result: Any,
        sys_cfg: dict,
        *,
        session_id: str | None = None,
    ) -> Any:
        """Inspect untagged images locally before cloud dispatch when opted in."""
        from aurarouter.media import model_supports_modality
        from aurarouter.savings.pricing import is_cloud_tier
        from aurarouter.sovereignty.gate import SovereigntyResult, SovereigntyVerdict

        local_vision_models: list[str] = []
        for candidate_role in ("vision", "vision_classifier", "reasoning"):
            for mid in self._config.get_role_chain(candidate_role):
                if mid in local_vision_models:
                    continue
                mcfg = self._config.get_model_config(mid) or {}
                if not model_supports_modality(mcfg, "vision"):
                    continue
                if not is_cloud_tier(
                    mcfg.get("hosting_tier"),
                    mcfg.get("provider", ""),
                    endpoint=mcfg.get("endpoint") or mcfg.get("mcp_endpoint"),
                ):
                    local_vision_models.append(mid)

        fail_closed = bool(sys_cfg.get("vision_sovereignty_preflight_fail_closed", True))
        if not local_vision_models:
            if fail_closed:
                return SovereigntyResult(
                    verdict=SovereigntyVerdict.SOVEREIGN,
                    reason="Vision sovereignty preflight enabled but no local vision model is available (fail-closed).",
                    matched_patterns=["vision_preflight_no_local_model"],
                )
            logger.warning("vision_sovereignty_preflight enabled but no local vision model found; continuing.")
            return current_result

        preflight_prompt = (
            "Inspect the attached image(s) for sovereignty triage. "
            "Extract any visible text, classification banners, badges, or sensitive identifiers (PII/PHI/secrets)."
        )
        try:
            preflight_res = self.execute(
                "vision",
                preflight_prompt,
                chain_override=[local_vision_models[0]],
                options={"images": norm_images, "_skip_vision_preflight": True},
            )
            extracted = preflight_res.text if preflight_res and preflight_res.text else ""
        except Exception as exc:
            logger.warning("Vision sovereignty preflight failed: %s", exc)
            extracted = ""
            if fail_closed:
                return SovereigntyResult(
                    verdict=SovereigntyVerdict.SOVEREIGN,
                    reason=f"Vision sovereignty preflight failed ({exc}); enforcing local-only (fail-closed).",
                    matched_patterns=["vision_preflight_error"],
                )

        if extracted and self._sovereignty_gate is not None:
            sov = self._sovereignty_gate.evaluate(extracted)
            if session_id:
                self._trace_logger.log_stage(session_id, "vision_sovereignty_preflight", {
                    "model_id": local_vision_models[0],
                    "verdict": str(sov.verdict),
                    "matched_patterns": list(sov.matched_patterns),
                })
            if sov.verdict != SovereigntyVerdict.OPEN:
                return sov
        return current_result

    async def execute_speculative(
        self,
        task: str,
        context: str | None = None,
        notional_callback=None,
        correction_callback=None,
        permissions: dict | None = None,
        images: Any = None,
        response_schema: dict | str | None = None,
    ):
        """Execute a task using speculative decoding via the SpeculativeOrchestrator.

        Delegates to the orchestrator for drafter→verifier coordination.
        Returns a dict with result, or None on failure.
        """
        task, _ = self._augment_prompt(task, "speculative")

        from aurarouter.speculative import SpeculativeOrchestrator

        orchestrator = SpeculativeOrchestrator(
            fabric=self,
            mcp_registry=getattr(self, '_mcp_registry', None),
            sovereignty_gate=self._sovereignty_gate,
            triage_router=getattr(self, '_triage_router', None),
        )
        return await orchestrator.execute_speculative(
            task=task,
            context=context,
            notional_callback=notional_callback,
            correction_callback=correction_callback,
            permissions=permissions,
            images=images,
            response_schema=response_schema,
        )

    # -------------------------------------------------------------------
    # TG7: Monologue reasoning execution
    # -------------------------------------------------------------------

    def close(self) -> None:
        """Flush telemetry/usage stores, persist cooldowns, close cached providers, and shut down background pools."""
        if self._cooldown_store is not None:
            try:
                if hasattr(self._rate_limit_tracker, "save_cooldowns"):
                    self._rate_limit_tracker.save_cooldowns()
            except Exception:
                logger.debug("Failed saving rate-limit cooldowns on close()", exc_info=True)
            try:
                self._cooldown_store.persist_circuit_breakers(self._circuit_breakers)
            except Exception:
                logger.debug("Failed persisting circuit breakers on close()", exc_info=True)

        if self._usage_store is not None and callable(getattr(self._usage_store, "flush", None)):
            try:
                self._usage_store.flush()
            except Exception:
                logger.debug("Failed flushing UsageStore on close()", exc_info=True)

        if callable(getattr(self._trace_logger, "flush", None)):
            try:
                self._trace_logger.flush()
            except Exception:
                logger.debug("Failed flushing TraceLogger on close()", exc_info=True)

        with self._provider_cache_lock:
            cached_providers = list(self._provider_cache.values())
        for prov in cached_providers:
            close_fn = getattr(prov, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    logger.debug("Failed closing cached provider on close()", exc_info=True)

        self._event_reporter.shutdown(wait=False)

    async def execute_monologue(
        self,
        task: str,
        context: str | None = None,
        max_iterations: int = 5,
        convergence_threshold: float = 0.85,
        mas_relevancy_threshold: float = 0.4,
        permissions: dict | None = None,
        event_callback=None,
        images: Any = None,
        response_schema: dict | str | None = None,
    ):
        """Execute a task using recursive multi-expert reasoning (AuraMonologue)."""
        task, _ = self._augment_prompt(task, "monologue")

        from aurarouter.monologue import MonologueOrchestrator

        orchestrator = MonologueOrchestrator(
            fabric=self,
            mcp_registry=getattr(self, '_mcp_registry', None),
            sovereignty_gate=self._sovereignty_gate,
            rag_pipeline=getattr(self, '_rag_pipeline', None),
        )
        return await orchestrator.reason(
            task=task,
            context=context,
            max_iterations=max_iterations,
            convergence_threshold=convergence_threshold,
            mas_relevancy_threshold=mas_relevancy_threshold,
            permissions=permissions,
            event_callback=event_callback,
            images=images,
            response_schema=response_schema,
        )

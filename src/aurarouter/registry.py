"""Runtime model registry — unified view of model availability across all providers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import threading
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from aurarouter.providers.base import BaseProvider
    from aurarouter.ratelimit.tracker import RateLimitTracker

logger = logging.getLogger(__name__)


class LocalModelState(str, Enum):
    """Standalone fallback for ModelState when auragrid contracts are not installed."""

    WARM = "warm"
    COLD = "cold"
    LOADING = "loading"
    UNKNOWN = "unknown"


@dataclass
class LocalModelTelemetry:
    """Standalone fallback telemetry record when auragrid contracts are not installed."""

    model_id: str
    provider_name: str
    state: LocalModelState


def _get_model_state_enum():
    try:
        from aurarouter.auragrid.contracts import ModelState

        return ModelState
    except ImportError:
        return LocalModelState


class RuntimeModelRegistry:
    """Unified view of model availability across all providers.

    Thread-safe. Aggregates telemetry from all configured providers
    via background polling on a daemon thread.

    Follows the IPC server daemon-thread pattern (see ``ipc.py``).
    """

    def __init__(
        self,
        providers: dict[str, BaseProvider] | Callable[[], dict[str, BaseProvider]],
        poll_interval: float = 15.0,
        rate_tracker: RateLimitTracker | None = None,
    ):
        self._providers = providers
        self._poll_interval = poll_interval
        self._rate_tracker = rate_tracker
        self._telemetry: dict[str, object] = {}  # model_id -> ModelTelemetry
        self._lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _resolve_providers(self) -> dict[str, BaseProvider]:
        if callable(self._providers):
            resolved = self._providers()
            return resolved if isinstance(resolved, dict) else {}
        return self._providers

    # ------------------------------------------------------------------
    # Public query API
    # ------------------------------------------------------------------

    def get_all_telemetry(self) -> dict:
        """Return current telemetry snapshot for all models. Key = model_id."""
        with self._lock:
            return dict(self._telemetry)

    def get_online_models(self) -> list[str]:
        """Return model_ids with state WARM or LOADING."""
        state_enum = _get_model_state_enum()
        online_values = {state_enum.WARM.value, state_enum.LOADING.value}
        with self._lock:
            return [
                mid
                for mid, t in self._telemetry.items()
                if hasattr(t, "state")
                and getattr(t.state, "value", t.state) in online_values
            ]

    def get_model_state(self, model_id: str):
        """Return current ModelState for a specific model, or UNKNOWN if not tracked."""
        state_enum = _get_model_state_enum()
        with self._lock:
            t = self._telemetry.get(model_id)
            if t is None or not hasattr(t, "state"):
                return state_enum.UNKNOWN
            return t.state

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start_polling(self) -> None:
        """Start the background telemetry polling loop."""
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="model-registry-poll"
        )
        self._thread.start()
        logger.info("Model registry polling started (interval=%.1fs)", self._poll_interval)

    def stop_polling(self) -> None:
        """Stop background polling and wait for the thread to exit."""
        if not self._running:
            return
        self._running = False
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self._poll_interval + 2)
            self._thread = None
        logger.info("Model registry polling stopped")

    # ------------------------------------------------------------------
    # Internal polling
    # ------------------------------------------------------------------

    def _poll_loop(self) -> None:
        """Background loop — polls providers then sleeps until stop or timeout."""
        while self._running:
            self._poll_once()
            self._stop_event.wait(timeout=self._poll_interval)

    def _poll_once(self) -> None:
        """Single poll cycle — query every provider for telemetry and slot utilization."""
        try:
            providers_map = self._resolve_providers()
            provider_items = list(providers_map.items())
        except (AttributeError, TypeError):
            return
        for name, provider in provider_items:
            telemetry = None
            try:
                if hasattr(provider, "get_telemetry"):
                    telemetry = provider.get_telemetry()
                    if telemetry is not None:
                        model_id = getattr(telemetry, "model_id", name)
                        with self._lock:
                            self._telemetry[model_id] = telemetry
                        logger.debug(
                            "Telemetry updated: %s -> %s",
                            model_id,
                            getattr(telemetry, "state", "unknown"),
                        )
            except Exception:
                logger.debug("registry._poll_once_error", exc_info=True)
                logger.debug(
                    "Telemetry poll failed for provider %s", name, exc_info=True
                )
                # Preserve last-known state if available; only set UNKNOWN for
                # providers that have never reported telemetry.
                with self._lock:
                    if name not in self._telemetry:
                        try:
                            from aurarouter.auragrid.contracts import ModelState, ModelTelemetry

                            self._telemetry[name] = ModelTelemetry(
                                model_id=name,
                                provider_name=name,
                                state=ModelState.UNKNOWN,
                            )
                        except ImportError:
                            self._telemetry[name] = LocalModelTelemetry(
                                model_id=name,
                                provider_name=name,
                                state=LocalModelState.UNKNOWN,
                            )

            if self._rate_tracker is not None and hasattr(provider, "get_slot_telemetry"):
                try:
                    slot_snap = provider.get_slot_telemetry()
                except Exception:
                    logger.debug(
                        "Slot telemetry poll failed for provider %s", name, exc_info=True
                    )
                    slot_snap = None
                if slot_snap is not None:
                    slot_model_id = (
                        getattr(telemetry, "model_id", None)
                        if telemetry is not None
                        else None
                    ) or getattr(provider, "model_name", None) or name
                    if isinstance(slot_snap, dict):
                        self._rate_tracker.record_slot_telemetry(
                            model_id=slot_model_id,
                            provider=name,
                            slot_telemetry=slot_snap,
                        )
                    else:
                        self._rate_tracker.record_slot_telemetry(
                            model_id=slot_model_id,
                            provider=name,
                            slot_utilization=getattr(slot_snap, "slot_utilization", None),
                            kv_cache_utilization=getattr(slot_snap, "kv_cache_utilization", None),
                            requests_waiting=getattr(slot_snap, "requests_waiting", None),
                        )

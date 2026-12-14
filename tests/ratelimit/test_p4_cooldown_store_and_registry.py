"""Wave 1 Verification (TG-9 / P4): Circuit recovery, CooldownStateStore & RuntimeModelRegistry."""

from __future__ import annotations

import builtins
import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from aurarouter.circuit_breaker import CircuitBreaker, CircuitBreakerRegistry
from aurarouter.ratelimit.models import RateLimitSnapshot
from aurarouter.ratelimit.state_store import (
    MAX_DAILY_COOLDOWN_S,
    MAX_TRANSIENT_COOLDOWN_S,
    CooldownStateStore,
)
from aurarouter.ratelimit.tracker import RateLimitTracker
from aurarouter.registry import LocalModelState, LocalModelTelemetry, RuntimeModelRegistry


class TestCircuitBreakerMonotonicRecovery:
    """Verify CircuitBreaker remaining_reset_seconds and cooldown hydration use monotonic time."""

    def test_remaining_reset_seconds_and_hydration(self) -> None:
        cb = CircuitBreaker("anthropic", failure_threshold=2, reset_timeout=30.0)
        assert cb.remaining_reset_seconds() == 0.0
        assert cb.cooldown_expires_monotonic() is None

        cb.record_failure()
        cb.record_failure()
        rem = cb.remaining_reset_seconds()
        assert 25.0 < rem <= 30.0
        deadline = cb.cooldown_expires_monotonic()
        assert deadline is not None
        assert deadline > time.monotonic()

        # Invalid/non-finite restore values are ignored safely
        fresh = CircuitBreaker("google", failure_threshold=3, reset_timeout=60.0)
        fresh.restore_cooldown(float("nan"))
        fresh.restore_cooldown(-10.0)
        assert fresh.is_available() is True

        # Valid restore clamps to reset_timeout and opens circuit
        fresh.restore_cooldown(120.0)
        assert fresh.is_available() is False
        assert 55.0 < fresh.remaining_reset_seconds() <= 60.0


class TestCooldownStateStoreEdgeGuards:
    """Verify dual-clock persistence, negative/future clock skew guards, and read-only FS fallback."""

    def test_persist_and_hydrate_cooldowns_and_circuits(self, tmp_path: Path) -> None:
        state_file = tmp_path / "ratelimit_state.json"
        store = CooldownStateStore(state_path=state_file)

        cb_reg = CircuitBreakerRegistry(failure_threshold=1, reset_timeout=45.0)
        cb_reg.get_or_create("openai").record_failure()

        store.save_cooldowns({"anthropic::claude-sonnet": (120.0, False), "google::gemini": (7200.0, True)})
        store.persist_circuit_breakers(cb_reg)

        cooldowns, circuits = store.load_state()
        assert "anthropic::claude-sonnet" in cooldowns
        assert 115.0 < cooldowns["anthropic::claude-sonnet"][0] <= 120.0
        assert cooldowns["anthropic::claude-sonnet"][1] is False
        assert 7190.0 < cooldowns["google::gemini"][0] <= 7200.0
        assert cooldowns["google::gemini"][1] is True
        assert "openai" in circuits
        assert 40.0 < circuits["openai"] <= 45.0

        restored_reg = CircuitBreakerRegistry(failure_threshold=3, reset_timeout=60.0)
        count = store.hydrate_circuit_breakers(restored_reg)
        assert count == 1
        assert restored_reg.get_or_create("openai").is_available() is False

    def test_negative_and_extreme_clock_skew_timestamps_guarded(self, tmp_path: Path) -> None:
        state_file = tmp_path / "skewed_state.json"
        now_wall = time.time()
        raw_payload = {
            "version": 1,
            "cooldowns": {
                "expired_neg_skew": {"expires_wall_ts": now_wall - 500.0, "is_daily": False},
                "huge_transient_skew": {"expires_wall_ts": now_wall + 999999.0, "is_daily": False},
                "huge_daily_skew": {"expires_wall_ts": now_wall + 999999.0, "is_daily": True},
                "bool_corrupt": {"expires_wall_ts": True, "is_daily": False},
            },
            "circuit_breakers": {
                "past_cb": {"expires_wall_ts": now_wall - 10.0},
                "future_cb": {"expires_wall_ts": now_wall + 500000.0},
            },
        }
        state_file.write_text(json.dumps(raw_payload), encoding="utf-8")

        store = CooldownStateStore(state_path=state_file)
        cooldowns, circuits = store.load_state()

        assert "expired_neg_skew" not in cooldowns
        assert "bool_corrupt" not in cooldowns
        assert cooldowns["huge_transient_skew"][0] <= MAX_TRANSIENT_COOLDOWN_S
        assert cooldowns["huge_daily_skew"][0] <= MAX_DAILY_COOLDOWN_S
        assert "past_cb" not in circuits
        assert circuits["future_cb"] <= MAX_TRANSIENT_COOLDOWN_S

    def test_readonly_filesystem_degrades_to_temp_or_noop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = CooldownStateStore(state_path=tmp_path / "primary" / "state.json")
        fallback_file = tmp_path / "fallback" / "state.json"
        store._fallback_path = fallback_file

        real_atomic = store._atomic_write_json

        # Case 1: Primary fails (read-only), fallback succeeds
        def _primary_fails(path: Path, payload: dict) -> bool:
            if path == store.state_path:
                return False
            return real_atomic(path, payload)

        monkeypatch.setattr(store, "_atomic_write_json", _primary_fails)
        store.save_cooldowns({"openai::gpt-4o": (30.0, False)})
        assert fallback_file.exists()

        # Case 2: Both primary and fallback fail -> silent no-op without raising
        monkeypatch.setattr(store, "_atomic_write_json", lambda _p, _d: False)
        store.save_cooldowns({"openai::gpt-4o": (30.0, False)})


class TestSlotTelemetryAndStandaloneRegistry:
    """Verify RateLimitTracker slot zero-div guard and RuntimeModelRegistry standalone operation."""

    def test_slot_telemetry_zero_total_slots_and_nan_guards(self, tmp_path: Path) -> None:
        store = CooldownStateStore(state_path=tmp_path / "tracker_state.json")
        tracker = RateLimitTracker(state_store=store)

        # total_slots=0 must not divide by zero; result clamps to [0.0, 1.0]
        tracker.record_slot_telemetry("local_qwen", "llamacpp-server", busy_slots=3, total_slots=0)
        assert tracker.get_slot_utilization("local_qwen", "llamacpp-server") == 1.0

        tracker.record_slot_telemetry(
            "local_qwen",
            "llamacpp-server",
            slot_telemetry={"busy_slots": 2, "total_slots": 4},
        )
        assert tracker.get_slot_utilization("local_qwen", "llamacpp-server") == 0.5

        # NaN slot_utilization is ignored rather than poisoning composite utilization
        tracker.record_slot_telemetry(
            "local_qwen", "llamacpp-server", slot_utilization=float("nan")
        )
        assert tracker.get_slot_utilization("local_qwen", "llamacpp-server") == 0.5

        # 429 cooldown persists through CooldownStateStore and reloads on new tracker
        lease = tracker.reserve("gpt-4o", "openai", est_input_tokens=100, est_output_tokens=50)
        tracker.settle_rate_limited(
            lease, snapshot=RateLimitSnapshot(retry_after_s=45.0, is_daily_quota=False)
        )

        reloaded_tracker = RateLimitTracker(state_store=store)
        util = reloaded_tracker.get_utilization("gpt-4o", "openai")
        assert util.seconds_until_reset > 35.0

    def test_runtime_model_registry_callable_providers_and_missing_auragrid_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_import = builtins.__import__

        def _block_auragrid(name: str, *args: object, **kwargs: object) -> object:
            if name.startswith("aurarouter.auragrid"):
                raise ImportError("auragrid contracts intentionally absent")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _block_auragrid)

        tracker = RateLimitTracker()
        mock_provider = MagicMock()
        mock_provider.get_telemetry.return_value = LocalModelTelemetry(
            model_id="local_llama",
            provider_name="llamacpp-server",
            state=LocalModelState.WARM,
        )
        mock_provider.get_slot_telemetry.return_value = {"busy": 1, "total": 4}

        reg = RuntimeModelRegistry(
            providers=lambda: {"llamacpp-server": mock_provider},
            rate_tracker=tracker,
        )
        reg._poll_once()

        assert reg.get_online_models() == ["local_llama"]
        assert reg.get_model_state("local_llama") == LocalModelState.WARM
        assert reg.get_model_state("nonexistent") == LocalModelState.UNKNOWN
        assert tracker.get_slot_utilization("local_llama", "llamacpp-server") == 0.25

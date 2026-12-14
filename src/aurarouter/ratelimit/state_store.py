"""Serverless atomic persistence for rate-limit cooldowns and circuit-breaker deadlines."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aurarouter._logging import get_logger

if TYPE_CHECKING:
    from aurarouter.circuit_breaker import CircuitBreakerRegistry

logger = get_logger("AuraRouter.RateLimit.StateStore")

MAX_DAILY_COOLDOWN_S = 86400.0
MAX_TRANSIENT_COOLDOWN_S = 3600.0


def _default_state_path() -> Path:
    return Path.home() / ".auracore" / "aurarouter" / "ratelimit_state.json"


def _fallback_state_path() -> Path:
    return Path(tempfile.gettempdir()) / "auracore" / "aurarouter" / "ratelimit_state.json"


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class CooldownStateStore:
    """Persists rate-limit cooldowns and circuit-breaker open deadlines atomically.

    Converts monotonic remaining durations to wall-clock expiration timestamps
    on save, and hydrates them back into bounded remaining monotonic durations
    on load. Degrades silently to ``tempfile.gettempdir()`` or no-op on
    read-only or restricted filesystems.
    """

    def __init__(self, state_path: str | Path | None = None) -> None:
        self._explicit_path = state_path is not None
        self._state_path = (
            Path(state_path).expanduser() if state_path is not None else _default_state_path()
        )
        self._fallback_path = _fallback_state_path()
        self._lock = threading.Lock()

    @property
    def state_path(self) -> Path:
        return self._state_path

    def _read_raw_unlocked(self) -> dict[str, Any]:
        candidates = [self._state_path]
        if not self._explicit_path or not self._state_path.exists():
            if not self._explicit_path:
                candidates.append(self._fallback_path)

        for path in candidates:
            try:
                if not path.exists():
                    continue
                raw = path.read_text(encoding="utf-8")
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError, TypeError):
                logger.debug("Failed reading cooldown state from %s", path, exc_info=True)
        return {}

    def _atomic_write_json(self, path: Path, payload: dict[str, Any]) -> bool:
        tmp_path: str | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                prefix=".ratelimit_",
                suffix=".tmp",
                dir=str(path.parent),
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
            return True
        except OSError:
            logger.debug("Atomic write failed for %s", path, exc_info=True)
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    logger.debug("Failed to remove temp file %s", tmp_path, exc_info=True)
            return False

    def _write_raw_unlocked(self, payload: dict[str, Any]) -> None:
        if self._atomic_write_json(self._state_path, payload):
            return
        if self._atomic_write_json(self._fallback_path, payload):
            return
        logger.debug("CooldownStateStore degraded to no-op (read-only filesystem)")

    @staticmethod
    def _serialize_cooldowns(
        cooldowns: dict[str, tuple[float, bool]],
        now_wall: float,
    ) -> dict[str, dict[str, Any]]:
        serialized: dict[str, dict[str, Any]] = {}
        for key, (remaining_s, is_daily) in cooldowns.items():
            if not _is_finite_number(remaining_s) or remaining_s <= 0.0:
                continue
            max_cap_s = MAX_DAILY_COOLDOWN_S if is_daily else MAX_TRANSIENT_COOLDOWN_S
            bounded_s = min(max_cap_s, float(remaining_s))
            expires_wall_ts = now_wall + bounded_s
            if not math.isfinite(expires_wall_ts):
                continue
            serialized[str(key)] = {
                "expires_wall_ts": expires_wall_ts,
                "is_daily": bool(is_daily),
            }
        return serialized

    @staticmethod
    def _serialize_circuits(
        circuit_breakers: dict[str, float],
        now_wall: float,
    ) -> dict[str, dict[str, Any]]:
        serialized: dict[str, dict[str, Any]] = {}
        for provider_name, remaining_s in circuit_breakers.items():
            if not _is_finite_number(remaining_s) or remaining_s <= 0.0:
                continue
            bounded_s = min(MAX_TRANSIENT_COOLDOWN_S, float(remaining_s))
            expires_wall_ts = now_wall + bounded_s
            if not math.isfinite(expires_wall_ts):
                continue
            serialized[str(provider_name)] = {
                "expires_wall_ts": expires_wall_ts,
            }
        return serialized

    @staticmethod
    def _hydrate_cooldowns(
        raw_cooldowns: Any,
        now_wall: float,
    ) -> dict[str, tuple[float, bool]]:
        if not isinstance(raw_cooldowns, dict):
            return {}
        hydrated: dict[str, tuple[float, bool]] = {}
        for key, entry in raw_cooldowns.items():
            if not isinstance(entry, dict):
                continue
            expires_wall_ts = entry.get("expires_wall_ts")
            if not _is_finite_number(expires_wall_ts):
                continue
            is_daily = bool(entry.get("is_daily", False))
            max_cap_s = MAX_DAILY_COOLDOWN_S if is_daily else MAX_TRANSIENT_COOLDOWN_S
            remaining_s = min(max_cap_s, max(0.0, float(expires_wall_ts) - now_wall))
            if not math.isfinite(remaining_s) or remaining_s <= 0.0:
                continue
            hydrated[str(key)] = (remaining_s, is_daily)
        return hydrated

    @staticmethod
    def _hydrate_circuits(
        raw_circuits: Any,
        now_wall: float,
    ) -> dict[str, float]:
        if not isinstance(raw_circuits, dict):
            return {}
        hydrated: dict[str, float] = {}
        for provider_name, entry in raw_circuits.items():
            if not isinstance(entry, dict):
                continue
            expires_wall_ts = entry.get("expires_wall_ts")
            if not _is_finite_number(expires_wall_ts):
                continue
            remaining_s = min(
                MAX_TRANSIENT_COOLDOWN_S,
                max(0.0, float(expires_wall_ts) - now_wall),
            )
            if not math.isfinite(remaining_s) or remaining_s <= 0.0:
                continue
            hydrated[str(provider_name)] = remaining_s
        return hydrated

    def save_state(
        self,
        cooldowns: dict[str, tuple[float, bool]] | None = None,
        circuit_breakers: dict[str, float] | None = None,
    ) -> None:
        """Persist active cooldowns and/or circuit-breaker open deadlines atomically."""
        with self._lock:
            now_wall = time.time()
            existing = self._read_raw_unlocked()
            if cooldowns is not None:
                serialized_cooldowns = self._serialize_cooldowns(cooldowns, now_wall)
            else:
                existing_cooldowns = self._hydrate_cooldowns(
                    existing.get("cooldowns"), now_wall
                )
                serialized_cooldowns = self._serialize_cooldowns(existing_cooldowns, now_wall)

            if circuit_breakers is not None:
                serialized_circuits = self._serialize_circuits(circuit_breakers, now_wall)
            else:
                existing_circuits = self._hydrate_circuits(
                    existing.get("circuit_breakers"), now_wall
                )
                serialized_circuits = self._serialize_circuits(existing_circuits, now_wall)

            payload = {
                "version": 1,
                "cooldowns": serialized_cooldowns,
                "circuit_breakers": serialized_circuits,
            }
            self._write_raw_unlocked(payload)

    def save_cooldowns(self, cooldowns: dict[str, tuple[float, bool]]) -> None:
        """Persist rate-limit cooldowns while preserving valid circuit-breaker deadlines."""
        self.save_state(cooldowns=cooldowns, circuit_breakers=None)

    def save_circuit_breakers(self, circuit_breakers: dict[str, float]) -> None:
        """Persist circuit-breaker open deadlines while preserving valid cooldowns."""
        self.save_state(cooldowns=None, circuit_breakers=circuit_breakers)

    def load_state(self) -> tuple[dict[str, tuple[float, bool]], dict[str, float]]:
        """Load active ``(cooldowns, circuit_breakers)`` as remaining monotonic seconds."""
        with self._lock:
            now_wall = time.time()
            raw = self._read_raw_unlocked()
            cooldowns = self._hydrate_cooldowns(raw.get("cooldowns"), now_wall)
            circuits = self._hydrate_circuits(raw.get("circuit_breakers"), now_wall)
            return cooldowns, circuits

    def load_monotonic_deadlines(
        self,
    ) -> tuple[dict[str, tuple[float, bool]], dict[str, float]]:
        """Load active ``(cooldowns, circuit_breakers)`` projected onto ``time.monotonic()``."""
        cooldowns, circuits = self.load_state()
        now_mono = time.monotonic()
        mono_cooldowns = {
            k: (now_mono + rem_s, is_daily) for k, (rem_s, is_daily) in cooldowns.items()
        }
        mono_circuits = {k: now_mono + rem_s for k, rem_s in circuits.items()}
        return mono_cooldowns, mono_circuits

    def persist_circuit_breakers(self, registry: CircuitBreakerRegistry) -> None:
        """Snapshot all open circuit breakers in ``registry`` to disk."""
        summary = registry._breakers if hasattr(registry, "_breakers") else {}
        deadlines: dict[str, float] = {}
        for name, breaker in dict(summary).items():
            rem = breaker.remaining_reset_seconds()
            if math.isfinite(rem) and rem > 0.0:
                deadlines[name] = rem
        self.save_circuit_breakers(deadlines)

    def hydrate_circuit_breakers(self, registry: CircuitBreakerRegistry) -> int:
        """Restore persisted open-circuit deadlines into ``registry``."""
        _, circuits = self.load_state()
        restored = 0
        for provider_name, remaining_s in circuits.items():
            breaker = registry.get_or_create(provider_name)
            breaker.restore_cooldown(remaining_s)
            restored += 1
        return restored

    def clear(self) -> None:
        """Remove persisted state file if present."""
        with self._lock:
            for path in (self._state_path, self._fallback_path):
                try:
                    if path.exists():
                        path.unlink()
                except OSError:
                    logger.debug("Failed to clear cooldown state %s", path, exc_info=True)

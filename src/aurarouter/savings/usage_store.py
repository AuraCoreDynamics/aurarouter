"""SQLite-backed usage persistence for AuraRouter token tracking."""

from __future__ import annotations

import atexit
import queue
import sqlite3
import threading
import weakref
from pathlib import Path
from typing import Any, Optional

from aurarouter._logging import get_logger
from aurarouter.savings.models import UsageRecord

logger = get_logger("AuraRouter.UsageStore")

_DEFAULT_DB_PATH = Path.home() / ".auracore" / "aurarouter" / "usage.db"
_STOP_SENTINEL = object()

_CREATE_TABLE = """\
CREATE TABLE IF NOT EXISTS usage (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    model_id    TEXT    NOT NULL,
    provider    TEXT    NOT NULL,
    role        TEXT    NOT NULL,
    intent      TEXT    NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    elapsed_s   REAL    NOT NULL,
    success     INTEGER NOT NULL,
    is_cloud    INTEGER NOT NULL,
    simulated_cost_avoided REAL NOT NULL DEFAULT 0.0,
    complexity_score INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    request_id TEXT NOT NULL DEFAULT '',
    fallback_hop INTEGER NOT NULL DEFAULT 0,
    hard_routed INTEGER NOT NULL DEFAULT 0,
    tokens_saved_compression INTEGER NOT NULL DEFAULT 0,
    actual_cost_usd REAL NOT NULL DEFAULT 0.0,
    lane_id TEXT NOT NULL DEFAULT '',
    route_profile TEXT NOT NULL DEFAULT '',
    lane_budget_tokens INTEGER NOT NULL DEFAULT 0,
    lane_headroom_tokens INTEGER NOT NULL DEFAULT 0
)
"""

_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("simulated_cost_avoided", "REAL NOT NULL DEFAULT 0.0"),
    ("complexity_score", "INTEGER NOT NULL DEFAULT 0"),
    ("cached_input_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("cache_creation_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("reasoning_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("request_id", "TEXT NOT NULL DEFAULT ''"),
    ("fallback_hop", "INTEGER NOT NULL DEFAULT 0"),
    ("hard_routed", "INTEGER NOT NULL DEFAULT 0"),
    ("tokens_saved_compression", "INTEGER NOT NULL DEFAULT 0"),
    ("actual_cost_usd", "REAL NOT NULL DEFAULT 0.0"),
    ("lane_id", "TEXT NOT NULL DEFAULT ''"),
    ("route_profile", "TEXT NOT NULL DEFAULT ''"),
    ("lane_budget_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("lane_headroom_tokens", "INTEGER NOT NULL DEFAULT 0"),
)

_INSERT_SQL = (
    "INSERT INTO usage "
    "(timestamp, model_id, provider, role, intent, "
    "input_tokens, output_tokens, elapsed_s, success, is_cloud, "
    "simulated_cost_avoided, complexity_score, "
    "cached_input_tokens, cache_creation_tokens, reasoning_tokens, "
    "request_id, fallback_hop, hard_routed, tokens_saved_compression, actual_cost_usd, "
    "lane_id, route_profile, lane_budget_tokens, lane_headroom_tokens) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)

_SELECT_COLS = (
    "timestamp, model_id, provider, role, intent, "
    "input_tokens, output_tokens, elapsed_s, success, is_cloud, "
    "simulated_cost_avoided, complexity_score, "
    "cached_input_tokens, cache_creation_tokens, reasoning_tokens, "
    "request_id, fallback_hop, hard_routed, tokens_saved_compression, actual_cost_usd, "
    "lane_id, route_profile, lane_budget_tokens, lane_headroom_tokens"
)


def _atexit_close(ref: weakref.ref[UsageStore]) -> None:
    store = ref()
    if store is not None:
        store.close()


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    try:
        return max(0, int(val))
    except (TypeError, ValueError, OverflowError):
        return 0


def _apply_routing_context(usage: UsageRecord, routing_context: Optional[Any]) -> None:
    if routing_context is not None:
        usage.simulated_cost_avoided = getattr(routing_context, "simulated_cost_avoided", 0.0)
        usage.complexity_score = getattr(routing_context, "complexity_score", 0)
        meta = getattr(routing_context, "metadata", None)
        if isinstance(meta, dict):
            lane_ctx = meta.get("lane_context")
            if isinstance(lane_ctx, dict):
                if not getattr(usage, "lane_id", ""):
                    setattr(usage, "lane_id", str(lane_ctx.get("lane_id") or lane_ctx.get("lane") or ""))
                if not getattr(usage, "route_profile", "") and lane_ctx.get("route_profile"):
                    setattr(usage, "route_profile", str(lane_ctx["route_profile"]))
                if not getattr(usage, "lane_budget_tokens", 0) and "lane_budget_tokens" in lane_ctx:
                    setattr(usage, "lane_budget_tokens", _safe_nonneg_int(lane_ctx["lane_budget_tokens"]))
                if not getattr(usage, "lane_headroom_tokens", 0) and "lane_headroom_tokens" in lane_ctx:
                    setattr(usage, "lane_headroom_tokens", _safe_nonneg_int(lane_ctx["lane_headroom_tokens"]))


def _record_to_tuple(usage: UsageRecord) -> tuple[Any, ...]:
    return (
        usage.timestamp,
        usage.model_id,
        usage.provider,
        usage.role,
        usage.intent,
        usage.input_tokens,
        usage.output_tokens,
        usage.elapsed_s,
        int(usage.success),
        int(usage.is_cloud),
        usage.simulated_cost_avoided,
        usage.complexity_score,
        usage.cached_input_tokens,
        usage.cache_creation_tokens,
        usage.reasoning_tokens,
        usage.request_id,
        usage.fallback_hop,
        int(usage.hard_routed),
        usage.tokens_saved_compression,
        usage.actual_cost_usd,
        str(getattr(usage, "lane_id", "") or ""),
        str(getattr(usage, "route_profile", "") or ""),
        _safe_nonneg_int(getattr(usage, "lane_budget_tokens", 0)),
        _safe_nonneg_int(getattr(usage, "lane_headroom_tokens", 0)),
    )


class UsageStore:
    """Thread-safe SQLite store for usage records with async micro-batching."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        max_queue_size: int = 10000,
        batch_size: int = 64,
    ) -> None:
        self.db_path = db_path or _DEFAULT_DB_PATH
        self._use_memory = str(self.db_path) == ":memory:"
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, max_queue_size))
        self._batch_size = max(1, batch_size)
        self._flush_cond = threading.Condition()
        self._pending_count = 0
        self._worker: Optional[threading.Thread] = None
        self._worker_lock = threading.Lock()
        self._closed = False
        self._atexit_cb = lambda ref=weakref.ref(self): _atexit_close(ref)
        atexit.register(self._atexit_cb)
        self._init_db()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            if self._use_memory:
                self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            else:
                self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
                self._conn.execute("PRAGMA journal_mode=WAL")
        return self._conn

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(_CREATE_TABLE)
        cursor = conn.execute("PRAGMA table_info(usage)")
        columns = {row[1] for row in cursor.fetchall()}
        for col_name, col_def in _MIGRATION_COLUMNS:
            if col_name not in columns:
                conn.execute(f"ALTER TABLE usage ADD COLUMN {col_name} {col_def}")
        conn.commit()

    def _init_db(self) -> None:
        with self._lock:
            try:
                if not self._use_memory:
                    self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = self._connect()
                self._init_schema(conn)
            except (sqlite3.OperationalError, OSError) as exc:
                if self._use_memory:
                    raise
                logger.warning(
                    "Failed to initialize usage DB at %s (%s); falling back to :memory:",
                    self.db_path,
                    exc,
                )
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    self._conn = None
                self._use_memory = True
                conn = self._connect()
                self._init_schema(conn)

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._closed:
                return
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="UsageStoreWriter",
                    daemon=True,
                )
                self._worker.start()

    def _write_batch(self, batch: list[UsageRecord]) -> None:
        if not batch:
            return
        rows = [_record_to_tuple(r) for r in batch]
        with self._lock:
            if self._closed and self._conn is None:
                return
            conn = self._connect()
            conn.executemany(_INSERT_SQL, rows)
            conn.commit()

    def _worker_loop(self) -> None:
        while True:
            try:
                first = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._closed:
                    return
                continue

            stop_requested = False
            batch: list[UsageRecord] = []
            if first is _STOP_SENTINEL:
                stop_requested = True
            else:
                batch.append(first)

            while len(batch) < self._batch_size:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is _STOP_SENTINEL:
                    stop_requested = True
                else:
                    batch.append(nxt)

            if batch:
                try:
                    self._write_batch(batch)
                except Exception as exc:
                    logger.warning("Async usage batch write failed: %s", exc)
                finally:
                    with self._flush_cond:
                        self._pending_count = max(0, self._pending_count - len(batch))
                        self._flush_cond.notify_all()

            if stop_requested:
                return

    def flush(self, timeout: float = 5.0) -> None:
        """Wait for all queued async usage records to be committed."""
        with self._flush_cond:
            if self._pending_count > 0:
                self._flush_cond.wait_for(lambda: self._pending_count == 0, timeout=timeout)

    def close(self) -> None:
        """Flush pending async writes, stop background worker, and close DB connection."""
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:
            pass

        self.flush(timeout=2.0)

        worker: Optional[threading.Thread] = None
        with self._worker_lock:
            self._closed = True
            worker = self._worker
            self._worker = None

        if worker is not None and worker.is_alive():
            try:
                self._queue.put_nowait(_STOP_SENTINEL)
            except queue.Full:
                pass
            worker.join(timeout=2.0)

        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record(self, usage: UsageRecord, routing_context: Optional[Any] = None) -> None:
        """Insert a single usage record."""
        _apply_routing_context(usage, routing_context)

        with self._lock:
            conn = self._connect()
            conn.execute(_INSERT_SQL, _record_to_tuple(usage))
            conn.commit()

    def record_async(self, usage: UsageRecord, routing_context: Optional[Any] = None) -> None:
        """Enqueue a usage record for micro-batched background persistence."""
        if self._closed:
            return
        _apply_routing_context(usage, routing_context)
        self._ensure_worker()

        with self._flush_cond:
            self._pending_count += 1
        try:
            self._queue.put_nowait(usage)
        except queue.Full:
            with self._flush_cond:
                self._pending_count = max(0, self._pending_count - 1)
                self._flush_cond.notify_all()
            logger.warning("UsageStore async queue is full; dropping usage record.")

    def query(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        model_id: Optional[str] = None,
        provider: Optional[str] = None,
        role: Optional[str] = None,
    ) -> list[UsageRecord]:
        """Return matching records with optional filters."""
        clauses: list[str] = []
        params: list[object] = []

        if start is not None:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end is not None:
            clauses.append("timestamp <= ?")
            params.append(end)
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(model_id)
        if provider is not None:
            clauses.append("provider = ?")
            params.append(provider)
        if role is not None:
            clauses.append("role = ?")
            params.append(role)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT {_SELECT_COLS} FROM usage{where} ORDER BY timestamp"

        with self._lock:
            conn = self._connect()
            rows = conn.execute(sql, params).fetchall()

        return [
            UsageRecord(
                timestamp=r[0],
                model_id=r[1],
                provider=r[2],
                role=r[3],
                intent=r[4],
                input_tokens=r[5],
                output_tokens=r[6],
                elapsed_s=r[7],
                success=bool(r[8]),
                is_cloud=bool(r[9]),
                simulated_cost_avoided=float(r[10] or 0.0),
                complexity_score=int(r[11] or 0),
                cached_input_tokens=int(r[12] or 0),
                cache_creation_tokens=int(r[13] or 0),
                reasoning_tokens=int(r[14] or 0),
                request_id=str(r[15] or ""),
                fallback_hop=int(r[16] or 0),
                hard_routed=bool(r[17] or 0),
                tokens_saved_compression=int(r[18] or 0),
                actual_cost_usd=float(r[19] or 0.0),
            )
            for r in rows
        ]

    def aggregate_tokens(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        group_by: str = "model_id",
    ) -> list[dict]:
        """SUM(input_tokens), SUM(output_tokens) grouped by *group_by* column."""
        allowed = {"model_id", "provider", "role", "intent"}
        if group_by not in allowed:
            raise ValueError(f"group_by must be one of {allowed}")

        clauses: list[str] = []
        params: list[object] = []
        if start is not None:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end is not None:
            clauses.append("timestamp <= ?")
            params.append(end)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT {group_by}, SUM(input_tokens), SUM(output_tokens) "
            f"FROM usage{where} GROUP BY {group_by}"
        )

        with self._lock:
            conn = self._connect()
            rows = conn.execute(sql, params).fetchall()

        return [
            {
                group_by: r[0],
                "input_tokens": r[1],
                "output_tokens": r[2],
                "total_tokens": r[1] + r[2],
            }
            for r in rows
        ]

    def total_tokens(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> dict:
        """Return total input, output, and combined token counts."""
        clauses: list[str] = []
        params: list[object] = []
        if start is not None:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end is not None:
            clauses.append("timestamp <= ?")
            params.append(end)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0) FROM usage{where}"

        with self._lock:
            conn = self._connect()
            row = conn.execute(sql, params).fetchone()

        if row is None:
            return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        inp, out = int(row[0]), int(row[1])
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}

    def route_efficiency_report(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> dict[str, Any]:
        """Compute cache hit ratio, local offload rate, compression savings, and cost totals."""
        clauses: list[str] = []
        params: list[object] = []
        if start is not None:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end is not None:
            clauses.append("timestamp <= ?")
            params.append(end)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT "
            "COUNT(*), "
            "COALESCE(SUM(CASE WHEN is_cloud = 0 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(CASE WHEN is_cloud = 1 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(input_tokens), 0), "
            "COALESCE(SUM(output_tokens), 0), "
            "COALESCE(SUM(cached_input_tokens), 0), "
            "COALESCE(SUM(cache_creation_tokens), 0), "
            "COALESCE(SUM(reasoning_tokens), 0), "
            "COALESCE(SUM(tokens_saved_compression), 0), "
            "COALESCE(SUM(actual_cost_usd), 0.0), "
            "COALESCE(SUM(simulated_cost_avoided), 0.0), "
            "COALESCE(SUM(CASE WHEN hard_routed = 1 THEN 1 ELSE 0 END), 0) "
            f"FROM usage{where}"
        )

        with self._lock:
            conn = self._connect()
            row = conn.execute(sql, params).fetchone()

        if row is None:
            row = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0)

        total_calls = int(row[0] or 0)
        local_calls = int(row[1] or 0)
        cloud_calls = int(row[2] or 0)
        sum_input = int(row[3] or 0)
        sum_output = int(row[4] or 0)
        sum_cached = int(row[5] or 0)
        sum_cache_creation = int(row[6] or 0)
        sum_reasoning = int(row[7] or 0)
        sum_saved_compression = int(row[8] or 0)
        sum_actual_cost = float(row[9] or 0.0)
        sum_cost_avoided = float(row[10] or 0.0)
        hard_routed_calls = int(row[11] or 0)

        cache_hit_ratio = min(1.0, max(0.0, float(sum_cached) / max(1.0, float(sum_input))))
        local_offload_rate = min(1.0, max(0.0, float(local_calls) / max(1.0, float(total_calls))))

        return {
            "total_calls": total_calls,
            "local_calls": local_calls,
            "cloud_calls": cloud_calls,
            "hard_routed_calls": hard_routed_calls,
            "total_input_tokens": sum_input,
            "total_output_tokens": sum_output,
            "total_cached_input_tokens": sum_cached,
            "total_cache_creation_tokens": sum_cache_creation,
            "total_reasoning_tokens": sum_reasoning,
            "cache_hit_ratio": cache_hit_ratio,
            "local_offload_rate": local_offload_rate,
            "total_tokens_saved_compression": sum_saved_compression,
            "total_actual_cost_usd": sum_actual_cost,
            "total_simulated_cost_avoided": sum_cost_avoided,
        }

    def purge_before(self, timestamp: str) -> int:
        """Delete records older than *timestamp*. Return number deleted."""
        with self._lock:
            conn = self._connect()
            cur = conn.execute(
                "DELETE FROM usage WHERE timestamp < ?", (timestamp,)
            )
            conn.commit()
            return cur.rowcount

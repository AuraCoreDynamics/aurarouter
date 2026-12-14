"""Wave 1 Verification (TG-9 / P5): Cache-aware pricing, async UsageStore, TraceLogger & plugin parity."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from aurarouter.providers.protocol import (
    ALL_TOOLS,
    CACHE_CREATION_TOKENS_KEY,
    CACHED_INPUT_TOKENS_KEY,
    ERROR_TYPE_CONTEXT_LENGTH,
    ERROR_TYPE_RATE_LIMIT,
    ERROR_TYPE_TRANSIENT,
    REASONING_TOKENS_KEY,
    REQUIRED_TOOLS,
    TTFT_ENVELOPE_KEY,
    USAGE_ENVELOPE_KEYS,
)
from aurarouter.routing_stack.factors import ElasticCostPenalty
from aurarouter.savings.models import GenerateResult, UsageRecord
from aurarouter.savings.pricing import _BUILTIN_PRICES, CostEngine, PricingCatalog
from aurarouter.savings.usage_store import UsageStore
from aurarouter.trace_logger import TraceLogger


class TestCacheAwarePricingAndCostGuards:
    """Verify asymmetric cache pricing, double-count guards, and max_chain_cost=0.0 guard."""

    def test_builtin_cache_rates_and_haiku_alias(self) -> None:
        haiku = _BUILTIN_PRICES["claude-3-5-haiku"]
        haiku_dated = _BUILTIN_PRICES["claude-3-5-haiku-20241022"]
        assert haiku == haiku_dated
        assert haiku.cache_read_per_million == pytest.approx(0.10 * haiku.input_per_million)
        assert haiku.cache_write_per_million == pytest.approx(1.25 * haiku.input_per_million)

        gem = _BUILTIN_PRICES["gemini-2.5-flash"]
        assert gem.cache_read_per_million == pytest.approx(0.25 * gem.input_per_million)

        gpt = _BUILTIN_PRICES["gpt-4o"]
        assert gpt.cache_read_per_million == pytest.approx(0.50 * gpt.input_per_million)

    def test_cost_engine_cache_discounts_and_double_count_guard(self) -> None:
        store = UsageStore(db_path=Path(":memory:"))
        try:
            engine = CostEngine(PricingCatalog(), store)

            # 1M total input tokens on Claude Sonnet ($3/M input, $0.30/M cache read, $3.75/M cache write)
            # 800k cached read + 100k cache write + 100k uncached + 0 output
            cost = engine.calculate_cost(
                input_tokens=1_000_000,
                output_tokens=0,
                model_name="claude-sonnet-4-20250514",
                provider="anthropic",
                cached_input_tokens=800_000,
                cache_creation_tokens=100_000,
            )
            expected = (100_000 * 3.00 + 800_000 * 0.30 + 100_000 * 3.75) / 1_000_000
            assert cost == pytest.approx(expected)

            # Double-counting guard: cached_input_tokens > input_tokens must never yield negative cost
            over_cached = engine.calculate_cost(
                input_tokens=100,
                output_tokens=0,
                model_name="gpt-4o",
                provider="openai",
                cached_input_tokens=500,
            )
            assert over_cached >= 0.0
            assert over_cached == pytest.approx((500 * 1.25) / 1_000_000)
        finally:
            store.close()

    def test_elastic_cost_penalty_max_chain_cost_zero_guard(self) -> None:
        penalty = ElasticCostPenalty(lambda_max=0.35, kappa=0.32)
        score = penalty.compute_penalty(raw_cost=0.0, max_chain_cost=0.0, complexity_score=2)
        assert score.value == 0.0

        # Even if raw_cost > 0 while max_chain_cost == 0.0, must short-circuit to 0.0 without ZeroDivisionError
        score_nonzero = penalty.compute_penalty(raw_cost=0.05, max_chain_cost=0.0, complexity_score=2)
        assert score_nonzero.value == 0.0


class TestUsageStoreMigrationAsyncAndReadonlyFallback:
    """Verify legacy DB migration, async micro-batching, efficiency report guards, and :memory: fallback."""

    def test_legacy_sqlite_table_auto_migrates_eight_new_columns(self, tmp_path: Path) -> None:
        db_file = tmp_path / "legacy_usage.db"
        conn = sqlite3.connect(str(db_file))
        conn.execute(
            """
            CREATE TABLE usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                role TEXT NOT NULL,
                intent TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                elapsed_s REAL NOT NULL,
                success INTEGER NOT NULL,
                is_cloud INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO usage (timestamp, model_id, provider, role, intent, "
            "input_tokens, output_tokens, elapsed_s, success, is_cloud) "
            "VALUES ('2026-12-12T00:00:00Z', 'qwen', 'ollama', 'coding', 'DIRECT', 50, 20, 0.2, 1, 0)"
        )
        conn.commit()
        conn.close()

        store = UsageStore(db_path=db_file, batch_size=4)
        try:
            rows = store.query()
            assert len(rows) == 1
            assert rows[0].cached_input_tokens == 0
            assert rows[0].request_id == ""

            # Enqueue 10 async records to exercise micro-batched executemany + flush
            for idx in range(10):
                store.record_async(
                    UsageRecord(
                        timestamp=f"2026-12-13T00:00:{idx:02d}Z",
                        model_id="claude-sonnet-4-20250514" if idx % 2 else "local_qwen",
                        provider="anthropic" if idx % 2 else "ollama",
                        role="coding",
                        intent="SIMPLE_CODE",
                        input_tokens=1000,
                        output_tokens=200,
                        elapsed_s=0.4,
                        success=True,
                        is_cloud=bool(idx % 2),
                        cached_input_tokens=600 if idx % 2 else 0,
                        cache_creation_tokens=100 if idx % 2 else 0,
                        reasoning_tokens=50,
                        request_id=f"req-{idx}",
                        fallback_hop=1 if idx == 9 else 0,
                        hard_routed=not bool(idx % 2),
                        tokens_saved_compression=150,
                        actual_cost_usd=0.001 if idx % 2 else 0.0,
                    )
                )
            store.flush(timeout=5.0)

            all_rows = store.query()
            assert len(all_rows) == 11

            report = store.route_efficiency_report()
            assert report["total_calls"] == 11
            assert 0.0 <= report["cache_hit_ratio"] <= 1.0
            assert 0.0 <= report["local_offload_rate"] <= 1.0
            assert report["total_tokens_saved_compression"] == 1500
        finally:
            store.close()

    def test_empty_store_efficiency_report_zero_denominator_guard(self) -> None:
        store = UsageStore(db_path=Path(":memory:"))
        try:
            report = store.route_efficiency_report()
            assert report["total_calls"] == 0
            assert report["cache_hit_ratio"] == 0.0
            assert report["local_offload_rate"] == 0.0
        finally:
            store.close()

    def test_readonly_db_path_falls_back_to_in_memory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Point db_path inside a regular file so mkdir(parents=True) raises OSError
        blocker_file = tmp_path / "not_a_directory"
        blocker_file.write_text("file blocking mkdir", encoding="utf-8")
        bad_db_path = blocker_file / "subdir" / "usage.db"

        store = UsageStore(db_path=bad_db_path)
        try:
            assert store._use_memory is True
            store.record(
                UsageRecord(
                    timestamp="2026-12-13T01:00:00Z",
                    model_id="m1",
                    provider="ollama",
                    role="coding",
                    intent="DIRECT",
                    input_tokens=10,
                    output_tokens=5,
                    elapsed_s=0.05,
                    success=True,
                    is_cloud=False,
                )
            )
            assert len(store.query()) == 1
        finally:
            store.close()


class TestStatelessTraceLoggerAndCrossRepoParity:
    """Verify TraceLogger stateless auto-ID and cross-repo plugin handoff contract."""

    def test_trace_logger_stateless_requests_toggle(self, tmp_path: Path) -> None:
        tl_off = TraceLogger(trace_dir=tmp_path, trace_stateless_requests=False)
        assert tl_off.log_stage("", "intent_classification", {"intent": "DIRECT"}) is None

        tl_on = TraceLogger(trace_dir=tmp_path, trace_stateless_requests=True)
        sid = tl_on.log_stage("", "intent_classification", {"intent": "DIRECT"})
        assert sid is not None
        assert sid.startswith("stateless-")
        records = tl_on.read_trace(sid)
        assert len(records) == 1
        assert records[0]["stage_type"] == "intent_classification"

    def test_handoff_plugins_to_aurarouter_contract_alignment(self) -> None:
        contract_path = (
            Path(__file__).resolve().parent.parent
            / "contracts"
            / "handoff_plugins_to_aurarouter.json"
        )
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        assert contract["sync_barrier"] == "BARRIER_WAVE1_PRIMITIVES_AND_PLUGINS"
        assert set(contract["protocol_tools"]["required"]) == REQUIRED_TOOLS
        assert set(contract["protocol_tools"]["required"]) | set(
            contract["protocol_tools"]["optional"]
        ) == ALL_TOOLS
        assert set(contract["error_envelope_types"]) == {
            ERROR_TYPE_RATE_LIMIT,
            ERROR_TYPE_CONTEXT_LENGTH,
            ERROR_TYPE_TRANSIENT,
        }

        gr_fields = set(GenerateResult.__dataclass_fields__.keys())
        for key in (
            "text",
            "model_id",
            "input_tokens",
            "output_tokens",
            CACHED_INPUT_TOKENS_KEY,
            CACHE_CREATION_TOKENS_KEY,
            REASONING_TOKENS_KEY,
            "context_limit",
            TTFT_ENVELOPE_KEY,
        ):
            assert key in gr_fields
        assert {
            CACHED_INPUT_TOKENS_KEY,
            CACHE_CREATION_TOKENS_KEY,
            REASONING_TOKENS_KEY,
            TTFT_ENVELOPE_KEY,
        }.issubset(USAGE_ENVELOPE_KEYS)

        for plugin_name, p_meta in contract["plugins"].items():
            assert set(p_meta["tools_exposed"]) == ALL_TOOLS, plugin_name
            assert CACHED_INPUT_TOKENS_KEY in p_meta["response_keys"], plugin_name

    def test_openai_plugin_model_cache_rates_match_builtin_pricing(self) -> None:
        import importlib.util

        openai_models_file = (
            Path(__file__).resolve().parents[3]
            / "aurarouter-openai"
            / "src"
            / "aurarouter_openai"
            / "models.py"
        )
        spec = importlib.util.spec_from_file_location("aurarouter_openai_models_check", openai_models_file)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        for entry in mod.OPENAI_MODELS:
            mid = entry["model_id"]
            assert entry["cache_read_per_1m"] == pytest.approx(0.50 * entry["cost_per_1m_input"]), mid
            assert mid in _BUILTIN_PRICES
            assert _BUILTIN_PRICES[mid].cache_read_per_million == pytest.approx(
                entry["cache_read_per_1m"]
            ), mid

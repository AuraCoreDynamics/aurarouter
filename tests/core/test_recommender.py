"""Tests for core hardware detection, BenchWarmerClient discovery, and model recommender."""

from __future__ import annotations

import json
import os
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from aurarouter.benchmarks import BenchWarmerClient, reset_benchwarmer_cache
from aurarouter.cli import main as cli_main
from aurarouter.hardware import HardwareInfo, detect_hardware
from aurarouter.recommender import discover_available_models, recommend_models


class _FakeHttpResponse:
    def __init__(self, payload: object) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None


def test_detect_hardware_multi_gpu_vram_and_ram_fallback() -> None:
    """Verify multi-GPU VRAM summation, used/free VRAM enrichment, and system RAM info."""
    smi_out = (
        "NVIDIA GeForce RTX 3090, 24576, 550.54\n"
        "NVIDIA GeForce RTX 3090, 24576, 550.54\n"
    )
    mock_run = MagicMock(return_value=MagicMock(returncode=0, stdout=smi_out))
    with (
        patch("aurarouter.hardware.subprocess.run", side_effect=mock_run),
        patch("aurarouter.hardware.probe_gpu_vram_mb", return_value=(4096.0, 49152.0)),
        patch("aurarouter.hardware._detect_system_ram_mb", return_value=65536),
        patch("aurarouter.hardware.importlib.metadata.distributions", return_value=[]),
    ):
        hw = detect_hardware()

    assert hw.has_nvidia is True
    assert hw.gpu_count == 2
    assert hw.vram_mb == 49152
    assert hw.vram_used_mb == 4096
    assert hw.vram_free_mb == 45056
    assert hw.ram_mb == 65536
    assert "x2" in hw.gpu_name

    # CPU-only fallback reports RAM without GPU
    with (
        patch("aurarouter.hardware.subprocess.run", side_effect=FileNotFoundError),
        patch("aurarouter.hardware._detect_system_ram_mb", return_value=32768),
        patch("aurarouter.hardware.importlib.metadata.distributions", return_value=[]),
        patch.dict(sys.modules, {"aurarouter.tuning": MagicMock(_detect_vram_bytes=lambda: 0)}),
    ):
        cpu_hw = detect_hardware()

    assert cpu_hw.has_nvidia is False
    assert cpu_hw.vram_mb == 0
    assert cpu_hw.ram_mb == 32768


def test_benchwarmer_client_three_tier_resolution() -> None:
    """Verify grid_service -> local_mvenv -> none resolution order."""
    reset_benchwarmer_cache()

    # Tier 1: AuraGrid / AuraSprout service discovery + HTTP call
    fake_ep = types.SimpleNamespace(endpoint_url="http://10.0.0.2:9001/invoke")
    fake_ctx = MagicMock()
    fake_ctx.__enter__.return_value = fake_ctx
    fake_ctx.__exit__.return_value = None
    fake_ctx.registry.discover.return_value = [fake_ep]

    fake_auragrid = types.ModuleType("auragrid")
    fake_auragrid.GridContext = MagicMock(return_value=fake_ctx)  # type: ignore[attr-defined]

    captured_requests: list[object] = []

    def _fake_urlopen(req, timeout=5.0):
        captured_requests.append(req)
        if req.full_url.endswith("/resolve_metadata"):
            return _FakeHttpResponse({"model_id": "test/model", "params_b": 7.0, "source": "hf_online"})
        if req.full_url.endswith("/rank"):
            return _FakeHttpResponse([{"model_id": "clean/coder-7b", "params_b": 7.0}])
        return _FakeHttpResponse({"status": "ok"})

    with (
        patch.dict(os.environ, {"AURAGRID_IPC_PORT": "5100", "AURAGRID_IPC_TOKEN": "tok-123"}),
        patch.dict(sys.modules, {"auragrid": fake_auragrid}),
        patch("aurarouter.benchmarks.urllib.request.urlopen", side_effect=_fake_urlopen),
    ):
        client = BenchWarmerClient()
        assert client.source == "grid_service"
        meta = client.resolve_model_metadata("test/model", allow_online=True)
        assert meta is not None and meta["params_b"] == 7.0
        pulls = client.rank_for_hardware(12.0, domain="coding", quant="q4_k_m", limit=3)
        assert pulls[0]["model_id"] == "clean/coder-7b"

    assert len(captured_requests) == 2
    assert captured_requests[0].headers.get("X-auragrid-ipc-token") == "tok-123"
    assert json.loads(captured_requests[0].data.decode("utf-8"))["allow_online"] is True

    # Tier 2: Same-mvenv fallback when IPC absent
    fake_bw_mod = types.ModuleType("benchwarmer")
    fake_oracle = MagicMock()
    fake_oracle.resolve_metadata.return_value = {"model_id": "local/m", "source": "benchmarks_db"}
    fake_bw_mod.BenchWarmer = MagicMock(return_value=fake_oracle)  # type: ignore[attr-defined]

    with (
        patch.dict(os.environ, {}, clear=True),
        patch.dict(sys.modules, {"benchwarmer": fake_bw_mod}),
    ):
        local_client = BenchWarmerClient()
        assert local_client.source == "local_mvenv"
        local_meta = local_client.resolve_model_metadata("local/m", allow_online=True)
        assert local_meta is not None and local_meta["source"] == "benchmarks_db"
        fake_oracle.resolve_metadata.assert_called_once_with("local/m", allow_online=True)

    # Tier 3: Clean standalone fallback when neither grid nor benchwarmer is available
    with (
        patch.dict(os.environ, {}, clear=True),
        patch.dict(sys.modules, {"benchwarmer": None}),
    ):
        none_client = BenchWarmerClient()
        assert none_client.source == "none"
        assert none_client.available is False
        assert none_client.resolve_model_metadata("x") is None
        assert none_client.rank_for_hardware(16.0) == []


def test_recommender_availability_first_and_benchwarmer_enrichment() -> None:
    """Prefer available models fitting usable VRAM with headroom and pass allow_online through."""
    hw = HardwareInfo(gpu_name="RTX 3090", gpu_count=1, vram_mb=24576, ram_mb=65536, has_nvidia=True)
    mock_client = MagicMock()
    mock_client.source = "grid_service"
    mock_client.available = True
    mock_client.resolve_model_metadata.side_effect = lambda mid, allow_online=False: {
        "model_id": mid,
        "params_b": 7.0 if "7b" in mid else 70.0,
        "architecture": "qwen2",
        "domain_scores": {"coding": 82.0 if "7b" in mid else 95.0, "edge": 75.0},
        "estimated_vram_gb": {"q4_k_m": 4.9 if "7b" in mid else 48.0},
        "source": "hf_online" if allow_online else "benchmarks_db",
    }
    mock_client.detect_anomalies.side_effect = lambda mid: {
        "status": "HIGH_CONTAMINATION_RISK" if "contaminated" in mid else "CLEAN"
    }
    mock_client.rank_for_hardware.return_value = [
        {"model_id": "Qwen/Qwen2.5-Coder-14B-Instruct", "params_b": 14.8}
    ]

    ollama_info = {
        "available": True,
        "endpoint": "http://localhost:11434",
        "models": [
            {"name": "qwen2.5-coder:7b", "size": "4.7 GB"},
            {"name": "huge-model:70b", "size": "42.0 GB"},
            {"name": "contaminated-7b", "size": "4.7 GB"},
        ],
    }

    with (
        patch("aurarouter.recommender.detect_ollama", return_value=ollama_info),
        patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-dummy-key-never-emitted"}, clear=False),
    ):
        avail = discover_available_models()
        assert any(m["model_id"] == "qwen2.5-coder:7b" for m in avail)
        assert any(m.get("env_key") == "NVIDIA_API_KEY" for m in avail)

        rec = recommend_models(
            hw,
            roles=["coding", "router"],
            quant="q4_k_m",
            context_headroom=0.85,
            allow_online_metadata=True,
            client=mock_client,
        )

    assert rec["benchwarmer_source"] == "grid_service"
    assert rec["usable_vram_gb"] == pytest.approx(20.4, abs=0.05)
    coding_picks = [r["model_id"] for r in rec["recommendations_by_role"]["coding"]]
    assert coding_picks[0] == "qwen2.5-coder:7b"
    assert "huge-model:70b" not in coding_picks
    assert "contaminated-7b" not in coding_picks
    assert rec["suggested_pulls"][0]["model_id"] == "Qwen/Qwen2.5-Coder-14B-Instruct"

    # Verify allow_online=True was passed through and secret value is NEVER emitted
    mock_client.resolve_model_metadata.assert_any_call("qwen2.5-coder:7b", allow_online=True)
    serialized = json.dumps(rec)
    assert "nvapi-dummy-key-never-emitted" not in serialized


def test_cli_recommend_json_stdout_is_valid(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `aurarouter --json recommend` emits strictly valid JSON on stdout."""
    fake_hw = HardwareInfo(gpu_name="Test GPU", gpu_count=1, vram_mb=16384, ram_mb=32768, has_nvidia=True)
    with (
        patch("aurarouter.recommender.detect_hardware", return_value=fake_hw),
        patch("aurarouter.recommender.detect_ollama", return_value={"available": False, "endpoint": "http://localhost:11434", "models": []}),
        patch("aurarouter.recommender.get_benchwarmer_client") as mock_get_client,
        patch.object(sys, "argv", ["aurarouter", "--json", "recommend", "--role", "coding"]),
    ):
        mock_client = MagicMock(source="none", available=False)
        mock_get_client.return_value = mock_client
        cli_main()

    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["benchwarmer_source"] == "none"
    assert parsed["hardware"]["gpu_name"] == "Test GPU"
    assert "coding" in parsed["recommendations_by_role"]
    assert "suggested_config" in parsed


def test_aurarouter_service_wires_host_proxy_and_secrets() -> None:
    """Verify AuraRouterService wires host.get_secret and host.get_service('BenchWarmerService')."""
    from aurarouter.benchmarks import set_host_benchwarmer_proxy
    from aurarouter.providers.base import BaseProvider, set_host_secret_resolver
    from aurarouter.service import AuraRouterService

    class _DummyProvider(BaseProvider):
        def generate(self, prompt, json_mode=False, response_schema=None, return_tokens=False, images=None):
            return ""

    fake_bw = MagicMock()
    fake_bw.health.return_value = {"status": "ok"}

    class _FakeHost:
        def get_secret(self, name: str) -> str | None:
            return {"NVIDIA_API_KEY": "nv-from-host"}.get(name)

        def get_service(self, name: str) -> object:
            assert name == "BenchWarmerService"
            return fake_bw

    try:
        with patch.dict(os.environ, {}, clear=True):
            svc = AuraRouterService(host=_FakeHost())
            health = svc.health()
            assert health["status"] == "ok"
            assert health["benchwarmer_source"] == "host_proxy"
            assert health["host_injected"] is True

            prov = _DummyProvider({"env_key": "NVIDIA_API_KEY"})
            assert prov.resolve_api_key() == "nv-from-host"
    finally:
        set_host_secret_resolver(None)
        set_host_benchwarmer_proxy(None)


def test_resolve_api_key_priority_and_vault_fallback() -> None:
    """Verify literal -> host resolver -> AuraSprout vault -> os.environ resolution order."""
    from aurarouter.providers.base import BaseProvider, set_host_secret_resolver

    class _DummyProvider(BaseProvider):
        def generate(self, prompt, json_mode=False, response_schema=None, return_tokens=False, images=None):
            return ""

    try:
        # 1. Explicit literal beats everything (unless placeholder)
        with patch.dict(os.environ, {"TEST_KEY": "from-env"}):
            set_host_secret_resolver(lambda _: "from-host")
            p_lit = _DummyProvider({"api_key": "literal-key", "env_key": "TEST_KEY"})
            assert p_lit.resolve_api_key() == "literal-key"
            p_ph = _DummyProvider({"api_key": "YOUR_API_KEY", "env_key": "TEST_KEY"})
            assert p_ph.resolve_api_key() == "from-host"

        # 2. PermissionError from host falls through cleanly to vault, then env
        def _deny(_name: str) -> str | None:
            raise PermissionError("not in requiredSecrets")

        fake_store = MagicMock()
        fake_store.vault_path.exists.return_value = True
        fake_store.get.return_value = {"name": "TEST_KEY", "value": "from-vault"}
        fake_store_mod = types.ModuleType("aurasprout.secrets.store")
        fake_store_mod.SproutSecretStore = MagicMock(return_value=fake_store)  # type: ignore[attr-defined]
        fake_secrets_pkg = types.ModuleType("aurasprout.secrets")
        fake_sprout_pkg = types.ModuleType("aurasprout")

        with (
            patch.dict(os.environ, {"TEST_KEY": "from-env"}),
            patch.dict(
                sys.modules,
                {
                    "aurasprout": fake_sprout_pkg,
                    "aurasprout.secrets": fake_secrets_pkg,
                    "aurasprout.secrets.store": fake_store_mod,
                },
            ),
        ):
            set_host_secret_resolver(_deny)
            p_vault = _DummyProvider({"env_key": "TEST_KEY"})
            assert p_vault.resolve_api_key() == "from-vault"

        # 3. Legacy env fallback when host resolver and vault yield nothing
        set_host_secret_resolver(None)
        fake_store.vault_path.exists.return_value = False
        with (
            patch.dict(os.environ, {"TEST_KEY": "from-env"}),
            patch.dict(
                sys.modules,
                {
                    "aurasprout": fake_sprout_pkg,
                    "aurasprout.secrets": fake_secrets_pkg,
                    "aurasprout.secrets.store": fake_store_mod,
                },
            ),
        ):
            p_env = _DummyProvider({"env_key": "TEST_KEY"})
            assert p_env.resolve_api_key() == "from-env"
    finally:
        set_host_secret_resolver(None)


def test_recommender_reasoning_uses_math_science_domain() -> None:
    """Verify 'reasoning' role scores against BenchWarmer's 'math_science' domain key."""
    hw = HardwareInfo(gpu_name="CPU", gpu_count=0, vram_mb=0, ram_mb=32768, has_nvidia=False)
    mock_client = MagicMock()
    mock_client.source = "host_proxy"
    mock_client.available = True
    mock_client.resolve_model_metadata.side_effect = lambda mid, allow_online=False: {
        "model_id": mid,
        "domain_scores": (
            {"math_science": 94.0}
            if mid == "gemini-2.5-pro"
            else {"reasoning": 60.0}
        ),
        "estimated_vram_gb": {},
        "source": "benchmarks_db",
    }
    mock_client.detect_anomalies.return_value = {"status": "CLEAN"}
    mock_client.rank_for_hardware.return_value = []

    fake_cfg = MagicMock()
    fake_cfg.get_all_model_ids.return_value = ["gem-pro", "other-reasoner"]
    fake_cfg.get_model_config.side_effect = lambda mid: {
        "gem-pro": {"provider": "gemini", "model_name": "gemini-2.5-pro", "hosting_tier": "cloud"},
        "other-reasoner": {"provider": "openai", "model_name": "other-model", "hosting_tier": "cloud"},
    }[mid]

    with patch("aurarouter.recommender.detect_ollama", return_value={"available": False, "endpoint": "http://localhost:11434", "models": []}):
        rec = recommend_models(hw, roles=["reasoning"], config=fake_cfg, client=mock_client)

    picks = rec["recommendations_by_role"]["reasoning"]
    assert picks[0]["model_id"] == "gemini-2.5-pro"
    assert picks[0]["domain"] == "math_science"
    assert picks[0]["recommendation_score"] > picks[1]["recommendation_score"]


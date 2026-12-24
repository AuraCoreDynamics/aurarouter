"""Unit tests for multi-node AuraGrid config overlays, hot-reload, discovery pinning, and VRAM probing."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
import yaml

from aurarouter.auragrid.auction import AuctionListener
from aurarouter.auragrid.config_loader import ConfigLoader as GridConfigLoader
from aurarouter.auragrid.mas_host import AuraRouterMasHost
from aurarouter.config import ConfigLoader as CoreConfigLoader
from aurarouter.fabric import ComputeFabric
from aurarouter.gpu import (
    clear_gpu_vram_cache,
    probe_gpu_vram_mb,
    probe_gpu_vram_mb_cached,
)
from aurarouter.providers.llamacpp_server import LlamaCppServerProvider


class _FakeCellConfig:
    """In-memory AsyncCellConfiguration stub for testing shared vs. node keys."""

    def __init__(self, initial: dict[str, dict] | None = None, watch_events: list[dict] | None = None):
        self.store: dict[str, dict] = dict(initial or {})
        self.watch_events = list(watch_events or [])
        self.set_calls: list[tuple[str, dict]] = []

    async def get(self, key: str):
        return self.store.get(key)

    async def set(self, key: str, value: dict):
        self.store[key] = value
        self.set_calls.append((key, value))

    async def watch(self, key: str):
        _ = key
        for event in self.watch_events:
            yield event


class TestConfigOverlayAndHotReload:
    """Verify deep-merge precedence and overlay preservation on shared cell updates."""

    def test_sibling_local_overlay_and_env_precedence(self, tmp_path: Path, monkeypatch):
        base_path = tmp_path / "auraconfig.yaml"
        local_path = tmp_path / "auraconfig.local.yaml"

        base_path.write_text(
            yaml.dump({
                "models": {
                    "nim_model": {"provider": "openapi", "endpoint": "https://integrate.api.nvidia.com/v1"},
                },
                "grid": {"auction": {"vram_pressure_threshold": 0.9}},
                "rate_limits": {"enabled": True, "models": {"nim_model": {"rpm": 40}}},
            })
        )
        local_path.write_text(
            yaml.dump({
                "models": {
                    "local_gpu": {"provider": "ollama", "endpoint": "http://127.0.0.1:11434/api/generate"},
                },
                "grid": {"auction": {"total_vram_mb": 24576}},
                "rate_limits": {"models": {"local_gpu": {"rpm": 120}}},
            })
        )
        monkeypatch.setenv("AURAROUTER_GRID__AUCTION__VRAM_PRESSURE_THRESHOLD", "0.85")

        loader = GridConfigLoader(
            manifest_metadata={
                "models": {
                    "shared_cloud": {"provider": "gemini", "model_name": "gemini-2.5-flash"},
                }
            },
            config_file_path=base_path,
            allow_missing=True,
        )
        loaded = loader.load()

        assert set(loaded.config["models"].keys()) == {"nim_model", "shared_cloud", "local_gpu"}
        assert loaded.config["grid"]["auction"]["total_vram_mb"] == 24576
        assert loaded.config["grid"]["auction"]["vram_pressure_threshold"] == "0.85"
        assert loaded.config["rate_limits"]["models"]["nim_model"]["rpm"] == 40
        assert loaded.config["rate_limits"]["models"]["local_gpu"]["rpm"] == 120

    def test_local_config_env_var_override(self, tmp_path: Path, monkeypatch):
        base_path = tmp_path / "auraconfig.yaml"
        custom_local = tmp_path / "rig3090.local.yaml"
        base_path.write_text(yaml.dump({"models": {"base_m": {"provider": "ollama"}}}))
        custom_local.write_text(yaml.dump({"grid": {"auction": {"total_vram_mb": 49152}}}))
        monkeypatch.setenv("AURACORE_ROUTER_LOCAL_CONFIG", str(custom_local))

        loaded = GridConfigLoader(config_file_path=base_path, allow_missing=True).load()
        assert loaded.config["grid"]["auction"]["total_vram_mb"] == 49152
        assert "base_m" in loaded.config["models"]

    def test_apply_config_change_preserves_node_local_overlay(self, tmp_path: Path):
        base_path = tmp_path / "auraconfig.yaml"
        local_path = tmp_path / "auraconfig.local.yaml"
        base_path.write_text(
            yaml.dump({
                "models": {"shared_m": {"provider": "openapi", "endpoint": "https://old.example/v1"}},
                "grid": {"auction": {"vram_pressure_threshold": 0.9}},
            })
        )
        local_path.write_text(
            yaml.dump({
                "models": {"local_gpu": {"provider": "ollama", "endpoint": "http://127.0.0.1:11434/api/generate"}},
                "grid": {"auction": {"total_vram_mb": 8192}},
            })
        )

        loader = GridConfigLoader(config_file_path=base_path, allow_missing=True)
        core = loader.load()

        # Simulate a shared cell update replacing models / grid dicts
        loader._apply_config_change(
            "models",
            {"shared_m": {"provider": "openapi", "endpoint": "https://new.example/v1"}, "shared_v2": {"provider": "gemini"}},
        )
        loader._apply_config_change("grid", {"auction": {"vram_pressure_threshold": 0.8}})

        assert core.config["models"]["shared_m"]["endpoint"] == "https://new.example/v1"
        assert "shared_v2" in core.config["models"]
        assert core.config["models"]["local_gpu"]["endpoint"] == "http://127.0.0.1:11434/api/generate"
        assert core.config["grid"]["auction"]["vram_pressure_threshold"] == 0.8
        assert core.config["grid"]["auction"]["total_vram_mb"] == 8192

    @pytest.mark.asyncio
    async def test_watch_loads_per_node_cell_key_and_save_strips_overlay(self, tmp_path: Path):
        base_path = tmp_path / "auraconfig.yaml"
        base_path.write_text(
            yaml.dump({"models": {"shared_m": {"provider": "openapi"}}})
        )
        cell = _FakeCellConfig(
            initial={
                "aurarouter": {"models": {"shared_m": {"provider": "openapi"}}},
                "aurarouter/nodes/rig-3090": {
                    "models": {"local_gpu": {"provider": "llamacpp-server", "endpoint": "http://127.0.0.1:8080"}},
                    "grid": {"auction": {"total_vram_mb": 49152}},
                },
            },
            watch_events=[{"models": {"shared_m": {"provider": "openapi", "model_name": "updated"}}}],
        )

        loader = GridConfigLoader(
            config_file_path=base_path,
            allow_missing=True,
            cell_config=cell,
            node_id="rig-3090",
        )
        loader.load()
        loader._grid_config_available = True

        received: list[CoreConfigLoader] = []
        await loader._watch_config_changes(received.append)

        assert len(received) == 1
        cfg = received[0].config
        assert cfg["models"]["shared_m"]["model_name"] == "updated"
        assert "local_gpu" in cfg["models"]
        assert cfg["grid"]["auction"]["total_vram_mb"] == 49152

        # Saving merged models to shared scope must NOT leak local_gpu
        await loader.save_config_change("models", dict(cfg["models"]), scope="shared")
        target_key, saved_payload = cell.set_calls[-1]
        assert target_key == "aurarouter"
        assert "shared_m" in saved_payload["models"]
        assert "local_gpu" not in saved_payload["models"]

        # Saving with scope="node" writes to the per-node key
        await loader.save_config_change("grid", {"auction": {"total_vram_mb": 24576}}, scope="node")
        node_key, node_payload = cell.set_calls[-1]
        assert node_key == "aurarouter/nodes/rig-3090"
        assert node_payload["grid"]["auction"]["total_vram_mb"] == 24576

    @pytest.mark.asyncio
    async def test_mas_host_wires_grid_config_loader_into_lifecycle(self):
        host = AuraRouterMasHost()
        captured_kwargs: dict = {}

        class _FakeLifecycle:
            def __init__(self, core_loader, **kwargs):
                captured_kwargs["core_loader"] = core_loader
                captured_kwargs.update(kwargs)
                self.config_loader = core_loader
                self.fabric = None
                self.registry = None

            async def startup(self):
                pass

            async def health_check(self):
                host.request_shutdown()
                return True

            async def shutdown(self):
                pass

        fake_grid_loader = Mock()
        fake_core_loader = Mock()
        fake_core_loader.config = {}
        fake_grid_loader.load.return_value = fake_core_loader

        with (
            patch("aurarouter.auragrid.mas_host.ConfigLoader", return_value=fake_grid_loader),
            patch("aurarouter.auragrid.mas_host.LifecycleCallbacks", _FakeLifecycle),
            patch("aurarouter.auragrid.mas_host._HAS_SDK", False),
            patch("aurarouter.auragrid.mas_host.asyncio.sleep", new=AsyncMock()),
            patch("aurarouter.gpu.probe_gpu_vram_mb", return_value=(None, None)),
        ):
            await host.run()

        assert captured_kwargs.get("grid_config_loader") is fake_grid_loader


class TestOllamaDiscoveryPinning:
    """Verify OllamaDiscovery only injects peers when explicitly opted in."""

    def _make_fabric(self, models: dict, discovered_endpoints: list[str]) -> ComputeFabric:
        core_cfg = CoreConfigLoader(allow_missing=True)
        core_cfg.config = {"models": models, "roles": {}}
        discovery = Mock()
        discovery.get_available_endpoints.return_value = discovered_endpoints
        return ComputeFabric(config=core_cfg, ollama_discovery=discovery)

    def test_pinned_endpoint_is_not_overwritten(self):
        fabric = self._make_fabric(
            models={
                "pinned_local": {
                    "provider": "ollama",
                    "model_name": "qwen2.5:7b",
                    "endpoint": "http://127.0.0.1:11434/api/generate",
                }
            },
            discovered_endpoints=["http://192.168.1.99:11434/api/generate"],
        )
        provider = fabric._get_provider("pinned_local")
        assert "endpoints" not in provider.config
        assert provider.config["endpoint"] == "http://127.0.0.1:11434/api/generate"

    def test_discover_true_injects_peers(self):
        peers = ["http://192.168.1.50:11434/api/generate", "http://192.168.1.51:11434/api/generate"]
        fabric = self._make_fabric(
            models={
                "opt_in": {
                    "provider": "ollama",
                    "model_name": "qwen2.5:7b",
                    "endpoint": "http://127.0.0.1:11434/api/generate",
                    "discover": True,
                }
            },
            discovered_endpoints=peers,
        )
        provider = fabric._get_provider("opt_in")
        assert provider.config["endpoints"] == peers

    def test_endpoint_auto_and_missing_inject_peers(self):
        peers = ["http://192.168.1.50:11434/api/generate"]
        fabric = self._make_fabric(
            models={
                "auto_ep": {"provider": "ollama", "model_name": "m1", "endpoint": "auto"},
                "missing_ep": {"provider": "ollama", "model_name": "m2"},
            },
            discovered_endpoints=peers,
        )
        assert fabric._get_provider("auto_ep").config["endpoints"] == peers
        assert fabric._get_provider("missing_ep").config["endpoints"] == peers


class TestGpuVramProbeAndTelemetry:
    """Verify nvidia-smi parsing, caching, AuctionListener fallback, and LlamaCppServer telemetry."""

    def test_probe_single_gpu(self):
        with patch("aurarouter.gpu.subprocess.check_output", return_value="2048, 8192\n"):
            assert probe_gpu_vram_mb() == (2048.0, 8192.0)

    def test_probe_dual_gpu_sums_vram(self):
        csv_out = "10240, 24576\n12288, 24576\n"
        with patch("aurarouter.gpu.subprocess.check_output", return_value=csv_out):
            assert probe_gpu_vram_mb() == (22528.0, 49152.0)

    def test_probe_missing_nvidia_smi_graceful(self):
        with patch("aurarouter.gpu.subprocess.check_output", side_effect=FileNotFoundError("nvidia-smi")):
            assert probe_gpu_vram_mb() == (None, None)
        with patch(
            "aurarouter.gpu.subprocess.check_output",
            side_effect=subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=2.0),
        ):
            assert probe_gpu_vram_mb() == (None, None)

    def test_probe_cached_respects_ttl(self):
        clear_gpu_vram_cache()
        mock_probe = MagicMock(return_value=(1000.0, 8000.0))
        with patch("aurarouter.gpu.probe_gpu_vram_mb", mock_probe):
            assert probe_gpu_vram_mb_cached(ttl_s=60.0) == (1000.0, 8000.0)
            assert probe_gpu_vram_mb_cached(ttl_s=60.0) == (1000.0, 8000.0)
        assert mock_probe.call_count == 1
        clear_gpu_vram_cache()

    def test_auction_listener_auto_probes_total_vram_when_unset(self):
        with patch("aurarouter.gpu.probe_gpu_vram_mb", return_value=(4096.0, 24576.0)):
            listener = AuctionListener(event_bridge=Mock(is_active=True), node_id="rig-3090")
        assert listener._total_vram_mb == 24576.0

    def test_llamacpp_server_telemetry_populates_vram_for_local_host_only(self):
        health_resp = Mock(status_code=200)
        slots_resp = Mock(status_code=200)
        slots_resp.json.return_value = [{"is_processing": False, "state": 0}]

        local_provider = LlamaCppServerProvider(
            {"model_name": "qwen-32b", "endpoint": "http://127.0.0.1:8080"}
        )
        remote_provider = LlamaCppServerProvider(
            {"model_name": "qwen-32b", "endpoint": "http://192.168.1.50:8080"}
        )

        with (
            patch("aurarouter.providers.llamacpp_server.httpx.get", side_effect=[health_resp, slots_resp]),
            patch("aurarouter.gpu.probe_gpu_vram_mb_cached", return_value=(18432.0, 24576.0)) as mock_probe,
        ):
            t_local = local_provider.get_telemetry()
            assert t_local.vram_usage_mb == 18432.0
            assert t_local.context_slots_free == 1
            mock_probe.assert_called_once()

        with (
            patch("aurarouter.providers.llamacpp_server.httpx.get", side_effect=[health_resp, slots_resp]),
            patch("aurarouter.gpu.probe_gpu_vram_mb_cached", return_value=(18432.0, 24576.0)) as mock_probe,
        ):
            t_remote = remote_provider.get_telemetry()
            assert t_remote.vram_usage_mb is None
            mock_probe.assert_not_called()

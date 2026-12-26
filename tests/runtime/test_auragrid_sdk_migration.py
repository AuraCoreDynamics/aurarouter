"""Verification tests for auragrid-py SDK migration and canonical manifest conformance."""

from __future__ import annotations

import asyncio
import ast
import json
from pathlib import Path
from typing import AsyncIterator, Dict, List

import jsonschema
import pytest

from aurarouter.auragrid.config_loader import ConfigLoader
from aurarouter.auragrid.discovery import OllamaDiscovery
from aurarouter.auragrid.manifest import ManifestBuilder, create_default_manifest
from aurarouter.auragrid.model_storage import GridModelStorage


REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_MANIFEST_PATH = REPO_ROOT / "manifests" / "auragrid_manifest.json"
SCHEMA_CANDIDATES = (
    Path(__file__).resolve().parents[3] / "auragrid-api" / "schemas" / "app.manifest.schema.json",
    Path(r"C:\projects\auracore\auragrid-api\schemas\app.manifest.schema.json"),
)


def _load_canonical_schema() -> dict | None:
    for candidate in SCHEMA_CANDIDATES:
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return None


class _MockWatchCellConfig:
    """Adapter wrapping auragrid.AsyncCellConfiguration to emit watch events cleanly."""

    def __init__(self, inner: object, events: List[Dict[str, object]]) -> None:
        self._inner = inner
        self._events = events

    async def watch(self, prefix: str) -> AsyncIterator[Dict[str, object]]:
        _ = prefix
        for event in self._events:
            yield event


class TestSdkBoundaryCleanliness:
    """Verify legacy auragrid.sdk imports are completely absent from source files."""

    def test_no_auragrid_sdk_imports_in_src(self) -> None:
        src_root = REPO_ROOT / "src" / "aurarouter"
        py_files = sorted(src_root.rglob("*.py"))
        assert len(py_files) > 0

        offenders: List[str] = []
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "auragrid.sdk" or alias.name.startswith("auragrid.sdk."):
                            offenders.append(f"{path}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "auragrid.sdk" or mod.startswith("auragrid.sdk."):
                        offenders.append(f"{path}:{node.lineno}: from {mod} import ...")

        assert offenders == [], f"Found legacy auragrid.sdk imports: {offenders}"


class TestCanonicalManifestConformance:
    """Verify static and dynamic manifests conform to app.manifest.schema.json."""

    def test_manifests_conform_to_canonical_schema(self) -> None:
        static_manifest = json.loads(STATIC_MANIFEST_PATH.read_text(encoding="utf-8"))
        dynamic_manifest = create_default_manifest()

        for manifest in (static_manifest, dynamic_manifest):
            assert isinstance(manifest["appId"], str)
            assert isinstance(manifest["name"], str)
            assert isinstance(manifest["version"], str)
            assert "isDefault" not in manifest
            assert len(manifest["services"]) >= 1
            svc = manifest["services"][0]
            assert svc["masId"] == "aurarouter-node"
            assert svc["runtime"] == "Python"
            assert svc["pythonConfig"]["managedVenv"] == "aurarouter"

        schema = _load_canonical_schema()
        if schema is not None:
            validator = jsonschema.Draft7Validator(schema)
            static_errors = [e.message for e in validator.iter_errors(static_manifest)]
            dynamic_errors = [e.message for e in validator.iter_errors(dynamic_manifest)]
            assert static_errors == []
            assert dynamic_errors == []

    def test_manifest_builder_accepts_managed_venv_and_legacy_kwarg(self) -> None:
        builder = ManifestBuilder(app_id="custom-app", name="Custom", version="1.2.3")
        builder.add_service(
            mas_id="svc-a",
            display_name="Service A",
            managed_venv="custom-venv",
        )
        builder.add_service(
            mas_id="svc-b",
            display_name="Service B",
            managed_venv_name="legacy-venv",
        )
        built = builder.build()
        assert built["services"][0]["pythonConfig"]["managedVenv"] == "custom-venv"
        assert built["services"][1]["pythonConfig"]["managedVenv"] == "legacy-venv"

    def test_app_manifest_uses_mas_host_and_pyproject_version(self) -> None:
        import tomllib

        app_manifest_path = REPO_ROOT / "app.manifest.json"
        pyproject_path = REPO_ROOT / "pyproject.toml"
        app_manifest = json.loads(app_manifest_path.read_text(encoding="utf-8"))
        pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

        expected_version = pyproject["project"]["version"]
        assert app_manifest["version"] == expected_version

        svc = app_manifest["services"][0]
        assert svc["masId"] == "aurarouter-node"
        assert svc["pythonConfig"]["serviceClass"] == "aurarouter.service:AuraRouterService"
        assert svc["requiredSecrets"] == []
        assert "NVIDIA_API_KEY" in svc["optionalSecrets"]
        assert "GEMINI_API_KEY" in svc["optionalSecrets"]

        dynamic_manifest = create_default_manifest()
        assert dynamic_manifest["version"] == expected_version
        dyn_svc = dynamic_manifest["services"][0]
        assert dyn_svc["masId"] == "aurarouter-node"
        assert dyn_svc["pythonConfig"]["arguments"] == "-m aurarouter.auragrid.mas_host"
        assert "scriptPath" not in dyn_svc["pythonConfig"]

        schema = _load_canonical_schema()
        if schema is not None:
            validator = jsonschema.Draft7Validator(schema)
            assert [e.message for e in validator.iter_errors(app_manifest)] == []


class TestAuragridPyIntegration:
    """Verify AuraRouter grid adapters work with auragrid-py async clients."""

    @pytest.mark.asyncio
    async def test_model_storage_round_trip_with_emulated_storage_client(self, tmp_path: Path) -> None:
        auragrid = pytest.importorskip("auragrid")
        emulated_ipc = auragrid.AsyncEmulatedIpcClient()
        storage_client = auragrid.AsyncStorageClient(emulated_ipc)
        storage = GridModelStorage(cache_dir=str(tmp_path / "cache"), storage_client=storage_client)
        await storage.start()

        model_file = tmp_path / "tiny.gguf"
        payload = b"GGUF-test-model-bytes-" * 64
        model_file.write_bytes(payload)

        uploaded = await storage.upload_model(str(model_file), "tiny-model")
        assert uploaded is True
        assert await storage.has_model("tiny-model") is True
        listed = await storage.list_models()
        assert "tiny-model" in listed

        downloaded_path = tmp_path / "downloaded.gguf"
        downloaded = await storage.download_model("tiny-model", str(downloaded_path))
        assert downloaded is True
        assert downloaded_path.read_bytes() == payload

    @pytest.mark.asyncio
    async def test_discovery_reads_members_from_async_cell_membership(self, monkeypatch: pytest.MonkeyPatch) -> None:
        auragrid = pytest.importorskip("auragrid")
        emulated_ipc = auragrid.AsyncEmulatedIpcClient()
        cell_membership = auragrid.AsyncCellMembership(emulated_ipc)
        CellMember = auragrid.CellMember
        expected_endpoint = "http://127.0.0.1:11434"

        async def _fake_members() -> List[CellMember]:
            return [
                CellMember.model_validate(
                    {
                        "nodeId": "node-1",
                        "state": "Healthy",
                        "lastHeartbeat": "2026-12-06T00:00:00Z",
                        "metadata": {"ollama_endpoint": expected_endpoint},
                    }
                )
            ]

        monkeypatch.setattr(cell_membership, "get_members", _fake_members)

        discovery = OllamaDiscovery(cell_membership=cell_membership, poll_interval=0.05)
        discovery.start()
        try:
            await asyncio.sleep(0.08)
            endpoints = discovery.get_available_endpoints()
            assert endpoints == [expected_endpoint]
        finally:
            discovery.close()

    @pytest.mark.asyncio
    async def test_config_loader_reacts_to_cell_config_watch(self) -> None:
        auragrid = pytest.importorskip("auragrid")
        emulated_ipc = auragrid.AsyncEmulatedIpcClient()
        real_cell_config = auragrid.AsyncCellConfiguration(emulated_ipc)
        await real_cell_config.set("aurarouter", "configured")

        events = [{"fallback_chain": ["fast-local", "cloud-fallback"]}]
        watcher = _MockWatchCellConfig(real_cell_config, events)

        loader = ConfigLoader(allow_missing=True, cell_config=watcher)
        base_cfg = loader.load()
        assert base_cfg is not None

        reloaded: List[object] = []
        loader.subscribe_to_config_changes(lambda new_cfg: reloaded.append(new_cfg))
        await asyncio.sleep(0.05)

        assert len(reloaded) == 1
        assert loader.manifest_metadata["fallback_chain"] == ["fast-local", "cloud-fallback"]

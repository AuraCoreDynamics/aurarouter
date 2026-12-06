"""
AuraGrid manifest management for AuraRouter.

Builds AppManifest-compatible dicts matching auragrid-api app.manifest.schema.json:
  AppManifest -> MasDefinition -> PythonMasConfig (camelCase keys)
"""

import json
from pathlib import Path
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger('aurarouter.auragrid.manifest')


def _get_version() -> str:
    """Read version from package metadata, fallback to pyproject.toml, then default."""
    try:
        from importlib.metadata import version
        return version("aurarouter")
    except Exception as ex:  # noqa: F841
        logger.debug("auragrid.manifest._get_version_error", exc_info=True)
    try:
        import tomllib
        pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
        if pyproject.exists():
            with open(pyproject, "rb") as f:
                data = tomllib.load(f)
            return data.get("project", {}).get("version", "0.6.0")
    except Exception as ex:  # noqa: F841
        logger.debug("auragrid.manifest._get_version_error", exc_info=True)
    return "0.6.0"


class ManifestBuilder:
    """Build AuraGrid AppManifest dicts for AuraRouter.

    Output conforms to auragrid-api/schemas/app.manifest.schema.json (camelCase):
    - appId, name, version, description
    - services: list of MasDefinition (masId, displayName, mode, runtime, pythonConfig)
    """

    def __init__(
        self,
        app_id: str = "aurarouter-v2",
        name: str = "AuraRouter",
        version: Optional[str] = None,
    ):
        self.app_id = app_id
        self.name = name
        self.version = version or _get_version()
        self.services: List[Dict[str, Any]] = []

    def add_service(
        self,
        mas_id: str,
        display_name: str,
        mode: str = "Distributed",
        script_path: str = "src/aurarouter/__main__.py",
        arguments: str = "--config auraconfig.yaml",
        managed_venv: Optional[str] = None,
        managed_venv_name: Optional[str] = None,
        requirements_file: str = "requirements.txt",
    ) -> "ManifestBuilder":
        """Add a MAS service definition."""
        venv = managed_venv or managed_venv_name or "aurarouter"
        self.services.append({
            "masId": mas_id,
            "displayName": display_name,
            "mode": mode,
            "runtime": "Python",
            "pythonConfig": {
                "scriptPath": script_path,
                "arguments": arguments,
                "workingDirectory": ".",
                "managedVenv": venv,
                "requirementsFile": requirements_file,
            },
        })
        return self

    def build(self) -> Dict[str, Any]:
        """Build the AppManifest dictionary conforming to app.manifest.schema.json."""
        return {
            "appId": self.app_id,
            "name": self.name,
            "version": self.version,
            "description": "Multi-model routing fabric for local and cloud LLMs",
            "isDefault": True,
            "services": self.services,
            "guiEntryPoints": [],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize manifest to JSON."""
        return json.dumps(self.build(), indent=indent)

    def save(self, path: Path) -> None:
        """Save manifest to file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.to_json())


def create_default_manifest() -> Dict[str, Any]:
    """
    Create the default AuraRouter manifest for AuraGrid.

    Returns:
        AppManifest dictionary matching C# schema.
    """
    builder = ManifestBuilder()
    builder.add_service(
        mas_id="aurarouter-node",
        display_name="AuraRouter Inference Node",
        mode="Distributed",
    )
    return builder.build()

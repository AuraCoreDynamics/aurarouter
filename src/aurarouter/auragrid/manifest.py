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
    except Exception:
        logger.debug("auragrid.manifest._get_version_error", exc_info=True)
    try:
        import tomllib
        pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
        if pyproject.exists():
            with open(pyproject, "rb") as f:
                data = tomllib.load(f)
            return data.get("project", {}).get("version", "0.7.0")
    except Exception:
        logger.debug("auragrid.manifest._get_version_error", exc_info=True)
    return "0.7.0"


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
        script_path: Optional[str] = None,
        arguments: str = "-m aurarouter.auragrid.mas_host",
        managed_venv: Optional[str] = None,
        managed_venv_name: Optional[str] = None,
        requirements_file: str = "requirements.txt",
    ) -> "ManifestBuilder":
        """Add a MAS service definition."""
        venv = managed_venv or managed_venv_name or "aurarouter"
        python_config: Dict[str, Any] = {
            "pythonExecutable": "python",
            "arguments": arguments,
            "workingDirectory": ".",
            "managedVenv": venv,
            "requirementsFile": requirements_file,
        }
        if script_path:
            python_config["scriptPath"] = script_path
        self.services.append({
            "masId": mas_id,
            "displayName": display_name,
            "mode": mode,
            "runtime": "Python",
            "pythonConfig": python_config,
        })
        return self

    def build(self) -> Dict[str, Any]:
        """Build the AppManifest dictionary conforming to app.manifest.schema.json."""
        return {
            "appId": self.app_id,
            "name": self.name,
            "version": self.version,
            "description": "Multi-model routing fabric for local and cloud LLMs",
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

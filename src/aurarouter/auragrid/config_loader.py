"""
Configuration loader for AuraRouter on AuraGrid.

Merges configuration from multiple sources (lowest to highest precedence):
1. Base local auraconfig.yaml file
2. Shared AuraGrid cell config (ICellConfiguration["aurarouter"]) / manifest_metadata
3. Node-local overlay file (auraconfig.local.yaml or AURACORE_ROUTER_LOCAL_CONFIG)
   and per-node cell key (ICellConfiguration["aurarouter/nodes/<node_id>"])
4. Environment variables (AURAROUTER_*, highest priority)
"""

import asyncio
import copy
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import yaml

from aurarouter._logging import get_logger
from aurarouter.config import ConfigLoader as AuraRouterConfigLoader

logger = get_logger("AuraRouter.ConfigLoader")


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *override* into a copy of *base* without mutating inputs."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _strip_overlay_keys(
    shared_value: Any,
    overlay_value: Any,
    existing_shared: Any = None,
) -> Any:
    """Remove keys that exist only in *overlay_value* from *shared_value*."""
    if not isinstance(shared_value, dict) or not isinstance(overlay_value, dict):
        return shared_value
    existing_dict = existing_shared if isinstance(existing_shared, dict) else {}
    cleaned: Dict[str, Any] = {}
    for key, val in shared_value.items():
        if key in overlay_value and key not in existing_dict:
            continue
        if isinstance(val, dict) and isinstance(overlay_value.get(key), dict):
            cleaned[key] = _strip_overlay_keys(
                val, overlay_value[key], existing_dict.get(key)
            )
        else:
            cleaned[key] = val
    return cleaned


class ConfigLoader:
    """Loads aurarouter configuration merged from multiple sources."""

    def __init__(
        self,
        manifest_metadata: Optional[Dict[str, Any]] = None,
        config_file_path: Optional[Path] = None,
        allow_missing: bool = False,
        cell_config: Optional[Any] = None,
        local_config_path: Optional[Path] = None,
        node_id: Optional[str] = None,
    ):
        """
        Initialize config loader.

        Args:
            manifest_metadata: Shared configuration from AuraGrid / cell config
            config_file_path: Path to base auraconfig.yaml file
            allow_missing: If True, don't fail if config not found
            cell_config: Optional injected auragrid.AsyncCellConfiguration instance
            local_config_path: Optional path to node-local overlay YAML file
            node_id: Optional AuraGrid node ID (defaults to AURAGRID_NODE_ID env var)
        """
        self.manifest_metadata = manifest_metadata or {}
        self.config_file_path = config_file_path
        self.local_config_path = local_config_path
        self.allow_missing = allow_missing
        self._node_id: Optional[str] = node_id if node_id is not None else os.environ.get("AURAGRID_NODE_ID")
        self._cell_config: Optional[Any] = cell_config
        self._node_overlay_metadata: Dict[str, Any] = {}
        self._watch_task: Optional[asyncio.Task] = None
        self._current_loader: Optional[AuraRouterConfigLoader] = None
        self._grid_config_available: bool = False

    def _node_cell_key(self) -> Optional[str]:
        if self._node_id and self._node_id != "unknown":
            return f"aurarouter/nodes/{self._node_id}"
        return None

    def _resolve_local_overlay_path(
        self, base_config_path: Optional[Path] = None
    ) -> Optional[Path]:
        """Resolve the node-local overlay YAML path if configured or present."""
        if self.local_config_path is not None:
            p = Path(self.local_config_path)
            return p if p.is_file() else None
        env_local = os.environ.get("AURACORE_ROUTER_LOCAL_CONFIG")
        if env_local:
            p = Path(env_local)
            return p if p.is_file() else None
        candidate_base = base_config_path or self.config_file_path
        if candidate_base is not None:
            sibling = Path(candidate_base).with_name("auraconfig.local.yaml")
            if sibling.is_file():
                return sibling
        return None

    def _read_local_overlay_file(
        self, base_config_path: Optional[Path] = None
    ) -> Dict[str, Any]:
        """Load node-local overlay YAML file if present."""
        overlay_path = self._resolve_local_overlay_path(base_config_path)
        if overlay_path is None:
            return {}
        try:
            with open(overlay_path, "r") as f:
                data = yaml.safe_load(f) or {}
            if isinstance(data, dict):
                logger.info(f"Loaded node-local overlay from: {overlay_path}")
                return data
            logger.warning(f"Node-local overlay at {overlay_path} is not a mapping; ignoring")
        except Exception as exc:
            logger.warning(f"Failed to read node-local overlay {overlay_path}: {exc}")
        return {}

    def _get_effective_node_overlay(
        self, base_config_path: Optional[Path] = None
    ) -> Dict[str, Any]:
        """Combine node-local overlay file and per-node cell config overlay."""
        file_overlay = self._read_local_overlay_file(base_config_path)
        if self._node_overlay_metadata:
            return _deep_merge(file_overlay, self._node_overlay_metadata)
        return file_overlay

    def load(self) -> AuraRouterConfigLoader:
        """
        Load configuration with proper precedence.

        Precedence (highest to lowest):
        1. Environment variables (AURAROUTER_*)
        2. Node-local overlay (aurarouter/nodes/<node_id> cell key, then
           auraconfig.local.yaml / AURACORE_ROUTER_LOCAL_CONFIG)
        3. Shared cell config / manifest metadata from AuraGrid
        4. Base local auraconfig.yaml file
        5. Built-in defaults

        Returns:
            AuraRouterConfigLoader instance ready for ComputeFabric initialization
        """
        try:
            loader = AuraRouterConfigLoader(
                config_path=str(self.config_file_path) if self.config_file_path else None,
                allow_missing=False,
            )
        except FileNotFoundError:
            if not self.allow_missing:
                raise
            loader = AuraRouterConfigLoader(allow_missing=True)

        if not hasattr(loader, "config") or not isinstance(loader.config, dict):
            loader.config = {}

        # Apply shared cell / manifest metadata overrides (deep merge)
        self._apply_manifest_overrides(loader)

        # Apply node-local overlay (file + per-node cell key)
        base_path = getattr(loader, "config_path", None) or self.config_file_path
        node_overlay = self._get_effective_node_overlay(base_path)
        if node_overlay:
            loader.config = _deep_merge(loader.config, node_overlay)

        # Apply environment variable overrides (highest precedence)
        self._apply_env_overrides(loader)

        self._current_loader = loader
        return loader

    def _apply_env_overrides(self, loader: AuraRouterConfigLoader) -> None:
        """Apply environment variable overrides to config."""
        prefix = "AURAROUTER_"

        if not hasattr(loader, "config"):
            loader.config = {}

        for key, value in os.environ.items():
            if key.startswith(prefix):
                config_key = key[len(prefix):].lower()

                # Handle nested keys with __ separator
                # e.g., AURAROUTER_MODELS__LOCAL_QWEN__ENDPOINT
                if "__" in config_key:
                    self._set_nested_value(loader.config, config_key.split("__"), value)
                else:
                    loader.config[config_key] = value

    def _apply_manifest_overrides(self, loader: AuraRouterConfigLoader) -> None:
        """Deep-merge AuraGrid shared cell / manifest metadata overrides."""
        if not hasattr(loader, "config"):
            loader.config = {}

        filtered = {k: v for k, v in self.manifest_metadata.items() if v is not None}
        if filtered:
            loader.config = _deep_merge(loader.config, filtered)

    @staticmethod
    def _set_nested_value(d: Dict[str, Any], keys: list, value: Any) -> None:
        """Set a nested value in a dictionary using a list of keys."""
        for key in keys[:-1]:
            if key not in d or not isinstance(d[key], dict):
                d[key] = {}
            d = d[key]
        d[keys[-1]] = value

    async def _load_node_cell_overlay(self, cell_config: Any) -> None:
        """Refresh per-node cell overlay from ``aurarouter/nodes/<node_id>``."""
        node_key = self._node_cell_key()
        if not node_key:
            return
        get_fn = getattr(cell_config, "get", None)
        if not callable(get_fn):
            return
        try:
            data = await get_fn(node_key)
            if isinstance(data, dict):
                self._node_overlay_metadata = copy.deepcopy(data)
                logger.debug("Loaded per-node cell overlay from '%s'", node_key)
        except Exception as exc:
            logger.debug("Unable to read per-node cell overlay '%s': %s", node_key, exc)

    def subscribe_to_config_changes(
        self, callback: Callable[[AuraRouterConfigLoader], None]
    ) -> None:
        """
        Subscribe to runtime configuration changes from AuraGrid.

        When configuration changes are detected, the callback will be invoked
        with a newly created AuraRouterConfigLoader instance containing the
        updated configuration.
        """
        if self._cell_config is not None:
            self._grid_config_available = True
        else:
            try:
                from auragrid import AsyncCellConfiguration, AsyncGridContext, IpcOptions

                _ = AsyncCellConfiguration  # verify symbol availability
                if os.environ.get("AURAGRID_IPC_PORT") and os.environ.get("AURAGRID_IPC_TOKEN"):
                    ctx = AsyncGridContext(IpcOptions.from_env())
                    self._cell_config = ctx.cell_config
                    self._grid_config_available = True
                else:
                    logger.debug(
                        "AuraGrid IPC env vars not set — running config loader in standalone mode."
                    )
                    self._grid_config_available = False
                    return
            except ImportError:
                logger.warning(
                    "AuraGrid SDK not found — running in standalone mode. "
                    "Grid config subscription will not be available."
                )
                self._grid_config_available = False
                return

        if self._watch_task is None:
            self._watch_task = asyncio.create_task(self._watch_config_changes(callback))
            logger.info("Subscribed to AuraGrid config changes")

    async def _watch_config_changes(
        self, callback: Callable[[AuraRouterConfigLoader], None]
    ) -> None:
        """
        Watch for configuration changes from AuraGrid cell config.

        Watches the shared ``aurarouter`` key, refreshes any per-node overlay at
        ``aurarouter/nodes/<node_id>``, deep-merges preserving node-local overrides,
        reloads the config loader, and invokes *callback*.
        """
        try:
            cell_config = self._cell_config
            if cell_config is None:
                from auragrid import AsyncGridContext, IpcOptions

                cell_config = AsyncGridContext(IpcOptions.from_env()).cell_config

            await self._load_node_cell_overlay(cell_config)
            logger.info("Watching AuraGrid cell config for 'aurarouter' changes")

            async for change in cell_config.watch("aurarouter"):
                if not isinstance(change, dict):
                    continue
                logger.debug(f"Config change detected: {list(change.keys())}")

                await self._load_node_cell_overlay(cell_config)

                # Deep-merge incoming shared change into manifest_metadata
                self.manifest_metadata = _deep_merge(self.manifest_metadata, change)

                for key, value in change.items():
                    self._apply_config_change(key, value)

                # Reload full precedence stack (base -> shared -> node overlay -> env)
                new_loader = self.load()
                callback(new_loader)
                logger.info("Config reloaded and callback invoked")

        except ImportError:
            logger.warning(
                "AuraGrid SDK not found — running in standalone mode. "
                "Grid config watch loop will not be available."
            )
        except asyncio.CancelledError:
            logger.debug("Config watch task cancelled")
            raise
        except Exception as e:
            logger.error(f"Error watching config changes: {e}", exc_info=True)

    def _apply_config_change(self, key: str, value: Any) -> None:
        """
        Apply an individual shared config change while preserving node-local overlays.
        """
        if not self._current_loader or not hasattr(self._current_loader, "config"):
            return

        config = self._current_loader.config

        if key == "endpoint":
            logger.info(f"Updating default endpoint to: {value}")
            if "models" in config:
                for model_config in config.get("models", {}).values():
                    if isinstance(model_config, dict) and "endpoint" not in model_config:
                        model_config["endpoint"] = value

        elif key == "enable_role" or key == "disable_role":
            role = value
            enabled = key == "enable_role"
            logger.info(f"{'Enabling' if enabled else 'Disabling'} role: {role}")
            if "roles" in config and role in config["roles"] and isinstance(config["roles"][role], dict):
                config["roles"][role]["enabled"] = enabled

        elif key == "fallback_chain":
            logger.info(f"Updating fallback chain: {value}")
            config["fallback_chain"] = value

        elif isinstance(value, dict) and isinstance(config.get(key), dict):
            # Deep-merge structured sections (models, grid, rate_limits, etc.)
            logger.info(f"Deep-merging '{key}' configuration")
            config[key] = _deep_merge(config[key], value)

        else:
            logger.debug(f"Applying generic config change: {key}")
            config[key] = copy.deepcopy(value)

        # Re-apply node-local overlay and env vars so shared updates cannot wipe node-local entries
        base_path = getattr(self._current_loader, "config_path", None) or self.config_file_path
        node_overlay = self._get_effective_node_overlay(base_path)
        if node_overlay:
            self._current_loader.config = _deep_merge(self._current_loader.config, node_overlay)
        self._apply_env_overrides(self._current_loader)

    async def save_config_change(
        self,
        key: str,
        value: Any,
        *,
        scope: str = "shared",
        include_node_overlay: bool = False,
    ) -> None:
        """
        Persist a configuration change.

        When ``scope="shared"`` (default), writes to the shared ``aurarouter`` cell
        key and strips node-local-only overlay entries unless
        ``include_node_overlay=True``. When ``scope="node"``, writes to
        ``aurarouter/nodes/<node_id>``.
        """
        if self._grid_config_available:
            try:
                cell_config = self._cell_config
                if cell_config is None:
                    from auragrid import AsyncGridContext, IpcOptions

                    cell_config = AsyncGridContext(IpcOptions.from_env()).cell_config

                target_key = "aurarouter"
                if scope == "node":
                    node_key = self._node_cell_key()
                    if not node_key:
                        raise ValueError("Cannot save node-scoped config without AURAGRID_NODE_ID")
                    target_key = node_key

                existing = await cell_config.get(target_key)
                merged = dict(existing) if isinstance(existing, dict) else {}

                value_to_save = value
                if scope == "shared" and not include_node_overlay and isinstance(value, dict):
                    base_path = (
                        getattr(self._current_loader, "config_path", None)
                        if self._current_loader
                        else self.config_file_path
                    )
                    node_overlay = self._get_effective_node_overlay(base_path)
                    if key in node_overlay:
                        value_to_save = _strip_overlay_keys(
                            value, node_overlay[key], merged.get(key)
                        )

                merged[key] = value_to_save
                await cell_config.set(target_key, merged)
                logger.info(f"Pushed config change for '{key}' to AuraGrid cell key '{target_key}'.")
                return
            except Exception as e:
                logger.error(f"Failed to push config change to AuraGrid: {e}")
                # Fallback to local save if push fails

        if self._current_loader:
            self._current_loader.config[key] = value
            try:
                self._current_loader.save()
                logger.info(f"Saved config change for '{key}' locally.")
            except Exception as e:
                logger.error(f"Failed to save config change locally: {e}")
        else:
            logger.warning("No current_loader available to save config.")

    def unsubscribe(self) -> None:
        """
        Unsubscribe from configuration changes and cancel watch task.

        This method is safe to call multiple times.
        """
        if self._watch_task is not None:
            logger.info("Unsubscribing from config changes")
            self._watch_task.cancel()
            
            # Wait for cancellation to complete
            try:
                # Try to await the task if we're in an async context
                # If not, we just cancel it and move on
                asyncio.get_running_loop()
                # We're inside a running loop — schedule cleanup
                asyncio.create_task(self._await_cancellation())
            except RuntimeError:
                # No running event loop — safe to use asyncio.run
                try:
                    asyncio.run(self._await_cancellation())
                except RuntimeError:
                    pass  # No event loop available at all, just cancel
            
            self._watch_task = None
            logger.debug("Config watch task cancelled")

    async def _await_cancellation(self) -> None:
        """Helper to await task cancellation and suppress CancelledError."""
        if self._watch_task is not None:
            try:
                await self._watch_task
            except asyncio.CancelledError:
                pass  # Expected on cancellation

    def close(self) -> None:
        """
        Close the config loader and cancel any active watch tasks.

        Should be called during shutdown to cleanup resources.
        """
        self.unsubscribe()

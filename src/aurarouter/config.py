from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import yaml

from aurarouter._logging import get_logger

if TYPE_CHECKING:
    from aurarouter.intent_registry import IntentRegistry

logger = get_logger("AuraRouter.Config")


def _default_config_path() -> Path:
    return Path.home() / ".auracore" / "aurarouter" / "auraconfig.yaml"


class ConfigLoader:
    """Finds, loads, mutates, and persists auraconfig.yaml.

    Read path (existing behaviour):
        Searches --config, AURACORE_ROUTER_CONFIG env var, then
        ~/.auracore/aurarouter/auraconfig.yaml.

    Write path (new):
        ``set_model``, ``remove_model``, ``set_role_chain``, ``remove_role``
        mutate the in-memory config.  ``save()`` atomically writes it back.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        allow_missing: bool = False,
    ):
        self._config_path: Optional[Path] = None

        if allow_missing:
            self.config: dict = {}
            return

        resolved = self._find_config(config_path)

        if not resolved:
            searched: list[str] = []
            if config_path:
                searched.append(
                    f"  - Command line (--config): {Path(config_path).resolve()}"
                )
            env_path = os.environ.get("AURACORE_ROUTER_CONFIG")
            if env_path:
                searched.append(
                    f"  - Environment variable (AURACORE_ROUTER_CONFIG): "
                    f"{Path(env_path).resolve()}"
                )
            searched.append(
                f"  - User home directory: {_default_config_path()}"
            )
            raise FileNotFoundError(
                "Could not find 'auraconfig.yaml'. "
                "Searched in the following locations:\n" + "\n".join(searched)
            )

        self._config_path = resolved
        with open(resolved, "r") as f:
            self.config = yaml.safe_load(f) or {}
        logger.info(f"Loaded configuration from: {resolved.resolve()}")
        self._load_ephemeral_catalog()
        self.validate_routing_sections()

    def validate_routing_sections(self):
        """Run warn-only schema validation over v2.1/v2.2 routing sections."""
        from aurarouter.routing_schema import validate_v2_routing_config

        res = validate_v2_routing_config(self.config)
        for err in res.errors:
            logger.warning("routing config error: %s", err)
        for warn in res.warnings:
            logger.warning("routing config warning: %s", warn)
        return res

    def _load_ephemeral_catalog(self) -> None:
        """Scan Python entry points for artifacts and inject them into the in-memory config."""
        self.config.setdefault("catalog", {})
        try:
            from importlib.metadata import entry_points
            try:
                eps = entry_points(group="aurarouter.catalog.artifacts")
            except TypeError:
                eps = entry_points().get("aurarouter.catalog.artifacts", [])
            
            for ep in eps:
                try:
                    # Expect the entry point to return a dict representing a CatalogArtifact
                    artifact_data = ep.load()()
                    artifact_id = ep.name
                    if artifact_id not in self.config["catalog"]:
                        self.config["catalog"][artifact_id] = artifact_data
                        logger.debug(f"Discovered artifact '{artifact_id}' via entry point.")
                except Exception as e:
                    logger.warning(f"Failed to load artifact from entry point {ep.name}: {e}")
        except Exception as e:
            logger.debug(f"Failed to scan entry points for artifacts: {e}")

    # ------------------------------------------------------------------
    # Config discovery
    # ------------------------------------------------------------------

    def _find_config(self, config_path: Optional[str]) -> Optional[Path]:
        """Search for auraconfig.yaml in priority order."""
        # 1. Explicit --config argument
        if config_path:
            p = Path(config_path)
            logger.info(f"Attempting config from --config: {p.resolve()}")
            if p.is_file():
                return p
            logger.warning(f"Config not found at --config path: {p.resolve()}")

        # 2. AURACORE_ROUTER_CONFIG environment variable
        env = os.environ.get("AURACORE_ROUTER_CONFIG")
        if env:
            p = Path(env)
            logger.info(f"Attempting config from env var: {p.resolve()}")
            if p.is_file():
                return p
            logger.warning(f"Config not found at env var path: {p.resolve()}")

        # 3. User home directory
        home = _default_config_path()
        logger.info(f"Attempting config from home dir: {home.resolve()}")
        if home.is_file():
            return home

        return None

    @property
    def config_path(self) -> Optional[Path]:
        """The resolved path the config was loaded from (or will save to)."""
        return self._config_path

    # ------------------------------------------------------------------
    # Read accessors
    # ------------------------------------------------------------------

    def get_role_chain(self, role: str) -> list[str]:
        """Get model chain for a role. Supports both flat list and nested dict formats.

        Returns a copy so callers cannot mutate internal state.
        """
        role_config = self.config.get("roles", {}).get(role, [])

        # Handle nested dict format (supports both 'chain' and 'models' keys)
        if isinstance(role_config, dict):
            raw_chain = list(role_config.get("chain", role_config.get("models", [])))
        else:
            # Handle flat list format (auraconfig.yaml style)
            raw_chain = list(role_config)

        # TG4.1: Validate models exist
        valid_chain = []
        configured_models = self.config.get("models", {})
        for model_id in raw_chain:
            if model_id in configured_models:
                valid_chain.append(model_id)
            else:
                logger.warning("get_role_chain_model_not_found role=%s model_id=%s", role, model_id)

        return valid_chain

    def get_model_config(self, model_id: str) -> dict:
        """Return a copy of the model config dict."""
        return dict(self.config.get("models", {}).get(model_id, {}))

    def get_role_allowed_mcp_tools(self, role: str) -> list[str] | None:
        """Return allowed MCP tools for a role, if explicitly set."""
        role_config = self.config.get("roles", {}).get(role, [])
        if isinstance(role_config, dict):
            return role_config.get("allowed_mcp_tools")
        return None

    def get_model_allowed_mcp_tools(self, model_id: str) -> list[str] | None:
        """Return allowed MCP tools for a model, if explicitly set."""
        model_cfg = self.config.get("models", {}).get(model_id, {})
        return model_cfg.get("allowed_mcp_tools")

    def get_provider_allowed_data_categories(self, provider_name: str) -> list[str]:
        """Return allowed data categories for a provider instance."""
        catalog = self.config.get("provider_catalog", {})
        
        # Check manual entries
        for entry in catalog.get("manual", []):
            if entry.get("name") == provider_name:
                return entry.get("allowed_data_categories", [])
                
        # If we have other catalog sources, we'd check them here
        return []

    def get_role_execution_mode(self, role: str) -> str | None:
        """Return the default execution mode configured for a role, if set."""
        role_config = self.config.get("roles", {}).get(role, [])
        if isinstance(role_config, dict):
            return role_config.get("execution_mode")
        return None

    def get_default_execution_mode(self) -> str:
        """Return global default execution mode (standard, speculative, monologue)."""
        return self.config.get("system", {}).get("execution_mode", "standard")

    def get_model_allowed_data_categories(self, model_id: str) -> list[str]:
        """Return allowed data categories for a model, inheriting from its provider if not explicitly overridden."""
        model_cfg = self.config.get("models", {}).get(model_id, {})
        if "allowed_data_categories" in model_cfg:
            return model_cfg["allowed_data_categories"]
            
        provider_name = model_cfg.get("provider")
        if provider_name:
            provider_cats = self.get_provider_allowed_data_categories(provider_name)
            if provider_cats:
                return provider_cats
        
        # If hosting_tier is on-prem or provider is a local inference engine, default to sovereign-capable
        tier = model_cfg.get("hosting_tier")
        from aurarouter.savings.pricing import is_cloud_tier
        if not is_cloud_tier(tier, provider_name or "", endpoint=model_cfg.get("endpoint")):
            return ["*"]
            
        return ["GENERAL"]

    def get_mcp_tool_allowed_data_categories(self, tool_name: str) -> list[str]:
        """Return allowed data categories for a specific MCP tool or catalog service.

        Resolution priority:
        1. ``mcp_tools.<tool_name>.allowed_data_categories``
        2. ``mcp.tools.<tool_name>.allowed_data_categories``
        3. ``mcp_servers.<server>.tools.<tool_name>.allowed_data_categories``
           (or inheriting ``mcp_servers.<server>.allowed_data_categories``)
        4. ``catalog.<service_or_tool>.allowed_data_categories``
        """
        if not tool_name:
            return []

        mcp_tools = self.config.get("mcp_tools", {})
        if isinstance(mcp_tools, dict):
            tool_cfg = mcp_tools.get(tool_name)
            if isinstance(tool_cfg, dict) and "allowed_data_categories" in tool_cfg:
                cats = tool_cfg.get("allowed_data_categories")
                return [str(c) for c in cats] if isinstance(cats, list) else []

        mcp_section = self.config.get("mcp", {})
        if isinstance(mcp_section, dict):
            nested_tools = mcp_section.get("tools", {})
            if isinstance(nested_tools, dict):
                nested_cfg = nested_tools.get(tool_name)
                if isinstance(nested_cfg, dict) and "allowed_data_categories" in nested_cfg:
                    cats = nested_cfg.get("allowed_data_categories")
                    return [str(c) for c in cats] if isinstance(cats, list) else []

        mcp_servers = self.config.get("mcp_servers", {})
        if isinstance(mcp_servers, dict):
            for server_name, server_cfg in mcp_servers.items():
                if not isinstance(server_cfg, dict):
                    continue
                bare_tool = tool_name
                has_server_prefix = False
                for sep in (".", "/", ":"):
                    prefix = f"{server_name}{sep}"
                    if tool_name.startswith(prefix):
                        bare_tool = tool_name[len(prefix):]
                        has_server_prefix = True
                        break

                srv_tools = server_cfg.get("tools")
                if isinstance(srv_tools, dict):
                    for candidate in (tool_name, bare_tool):
                        t_entry = srv_tools.get(candidate)
                        if isinstance(t_entry, dict) and "allowed_data_categories" in t_entry:
                            cats = t_entry.get("allowed_data_categories")
                            return [str(c) for c in cats] if isinstance(cats, list) else []
                    if (
                        tool_name in srv_tools or bare_tool in srv_tools
                    ) and "allowed_data_categories" in server_cfg:
                        cats = server_cfg.get("allowed_data_categories")
                        return [str(c) for c in cats] if isinstance(cats, list) else []
                elif isinstance(srv_tools, list) and (
                    tool_name in srv_tools or bare_tool in srv_tools
                ):
                    if "allowed_data_categories" in server_cfg:
                        cats = server_cfg.get("allowed_data_categories")
                        return [str(c) for c in cats] if isinstance(cats, list) else []

                if (
                    tool_name == server_name or has_server_prefix
                ) and "allowed_data_categories" in server_cfg:
                    cats = server_cfg.get("allowed_data_categories")
                    return [str(c) for c in cats] if isinstance(cats, list) else []

        catalog = self.config.get("catalog", {})
        if isinstance(catalog, dict):
            direct_entry = catalog.get(tool_name)
            if isinstance(direct_entry, dict) and "allowed_data_categories" in direct_entry:
                cats = direct_entry.get("allowed_data_categories")
                return [str(c) for c in cats] if isinstance(cats, list) else []
            for srv_id, srv_entry in catalog.items():
                if not isinstance(srv_entry, dict) or "allowed_data_categories" not in srv_entry:
                    continue
                if any(tool_name.startswith(f"{srv_id}{sep}") for sep in (".", "/", ":")):
                    cats = srv_entry.get("allowed_data_categories")
                    return [str(c) for c in cats] if isinstance(cats, list) else []

        return []

    def get_all_model_ids(self) -> list[str]:
        """Return all configured model IDs."""
        return list(self.config.get("models", {}).keys())

    def get_all_roles(self) -> list[str]:
        """Return all configured role names."""
        return list(self.config.get("roles", {}).keys())

    # ------------------------------------------------------------------
    # Provider catalog accessors
    # ------------------------------------------------------------------

    def get_catalog_manual_entries(self) -> list[dict]:
        """Return manually configured provider catalog entries.

        Reads from ``provider_catalog.manual`` in the config::

            provider_catalog:
              manual:
                - name: gemini
                  endpoint: http://localhost:9001
                  auto_start: true
        """
        return self.config.get("provider_catalog", {}).get("manual", [])

    def add_catalog_manual_entry(
        self,
        name: str,
        endpoint: str,
        auto_start: bool = False,
    ) -> None:
        """Add a manual provider entry to the catalog config."""
        catalog = self.config.setdefault("provider_catalog", {})
        manual: list[dict] = catalog.setdefault("manual", [])

        # Update existing entry if name matches
        for entry in manual:
            if entry.get("name") == name:
                entry["endpoint"] = endpoint
                entry["auto_start"] = auto_start
                return

        manual.append({
            "name": name,
            "endpoint": endpoint,
            "auto_start": auto_start,
        })

    def remove_catalog_manual_entry(self, name: str) -> bool:
        """Remove a manual provider entry by name. Returns True if found."""
        manual = self.config.get("provider_catalog", {}).get("manual", [])
        for i, entry in enumerate(manual):
            if entry.get("name") == name:
                manual.pop(i)
                return True
        return False

    def get_catalog_auto_start_entrypoints(self) -> bool:
        """Whether to auto-start entry-point providers on server boot."""
        return self.config.get("provider_catalog", {}).get(
            "auto_start_entrypoints", True
        )

    def get_max_review_iterations(self) -> int:
        """Return max_review_iterations from execution config, default 3."""
        return self.config.get("execution", {}).get("max_review_iterations", 3)

    def get_max_plan_steps(self) -> int:
        """Return max_plan_steps from execution config (clamped >= 1, default 5)."""
        exec_cfg = self.config.get("execution", {})
        raw = exec_cfg.get("max_plan_steps", 5) if isinstance(exec_cfg, dict) else 5
        if isinstance(raw, bool):
            return 5
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            return 5

    def get_max_session_continuations(self) -> int:
        """Return max_session_continuations from execution config (clamped [0, 10], default 2)."""
        exec_cfg = self.config.get("execution", {})
        raw = exec_cfg.get("max_session_continuations", 2) if isinstance(exec_cfg, dict) else 2
        if isinstance(raw, bool):
            return 2
        try:
            return max(0, min(10, int(raw)))
        except (TypeError, ValueError):
            return 2

    def get_broadcast_timeout(self) -> float:
        """Return broker broadcast timeout from execution config, default 10.0."""
        return float(
            self.config.get("execution", {}).get("broadcast_timeout", 10.0)
        )

    @property
    def event_reporter_max_workers(self) -> int:
        """Max worker threads for the EventReporter pool (default 8)."""
        return int(self.config.get("event_reporter_max_workers", 8))

    @property
    def event_reporter_max_queue_depth(self) -> int:
        """Max in-flight + pending events before dropping (default 256)."""
        return int(self.config.get("event_reporter_max_queue_depth", 256))

    def get_model_hosting_tier(self, model_id: str) -> str | None:
        """Return the hosting_tier for a model, or None if not set."""
        model_cfg = self.config.get("models", {}).get(model_id, {})
        return model_cfg.get("hosting_tier")

    # ------------------------------------------------------------------
    # Mutation methods
    # ------------------------------------------------------------------

    def set_model(self, model_id: str, model_config: dict) -> None:
        """Add or update a model definition."""
        if "models" not in self.config:
            self.config["models"] = {}
        self.config["models"][model_id] = model_config

    def remove_model(self, model_id: str) -> bool:
        """Remove a model definition. Returns True if it existed."""
        models = self.config.get("models", {})
        if model_id in models:
            del models[model_id]
            return True
        return False

    def set_role_chain(self, role: str, chain: list[str]) -> None:
        """Set the model chain for a role (flat list format)."""
        if "roles" not in self.config:
            self.config["roles"] = {}
        self.config["roles"][role] = chain

    def remove_role(self, role: str) -> bool:
        """Remove a role. Returns True if it existed."""
        roles = self.config.get("roles", {})
        if role in roles:
            del roles[role]
            return True
        return False

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[Path] = None) -> Path:
        """Atomically write the current config to YAML.

        Parameters
        ----------
        path:
            Target file.  Defaults to the path the config was originally
            loaded from, or ``~/.auracore/aurarouter/auraconfig.yaml``.

        Returns
        -------
        The path the file was written to.
        """
        target = path or self._config_path or _default_config_path()
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Atomic write: write to temp file in same directory, then rename
        fd, tmp_path = tempfile.mkstemp(
            dir=str(target.parent), suffix=".yaml.tmp"
        )
        try:
            with os.fdopen(fd, "w") as f:
                yaml.dump(
                    self.config,
                    f,
                    default_flow_style=False,
                    sort_keys=False,
                    allow_unicode=True,
                )
            os.replace(tmp_path, str(target))
        except BaseException:
            # Clean up temp file on failure
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        self._config_path = target
        logger.info(f"Configuration saved to: {target}")
        return target

    def to_yaml(self) -> str:
        """Return the current config as a YAML string (for preview)."""
        return yaml.dump(
            self.config,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )

    # ------------------------------------------------------------------
    # Savings / triage / sessions / grid config accessors
    # ------------------------------------------------------------------

    def add_triage_rule(
        self, max_complexity: int, preferred_role: str, description: str = ""
    ) -> dict:
        """Add a triage rule to auraconfig.yaml and save."""
        savings = self.config.setdefault("savings", {})
        triage = savings.setdefault("triage", {})
        rules = triage.setdefault("rules", [])
        rule = {
            "max_complexity": int(max_complexity),
            "preferred_role": str(preferred_role),
            "description": str(description),
        }
        rules.append(rule)
        self.save()
        return rule

    def is_savings_enabled(self) -> bool:
        """Whether the savings subsystem is enabled (opt-out design, defaults to True)."""
        return self.config.get("savings", {}).get("enabled", True)

    def get_savings_config(self) -> dict:
        """Return the savings config section."""
        return self.config.get("savings", {})

    def get_pricing_overrides(self) -> dict:
        """Return per-model pricing overrides from savings config."""
        return self.config.get("savings", {}).get("pricing_overrides", {})

    def get_model_pricing(self, model_id: str) -> tuple:
        """Return pricing config for a specific model as (input_per_million, output_per_million).

        Returns (None, None) if no pricing is configured.
        """
        model_cfg = self.get_model_config(model_id)
        inp = model_cfg.get("cost_per_1m_input")
        out = model_cfg.get("cost_per_1m_output")
        return (inp, out)

    def get_model_cache_pricing(self, model_id: str) -> tuple[float | None, float | None]:
        """Return asymmetric prompt-cache pricing as (cache_read_per_million, cache_write_per_million)."""
        model_cfg = self.get_model_config(model_id)
        cache_read = model_cfg.get("cost_per_1m_cache_read")
        cache_write = model_cfg.get("cost_per_1m_cache_write")
        return (cache_read, cache_write)

    def get_privacy_config(self) -> dict:
        """Return privacy config from savings."""
        return self.config.get("savings", {}).get("privacy", {})

    def get_budget_config(self) -> dict:
        """Return budget config from savings."""
        return self.config.get("savings", {}).get("budget", {})

    def get_triage_config(self) -> dict:
        """Return triage config from savings."""
        return self.config.get("savings", {}).get("triage", {})

    def get_feedback_config(self) -> dict:
        """Return the feedback config from savings."""
        return self.config.get("savings", {}).get("feedback", {})

    def is_feedback_enabled(self) -> bool:
        """Whether routing feedback recording is enabled."""
        return self.get_feedback_config().get("enabled", False)

    def get_grid_services_config(self) -> dict:
        """Return the grid_services configuration section."""
        return self.config.get("grid_services", {})

    def get_sessions_config(self) -> dict:
        """Return the sessions configuration section."""
        return self.config.get("sessions", {})

    # ------------------------------------------------------------------
    # XLM integration accessors
    # ------------------------------------------------------------------

    def get_xlm_config(self) -> dict:
        """Return the 'xlm' section from config, or empty dict."""
        return self.config.get("xlm", {})

    def is_xlm_augmentation_enabled(self) -> bool:
        """Check xlm.features.prompt_augmentation flag."""
        return self.get_xlm_config().get("features", {}).get("prompt_augmentation", False)

    def is_xlm_usage_reporting_enabled(self) -> bool:
        """Check xlm.features.usage_reporting flag."""
        return self.get_xlm_config().get("features", {}).get("usage_reporting", False)

    def get_xlm_endpoint(self) -> str:
        """Return xlm.endpoint URL, or empty string."""
        return self.get_xlm_config().get("endpoint", "")

    @property
    def replica_count(self) -> int:
        """Number of AuraRouter replicas sharing the XLM rate-limit budget.

        Resolution order: AURACORE_REPLICA_COUNT env-var → config key
        'replica_count' → 1.  Clamped to [1, 100].
        """
        env_val = os.environ.get("AURACORE_REPLICA_COUNT", "")
        try:
            raw = int(env_val) if env_val else int(self.config.get("replica_count", 1))
        except (ValueError, TypeError):
            raw = 1
        return max(1, min(100, raw))

    # ------------------------------------------------------------------
    # RAG enrichment & sovereignty accessors
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Pluggable Analyzer Pipeline config (TG1)
    # ------------------------------------------------------------------

    def get_pipeline_config(self) -> dict:
        """Return the system.analyzer_pipeline configuration section.

        Sensible defaults:
          enabled: false
          confidence_threshold: 0.85
          analyzers: ["onnx-vector", "edge-complexity", "slm-intent"]
          keyword_fastpath_enabled: true
          slm_escalation_max_tokens: 256
        """
        defaults: dict = {
            "enabled": False,
            "confidence_threshold": 0.85,
            "analyzers": ["onnx-vector", "edge-complexity", "slm-intent"],
            "keyword_fastpath_enabled": True,
            "slm_escalation_max_tokens": 256,
        }
        sys_cfg = self.config.get("system", {})
        cfg = sys_cfg.get("analyzer_pipeline", {}) if isinstance(sys_cfg, dict) else {}
        if not isinstance(cfg, dict):
            cfg = {}
        return {**defaults, **cfg}

    def is_analyzer_pipeline_enabled(self) -> bool:
        """Return True when the local-first analyzer pipeline should run.

        Honors explicit ``system.analyzer_pipeline.enabled`` if present; otherwise
        defaults to ``True`` when ``system.active_analyzer`` is configured.
        """
        sys_cfg = self.config.get("system", {})
        if not isinstance(sys_cfg, dict):
            return False
        pipe_cfg = sys_cfg.get("analyzer_pipeline")
        if isinstance(pipe_cfg, dict) and "enabled" in pipe_cfg:
            val = pipe_cfg["enabled"]
            return val if isinstance(val, bool) else bool(val)
        return bool(sys_cfg.get("active_analyzer"))

    def get_complexity_scorer_config(self) -> dict:
        """Return edge_complexity sub-section of system.analyzer_pipeline.

        Defaults: simple_ceiling=3, complex_floor=7.
        """
        defaults: dict = {"simple_ceiling": 3, "complex_floor": 7}
        cfg = (
            self.config.get("system", {})
            .get("analyzer_pipeline", {})
            .get("edge_complexity", {})
        )
        return {**defaults, **cfg}

    def get_hard_route_config(self) -> dict:
        """Return savings.hard_route configuration section.

        Defaults: reference_cloud_model='claude-3-5-haiku',
                  reference_cloud_provider='anthropic',
                  assumed_output_tokens=200,
                  strict_local_only=False.
        """
        defaults: dict = {
            "reference_cloud_model": "claude-3-5-haiku",
            "reference_cloud_provider": "anthropic",
            "assumed_output_tokens": 200,
            "strict_local_only": False,
        }
        pipe_hr = (
            self.config.get("system", {})
            .get("analyzer_pipeline", {})
            .get("hard_route", {})
        )
        savings_hr = self.config.get("savings", {}).get("hard_route", {})
        merged = dict(defaults)
        if isinstance(pipe_hr, dict):
            merged.update(pipe_hr)
        if isinstance(savings_hr, dict):
            merged.update(savings_hr)
        return merged

    def is_rag_enrichment_enabled(self) -> bool:
        """Check system.rag_enrichment flag (default False)."""
        return self.config.get("system", {}).get("rag_enrichment", False)

    def is_sovereignty_enforcement_enabled(self) -> bool:
        """Check system.sovereignty_enforcement flag (default False)."""
        return self.config.get("system", {}).get("sovereignty_enforcement", False)

    def get_sovereignty_patterns(self) -> list[dict]:
        """Return custom sovereignty patterns from system.sovereignty_patterns."""
        return self.config.get("system", {}).get("sovereignty_patterns", [])

    # ------------------------------------------------------------------
    # Dynamic Routing Accessors
    # ------------------------------------------------------------------
    
    def is_dynamic_routing_enabled(self) -> bool:
        """Check system.dynamic_routing_enabled flag (default False)."""
        return self.config.get("system", {}).get("dynamic_routing_enabled", False)
        
    def get_optimizer_strategy(self) -> str:
        """Return system.optimizer_strategy (default 'cheapest_valid')."""
        return self.config.get("system", {}).get("optimizer_strategy", "cheapest_valid")

    # ------------------------------------------------------------------
    # MCP tool enable/disable
    # ------------------------------------------------------------------

    def is_mcp_tool_enabled(self, tool_name: str, default: bool = True) -> bool:
        """Check whether a specific MCP tool is enabled in config."""
        tools_cfg = self.config.get("mcp", {}).get("tools", {})
        tool_cfg = tools_cfg.get(tool_name, {})
        if isinstance(tool_cfg, dict):
            return tool_cfg.get("enabled", default)
        return default

    def set_mcp_tool_enabled(self, tool_name: str, enabled: bool) -> None:
        """Set the enabled state for a specific MCP tool."""
        mcp = self.config.setdefault("mcp", {})
        tools = mcp.setdefault("tools", {})
        tools.setdefault(tool_name, {})["enabled"] = enabled

    def get_mcp_tools_config(self) -> dict:
        """Return the full mcp.tools config section."""
        return self.config.get("mcp", {}).get("tools", {})

    def get_mcp_profile(self) -> str:
        """Return active MCP tool-registration profile ('routing_only', 'standard', or 'full')."""
        valid_profiles = {"routing_only", "standard", "full"}
        env_profile = os.environ.get("AURAROUTER_MCP_PROFILE", "").strip().lower()
        if env_profile in valid_profiles:
            return env_profile
        mcp_cfg = self.config.get("mcp", {})
        raw = mcp_cfg.get("profile", "full") if isinstance(mcp_cfg, dict) else "full"
        candidate = str(raw).strip().lower() if isinstance(raw, str) else "full"
        return candidate if candidate in valid_profiles else "full"

    def is_mcp_compact_descriptions_enabled(self) -> bool:
        """Whether compact single-line MCP tool descriptions are enabled (default False)."""
        mcp_cfg = self.config.get("mcp", {})
        if not isinstance(mcp_cfg, dict):
            return False
        val = mcp_cfg.get("compact_descriptions", False)
        return val if isinstance(val, bool) else False

    def get_intent_allowed_mcp_tools(self, intent: str) -> list[str] | None:
        """Return intent-scoped MCP tool allowlist from ``mcp.intent_tool_bindings``, if set."""
        if not intent:
            return None
        mcp_cfg = self.config.get("mcp", {})
        bindings = mcp_cfg.get("intent_tool_bindings") if isinstance(mcp_cfg, dict) else None
        if not isinstance(bindings, dict):
            return None
        for key in (intent, intent.upper(), intent.lower()):
            if key in bindings:
                val = bindings[key]
                return [str(t) for t in val] if isinstance(val, list) else None
        return None

    # ------------------------------------------------------------------
    # Semantic verbs config
    # ------------------------------------------------------------------

    def set_semantic_verb(self, role: str, synonyms: list[str]) -> None:
        """Set custom semantic verb synonyms for a role."""
        verbs = self.config.setdefault("semantic_verbs", {})
        verbs[role] = synonyms

    def get_semantic_verbs(self) -> dict:
        """Return custom semantic verb mappings."""
        return self.config.get("semantic_verbs", {})

    # ------------------------------------------------------------------
    # Tag-to-role auto-integration
    # ------------------------------------------------------------------

    def auto_join_roles(
        self,
        model_id: str,
        tags: list[str],
        intent_registry: "IntentRegistry | None" = None,
        supported_intents: list[str] | None = None,
    ) -> list[str]:
        """Add model_id to role chains when tags match role names or synonyms.

        If *intent_registry* is provided and *supported_intents* is non-empty,
        each supported intent is resolved to a target role via the registry
        and the model is auto-joined to that role as well.

        Parameters
        ----------
        model_id:
            The model to add to role chains.
        tags:
            Freeform tags for tag-based auto-join.
        intent_registry:
            Optional :class:`IntentRegistry` for intent-to-role resolution.
        supported_intents:
            Optional list of intent names the model declares support for.

        Returns list of role names the model was added to.
        """
        from aurarouter.semantic_verbs import resolve_synonym

        custom_verbs = self.get_semantic_verbs()
        roles_joined: list[str] = []
        existing_roles = set(self.get_all_roles())

        for tag in tags:
            # Try direct role match (case-insensitive)
            tag_lower = tag.strip().lower()
            matched_role = None
            for role in existing_roles:
                if tag_lower == role.lower():
                    matched_role = role
                    break

            # Try synonym resolution
            if matched_role is None:
                resolved = resolve_synonym(tag, custom_verbs or None)
                if resolved.lower() != tag_lower and resolved in existing_roles:
                    matched_role = resolved

            if matched_role is not None:
                chain = self.get_role_chain(matched_role)
                if model_id not in chain:
                    self.set_role_chain(matched_role, chain + [model_id])
                    roles_joined.append(matched_role)

        # Intent-based auto-join: resolve each supported intent to a role
        if intent_registry is not None and supported_intents:
            for intent_name in supported_intents:
                target_role = intent_registry.resolve_role(intent_name)
                if target_role is None:
                    continue
                # Ensure the role exists in config
                if target_role not in existing_roles:
                    continue
                if target_role in roles_joined:
                    continue
                chain = self.get_role_chain(target_role)
                if model_id not in chain:
                    self.set_role_chain(target_role, chain + [model_id])
                    roles_joined.append(target_role)

        return roles_joined

    # ------------------------------------------------------------------
    # Unified Artifact Catalog CRUD
    # ------------------------------------------------------------------

    def catalog_get(self, artifact_id: str) -> dict | None:
        """Look up an artifact by ID.

        Checks ``config["catalog"][id]`` first, then falls back to
        ``config["models"][id]`` (legacy models treated as kind=model).

        Analyzer artifacts are enriched with a computed
        ``declared_intents`` field extracted from ``role_bindings`` keys.
        """
        from aurarouter.analyzer_schema import extract_declared_intents

        entry = self.config.get("catalog", {}).get(artifact_id)
        if entry is not None:
            result = dict(entry)
            if result.get("kind") == "analyzer":
                result["declared_intents"] = extract_declared_intents(result)
            return result
        # Legacy fallback: models section
        model_cfg = self.config.get("models", {}).get(artifact_id)
        if model_cfg is not None:
            result = dict(model_cfg)
            result.setdefault("kind", "model")
            result.setdefault("display_name", artifact_id)
            return result
        return None

    def catalog_list(self, kind: str | None = None) -> list[str]:
        """Return artifact IDs from catalog + legacy models.

        If *kind* is provided, only IDs matching that kind are returned.
        Legacy models are treated as ``kind="model"``.
        """
        ids: list[str] = []

        # Catalog section
        for aid, data in self.config.get("catalog", {}).items():
            if kind is None or data.get("kind", "model") == kind:
                ids.append(aid)

        # Legacy models section (kind=model)
        if kind is None or kind == "model":
            for mid in self.config.get("models", {}).keys():
                if mid not in ids:
                    ids.append(mid)

        return ids

    def catalog_set(self, artifact_id: str, data: dict) -> None:
        """Write an artifact to ``config["catalog"][artifact_id]``.

        If the artifact is an analyzer, its spec is validated and any
        warnings or errors are logged.  Validation is warn-only — the
        artifact is always written for backwards compatibility.
        """
        catalog = self.config.setdefault("catalog", {})
        catalog[artifact_id] = data

        # Validate analyzer specs at registration time (warn-only)
        if data.get("kind") == "analyzer":
            from aurarouter.analyzer_schema import validate_analyzer_spec

            available_roles = self.get_all_roles() or None
            result = validate_analyzer_spec(data, available_roles=available_roles)
            for err in result.errors:
                logger.warning(
                    "analyzer %s spec error: %s", artifact_id, err
                )
            for warn in result.warnings:
                logger.warning(
                    "analyzer %s spec warning: %s", artifact_id, warn
                )
            # declared_intents are computed dynamically in catalog_get()
            # and catalog_query() — no need to store in the raw config dict.

    def catalog_remove(self, artifact_id: str) -> bool:
        """Remove an artifact from ``config["catalog"]``. Returns True if existed."""
        catalog = self.config.get("catalog", {})
        if artifact_id in catalog:
            del catalog[artifact_id]
            return True
        return False

    def catalog_get_declared_intents(self, analyzer_id: str) -> list[str]:
        """Extract intent names from an analyzer's role_bindings keys.

        Returns an empty list if the artifact is not found, is not an
        analyzer, or has no role_bindings.
        """
        from aurarouter.analyzer_schema import extract_declared_intents

        data = self.catalog_get(analyzer_id)
        if data is None or data.get("kind") != "analyzer":
            return []
        return extract_declared_intents(data)

    def catalog_query(
        self,
        kind: str | None = None,
        tags: list[str] | None = None,
        capabilities: list[str] | None = None,
        provider: str | None = None,
        intents: list[str] | None = None,
        supported_intents: list[str] | None = None,
    ) -> list[dict]:
        """Filtered query over catalog + legacy models.

        Each result dict is enriched with ``artifact_id``.  Analyzer
        artifacts are also enriched with ``declared_intents``.

        Parameters
        ----------
        kind:
            Filter by artifact kind (model, service, analyzer).
        tags:
            All specified tags must be present on the artifact.
        capabilities:
            All specified capabilities must be present.
        provider:
            Exact provider match.
        intents:
            Filter analyzer artifacts to those whose ``role_bindings``
            keys include at least one of the requested intents.  Non-
            analyzer artifacts are excluded when this filter is active.
        supported_intents:
            Filter model artifacts to those whose ``supported_intents``
            list includes at least one of the requested intents.
            Artifacts without ``supported_intents`` are excluded.
        """
        from aurarouter.analyzer_schema import extract_declared_intents

        results: list[dict] = []

        # Gather all candidates: catalog entries + legacy models
        candidates: dict[str, dict] = {}
        for aid, data in self.config.get("catalog", {}).items():
            candidates[aid] = dict(data)
        for mid, mcfg in self.config.get("models", {}).items():
            if mid not in candidates:
                entry = dict(mcfg)
                entry.setdefault("kind", "model")
                entry.setdefault("display_name", mid)
                candidates[mid] = entry

        for aid, data in candidates.items():
            # Filter by kind
            if kind is not None and data.get("kind", "model") != kind:
                continue
            # Filter by tags (all specified tags must be present)
            if tags is not None:
                entry_tags = set(data.get("tags", []))
                if not all(t in entry_tags for t in tags):
                    continue
            # Filter by capabilities (all specified caps must be present)
            if capabilities is not None:
                entry_caps = set(data.get("capabilities", []))
                if not all(c in entry_caps for c in capabilities):
                    continue
            # Filter by provider
            if provider is not None and data.get("provider", "") != provider:
                continue
            # Filter by intents (analyzer-only)
            if intents is not None:
                if data.get("kind", "model") != "analyzer":
                    continue
                artifact_intents = set(extract_declared_intents(data))
                if not any(i in artifact_intents for i in intents):
                    continue
            # Filter by supported_intents (model supported_intents field)
            if supported_intents is not None:
                entry_supported = set(data.get("supported_intents", []))
                if not any(si in entry_supported for si in supported_intents):
                    continue

            result = dict(data)
            result["artifact_id"] = aid

            # Enrich analyzer artifacts with declared_intents
            if data.get("kind") == "analyzer":
                result["declared_intents"] = extract_declared_intents(data)

            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Active analyzer
    # ------------------------------------------------------------------

    def get_active_analyzer(self) -> str | None:
        """Read the active analyzer ID from ``config["system"]["active_analyzer"]``."""
        return self.config.get("system", {}).get("active_analyzer")

    def set_active_analyzer(self, analyzer_id: str | None) -> None:
        """Write (or clear) the active analyzer in ``config["system"]``."""
        system = self.config.setdefault("system", {})
        if analyzer_id is None:
            system.pop("active_analyzer", None)
        else:
            system["active_analyzer"] = analyzer_id

    # ------------------------------------------------------------------
    # v2.1 Stacked Routing, Rate-Limit & Failover Projection Accessors
    # ------------------------------------------------------------------

    def get_rate_limits_config(self) -> dict:
        """Return the validated ``rate_limits`` configuration section with v2.1 defaults."""
        from aurarouter.routing_schema import normalize_rate_limits_config

        return normalize_rate_limits_config(self.config)

    def get_routing_stack_config(self) -> dict:
        """Return the validated ``routing_stack`` configuration section with v2.1 defaults.

        Defaults ``mode`` to ``"off"`` when the ``routing_stack`` section is
        absent (preserving legacy static chain order), or ``"shadow"`` when
        ``routing_stack`` is present without an explicit ``mode``.
        """
        from aurarouter.routing_schema import normalize_routing_stack_config

        return normalize_routing_stack_config(self.config)

    def get_failover_projection_config(self) -> dict:
        """Return validated ``sessions.failover_projection`` configuration with v2.1 defaults."""
        from aurarouter.routing_schema import normalize_failover_projection_config

        return normalize_failover_projection_config(self.config)

    def get_streaming_config(self) -> dict:
        """Return validated ``streaming`` configuration with v2.1 TTFT deadline defaults."""
        from aurarouter.routing_schema import normalize_streaming_config

        return normalize_streaming_config(self.config)

    def get_context_budget_config(self) -> dict:
        """Return validated ``execution.context_budget`` configuration with Phase 0 defaults."""
        from aurarouter.routing_schema import normalize_context_budget_config

        return normalize_context_budget_config(self.config)

    def get_scorer_config(self) -> dict:
        """Return validated ``execution.scorer`` configuration with Phase 0 defaults."""
        from aurarouter.routing_schema import normalize_scorer_config

        return normalize_scorer_config(self.config)

    def get_resilience_config(self) -> dict:
        """Return validated ``resilience`` configuration with Phase 0 defaults."""
        from aurarouter.routing_schema import normalize_resilience_config

        return normalize_resilience_config(self.config)

    def get_system_guardrails_config(self) -> dict:
        """Return validated ``system`` execution guardrail parameters."""
        from aurarouter.routing_schema import normalize_system_guardrails_config

        return normalize_system_guardrails_config(self.config)

    def get_fmoe_config(self) -> dict:
        """Return validated ``fmoe`` orchestration and ``monolithic`` route-profile settings."""
        from aurarouter.routing_schema import normalize_fmoe_config

        return normalize_fmoe_config(self.config)

    def get_route_profile(self, override: str | None = None) -> str:
        """Resolve active route profile ('standard' or 'monolithic')."""
        from aurarouter.routing_schema import VALID_ROUTE_PROFILES

        if isinstance(override, str):
            cand = override.strip().lower()
            if cand in VALID_ROUTE_PROFILES:
                return cand
        return self.get_fmoe_config()["route_profile"]

    def resolve_monolithic_chain(
        self,
        role: str = "coding",
        model_id: str | None = None,
    ) -> list[str]:
        """Return a single-model direct fallback chain for ``monolithic`` route execution."""
        models = self.config.get("models", {})
        if model_id and isinstance(models, dict) and model_id in models:
            return [model_id]

        chain = self.get_role_chain(role)
        if chain:
            return [chain[0]]

        fallback_role = self.get_fmoe_config().get("monolithic_fallback_role", "coding")
        for candidate_role in (fallback_role, "router"):
            if candidate_role and candidate_role != role:
                fb_chain = self.get_role_chain(candidate_role)
                if fb_chain:
                    return [fb_chain[0]]

        if isinstance(models, dict) and models:
            return [next(iter(models.keys()))]
        return []


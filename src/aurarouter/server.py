import json
import math
from pathlib import Path
import re
from typing import Any

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from aurarouter._logging import get_logger
from aurarouter.budget_sync import (
    BudgetSyncStore,
    get_global_budget_fn as _get_global_budget,
    report_budget_sync_fn as _report_budget_sync,
)
from aurarouter.config import ConfigLoader
from aurarouter.fabric import ComputeFabric
from aurarouter.registration import (
    RegistrationStore,
    discovery_status_fn as _discovery_status,
    registration_ready_fn as _registration_ready,
)
from aurarouter.mcp_tools import (
    catalog_get_artifact as _catalog_get_artifact,
    catalog_list_artifacts as _catalog_list_artifacts,
    catalog_register_artifact as _catalog_register_artifact,
    catalog_remove_artifact as _catalog_remove_artifact,
    compare_models as _compare_models,
    generate_code as _generate_code,
    get_active_analyzer as _get_active_analyzer,
    list_assets as _list_assets,
    list_intents as _list_intents,
    list_models as _list_models,
    list_skills as _list_skills,
    read_skill as _read_skill,
    local_inference as _local_inference,
    rag_status as _rag_status,
    register_asset as _register_asset,
    register_remote_asset as _register_remote_asset,
    route_task as _route_task,
    set_active_analyzer as _set_active_analyzer,
    sovereignty_status as _sovereignty_status,
    speculative_execute as _speculative_execute,
    speculative_status as _speculative_status,
    unregister_asset as _unregister_asset,
    monologue_execute as _monologue_execute,
    monologue_status as _monologue_status,
    monologue_trace as _monologue_trace,
    ratelimit_status as _ratelimit_status,
    recommend_for_taskgroup as _recommend_for_taskgroup,
    routing_explain as _routing_explain,
    routing_stack_status as _routing_stack_status,
    benchmarks_model as _benchmarks_model,
    benchmarks_compare as _benchmarks_compare,
    benchmarks_pareto as _benchmarks_pareto,
    fabric_telemetry as _fabric_telemetry,
    negotiate_budget as _negotiate_budget,
)
from aurarouter.savings.budget import BudgetManager
from aurarouter.savings.pricing import CostEngine, ModelPrice, PricingCatalog
from aurarouter.sovereignty.privacy import PrivacyAuditor, PrivacyPattern, PrivacyStore
from aurarouter.savings.triage import TriageRouter
from aurarouter.savings.usage_store import UsageStore

logger = get_logger("AuraRouter.Server")


def _build_savings_components(config: ConfigLoader):
    """Instantiate savings components from config. Returns kwargs for ComputeFabric."""
    if not config.is_savings_enabled():
        return {}

    savings_cfg = config.get_savings_config()

    # UsageStore
    db_path_raw = savings_cfg.get("db_path")
    db_path = Path(db_path_raw) if db_path_raw else None
    batch_size_raw = savings_cfg.get("batch_size", 64)
    queue_size_raw = savings_cfg.get("max_queue_size", 10000)
    batch_size = (
        max(1, int(batch_size_raw))
        if isinstance(batch_size_raw, (int, float)) and not isinstance(batch_size_raw, bool)
        else 64
    )
    max_queue_size = (
        max(1, int(queue_size_raw))
        if isinstance(queue_size_raw, (int, float)) and not isinstance(queue_size_raw, bool)
        else 10000
    )
    usage_store = UsageStore(
        db_path=db_path,
        max_queue_size=max_queue_size,
        batch_size=batch_size,
    )

    # PricingCatalog (including optional cache read/write pricing overrides)
    overrides: dict[str, ModelPrice] = {}
    overrides_raw = config.get_pricing_overrides()
    if overrides_raw:
        for k, v in overrides_raw.items():
            if not isinstance(v, dict):
                continue
            inp = float(v.get("input_per_million", 0.0))
            out = float(v.get("output_per_million", 0.0))
            cr_raw = v.get("cache_read_per_million")
            cw_raw = v.get("cache_write_per_million")
            overrides[k] = ModelPrice(
                inp if math.isfinite(inp) else 0.0,
                out if math.isfinite(out) else 0.0,
                cache_read_per_million=(
                    float(cr_raw)
                    if isinstance(cr_raw, (int, float))
                    and not isinstance(cr_raw, bool)
                    and math.isfinite(float(cr_raw))
                    else None
                ),
                cache_write_per_million=(
                    float(cw_raw)
                    if isinstance(cw_raw, (int, float))
                    and not isinstance(cw_raw, bool)
                    and math.isfinite(float(cw_raw))
                    else None
                ),
            )

    if hasattr(config, "get_model_cache_pricing") and hasattr(config, "get_all_model_ids"):
        for model_id in config.get_all_model_ids():
            cache_read, cache_write = config.get_model_cache_pricing(model_id)
            if cache_read is not None or cache_write is not None:
                inp_p, out_p = config.get_model_pricing(model_id)
                existing = overrides.get(model_id)
                eff_inp = (
                    float(inp_p)
                    if inp_p is not None and math.isfinite(float(inp_p))
                    else (existing.input_per_million if existing else 0.0)
                )
                eff_out = (
                    float(out_p)
                    if out_p is not None and math.isfinite(float(out_p))
                    else (existing.output_per_million if existing else 0.0)
                )
                eff_cr = (
                    float(cache_read)
                    if cache_read is not None and math.isfinite(float(cache_read))
                    else (existing.cache_read_per_million if existing else None)
                )
                eff_cw = (
                    float(cache_write)
                    if cache_write is not None and math.isfinite(float(cache_write))
                    else (existing.cache_write_per_million if existing else None)
                )
                overrides[model_id] = ModelPrice(
                    eff_inp,
                    eff_out,
                    cache_read_per_million=eff_cr,
                    cache_write_per_million=eff_cw,
                )

    pricing_catalog = PricingCatalog(
        overrides=overrides or None,
        config_resolver=config.get_model_pricing,
    )

    # PrivacyAuditor + PrivacyStore
    privacy_cfg = config.get_privacy_config()
    privacy_auditor = None
    privacy_store = None
    if privacy_cfg.get("enabled", True):
        custom_raw = privacy_cfg.get("custom_patterns", [])
        custom = [
            PrivacyPattern(
                name=p["name"],
                pattern=p["pattern"],
                severity=p.get("severity", "medium"),
                description=p.get("description", ""),
            )
            for p in custom_raw
        ]
        privacy_auditor = PrivacyAuditor(custom_patterns=custom or None)
        privacy_store = PrivacyStore(db_path=db_path)

    # CostEngine + optional BudgetManager
    cost_engine = CostEngine(pricing_catalog, usage_store)
    budget_cfg = config.get_budget_config()
    budget_manager = None
    if budget_cfg.get("enabled", False):
        budget_manager = BudgetManager(cost_engine, budget_cfg)

    return {
        "usage_store": usage_store,
        "pricing_catalog": pricing_catalog,
        "cost_engine": cost_engine,
        "privacy_auditor": privacy_auditor,
        "privacy_store": privacy_store,
        "budget_manager": budget_manager,
    }


def _build_triage_router(config: ConfigLoader) -> TriageRouter | None:
    """Build a TriageRouter from config, or None if triage is not enabled."""
    triage_cfg = config.get_triage_config()
    if not triage_cfg.get("enabled", False):
        return None
    return TriageRouter.from_config(triage_cfg)


# Inbound MCP surface profiles (routing_only=4 tools, standard=10 tools, full=all).
MCP_PROFILE_ALLOWLISTS: dict[str, frozenset[str] | None] = {
    "routing_only": frozenset({
        "route_task",
        "local_inference",
        "generate_code",
        "list_models",
    }),
    "standard": frozenset({
        "route_task",
        "local_inference",
        "generate_code",
        "list_models",
        "list_intents",
        "aurarouter.routing.explain",
        "aurarouter.routing.recommend_for_taskgroup",
        "aurarouter.budget.status",
        "aurarouter.ratelimit.status",
        "aurarouter.sovereignty.status",
    }),
    "full": None,
}


def resolve_active_mcp_profile(config: ConfigLoader) -> str:
    """Resolve active MCP profile from ConfigLoader ('routing_only', 'standard', or 'full')."""
    if hasattr(config, "get_mcp_profile"):
        profile = config.get_mcp_profile()
        if profile in MCP_PROFILE_ALLOWLISTS:
            return profile
    return "full"


def _compact_tool_description(text: str, max_chars: int = 160) -> str:
    """Collapse a multi-paragraph tool description into a single concise sentence."""
    if not text:
        return ""
    first_line = " ".join(text.strip().splitlines()).strip()
    match = re.search(r"[.!?](?:\s|$)", first_line)
    summary = first_line[: match.start() + 1] if match else first_line
    if len(summary) > max_chars:
        return summary[: max(1, max_chars - 3)].rstrip() + "..."
    return summary


def _clamp_unit_float(val: Any) -> float:
    """Clamp a numeric value into [0.0, 1.0], returning 0.0 on non-finite/invalid input."""
    if isinstance(val, bool) or val is None:
        return 0.0
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num):
        return 0.0
    return min(1.0, max(0.0, num))


def _guard_reset_seconds(val: Any, default: float = 60.0) -> float:
    """Guard rate-limit reset duration against non-finite or non-positive values."""
    safe_default = max(1.0, float(default))
    if isinstance(val, bool) or val is None:
        return safe_default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return safe_default
    if not math.isfinite(num) or num <= 0.0:
        return safe_default
    return max(1.0, num)


# Default enabled state for each MCP tool.
_MCP_TOOL_DEFAULTS: dict[str, bool] = {
    "route_task": True,
    "local_inference": True,
    "generate_code": True,
    "compare_models": False,
    "list_models": True,
    "aurarouter.assets.list": True,
    "aurarouter.assets.register": True,
    "aurarouter.assets.register_remote": True,
    "aurarouter.assets.unregister": True,
    "aurarouter.skills.list": True,
    "aurarouter.skills.read": True,
    "intelligent_code_gen": False,
    "aurarouter.budget.report_sync": True,
    "aurarouter.budget.global": True,
    "aurarouter.ratelimit.status": True,
    "aurarouter.routing.stack_status": True,
    "aurarouter.routing.explain": True,
    "aurarouter.routing.recommend_for_taskgroup": True,
    "aurarouter.fmoe.negotiate_budget": True,
    "aurarouter.fmoe.telemetry": True,
}


def create_mcp_server(config: ConfigLoader) -> FastMCP:
    """Factory that builds a fully-wired FastMCP server instance."""
    import json as _json

    mcp = FastMCP("AuraRouter")

    # T9.1 — discovery handshake store (shared by catalog.register + HTTP routes)
    registration_store = RegistrationStore()
    # T9.2 — global budget sync store
    budget_sync_store = BudgetSyncStore()

    savings_kwargs = _build_savings_components(config)
    fabric = ComputeFabric(config, **savings_kwargs)
    triage_router = _build_triage_router(config)

    # --- Grid services (opt-in) ---
    registry = None
    grid_cfg = config.get_grid_services_config()
    if grid_cfg.get("endpoints"):
        from aurarouter.mcp_client import GridMcpClient, McpClientRegistry

        registry = McpClientRegistry()
        for ep in grid_cfg["endpoints"]:
            url = ep.get("url", "")
            name = ep.get("name", url)
            if not url:
                continue
            client = GridMcpClient(base_url=url, name=name)
            connected = client.connect()
            registry.register(name, client)
            if not connected:
                logger.warning(f"Grid service '{name}' at {url} not reachable")

        # Auto-sync discovered models into config
        if grid_cfg.get("auto_sync_models", True):
            discovery_tool = grid_cfg.get("model_discovery_tool")
            if not discovery_tool:
                logger.info("No model_discovery_tool configured; relying on push registration")
            added = registry.sync_models(config, model_discovery_tool=discovery_tool)
            if added:
                logger.info(f"Auto-registered {added} remote model(s) from grid services")

        # Inject routing advisors into fabric
        fabric.set_routing_advisors(registry)

    # --- Provider catalog (discover entry-point & manual providers) ---
    from aurarouter.catalog import ProviderCatalog

    catalog = ProviderCatalog(config)
    catalog.discover()

    # Auto-start providers that have auto_start: true
    for manual_entry in config.get_catalog_manual_entries():
        entry_name = manual_entry.get("name", "")
        if manual_entry.get("auto_start", False) and entry_name:
            catalog.start_provider(entry_name)

    # Auto-start entry-point providers if configured
    if config.get_catalog_auto_start_entrypoints():
        for entry in catalog.get_entrypoint_providers():
            if entry.metadata and entry.metadata.command:
                catalog.start_provider(entry.name)

    # Auto-register models from running providers
    for entry_name, entry in catalog._entries.items():
        if entry.source in ("entrypoint", "manual"):
            added = catalog.auto_register_models(entry_name, config)
            if added:
                logger.info(
                    "Auto-registered %d model(s) from provider '%s'",
                    added, entry_name,
                )

    active_profile = resolve_active_mcp_profile(config)
    profile_allowlist = MCP_PROFILE_ALLOWLISTS.get(active_profile)
    tools_cfg = config.get_mcp_tools_config() if hasattr(config, "get_mcp_tools_config") else {}

    def _is_enabled(tool_name: str) -> bool:
        if isinstance(tools_cfg, dict):
            explicit = tools_cfg.get(tool_name)
            if isinstance(explicit, dict) and "enabled" in explicit:
                return bool(explicit["enabled"])
        if profile_allowlist is not None:
            return tool_name in profile_allowlist
        default = _MCP_TOOL_DEFAULTS.get(tool_name, True)
        return config.is_mcp_tool_enabled(tool_name, default=default)

    # --- Conditionally register tools ---

    if _is_enabled("route_task"):
        @mcp.tool()
        def route_task(
            task: str, context: str = "", format: str = "text",
            permissions: str = "",
            execution_mode: str = "",
            intent: str = "",
            images: list[Any] | str | None = None,
            response_schema: dict[str, Any] | str | None = None,
        ) -> str:
            """Route a task to local or specialized AI models with automatic
            fallback. Provides access to local LLMs and multi-model
            orchestration not available in this environment. Use for any task
            that benefits from local inference, privacy-preserving processing,
            multimodal vision/OCR analysis, or multi-model routing."""
            perms_dict = None
            if permissions:
                try:
                    perms_dict = json.loads(permissions)
                except (json.JSONDecodeError, ValueError) as ex:
                    logger.warning("route_task_invalid_permissions_json permissions=%s error=%s", permissions, str(ex))

            parsed_images: list[Any] | None = None
            if isinstance(images, str):
                raw_img = images.strip()
                if raw_img:
                    if raw_img.startswith(("[", "{")):
                        try:
                            loaded = json.loads(raw_img)
                            parsed_images = loaded if isinstance(loaded, list) else [loaded]
                        except (json.JSONDecodeError, ValueError):
                            parsed_images = [raw_img]
                    else:
                        parsed_images = [raw_img]
            elif images is not None:
                parsed_images = list(images)

            return _route_task(
                fabric, triage_router, task=task, context=context, format=format,
                config=config, options={"permissions": perms_dict} if perms_dict else None,
                intent=intent or None,
                execution_mode=execution_mode or None,
                images=parsed_images,
                response_schema=response_schema,
            )

    if _is_enabled("local_inference"):
        @mcp.tool()
        def local_inference(prompt: str, context: str = "") -> str:
            """Execute a prompt on local/private AI models (Ollama, llama.cpp)
            without sending data to cloud APIs. Use for privacy-sensitive
            tasks, offline processing, or when data must not leave the local
            network."""
            return _local_inference(fabric, prompt=prompt, context=context)

    if _is_enabled("generate_code"):
        @mcp.tool()
        def generate_code(
            task_description: str, file_context: str = "", language: str = "python",
        ) -> str:
            """Multi-step code generation with automatic planning. Breaks
            complex coding tasks into atomic steps and executes sequentially
            across specialized local and cloud models with fallback."""
            return _generate_code(
                fabric, triage_router,
                task_description=task_description,
                file_context=file_context,
                language=language,
            )

    if _is_enabled("compare_models"):
        @mcp.tool()
        def compare_models(prompt: str, models: str = "") -> str:
            """Run a prompt across multiple AI models and return all responses
            for comparison. Useful for evaluating model quality, testing
            prompts, or choosing the best response. Provide comma-separated
            model IDs, or leave empty to use all configured models."""
            return _compare_models(fabric, prompt=prompt, models=models)

    if _is_enabled("list_models"):
        @mcp.tool()
        def list_models() -> str:
            """List all configured model IDs with their provider, endpoint,
            and tags. Includes both local and auto-discovered remote models."""
            return _list_models(fabric)

    if _is_enabled("aurarouter.assets.list"):
        @mcp.tool(name="aurarouter.assets.list")
        def list_assets() -> str:
            """List physical GGUF model files in local storage. Returns
            JSON array with repo, filename, path, size, and metadata for
            each downloaded model. Use this to discover available local
            assets for inference."""
            return _list_assets()

    if _is_enabled("aurarouter.skills.list"):
        @mcp.tool(name="aurarouter.skills.list")
        def list_skills(skills_root: str = "") -> str:
            """List companion agent skills installed across the system.
            Discovers skills from ~/.agents/skills and detected harnesses
            (Claude Code, Antigravity, OpenCode). Returns JSON array of
            skill definitions with names, descriptions, and file paths."""
            return _list_skills(skills_root=skills_root or None)

    if _is_enabled("aurarouter.skills.read"):
        @mcp.tool(name="aurarouter.skills.read")
        def read_skill(skill_name: str) -> str:
            """Read the full SKILL.md instruction and capability manual
            for an installed companion skill."""
            return _read_skill(skill_name)

    if _is_enabled("aurarouter.assets.register"):
        @mcp.tool(name="aurarouter.assets.register")
        def register_asset(
            model_id: str,
            file_path: str,
            repo: str = "local",
            tags: str = "",
            cost_per_1m_input: float = -1.0,
            cost_per_1m_output: float = -1.0,
            hosting_tier: str = "",
        ) -> str:
            """Register a new GGUF model file for immediate routing. Adds
            the model to both the physical asset registry and the routing
            configuration with the specified capability tags. Tags matching
            existing role names or semantic verb synonyms automatically add
            the model to those role chains. The model becomes routable
            immediately without server restart.

            Optional cost and tier metadata:
            - cost_per_1m_input: Cost per 1M input tokens in USD (-1.0 = not set)
            - cost_per_1m_output: Cost per 1M output tokens in USD (-1.0 = not set)
            - hosting_tier: "on-prem", "cloud", or "dedicated-tenant" (empty = infer)
            """
            return _register_asset(
                fabric, config,
                model_id=model_id,
                file_path=file_path,
                repo=repo,
                tags=tags,
                cost_per_1m_input=cost_per_1m_input,
                cost_per_1m_output=cost_per_1m_output,
                hosting_tier=hosting_tier,
            )

    if _is_enabled("aurarouter.assets.register_remote"):
        @mcp.tool(name="aurarouter.assets.register_remote")
        def register_remote_asset(
            model_id: str,
            endpoint_url: str,
            provider: str = "openapi",
            tags: str = "",
            capabilities: str = "",
            context_window: int = 0,
            cost_per_1m_input: float = -1.0,
            cost_per_1m_output: float = -1.0,
            hosting_tier: str = "",
            node_id: str = "",
        ) -> str:
            """Register a remote model endpoint for immediate routing without
            requiring a local file. Creates a routing entry pointing to the
            remote inference endpoint. Tags matching existing role names or
            semantic verb synonyms automatically add the model to those role
            chains. Use this for models hosted on AuraGrid nodes or external
            inference servers."""
            return _register_remote_asset(
                fabric, config,
                model_id=model_id,
                endpoint_url=endpoint_url,
                provider=provider,
                tags=tags,
                capabilities=capabilities,
                context_window=context_window,
                cost_per_1m_input=cost_per_1m_input,
                cost_per_1m_output=cost_per_1m_output,
                hosting_tier=hosting_tier,
                node_id=node_id,
            )

    if _is_enabled("aurarouter.assets.unregister"):
        @mcp.tool(name="aurarouter.assets.unregister")
        def unregister_asset(
            model_id: str,
            remove_from_roles: bool = True,
            delete_file: bool = False,
        ) -> str:
            """Unregister a model from routing config and optionally delete
            the physical file. Removes the model from all role chains and
            updates routing immediately."""
            return _unregister_asset(
                fabric, config,
                model_id=model_id,
                remove_from_roles=remove_from_roles,
                delete_file=delete_file,
            )

    # --- Deprecated alias for backwards compatibility ---
    if _is_enabled("intelligent_code_gen"):
        @mcp.tool()
        def intelligent_code_gen(
            task_description: str, file_context: str = "", language: str = "python",
        ) -> str:
            """[DEPRECATED - use generate_code instead] Multi-model code generation
            with intent classification and auto-planning."""
            return _generate_code(
                fabric, triage_router,
                task_description=task_description,
                file_context=file_context,
                language=language,
            )

    # --- Session management (opt-in) ---
    session_manager = None
    sessions_cfg = config.get_sessions_config()
    if sessions_cfg.get("enabled", False):
        from aurarouter.sessions import SessionStore, SessionManager

        store_path = sessions_cfg.get("store_path")
        store = SessionStore(
            db_path=Path(store_path) if store_path else None
        )
        session_manager = SessionManager(
            store=store,
            condensation_threshold=sessions_cfg.get("condensation_threshold", 0.8),
            auto_gist=sessions_cfg.get("auto_gist", True),
            generate_fn=lambda role, prompt: fabric.execute(role, prompt),
        )

    if session_manager is not None:
        from aurarouter.mcp_tools import register_session_tools
        register_session_tools(mcp, fabric, session_manager)

    # --- Grid service tools (opt-in, only when grid services exist) ---
    if registry is not None:
        from aurarouter.mcp_tools import register_grid_tools
        register_grid_tools(mcp, fabric, registry)

    # --- Unified artifact catalog & default analyzer ---
    from aurarouter.analyzers import create_default_analyzer

    default_analyzer = create_default_analyzer()
    if config.catalog_get(default_analyzer.artifact_id) is None:
        config.catalog_set(default_analyzer.artifact_id, default_analyzer.to_dict())

    if config.get_active_analyzer() is None:
        config.set_active_analyzer(default_analyzer.artifact_id)

    # --- Catalog MCP tools ---
    if _is_enabled("aurarouter.catalog.list"):
        @mcp.tool(name="aurarouter.catalog.list")
        def catalog_list_artifacts(kind: str = "") -> str:
            """List all artifacts in the unified catalog, optionally filtered
            by kind (model, service, analyzer)."""
            return _catalog_list_artifacts(config, kind=kind or None)

    if _is_enabled("aurarouter.catalog.get"):
        @mcp.tool(name="aurarouter.catalog.get")
        def catalog_get_artifact(artifact_id: str) -> str:
            """Get details for a single catalog artifact by ID."""
            return _catalog_get_artifact(config, artifact_id)

    if _is_enabled("aurarouter.catalog.register"):
        @mcp.tool(name="aurarouter.catalog.register")
        def catalog_register_artifact(
            artifact_id: str,
            kind: str,
            display_name: str,
            description: str = "",
            provider: str = "",
            version: str = "",
            tags: str = "",
            capabilities: str = "",
            handshake_version: int = 0,
            specialized_model_id: str = "",
            updated_at: str = "",
        ) -> str:
            """Register a new artifact (model, service, or analyzer) in the
            unified catalog.  When handshake_version=1 is supplied the response
            includes a catalog_id for the three-phase discovery handshake."""
            kwargs: dict = {}
            if description:
                kwargs["description"] = description
            if provider:
                kwargs["provider"] = provider
            if version:
                kwargs["version"] = version
            if specialized_model_id:
                kwargs["specialized_model_id"] = specialized_model_id
            if updated_at:
                kwargs["updated_at"] = updated_at
            if tags:
                # tags may arrive as a comma-separated string or a list
                if isinstance(tags, list):
                    kwargs["tags"] = tags
                else:
                    kwargs["tags"] = [t.strip() for t in tags.split(",") if t.strip()]
            # capabilities may arrive as a comma-separated string or a JSON array
            caps_list: list[str] = []
            if capabilities:
                if isinstance(capabilities, list):
                    caps_list = [str(c) for c in capabilities]
                else:
                    caps_list = [c.strip() for c in capabilities.split(",") if c.strip()]
                kwargs["capabilities"] = caps_list

            _catalog_register_artifact(
                config, artifact_id=artifact_id, kind=kind,
                display_name=display_name, **kwargs,
            )

            # T9.1: v1 handshake — return ACK with catalog_id
            if handshake_version == 1:
                catalog_id, accepted = registration_store.announce(artifact_id, caps_list)
                return _json.dumps({
                    "catalog_id": catalog_id,
                    "accepted_capabilities": accepted,
                    "handshake_version": 1,
                })

            # Legacy: plain success (backward compat with old callers)
            return _json.dumps({"success": True, "artifact_id": artifact_id, "kind": kind})

    if _is_enabled("aurarouter.catalog.remove"):
        @mcp.tool(name="aurarouter.catalog.remove")
        def catalog_remove_artifact(artifact_id: str) -> str:
            """Remove an artifact from the unified catalog."""
            return _catalog_remove_artifact(config, artifact_id)

    if _is_enabled("aurarouter.analyzer.set_active"):
        @mcp.tool(name="aurarouter.analyzer.set_active")
        def set_active_analyzer(analyzer_id: str = "") -> str:
            """Set or clear the active analyzer for routing."""
            return _set_active_analyzer(config, analyzer_id=analyzer_id or None)

    if _is_enabled("aurarouter.analyzer.get_active"):
        @mcp.tool(name="aurarouter.analyzer.get_active")
        def get_active_analyzer() -> str:
            """Get the currently active analyzer ID."""
            return _get_active_analyzer(config)

    if _is_enabled("list_intents"):
        @mcp.tool(name="list_intents")
        def list_intents_alias() -> str:
            """Alias for aurarouter.intents.list."""
            return _list_intents(config)

    if _is_enabled("aurarouter.intents.list"):
        @mcp.tool(name="aurarouter.intents.list")
        def list_intents() -> str:
            """List all available intents (built-in and analyzer-declared) with
            their target roles and sources. Useful for discovering what intent
            classifications are available for routing decisions."""
            return _list_intents(config)

    if _is_enabled("aurarouter.sovereignty.status"):
        @mcp.tool(name="aurarouter.sovereignty.status")
        def sovereignty_status() -> str:
            """Return sovereignty enforcement status, custom pattern count,
            and available local models."""
            return _sovereignty_status(fabric)

    if _is_enabled("aurarouter.rag.status"):
        @mcp.tool(name="aurarouter.rag.status")
        def rag_status() -> str:
            """Return RAG enrichment status and XLM endpoint configuration."""
            return _rag_status(fabric)

    if _is_enabled("aurarouter.budget.status"):
        @mcp.tool(name="aurarouter.budget.status")
        def budget_status() -> str:
            """Return current daily and monthly spend and limits."""
            if not fabric._budget_manager:
                return "Budget manager not configured"

            status = fabric._budget_manager.check_budget("cloud-generic")
            return json.dumps({
                "enabled": fabric._budget_manager.is_enabled(),
                "daily_spend": status.daily_spend,
                "monthly_spend": status.monthly_spend,
                "daily_limit": status.daily_limit,
                "monthly_limit": status.monthly_limit,
                "daily_remaining": fabric._budget_manager.get_daily_remaining(),
                "monthly_remaining": fabric._budget_manager.get_monthly_remaining(),
            }, indent=2)

    # --- TG7: Speculative decoding tools ---
    if _is_enabled("aurarouter.speculative.execute"):
        @mcp.tool(name="aurarouter.speculative.execute")
        def speculative_execute(
            task: str, context: str = "",
            permissions: str = "",
        ) -> str:
            """Execute a task using speculative decoding with drafter/verifier."""
            return _speculative_execute(
                fabric, task=task, context=context, permissions=permissions
            )

    if _is_enabled("aurarouter.speculative.status"):
        @mcp.tool(name="aurarouter.speculative.status")
        def speculative_status_tool() -> str:
            """Return speculative decoding status and active sessions."""
            return _speculative_status(fabric)

    # --- TG10: AuraMonologue reasoning tools ---
    if _is_enabled("aurarouter.monologue.execute"):
        @mcp.tool(name="aurarouter.monologue.execute")
        def monologue_execute(
            task: str,
            context: str = "",
            max_iterations: int = 5,
            convergence_threshold: float = 0.85,
            mas_relevancy_threshold: float = 0.4,
            permissions: str = "",
        ) -> str:
            """Execute a task using recursive multi-expert reasoning (AuraMonologue)."""
            return _monologue_execute(
                fabric, task=task, context=context,
                max_iterations=max_iterations,
                convergence_threshold=convergence_threshold,
                mas_relevancy_threshold=mas_relevancy_threshold,
                permissions=permissions,
            )

    if _is_enabled("aurarouter.monologue.status"):
        @mcp.tool(name="aurarouter.monologue.status")
        def monologue_status_tool() -> str:
            """Return AuraMonologue status and active sessions."""
            return _monologue_status(fabric)

    if _is_enabled("aurarouter.monologue.trace"):
        @mcp.tool(name="aurarouter.monologue.trace")
        def monologue_trace(session_id: str) -> str:
            """Retrieve the full reasoning trace for a monologue session."""
            return _monologue_trace(fabric, session_id=session_id)

    # --- T9.1: Service discovery handshake tools ---

    if _is_enabled("aurarouter.registration.ready"):
        @mcp.tool(name="aurarouter.registration.ready")
        def registration_ready(catalog_id: str) -> str:
            """Confirm service is operational after ANNOUNCE ACK (discovery handshake phase 3).

            Args:
                catalog_id: The catalog_id received in the ANNOUNCE ACK response.

            Returns:
                JSON: {"ok": true, "catalog_id": "..."} or {"error": "..."}.
            """
            return _registration_ready(registration_store, catalog_id)

    if _is_enabled("aurarouter.discovery.status"):
        @mcp.tool(name="aurarouter.discovery.status")
        def discovery_status() -> str:
            """Return registration status for all services in the discovery registry.

            Returns:
                JSON: {"services": [{"name": "auraxlm", "status": "operational|pending|unregistered",
                       "catalog_id": "..."}, ...]}
            """
            return _discovery_status(registration_store)

    # --- T9.1: Custom HTTP routes (direct HTTP, not MCP JSON-RPC) ---

    @mcp.custom_route("/api/registration/ready", methods=["POST"])
    async def http_registration_ready(request: Request) -> Response:
        """HTTP endpoint for the READY phase of the discovery handshake.

        Accepts: {"catalog_id": "...", "status": "operational", "handshake_version": 1}
        Returns: 200 {"ok": true, "catalog_id": "..."} or 404 {"error": "..."}
        """
        try:
            body = await request.json()
        except Exception as ex:
            logger.warning("registration_ready_invalid_json error=%s", str(ex))
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

        catalog_id = body.get("catalog_id", "")
        result_json = _registration_ready(registration_store, catalog_id)
        try:
            result = _json.loads(result_json)
        except _json.JSONDecodeError as ex:
            logger.error("registration_ready_response_parse_failed error=%s", str(ex))
            return JSONResponse({"error": "Internal parse error"}, status_code=500)
        status_code = 200 if result.get("ok") else 404
        return JSONResponse(result, status_code=status_code)

    @mcp.custom_route("/api/discovery/status", methods=["GET"])
    async def http_discovery_status(request: Request) -> Response:
        """HTTP endpoint returning registration status for all services."""
        raw = _discovery_status(registration_store)
        try:
            return JSONResponse(_json.loads(raw))
        except _json.JSONDecodeError as ex:
            logger.error("discovery_status_parse_failed error=%s", str(ex))
            return JSONResponse({"error": "Internal parse error"}, status_code=500)

    @mcp.custom_route("/catalog/register", methods=["POST"])
    async def http_catalog_register(request: Request) -> Response:
        """HTTP endpoint for push-based catalog registration (used by AuraCode, etc.)."""
        try:
            body = await request.json()
        except Exception as ex:
            return JSONResponse({"error": f"Invalid JSON body: {ex}"}, status_code=400)

        artifact_id = body.get("artifact_id", "")
        kind = body.get("kind", "service")
        display_name = body.get("display_name", artifact_id)
        if not artifact_id:
            return JSONResponse({"error": "artifact_id is required"}, status_code=400)

        kwargs = {k: v for k, v in body.items() if k not in ("artifact_id", "kind", "display_name")}
        result_json = _catalog_register_artifact(
            config, artifact_id=artifact_id, kind=kind, display_name=display_name, **kwargs
        )
        try:
            result = _json.loads(result_json)
        except _json.JSONDecodeError:
            return JSONResponse({"error": "Internal registration error"}, status_code=500)
        status_code = 200 if result.get("success") or result.get("ok") else 400
        return JSONResponse(result, status_code=status_code)

    @mcp.custom_route("/catalog/remove", methods=["POST"])
    async def http_catalog_remove(request: Request) -> Response:
        """HTTP endpoint for catalog removal."""
        try:
            body = await request.json()
        except Exception as ex:
            return JSONResponse({"error": f"Invalid JSON body: {ex}"}, status_code=400)

        artifact_id = body.get("artifact_id", "")
        if not artifact_id:
            return JSONResponse({"error": "artifact_id is required"}, status_code=400)

        result_json = _catalog_remove_artifact(config, artifact_id)
        try:
            result = _json.loads(result_json)
        except _json.JSONDecodeError:
            return JSONResponse({"error": "Internal removal error"}, status_code=500)
        status_code = 200 if result.get("success") else 404
        return JSONResponse(result, status_code=status_code)

    @mcp.custom_route("/catalog/list", methods=["GET"])
    async def http_catalog_list(request: Request) -> Response:
        """HTTP endpoint for listing catalog artifacts."""
        kind = request.query_params.get("kind")
        artifacts = _catalog_list_artifacts(config, kind=kind)
        try:
            return JSONResponse(_json.loads(artifacts))
        except _json.JSONDecodeError:
            return JSONResponse({"error": "Internal list error"}, status_code=500)

    # --- T9.2: Budget synchronization tools ---

    if _is_enabled("aurarouter.budget.report_sync"):
        @mcp.tool(name="aurarouter.budget.report_sync")
        def report_budget_sync(payload_json: str) -> str:
            """Accept a cross-project budget sync report and store it.

            Args:
                payload_json: JSON string conforming to BudgetSyncMessage:
                    {"source": "aurarouter|auraxlm|auragrid",
                     "period_start": "<ISO datetime>",
                     "period_end": "<ISO datetime>",
                     "token_spend": {"input": 0, "output": 0},
                     "inference_cost_usd": 0.0,
                     "compute_cost_usd": 0.0}

            Returns:
                JSON: {"ok": true, "source": "..."} or {"error": "..."}.
            """
            return _report_budget_sync(budget_sync_store, payload_json)

    if _is_enabled("aurarouter.budget.global"):
        @mcp.tool(name="aurarouter.budget.global")
        def get_global_budget() -> str:
            """Return a merged view of all cross-project budget sync reports.

            Aggregates token spend and costs across aurarouter, auraxlm, and auragrid.
            Last-write-wins per source; resets on AuraRouter restart.

            Returns:
                JSON: {"period_start": "...", "period_end": "...",
                       "total_input_tokens": 0, "total_output_tokens": 0,
                       "total_inference_cost_usd": 0.0, "total_compute_cost_usd": 0.0,
                       "sources_reported": [...]}
            """
            return _get_global_budget(budget_sync_store)

    # --- v2.1: Rate-limit telemetry & stacked routing explainability ---

    if _is_enabled("aurarouter.ratelimit.status"):
        @mcp.tool(name="aurarouter.ratelimit.status")
        def ratelimit_status_tool(provider: str = "", model_id: str = "") -> str:
            """Return live multi-dimensional rate-limit utilization, headroom scores,
            and saturation states across providers and models."""
            return _ratelimit_status(fabric, provider=provider, model_id=model_id)

    if _is_enabled("aurarouter.routing.stack_status"):
        @mcp.tool(name="aurarouter.routing.stack_status")
        def routing_stack_status_tool() -> str:
            """Return Two-Stage RoutingPolicyStack mode, bandit status, and lock-free
            PosteriorSnapshotCache metrics."""
            return _routing_stack_status(fabric)

    if _is_enabled("aurarouter.routing.explain"):
        @mcp.tool(name="aurarouter.routing.explain")
        def routing_explain_tool(
            role: str = "coding",
            prompt: str = "",
            complexity_score: int = 5,
            intent: str = "DIRECT",
            session_id: str = "",
        ) -> str:
            """Dry-run Stage 1 eligibility filters and Stage 2 utility scoring for a
            role and return the full per-factor RoutingDecisionTrace."""
            return _routing_explain(
                fabric,
                role=role,
                prompt=prompt,
                complexity_score=complexity_score,
                intent=intent,
                session_id=session_id,
            )

    if _is_enabled("aurarouter.routing.recommend_for_taskgroup"):
        @mcp.tool(name="aurarouter.routing.recommend_for_taskgroup")
        def recommend_for_taskgroup_tool(
            scoring_entry: dict[str, Any] | str,
            tg_id: str = "",
        ) -> str:
            """Deterministically map a BLACK Task Group scoring.json entry (dict or JSON
            string) to an AuraRouter FMoE routing policy including recommended intent,
            role, required capabilities, local sovereignty gating, and remediation budget."""
            return _recommend_for_taskgroup(
                scoring_entry,
                tg_id=tg_id,
                fabric=fabric,
            )

    if _is_enabled("aurarouter.benchmarks.model"):
        @mcp.tool(name="aurarouter.benchmarks.model")
        def benchmarks_model_tool(model_id: str) -> str:
            """Retrieve benchmark scores (IFEval, Math, Arena Elo), quantization VRAM footprint,
            and Goodhart contamination audit for a model."""
            return _benchmarks_model(model_id)

    if _is_enabled("aurarouter.benchmarks.compare"):
        @mcp.tool(name="aurarouter.benchmarks.compare")
        def benchmarks_compare_tool(model_a: str, model_b: str) -> str:
            """Side-by-side metric delta comparison between two models."""
            return _benchmarks_compare(model_a, model_b)

    if _is_enabled("aurarouter.benchmarks.pareto"):
        @mcp.tool(name="aurarouter.benchmarks.pareto")
        def benchmarks_pareto_tool(
            metric: str = "hf_v2_avg",
            max_vram_gb: float = 0.0,
            quant: str = "q4_k_m",
        ) -> str:
            """Calculate hardware-constrained capability vs VRAM Pareto-optimal efficiency frontier."""
            vram_limit = float(max_vram_gb) if max_vram_gb > 0.0 else None
            return _benchmarks_pareto(metric=metric, max_vram_gb=vram_limit, quant=quant)

    if _is_enabled("aurarouter.fmoe.negotiate_budget"):
        @mcp.tool(name="aurarouter.fmoe.negotiate_budget")
        def fmoe_negotiate_budget_tool(
            role: str = "coding",
            model_id: str = "",
            requested_input_tokens: int = 0,
            reserved_output_tokens: int = -1,
            safety_margin_ratio: float = -1.0,
            parallel_lanes: int = 1,
            prefer_local: bool = False,
            route_profile: str = "",
        ) -> str:
            """Negotiate bounded token headroom and concurrency slots for an FMoE lane."""
            res_out = reserved_output_tokens if reserved_output_tokens >= 0 else None
            margin = (
                safety_margin_ratio
                if math.isfinite(safety_margin_ratio) and safety_margin_ratio >= 0.0
                else None
            )
            return _negotiate_budget(
                fabric,
                role=role,
                model_id=model_id,
                requested_input_tokens=max(0, requested_input_tokens),
                reserved_output_tokens=res_out,
                safety_margin_ratio=margin,
                parallel_lanes=max(1, parallel_lanes),
                prefer_local=prefer_local,
                route_profile=route_profile,
            )

    if _is_enabled("aurarouter.fmoe.telemetry"):
        @mcp.tool(name="aurarouter.fmoe.telemetry")
        def fmoe_telemetry_tool() -> str:
            """Return bounded, zero-daemon FMoE telemetry and active route-profile summary."""
            return _fabric_telemetry(fabric)

    @mcp.custom_route("/api/fmoe/telemetry", methods=["GET"])
    async def http_fmoe_telemetry(request: Request) -> Response:
        """HTTP endpoint returning bounded FMoE telemetry and active route-profile summary."""
        raw = _fabric_telemetry(fabric)
        try:
            return JSONResponse(_json.loads(raw))
        except _json.JSONDecodeError:
            return JSONResponse({"error": "Internal serialization error"}, status_code=500)

    @mcp.custom_route("/api/ratelimit/status", methods=["GET"])
    async def http_ratelimit_status(request: Request) -> Response:
        """HTTP endpoint returning rate-limit telemetry, optionally emitting RFC 8941 headers."""
        from aurarouter.ratelimit.parsers import format_ietf_ratelimit_headers

        provider = request.query_params.get("provider", "")
        model_id = request.query_params.get("model_id", "")
        raw = _ratelimit_status(fabric, provider=provider, model_id=model_id)
        try:
            payload = _json.loads(raw)
        except _json.JSONDecodeError:
            return JSONResponse({"error": "Internal serialization error"}, status_code=500)

        headers: dict[str, str] = {}
        rl_cfg = config.get_rate_limits_config()
        emit_ietf = bool(rl_cfg.get("emit_ietf_headers", False)) or (
            request.query_params.get("ietf") in ("1", "true", "yes")
        )
        if emit_ietf:
            if provider and model_id:
                u = fabric.rate_limit_tracker.get_utilization(model_id, provider)
                clamped_rpm_u = _clamp_unit_float(getattr(u, "rpm_utilization", 0.0))
                rem_pct = max(0, min(100, int((1.0 - clamped_rpm_u) * 100)))
                reset_s = _guard_reset_seconds(getattr(u, "seconds_until_reset", 60.0))
                headers.update(
                    format_ietf_ratelimit_headers(
                        rpm_limit=100,
                        rpm_remaining=rem_pct,
                        rpm_reset_s=reset_s,
                    )
                )
            else:
                all_u = fabric.rate_limit_tracker.get_all_utilizations()
                max_u = max(
                    (_clamp_unit_float(v.get("composite_utilization", 0.0)) for v in all_u.values()),
                    default=0.0,
                )
                max_rst = max(
                    (_guard_reset_seconds(v.get("seconds_until_reset", 0.0)) for v in all_u.values()),
                    default=60.0,
                )
                rem_pct = max(0, min(100, int((1.0 - _clamp_unit_float(max_u)) * 100)))
                headers.update(
                    format_ietf_ratelimit_headers(
                        rpm_limit=100,
                        rpm_remaining=rem_pct,
                        rpm_reset_s=_guard_reset_seconds(max_rst),
                    )
                )

        return JSONResponse(payload, headers=headers)

    if (
        hasattr(config, "is_mcp_compact_descriptions_enabled")
        and config.is_mcp_compact_descriptions_enabled()
    ):
        for tool in mcp._tool_manager.list_tools():
            if getattr(tool, "description", None):
                tool.description = _compact_tool_description(tool.description)

    return mcp

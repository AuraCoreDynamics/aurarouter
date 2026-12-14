"""
AuraRouter services exposed as AuraGrid services.

This module wraps aurarouter's routing roles as AuraGrid-compatible services
that can be discovered and called by other grid applications.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, List, Mapping, Optional

from aurarouter.budgeter import build_prefix_stable_prompt
from aurarouter.config import ConfigLoader as CoreConfigLoader
from aurarouter.fabric import ComputeFabric
from aurarouter.mcp_tools import (
    _get_max_plan_steps,
    _get_or_create_pipeline,
    _summarize_prior_steps,
)
from aurarouter.routing import analyze_intent, generate_plan

from .context_ref import ContextRef, resolve_context_payload

logger = logging.getLogger(__name__)

try:
    from auragrid import auragrid_method, auragrid_service
except ImportError:
    logger.warning(
        "AuraGrid SDK not found — running in standalone mode. "
        "Grid integration will not be available."
    )

    # Fallback decorators if auragrid-sdk not installed
    def auragrid_service(name: str):
        return lambda cls: cls

    def auragrid_method():
        return lambda fn: fn


def _extract_text(res: Any) -> Optional[str]:
    """Extract plain string text from a GenerateResult or legacy string mock."""
    if res is None:
        return None
    if isinstance(res, str):
        return res
    text_attr = getattr(res, "text", None)
    if isinstance(text_attr, str):
        return text_attr
    return str(res)


def _get_real_config(fabric: Any) -> Optional[CoreConfigLoader]:
    """Return the underlying CoreConfigLoader only when it is a real ConfigLoader instance."""
    for attr in ("config", "_config"):
        candidate = getattr(fabric, attr, None)
        if isinstance(candidate, CoreConfigLoader):
            return candidate
    return None


def _classify_with_local_pipeline(
    fabric: Any,
    task: str,
    context: str = "",
) -> Optional[tuple[str, int]]:
    """Attempt zero-token local intent classification via AnalyzerPipeline when enabled."""
    cfg = _get_real_config(fabric)
    if cfg is None or not cfg.is_analyzer_pipeline_enabled():
        return None
    try:
        from aurarouter.intent_registry import build_intent_registry

        intent_reg = build_intent_registry(cfg)
        pipeline = _get_or_create_pipeline(cfg, fabric, intent_reg)
        if pipeline is None:
            return None
        analysis = pipeline.run(task, context=context)
        if analysis is not None and getattr(analysis, "intent", None):
            complexity = max(1, min(10, int(getattr(analysis, "complexity_score", 3) or 3)))
            return (str(analysis.intent), complexity)
    except Exception as exc:
        logger.debug("Local AnalyzerPipeline classification skipped: %s", exc)
    return None


def _parse_classification_fallback(raw_value: Any) -> tuple[str, int, bool]:
    """Normalize a TriageResult, JSON string, or plain string into (intent, complexity, success)."""
    if raw_value is None:
        return ("SIMPLE_CODE", 1, False)
    intent_attr = getattr(raw_value, "intent", None)
    if isinstance(intent_attr, str) and intent_attr:
        comp_attr = getattr(raw_value, "complexity", getattr(raw_value, "complexity_score", 3))
        try:
            comp_int = max(1, min(10, int(comp_attr)))
        except (TypeError, ValueError):
            comp_int = 3
        return (intent_attr, comp_int, True)

    text = _extract_text(raw_value)
    if not text:
        return ("SIMPLE_CODE", 1, False)
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict) and parsed.get("intent"):
            comp = max(1, min(10, int(parsed.get("complexity", 3) or 3)))
            return (str(parsed["intent"]), comp, True)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return (stripped, 3, True)


def _extract_context_inputs(
    context: Optional[Dict[str, Any]],
    context_ref: Optional[Mapping[str, Any] | ContextRef] = None,
) -> tuple[str, Optional[Mapping[str, Any] | ContextRef]]:
    """Unpack inline file_context and optional ContextRef from a service `context` dict."""
    inline_text = ""
    effective_ref = context_ref
    if isinstance(context, dict):
        raw_inline = context.get("file_context") or context.get("context") or ""
        if isinstance(raw_inline, str):
            inline_text = raw_inline
        if effective_ref is None and context.get("context_ref") is not None:
            cand = context.get("context_ref")
            if isinstance(cand, (Mapping, ContextRef)):
                effective_ref = cand
    return inline_text, effective_ref


@auragrid_service(name="RouterService")
class RouterService:
    """
    Intent classification service.

    Analyzes incoming tasks to determine routing strategy.
    """

    def __init__(self, fabric: ComputeFabric, storage_client: Optional[Any] = None):
        """Initialize with ComputeFabric and optional AuraGrid AsyncStorageClient."""
        self.fabric = fabric
        self._storage_client = storage_client

    def set_storage_client(self, storage_client: Optional[Any]) -> None:
        """Attach an AuraGrid storage client for resolving CAS blob URIs."""
        self._storage_client = storage_client

    async def _resolve_grid_images(self, images: Optional[List[Any]]) -> List[Any]:
        if not images:
            return []
        resolved: List[Any] = []
        for item in images:
            if isinstance(item, dict) and "storage_uri" in item:
                if self._storage_client is None:
                    raise RuntimeError("Grid storage_client is required to resolve storage_uri blobs")
                uri = str(item["storage_uri"])
                raw_bytes = await self._storage_client.read(uri)
                if raw_bytes is None:
                    raise FileNotFoundError(f"Grid blob not found at {uri}")
                expected_sha = item.get("sha256")
                if expected_sha:
                    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                    if actual_sha.lower() != str(expected_sha).lower():
                        raise ValueError(
                            f"Grid blob SHA-256 mismatch for {uri}: expected {expected_sha}, got {actual_sha}"
                        )
                resolved.append(raw_bytes)
            else:
                resolved.append(item)
        return resolved

    @auragrid_method()
    async def execute_multimodal(
        self,
        task: str,
        context: str = "",
        images: Optional[List[Any]] = None,
        response_schema: Optional[Dict[str, Any]] = None,
        intent: Optional[str] = None,
        execution_mode: Optional[str] = None,
        prefer_local: bool = False,
        role_override: Optional[str] = None,
        context_ref: Optional[Mapping[str, Any] | ContextRef] = None,
    ) -> Dict[str, Any]:
        """Execute a multimodal or structured extraction request on this AuraRouter MAS node."""
        resolved_images = await self._resolve_grid_images(images)
        resolved_ctx, focus_symbols = await resolve_context_payload(
            file_context=context,
            context_ref=context_ref,
            storage_client=self._storage_client,
        )
        effective_intent = intent or ("VISION_EXTRACTION" if resolved_images else "EXTRACTION")
        target_role = role_override or (
            "vision" if effective_intent in ("VISION_OCR", "VISION_EXTRACTION") else "coding"
        )
        cfg = _get_real_config(self.fabric)
        if not role_override and target_role == "vision" and cfg and not cfg.get_role_chain("vision"):
            target_role = "coding"

        exec_opts: Dict[str, Any] = {"intent": effective_intent}
        if focus_symbols:
            exec_opts["focus_symbols"] = sorted(focus_symbols)
        if resolved_images:
            exec_opts["images"] = resolved_images
        if response_schema is not None:
            exec_opts["response_schema"] = response_schema
        if execution_mode:
            exec_opts["execution_mode"] = execution_mode

        chain_override: Optional[List[str]] = None
        if prefer_local and hasattr(self.fabric, "get_local_chain") and cfg:
            local_chain = self.fabric.get_local_chain(target_role) or []
            full_chain = cfg.get_role_chain(target_role) or []
            if local_chain:
                chain_override = local_chain + [m for m in full_chain if m not in local_chain]

        prompt, _ = build_prefix_stable_prompt(
            static_context=f"CONTEXT:\n{resolved_ctx}" if resolved_ctx else "",
            dynamic_task=f"TASK: {task}" if resolved_ctx else task,
        )
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            None,
            lambda: self.fabric.execute(
                target_role,
                prompt,
                json_mode=response_schema is not None,
                options=exec_opts,
                chain_override=chain_override,
            ),
        )
        text = _extract_text(res) or ""
        return {
            "output": text,
            "intent": str(effective_intent),
            "model_id": str(getattr(res, "model_id", "") or "") if res else "",
            "provider": str(getattr(res, "provider", "") or "") if res else "",
            "input_tokens": int(getattr(res, "input_tokens", 0) or 0) if res else 0,
            "output_tokens": int(getattr(res, "output_tokens", 0) or 0) if res else 0,
            "success": bool(text),
        }

    @auragrid_method()
    async def classify_intent(
        self,
        task_description: str,
        context: Optional[Dict[str, Any]] = None,
        context_ref: Optional[Mapping[str, Any] | ContextRef] = None,
    ) -> Dict[str, Any]:
        """Classify a task intent using local AnalyzerPipeline first, returning JSON primitives."""
        inline_ctx, eff_ref = _extract_context_inputs(context, context_ref)
        resolved_ctx, _ = await resolve_context_payload(
            file_context=inline_ctx,
            context_ref=eff_ref,
            storage_client=self._storage_client,
        )

        local_hit = _classify_with_local_pipeline(self.fabric, task_description, context=resolved_ctx)
        if local_hit is not None:
            intent_str, complexity_int = local_hit
            return {
                "classification": str(intent_str),
                "complexity": int(complexity_int),
                "task": str(task_description),
                "success": True,
            }

        loop = asyncio.get_running_loop()
        cfg = _get_real_config(self.fabric)
        classify_prompt = (
            f"{task_description}\n\nCONTEXT:\n{resolved_ctx}" if resolved_ctx else task_description
        )
        if cfg is not None:
            triage = await loop.run_in_executor(None, analyze_intent, self.fabric, classify_prompt)
            intent_str, complexity_int, ok = _parse_classification_fallback(triage)
        else:
            raw_decision = await loop.run_in_executor(
                None,
                self.fabric.execute,
                "router",
                classify_prompt,
                False,
            )
            intent_str, complexity_int, ok = _parse_classification_fallback(raw_decision)

        return {
            "classification": str(intent_str) if ok else "",
            "complexity": int(complexity_int),
            "task": str(task_description),
            "success": bool(ok),
        }


@auragrid_service(name="ReasoningService")
class ReasoningService:
    """
    Architectural planning service.

    Generates execution plans for complex tasks.
    """

    def __init__(self, fabric: ComputeFabric, storage_client: Optional[Any] = None):
        """Initialize with ComputeFabric instance."""
        self.fabric = fabric
        self._storage_client = storage_client

    def set_storage_client(self, storage_client: Optional[Any]) -> None:
        """Attach an AuraGrid storage client for resolving CAS blob URIs."""
        self._storage_client = storage_client

    @auragrid_method()
    async def generate_plan(
        self,
        intent: str,
        context: Optional[Dict[str, Any]] = None,
        context_ref: Optional[Mapping[str, Any] | ContextRef] = None,
    ) -> Dict[str, Any]:
        """Generate a bounded JSON-serializable execution plan (`list[str]`) for an intent."""
        inline_ctx, eff_ref = _extract_context_inputs(context, context_ref)
        resolved_ctx, _ = await resolve_context_payload(
            file_context=inline_ctx,
            context_ref=eff_ref,
            storage_client=self._storage_client,
        )

        max_steps = _get_max_plan_steps(self.fabric)
        loop = asyncio.get_running_loop()
        cfg = _get_real_config(self.fabric)

        steps: List[str] = []
        raw_succeeded = False
        if cfg is not None:
            planned = await loop.run_in_executor(
                None, generate_plan, self.fabric, intent, resolved_ctx
            )
            if planned:
                steps = [str(s) for s in planned if s is not None and str(s).strip()][:max_steps]
                raw_succeeded = len(steps) > 0
        else:
            plan_input = f"CONTEXT:\n{resolved_ctx}\n\nTASK: {intent}" if resolved_ctx else intent
            raw_plan = await loop.run_in_executor(
                None,
                self.fabric.execute,
                "reasoning",
                plan_input,
                True,
            )
            plan_text = _extract_text(raw_plan)
            if plan_text:
                raw_succeeded = True
                try:
                    parsed = json.loads(plan_text)
                    if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
                        parsed = parsed["steps"]
                    if isinstance(parsed, list):
                        steps = [str(item) for item in parsed if item is not None][:max_steps]
                    else:
                        steps = [str(parsed)]
                except (json.JSONDecodeError, TypeError, ValueError):
                    steps = [plan_text]

        return {
            "steps": steps,
            "intent": str(intent),
            "step_count": int(len(steps)),
            "success": bool(raw_succeeded),
        }


@auragrid_service(name="CodingService")
class CodingService:
    """
    Code generation service.

    Generates code based on a plan step.
    """

    def __init__(self, fabric: ComputeFabric, storage_client: Optional[Any] = None):
        """Initialize with ComputeFabric instance."""
        self.fabric = fabric
        self._storage_client = storage_client

    def set_storage_client(self, storage_client: Optional[Any]) -> None:
        """Attach an AuraGrid storage client for resolving CAS blob URIs."""
        self._storage_client = storage_client

    @auragrid_method()
    async def generate_code(
        self,
        plan_step: str,
        language: str = "python",
        context_ref: Optional[Mapping[str, Any] | ContextRef] = None,
        diff_only: bool = False,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate code for a plan step, returning JSON-serializable string primitives."""
        inline_ctx, eff_ref = _extract_context_inputs(context, context_ref)
        resolved_ctx, focus_symbols = await resolve_context_payload(
            file_context=inline_ctx,
            context_ref=eff_ref,
            storage_client=self._storage_client,
        )

        directive = (
            "Return ONLY a valid unified diff patch."
            if diff_only
            else "Return ONLY valid code."
        )
        if resolved_ctx or diff_only:
            prompt, _ = build_prefix_stable_prompt(
                role_instruction=f"You are an expert {language} engineer.",
                static_context=f"CONTEXT:\n{resolved_ctx}" if resolved_ctx else "",
                dynamic_task=f"Generate {language} code for: {plan_step}",
                output_directive=directive,
            )
        else:
            prompt = f"Generate {language} code for: {plan_step}"

        loop = asyncio.get_running_loop()
        cfg = _get_real_config(self.fabric)
        if cfg is not None:
            exec_opts: Dict[str, Any] = {"intent": "SIMPLE_CODE"}
            if focus_symbols:
                exec_opts["focus_symbols"] = sorted(focus_symbols)
            raw_code = await loop.run_in_executor(
                None,
                lambda: self.fabric.execute("coding", prompt, False, options=exec_opts),
            )
        else:
            raw_code = await loop.run_in_executor(
                None,
                self.fabric.execute,
                "coding",
                prompt,
                False,
            )

        code_text = _extract_text(raw_code)
        return {
            "code": code_text if code_text is not None else "",
            "language": str(language),
            "plan_step": str(plan_step),
            "diff_only": bool(diff_only),
            "success": bool(code_text is not None and len(code_text) > 0),
        }


@auragrid_service(name="UnifiedRouterService")
class UnifiedRouterService:
    """
    Unified intelligent code generation service.

    Coordinates routing, planning, and code generation.
    """

    def __init__(self, fabric: ComputeFabric, storage_client: Optional[Any] = None):
        """Initialize with ComputeFabric instance."""
        self._fabric = fabric
        self._storage_client = storage_client

    def set_storage_client(self, storage_client: Optional[Any]) -> None:
        """Attach an AuraGrid storage client for resolving CAS blob URIs."""
        self._storage_client = storage_client

    @auragrid_method()
    async def intelligent_code_gen(
        self,
        task_description: str,
        file_context: str = "",
        language: str = "python",
        context_ref: Optional[Mapping[str, Any] | ContextRef] = None,
    ) -> str:
        """AuraRouter V3: Multi-model routing with Local Intent Gating and Bounded Auto-Planning."""
        resolved_ctx, focus_symbols = await resolve_context_payload(
            file_context=file_context,
            context_ref=context_ref,
            storage_client=self._storage_client,
        )

        loop = asyncio.get_running_loop()
        local_hit = _classify_with_local_pipeline(
            self._fabric, task_description, context=resolved_ctx
        )
        if local_hit is not None:
            triage_intent, triage_complexity = local_hit
        else:
            triage_res = await loop.run_in_executor(
                None, analyze_intent, self._fabric, task_description
            )
            triage_intent, triage_complexity, _ = _parse_classification_fallback(triage_res)

        exec_options: Dict[str, Any] = {
            "intent": str(triage_intent),
            "complexity_score": int(triage_complexity),
        }
        if focus_symbols:
            exec_options["focus_symbols"] = sorted(focus_symbols)

        static_ctx_block = f"CONTEXT:\n{resolved_ctx}" if resolved_ctx else ""

        if triage_intent in ("SIMPLE_CODE", "DIRECT"):
            prompt, _ = build_prefix_stable_prompt(
                role_instruction=f"You are an expert {language} code generator.",
                static_context=static_ctx_block,
                dynamic_task=f"TASK: {task_description}\nLANG: {language}",
                output_directive="CODE ONLY.",
            )
            raw_res = await loop.run_in_executor(
                None,
                lambda: self._fabric.execute("coding", prompt, options=exec_options),
            )
            text = _extract_text(raw_res)
            return text if text else "Error: Generation failed."

        # Multi-step COMPLEX_REASONING path with bounded plan steps and step digests
        plan = await loop.run_in_executor(
            None, generate_plan, self._fabric, task_description, resolved_ctx
        )
        max_steps = _get_max_plan_steps(self._fabric)
        bounded_plan = [str(s) for s in (plan or []) if s is not None and str(s).strip()][:max_steps]
        if not bounded_plan:
            bounded_plan = [task_description]

        output: list[str] = []
        for i, step in enumerate(bounded_plan):
            prior_digest = (
                f"PREVIOUS_CODE_DIGEST:\n{_summarize_prior_steps(output, max_tokens=600)}"
                if output
                else ""
            )
            step_prompt, _ = build_prefix_stable_prompt(
                role_instruction=f"You are an expert {language} code generator.",
                static_context=static_ctx_block,
                prior_step_digest=prior_digest,
                dynamic_task=f"GOAL: {step}\nLANG: {language}",
                output_directive="Return ONLY valid code.",
            )
            raw_code = await loop.run_in_executor(
                None,
                lambda sp=step_prompt: self._fabric.execute("coding", sp, options=exec_options),
            )
            code_text = _extract_text(raw_code)
            if code_text:
                output.append(f"\n# --- Step {i + 1}: {step} ---\n{code_text}")
            else:
                output.append(f"\n# Step {i + 1} Failed.")

        return "\n".join(output)


@auragrid_service(name="AuraCatalog")
class AuraCatalogService:
    """Catalog management service exposed to AuraGrid MAS."""

    def __init__(self, config=None, registration_store=None):
        self.config = config
        self.registration_store = registration_store

    @auragrid_method()
    async def Register(
        self,
        artifact_id: str,
        kind: str = "service",
        display_name: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Register an artifact in the unified catalog."""
        from aurarouter.mcp_tools import catalog_register_artifact

        if not display_name:
            display_name = artifact_id
        res_str = catalog_register_artifact(
            self.config,
            artifact_id=artifact_id,
            kind=kind,
            display_name=display_name,
            **kwargs,
        )
        try:
            return json.loads(res_str)
        except Exception:
            return {"success": True, "artifact_id": artifact_id, "kind": kind}

    @auragrid_method()
    async def Remove(self, artifact_id: str) -> Dict[str, Any]:
        """Remove an artifact from the unified catalog."""
        from aurarouter.mcp_tools import catalog_remove_artifact

        res_str = catalog_remove_artifact(self.config, artifact_id=artifact_id)
        try:
            return json.loads(res_str)
        except Exception:
            return {"success": True, "artifact_id": artifact_id}

    @auragrid_method()
    async def List(self, kind: Optional[str] = None) -> Any:
        """List artifacts from the unified catalog."""
        from aurarouter.mcp_tools import catalog_list_artifacts

        res_str = catalog_list_artifacts(self.config, kind=kind)
        try:
            return json.loads(res_str)
        except Exception:
            return []

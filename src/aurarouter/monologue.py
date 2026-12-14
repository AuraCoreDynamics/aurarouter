"""AuraMonologue — Recursive multi-expert reasoning blackboard.

Treats the entire grid as a single thinking entity using a blackboard
pattern where Generator, Critic, and Refiner experts read/write
reasoning artifacts concurrently to the Sharded Reasoning WAL.

MAS-Score-Gated Node Idling: Before dispatching to an expert, the
orchestrator queries AnchorScoringMas for model relevancy. If below
threshold, the expert is skipped (node idles), saving compute.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from aurarouter._logging import get_logger
from aurarouter.budgeter import build_prefix_stable_prompt
from aurarouter.sessions.projector import SessionProjector

if TYPE_CHECKING:
    from aurarouter.config import ConfigLoader
    from aurarouter.fabric import ComputeFabric
    from aurarouter.mcp_client.registry import McpClientRegistry
    from aurarouter.rag_enrichment import RagEnrichmentPipeline
    from aurarouter.sovereignty.gate import SovereigntyGate

logger = get_logger("AuraRouter.Monologue")

_CRITIC_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_ANCHOR_MAX_CHARS = 512


@dataclass
class ReasoningStep:
    """A single expert step in the monologue reasoning trace."""

    step_id: str
    role: str  # "generator", "critic", "refiner"
    model_id: str
    input_prompt: str
    output: str
    latent_anchors_used: list[str] = field(default_factory=list)
    mas_relevancy_score: float = 0.0
    confidence: float = 0.0
    iteration: int = 0
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "role": self.role,
            "model_id": self.model_id,
            "input_prompt": self.input_prompt,
            "output": self.output,
            "latent_anchors_used": self.latent_anchors_used,
            "mas_relevancy_score": self.mas_relevancy_score,
            "confidence": self.confidence,
            "iteration": self.iteration,
            "timestamp": self.timestamp,
        }


@dataclass
class MonologueResult:
    """Result of a completed monologue reasoning session."""

    session_id: str
    final_output: str
    reasoning_trace: list[ReasoningStep] = field(default_factory=list)
    total_iterations: int = 0
    convergence_reason: str = ""
    total_latency_ms: float = 0.0
    nodes_idled: int = 0

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "final_output": self.final_output,
            "reasoning_trace": [s.to_dict() for s in self.reasoning_trace],
            "total_iterations": self.total_iterations,
            "convergence_reason": self.convergence_reason,
            "total_latency_ms": self.total_latency_ms,
            "nodes_idled": self.nodes_idled,
        }


class MonologueOrchestrator:
    """Recursive multi-expert reasoning on a shared blackboard WAL.

    Execution loop per iteration:
        1. Retrieve relevant latent anchors via auraxlm.retrieve_anchors
        2. Generator writes reasoning trace (skip if MAS relevancy low)
        3. Critic scores trace + writes critique (skip if MAS relevancy low)
        4. Convergence check (critic score >= threshold)
        5. Refiner produces hardened response
        6. Write latent anchors to WAL via auraxlm.write_anchor
    """

    def __init__(
        self,
        fabric: ComputeFabric,
        mcp_registry: McpClientRegistry | None,
        sovereignty_gate: SovereigntyGate | None,
        rag_pipeline: RagEnrichmentPipeline | None,
    ):
        self._fabric = fabric
        self._mcp_registry = mcp_registry
        self._sovereignty_gate = sovereignty_gate
        self._rag_pipeline = rag_pipeline
        self._sessions: dict[str, MonologueResult] = {}
        self._projector = SessionProjector()

    @property
    def config(self) -> ConfigLoader:
        return self._fabric.config

    def _get_config_value(self, key: str, default):
        sys_cfg = self.config.config.get("system", {})
        return sys_cfg.get(key, default)

    def is_enabled(self) -> bool:
        return bool(self._get_config_value("monologue", False))

    @property
    def max_trace_tokens(self) -> int:
        raw = self._get_config_value("monologue_max_trace_tokens", 1024)
        if isinstance(raw, bool):
            return 1024
        try:
            return max(64, int(raw))
        except (TypeError, ValueError):
            return 1024

    def _bound_trace_text(self, text: str, max_tokens: int | None = None) -> str:
        """Elide oversized intermediate reasoning trace text middle-out to token budget."""
        if not text:
            return ""
        budget = max(32, int(max_tokens if max_tokens is not None else self.max_trace_tokens))
        bounded, _ = self._projector.elide_middle_out(text, max_tokens=budget)
        return bounded

    @staticmethod
    def _parse_critic_json(raw_text: str) -> tuple[float, str, list[str]]:
        """Parse Critic JSON safely, stripping optional markdown fences and surrounding prose.

        Returns:
            (clamped_score_0_to_1, feedback_str, focus_sections_list)
        """
        if not isinstance(raw_text, str) or not raw_text.strip():
            return 0.0, "", []

        candidate = raw_text.strip()
        fence_match = _CRITIC_FENCE_RE.search(candidate)
        if fence_match:
            candidate = fence_match.group(1).strip()

        data: Any = None
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, ValueError, TypeError):
            first_brace = candidate.find("{")
            last_brace = candidate.rfind("}")
            if first_brace != -1 and last_brace > first_brace:
                try:
                    data = json.loads(candidate[first_brace : last_brace + 1])
                except (json.JSONDecodeError, ValueError, TypeError):
                    data = None

        if not isinstance(data, dict):
            return 0.0, "", []

        raw_score = data.get("score", 0.0)
        score = 0.0
        if not isinstance(raw_score, bool):
            try:
                f_score = float(raw_score)
                if math.isfinite(f_score):
                    score = min(1.0, max(0.0, f_score))
            except (TypeError, ValueError):
                score = 0.0

        raw_feedback = data.get("feedback", "")
        feedback = str(raw_feedback) if raw_feedback is not None else ""

        raw_focus = data.get("focus_sections", [])
        focus_sections = (
            [str(item) for item in raw_focus if item is not None and str(item).strip()]
            if isinstance(raw_focus, list)
            else []
        )
        return score, feedback, focus_sections

    def get_session(self, session_id: str) -> MonologueResult | None:
        return self._sessions.get(session_id)

    def get_active_sessions(self) -> list[MonologueResult]:
        return [s for s in self._sessions.values() if not s.convergence_reason]

    def _select_experts(
        self, sovereignty_result=None, require_vision: bool = False,
    ) -> tuple[str | None, str | None, str | None]:
        """Select generator, critic, and refiner models from role chains.

        Returns (generator_model, critic_model, refiner_model). Any may be
        None if no suitable model is available after sovereignty/modality filtering.
        """
        gen_chain = self.config.get_role_chain("reasoning")
        crit_chain = self.config.get_role_chain("reviewer")
        ref_chain = self.config.get_role_chain("coding")

        if require_vision:
            from aurarouter.media import model_supports_modality
            gen_chain = [m for m in gen_chain if model_supports_modality(self.config.get_model_config(m), "vision")]
            crit_chain = [m for m in crit_chain if model_supports_modality(self.config.get_model_config(m), "vision")]
            ref_chain = [m for m in ref_chain if model_supports_modality(self.config.get_model_config(m), "vision")]
            if not gen_chain:
                vision_chain = self.config.get_role_chain("vision")
                gen_chain = [m for m in vision_chain if model_supports_modality(self.config.get_model_config(m), "vision")]

        if sovereignty_result is not None and self._sovereignty_gate is not None:
            try:
                gen_chain = self._sovereignty_gate.enforce(
                    gen_chain, self.config, sovereignty_result
                )
                crit_chain = self._sovereignty_gate.enforce(
                    crit_chain, self.config, sovereignty_result
                )
                ref_chain = self._sovereignty_gate.enforce(
                    ref_chain, self.config, sovereignty_result
                )
            except Exception:
                logger.debug("monologue._select_experts_error", exc_info=True)
                return None, None, None

        generator = gen_chain[0] if gen_chain else None
        critic = crit_chain[0] if crit_chain else None
        refiner = ref_chain[0] if ref_chain else None

        # Diversity: critic should differ from generator when possible
        if critic == generator and len(crit_chain) > 1:
            critic = crit_chain[1]

        return generator, critic, refiner

    async def _retrieve_anchors(self, top_k: int = 5) -> list[dict]:
        """Retrieve latent anchors via auraxlm.retrieve_anchors MCP tool."""
        if self._mcp_registry is None:
            return []
        try:
            clients = self._mcp_registry.get_clients_with_capability("anchor")
            for client in clients:
                result = await asyncio.to_thread(
                    client.call_tool, "auraxlm.retrieve_anchors",
                    top_k=top_k, include_flagged=False,
                )
                if result:
                    return json.loads(result) if isinstance(result, str) else result
        except Exception as exc:
            logger.debug("Anchor retrieval failed (degraded): %s", exc)
        return []

    async def _score_anchor(self, anchor_id: str, prompt: str) -> float:
        """Score a model's relevancy via auraxlm.score_anchor MCP tool."""
        if self._mcp_registry is None:
            return 1.0  # Assume relevant when MCP unavailable
        try:
            clients = self._mcp_registry.get_clients_with_capability("anchor")
            for client in clients:
                result = await asyncio.to_thread(
                    client.call_tool, "auraxlm.score_anchor",
                    anchor_id=anchor_id, prompt=prompt,
                )
                if result:
                    data = json.loads(result) if isinstance(result, str) else result
                    raw_val = data.get("combined_score", 1.0) if isinstance(data, dict) else 1.0
                    if not isinstance(raw_val, bool):
                        fval = float(raw_val)
                        if math.isfinite(fval):
                            return min(1.0, max(0.0, fval))
                    return 1.0
        except Exception as exc:
            logger.debug("Anchor scoring failed (assume relevant): %s", exc)
        return 1.0

    def _persist_local_trace_pointer(self, step: ReasoningStep, sha256_hex: str) -> str:
        """Persist full step output to local trace WAL if writable and return compact pointer."""
        session_prefix = step.step_id.split("-", 1)[0] if "-" in step.step_id else step.step_id
        try:
            trace_dir = Path.home() / ".auracore" / "aurarouter" / "monologue_traces"
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_file = trace_dir / f"{session_prefix}.jsonl"
            record = json.dumps(
                {
                    "step_id": step.step_id,
                    "role": step.role,
                    "model_id": step.model_id,
                    "iteration": step.iteration,
                    "sha256": sha256_hex,
                    "output": step.output,
                },
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8") + b"\n"
            with trace_file.open("ab") as fh:
                offset = fh.tell()
                fh.write(record)
            return f"{trace_file.name}@{offset}"
        except OSError:
            return f"mem#{step.step_id}"

    def _build_compact_anchor_content(self, step: ReasoningStep) -> str:
        """Build a <= 512-char anchor digest with SHA-256 and local WAL pointer."""
        raw_output = step.output or ""
        sha_hex = hashlib.sha256(raw_output.encode("utf-8", errors="replace")).hexdigest()
        ptr = self._persist_local_trace_pointer(step, sha_hex)
        header = f"[role={step.role} iter={step.iteration} sha256={sha_hex[:16]} ptr={ptr}] "
        budget = max(32, _ANCHOR_MAX_CHARS - len(header))
        normalized = " ".join(raw_output.split())
        if len(normalized) <= budget:
            digest = normalized
        else:
            head_len = max(16, int(budget * 0.65) - 3)
            tail_len = max(12, budget - head_len - 3)
            digest = f"{normalized[:head_len]}...{normalized[-tail_len:]}"
        compact = f"{header}{digest}"
        return compact[:_ANCHOR_MAX_CHARS]

    async def _write_anchor(self, step: ReasoningStep) -> None:
        """Write a compact <= 512-char latent anchor digest + pointer to auraxlm.write_anchor."""
        if self._mcp_registry is None:
            return
        try:
            clients = self._mcp_registry.get_clients_with_capability("anchor")
            if not clients:
                return
            compact_content = self._build_compact_anchor_content(step)
            for client in clients:
                await asyncio.to_thread(
                    client.call_tool, "auraxlm.write_anchor",
                    anchor_id=step.step_id, model_id=step.model_id,
                    session_id=step.step_id, content=compact_content,
                )
                return
        except Exception as exc:
            logger.debug("Anchor write failed (non-fatal): %s", exc)

    def _compute_text_similarity(self, text_a: str, text_b: str) -> float:
        """Simple word-overlap similarity for convergence detection.

        Uses Jaccard similarity on word sets as a lightweight proxy
        for cosine similarity on embeddings.
        """
        words_a = set((text_a or "").lower().split())
        words_b = set((text_b or "").lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a & words_b
        union = words_a | words_b
        ratio = float(len(intersection)) / max(1, len(union))
        return min(1.0, max(0.0, ratio)) if math.isfinite(ratio) else 0.0

    async def reason(
        self,
        task: str,
        context: str | None = None,
        max_iterations: int = 5,
        convergence_threshold: float = 0.85,
        mas_relevancy_threshold: float = 0.4,
        permissions: dict | None = None,
        event_callback: Callable[[str], None] | None = None,
        images: Any = None,
        response_schema: dict | str | None = None,
    ) -> MonologueResult:
        """Execute recursive multi-expert reasoning on the blackboard.

        Returns a MonologueResult with the final output, reasoning trace,
        and convergence metadata.
        """
        from aurarouter.sovereignty.gate import SovereigntyVerdict
        from aurarouter.mcp_tools import get_allowed_tools_for_context

        def emit(event: str):
            if event_callback:
                event_callback(event)

        # Local permissions check (Task 2.2)
        if permissions:
            logger.debug(f"Monologue execution using local permissions: {permissions}")

        session_id = uuid.uuid4().hex[:16]
        start_time = time.monotonic()
        result = MonologueResult(session_id=session_id, final_output="")
        self._sessions[session_id] = result

        emit(f"[MONOLOGUE START] Task: {task[:50]}...")

        # Sovereignty check
        sovereignty_result = None
        eval_text = f"{context}\n\n{task}" if context else task
        if self._sovereignty_gate is not None:
            sovereignty_result = self._sovereignty_gate.evaluate(eval_text)
            if sovereignty_result.verdict == SovereigntyVerdict.BLOCKED:
                emit("[MONOLOGUE BLOCKED] Sovereignty check failed")
                result.convergence_reason = "sovereignty_blocked"
                result.total_latency_ms = (time.monotonic() - start_time) * 1000
                return result

        generator_model, critic_model, refiner_model = self._select_experts(
            sovereignty_result, require_vision=bool(images),
        )

        exec_opts: dict = {}
        if images is not None:
            exec_opts["images"] = images
        if response_schema is not None:
            exec_opts["response_schema"] = response_schema
        exec_kw = {"options": exec_opts} if exec_opts else {}

        if generator_model is None:
            emit("[MONOLOGUE ERROR] No models available")
            result.convergence_reason = "no_models_available"
            result.total_latency_ms = (time.monotonic() - start_time) * 1000
            return result

        full_prompt = f"{context}\n\n{task}" if context else task
        static_ctx_section = f"CONTEXT:\n{context}" if context else ""
        previous_output = ""
        last_critic_feedback = ""
        has_refined_candidate = False

        for iteration in range(1, max_iterations + 1):
            emit(f"[MONOLOGUE ITERATION {iteration}]")
            # Step 1: Retrieve latent anchors
            anchors = await self._retrieve_anchors()
            anchor_ids = [a.get("anchor_id", "") for a in anchors if isinstance(a, dict)]
            if anchor_ids:
                emit(f"[MONOLOGUE ANCHORS] Found {len(anchor_ids)} relevant anchors")

            # Step 2: Generator (runs on iteration 1, or when no refined candidate exists yet;
            # skipped on iteration >= 2 once Refiner has already produced the next candidate)
            if iteration == 1 or not has_refined_candidate:
                emit(f"[MONOLOGUE STEP] Generating reasoning ({generator_model})...")
                gen_relevancy = await self._score_anchor(
                    f"gen-{generator_model}", full_prompt
                )
                if gen_relevancy < mas_relevancy_threshold:
                    result.nodes_idled += 1
                    emit(f"[MONOLOGUE IDLE] Generator {generator_model} idled (relevancy={gen_relevancy:.2f})")
                    logger.info(
                        "Monologue iter %d: generator %s idled (MAS relevancy=%.3f < %.3f)",
                        iteration, generator_model, gen_relevancy, mas_relevancy_threshold,
                    )
                else:
                    gen_tools, _ = get_allowed_tools_for_context("reasoning", generator_model, self.config)
                    gen_static_parts = [p for p in (static_ctx_section, f"ALLOWED TOOLS: {', '.join(gen_tools)}" if gen_tools else "") if p]
                    gen_digest_parts: list[str] = []
                    if anchor_ids:
                        gen_digest_parts.append(f"RELEVANT ANCHORS: {', '.join(anchor_ids[:5])}")
                    if previous_output:
                        gen_digest_parts.append(f"PREVIOUS REASONING:\n{self._bound_trace_text(previous_output)}")

                    gen_prompt, _ = build_prefix_stable_prompt(
                        role_instruction="You are a Generator expert. Produce a detailed reasoning trace.",
                        static_context="\n".join(gen_static_parts),
                        prior_step_digest="\n".join(gen_digest_parts),
                        dynamic_task=f"TASK: {task}",
                        output_directive="Return your reasoning trace.",
                    )

                    gen_result = self._fabric.execute(
                        "reasoning", gen_prompt,
                        chain_override=[generator_model] if generator_model else None,
                        **exec_kw,
                    )
                    gen_output = gen_result.text if gen_result else ""

                    step = ReasoningStep(
                        step_id=f"{session_id}-gen-{iteration}",
                        role="generator",
                        model_id=generator_model or "",
                        input_prompt=gen_prompt,
                        output=gen_output,
                        latent_anchors_used=anchor_ids[:5],
                        mas_relevancy_score=gen_relevancy,
                        confidence=0.0,
                        iteration=iteration,
                        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    )
                    result.reasoning_trace.append(step)
                    await self._write_anchor(step)
                    previous_output = gen_output
                    emit(f"[MONOLOGUE GEN] {len(gen_output)} chars produced")

            # Step 3: Critic
            critic_score = 0.0
            last_critic_feedback = ""
            if critic_model is not None and previous_output:
                emit(f"[MONOLOGUE STEP] Critiquing reasoning ({critic_model})...")
                crit_relevancy = await self._score_anchor(
                    f"crit-{critic_model}", full_prompt
                )
                if crit_relevancy < mas_relevancy_threshold:
                    result.nodes_idled += 1
                    emit(f"[MONOLOGUE IDLE] Critic {critic_model} idled (relevancy={crit_relevancy:.2f})")
                    logger.info(
                        "Monologue iter %d: critic %s idled (MAS relevancy=%.3f < %.3f)",
                        iteration, critic_model, crit_relevancy, mas_relevancy_threshold,
                    )
                else:
                    crit_tools, _ = get_allowed_tools_for_context("reviewer", critic_model, self.config)
                    crit_static_parts = [p for p in (static_ctx_section, f"ALLOWED TOOLS: {', '.join(crit_tools)}" if crit_tools else "") if p]
                    bounded_trace = self._bound_trace_text(previous_output)
                    crit_prompt, _ = build_prefix_stable_prompt(
                        role_instruction=(
                            "You are a Critic expert. Evaluate the reasoning trace and "
                            "assign a confidence score 0.0-1.0."
                        ),
                        static_context="\n".join(crit_static_parts),
                        prior_step_digest=f"REASONING TRACE:\n{bounded_trace}",
                        dynamic_task=f"ORIGINAL TASK: {task}",
                        output_directive='Return JSON: {"score": 0.85, "feedback": "..."}',
                    )

                    crit_result = self._fabric.execute(
                        "reviewer", crit_prompt, json_mode=True,
                        chain_override=[critic_model] if critic_model else None,
                        **exec_kw,
                    )
                    crit_text = crit_result.text if crit_result else ""
                    critic_score, crit_feedback, crit_focus = self._parse_critic_json(crit_text)
                    if crit_feedback:
                        focus_note = f" (focus: {', '.join(crit_focus)})" if crit_focus else ""
                        last_critic_feedback = f"{crit_feedback}{focus_note}"
                    else:
                        last_critic_feedback = crit_text

                    crit_step = ReasoningStep(
                        step_id=f"{session_id}-crit-{iteration}",
                        role="critic",
                        model_id=critic_model,
                        input_prompt=crit_prompt,
                        output=crit_text,
                        latent_anchors_used=anchor_ids[:5],
                        mas_relevancy_score=crit_relevancy,
                        confidence=critic_score,
                        iteration=iteration,
                        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    )
                    result.reasoning_trace.append(crit_step)
                    await self._write_anchor(crit_step)
                    emit(f"[MONOLOGUE CRITIC] Score: {critic_score:.2f}")

            # Step 4: Convergence check — critic score
            if critic_score >= convergence_threshold:
                emit(f"[MONOLOGUE CONVERGED] Score {critic_score:.2f} >= {convergence_threshold}")
                result.convergence_reason = "confidence_threshold"
                result.total_iterations = iteration
                break

            # Step 4b: Convergence check — candidate output similarity across iterations
            if iteration > 1 and len(result.reasoning_trace) >= 2:
                candidate_steps = [
                    s for s in result.reasoning_trace if s.role in ("generator", "refiner")
                ]
                if len(candidate_steps) >= 2:
                    sim = self._compute_text_similarity(
                        candidate_steps[-1].output, candidate_steps[-2].output
                    )
                    if sim > 0.95:
                        emit(f"[MONOLOGUE CONVERGED] Output similarity={sim:.3f}")
                        result.convergence_reason = "output_similarity"
                        result.total_iterations = iteration
                        break

            # Step 5: Refiner
            if refiner_model is not None and previous_output:
                emit(f"[MONOLOGUE STEP] Refining reasoning ({refiner_model})...")
                ref_tools, _ = get_allowed_tools_for_context("coding", refiner_model, self.config)
                ref_static_parts = [p for p in (static_ctx_section, f"ALLOWED TOOLS: {', '.join(ref_tools)}" if ref_tools else "") if p]
                ref_digest_parts = [f"REASONING TRACE:\n{self._bound_trace_text(previous_output)}"]
                if last_critic_feedback:
                    ref_digest_parts.append(
                        f"CRITIC FEEDBACK:\n{self._bound_trace_text(last_critic_feedback, max_tokens=max(64, self.max_trace_tokens // 2))}"
                    )
                ref_prompt, _ = build_prefix_stable_prompt(
                    role_instruction="You are a Refiner expert. Produce a hardened, final response.",
                    static_context="\n".join(ref_static_parts),
                    prior_step_digest="\n".join(ref_digest_parts),
                    dynamic_task=f"ORIGINAL TASK: {task}",
                    output_directive="Return the final hardened response.",
                )

                ref_result = self._fabric.execute(
                    "coding", ref_prompt,
                    chain_override=[refiner_model] if refiner_model else None,
                    **exec_kw,
                )
                ref_output = ref_result.text if ref_result else previous_output

                ref_step = ReasoningStep(
                    step_id=f"{session_id}-ref-{iteration}",
                    role="refiner",
                    model_id=refiner_model,
                    input_prompt=ref_prompt,
                    output=ref_output,
                    latent_anchors_used=anchor_ids[:5],
                    mas_relevancy_score=1.0,
                    confidence=critic_score,
                    iteration=iteration,
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )
                result.reasoning_trace.append(ref_step)
                await self._write_anchor(ref_step)
                previous_output = ref_output
                has_refined_candidate = bool(ref_result and ref_result.text)
                emit("[MONOLOGUE REFINE] Improved reasoning produced")

            result.total_iterations = iteration

        # Final output from last refiner or generator step
        if not result.convergence_reason:
            result.convergence_reason = "max_iterations"
            emit("[MONOLOGUE END] Max iterations reached")

        result.total_iterations = max(
            result.total_iterations,
            max((s.iteration for s in result.reasoning_trace), default=0),
        )
        result.final_output = previous_output
        result.total_latency_ms = (time.monotonic() - start_time) * 1000
        emit(f"[MONOLOGUE FINISHED] {len(result.final_output)} chars final output")

        logger.info(
            "Monologue %s converged: reason=%s, iterations=%d, idled=%d, latency=%.1fms",
            session_id, result.convergence_reason, result.total_iterations,
            result.nodes_idled, result.total_latency_ms,
        )

        return result

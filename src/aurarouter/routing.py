from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from aurarouter._logging import get_logger
from aurarouter.budgeter import build_prefix_stable_prompt
from aurarouter.semantic_verbs import resolve_synonym

if TYPE_CHECKING:
    from aurarouter.broker import AnalyzerBid, BrokerResult
    from aurarouter.fabric import ComputeFabric
    from aurarouter.intent_registry import IntentRegistry

logger = get_logger("AuraRouter.Routing")


@dataclass
class TriageResult:
    """Result of intent analysis including complexity scoring."""

    intent: str
    complexity: int


@dataclass
class ReviewResult:
    """Structured verdict from the reviewer role."""

    verdict: str  # "PASS" or "FAIL"
    feedback: str  # Human-readable assessment
    correction_hints: list[str]  # Actionable suggestions for correction

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "feedback": self.feedback,
            "correction_hints": self.correction_hints,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ReviewResult":
        return cls(
            verdict=data.get("verdict", "PASS"),
            feedback=data.get("feedback", ""),
            correction_hints=data.get("correction_hints", []),
        )


_OCR_KEYWORDS = ("ocr", "read text", "transcribe", "extract text", "document text", "text extraction")
_VISION_INTENTS = {"VISION_OCR", "VISION_EXTRACTION"}


def _default_vision_triage(task: str) -> TriageResult:
    lower = (task or "").lower()
    if any(kw in lower for kw in _OCR_KEYWORDS):
        return TriageResult(intent="VISION_OCR", complexity=4)
    return TriageResult(intent="VISION_EXTRACTION", complexity=5)


_CODE_FENCE_STRIP_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = _CODE_FENCE_STRIP_RE.sub("", text).strip()
    return text


def _resolve_max_plan_steps(fabric: ComputeFabric) -> int:
    cfg = getattr(fabric, "config", None) or getattr(fabric, "_config", None)
    fn = getattr(cfg, "get_max_plan_steps", None)
    if callable(fn):
        try:
            val = fn()
            if isinstance(val, int) and not isinstance(val, bool):
                return max(1, val)
        except Exception:
            pass
    return 5


def analyze_intent(
    fabric: ComputeFabric,
    task: str,
    custom_verbs: dict[str, list[str]] | None = None,
    intent_registry: IntentRegistry | None = None,
    has_images: bool = False,
    context: str = "",
) -> TriageResult:
    """Classify a task and estimate complexity via the router role.

    Uses static-first prompt ordering so role directives and intent options
    form a deterministic cacheable prefix ahead of the dynamic task payload.
    """
    roles_hint = ""
    if custom_verbs:
        parts = [
            f"{role} (synonyms: {', '.join(syns)})"
            for role, syns in sorted(custom_verbs.items())
            if syns
        ]
        if parts:
            roles_hint = "Available roles: " + "; ".join(parts)

    if intent_registry:
        intent_choices_block = intent_registry.build_classifier_choices()
        intent_names = intent_registry.get_intent_names()
        options_line = f"Options:\n{intent_choices_block}"
    else:
        intent_names = [
            "DIRECT",
            "SIMPLE_CODE",
            "COMPLEX_REASONING",
            "VISION_OCR",
            "VISION_EXTRACTION",
        ]
        options_line = f"Options: {json.dumps(intent_names)}"

    role_instruction = (
        "CLASSIFY intent.\n"
        'Return JSON: {"intent": "...", "complexity": 5}\n'
        "Where complexity is 1-10 (1=trivial, 10=very complex).\n"
        "Use DIRECT for simple questions, jokes, or single-turn tasks that don't require code or multi-step reasoning."
    )
    static_ctx = "\n".join(part for part in (options_line.strip(), roles_hint.strip()) if part)
    image_hint = (
        "\nNote: The request includes attached image(s) for multimodal vision analysis."
        if has_images
        else ""
    )
    context_hint = f'\nContext: "{context[:1000]}"' if context else ""
    dynamic_task = f'Task: "{task}"{context_hint}{image_hint}'

    prompt, _ = build_prefix_stable_prompt(
        role_instruction=role_instruction,
        static_context=static_ctx,
        dynamic_task=dynamic_task,
    )
    res = fabric.execute("router", prompt, json_mode=True)
    try:
        data = json.loads(_strip_json_fences(res.text if res else ""))
        raw_intent = data.get("intent", "DIRECT")

        if intent_registry:
            if raw_intent in intent_names:
                intent = raw_intent
            else:
                resolved = resolve_synonym(raw_intent, custom_verbs)
                intent = resolved if resolved in intent_names else "DIRECT"
        else:
            intent = resolve_synonym(raw_intent, custom_verbs)

        default_cplx = 1 if intent == "DIRECT" else 5
        raw_cplx = data.get("complexity", default_cplx)
        if isinstance(raw_cplx, (int, float)) and not isinstance(raw_cplx, bool):
            complexity = max(1, min(10, int(raw_cplx)))
        else:
            complexity = default_cplx

        if has_images and intent in ("DIRECT", "SIMPLE_CODE", "COMPLEX_REASONING"):
            orig_intent = intent
            triage_text = f"{task}\n{context}" if context else task
            fallback_vision = _default_vision_triage(triage_text)
            intent = fallback_vision.intent
            if orig_intent == "DIRECT" or complexity <= 1:
                complexity = fallback_vision.complexity

        return TriageResult(
            intent=intent,
            complexity=complexity,
        )
    except Exception:
        logger.debug("routing.analyze_intent_error", exc_info=True)
        if has_images:
            return _default_vision_triage(task)
        return TriageResult(intent="DIRECT", complexity=1)


def generate_plan(
    fabric: ComputeFabric, task: str, context: str
) -> list[str]:
    """Ask the reasoning role to produce a bounded ordered list of atomic steps."""
    role_instruction = (
        "You are a Lead Software Architect.\n"
        "Create a strictly sequential JSON list of atomic coding steps.\n"
        'Example: ["Create utils.py", "Implement class in utils.py", "Update main.py"]\n'
        "Return JSON List only."
    )
    static_ctx = f"CONTEXT: {context}" if context else ""
    prompt, _ = build_prefix_stable_prompt(
        role_instruction=role_instruction,
        static_context=static_ctx,
        dynamic_task=f"TASK: {task}",
    )
    res = fabric.execute("reasoning", prompt)
    if not res or not res.text:
        return [task]

    clean = _strip_json_fences(res.text)
    try:
        parsed = json.loads(clean)
        if isinstance(parsed, list) and parsed:
            max_steps = _resolve_max_plan_steps(fabric)
            return [str(step) for step in parsed[:max_steps]]
        return [task]
    except Exception:
        logger.debug("routing.generate_plan_error", exc_info=True)
        return [task]


def review_output(
    fabric: ComputeFabric,
    task: str,
    output: str,
    iteration: int = 1,
    images: Any = None,
) -> ReviewResult:
    """Send output to the reviewer role for quality assessment.

    Returns a structured ReviewResult. If the reviewer role is not
    configured or the call fails, returns a PASS verdict (fail-open).
    When *images* are attached, skips review if no vision-capable reviewer
    is configured so text-only reviewers do not reject visual outputs.
    """
    if images:
        from aurarouter.media import model_supports_modality
        cfg = getattr(fabric, "config", None) or getattr(fabric, "_config", None)
        rev_chain = cfg.get_role_chain("reviewer") if cfg and hasattr(cfg, "get_role_chain") else []
        vision_reviewers = [
            m for m in rev_chain
            if model_supports_modality(cfg.get_model_config(m), "vision")
        ]
        if not vision_reviewers:
            return ReviewResult(
                verdict="PASS",
                feedback="Skipped visual review: no vision-capable reviewer model configured.",
                correction_hints=[],
            )

    role_instruction = (
        "You are a senior code reviewer. Assess the following output "
        "against the original task.\n"
        "Return JSON only:\n"
        '{"verdict": "PASS" or "FAIL", '
        '"feedback": "brief assessment", '
        '"correction_hints": ["actionable hint 1", ...]}\n'
        "If the output correctly addresses the task, verdict is PASS."
    )
    review_prompt, _ = build_prefix_stable_prompt(
        role_instruction=role_instruction,
        static_context=f"ORIGINAL TASK:\n{task}",
        dynamic_task=f"OUTPUT (iteration {iteration}):\n{output}",
    )
    try:
        raw = (
            fabric.execute("reviewer", review_prompt, json_mode=True, options={"images": images})
            if images
            else fabric.execute("reviewer", review_prompt, json_mode=True)
        )
        if not raw or not raw.text:
            return ReviewResult(
                verdict="PASS",
                feedback="Reviewer unavailable",
                correction_hints=[],
            )
        data = json.loads(_strip_json_fences(raw.text))
        return ReviewResult.from_dict(data)
    except Exception as exc:
        logger.warning("Review failed (fail-open): %s", exc)
        return ReviewResult(
            verdict="PASS",
            feedback=f"Review error: {exc}",
            correction_hints=[],
        )


def generate_correction_plan(
    fabric: ComputeFabric,
    task: str,
    output: str,
    review: ReviewResult,
) -> list[str]:
    """Generate a bounded correction plan based on reviewer feedback."""
    hints = "\n".join(f"- {h}" for h in review.correction_hints) or "No specific hints."
    role_instruction = (
        "You are a Lead Software Architect.\n"
        "Create a strictly sequential JSON list of atomic correction steps.\n"
        "Return JSON List only."
    )
    correction_prompt, _ = build_prefix_stable_prompt(
        role_instruction=role_instruction,
        static_context=f"ORIGINAL TASK:\n{task}",
        prior_step_digest=f"PREVIOUS OUTPUT (rejected by reviewer):\n{output}",
        dynamic_task=f"REVIEWER FEEDBACK:\n{review.feedback}\n\nCORRECTION HINTS:\n{hints}",
    )
    try:
        raw = fabric.execute("reasoning", correction_prompt, json_mode=True)
        if raw and raw.text:
            steps = json.loads(_strip_json_fences(raw.text))
            if isinstance(steps, list) and steps:
                max_steps = _resolve_max_plan_steps(fabric)
                return [str(s) for s in steps[:max_steps]]
    except Exception:
        logger.debug("routing.generate_correction_plan_error", exc_info=True)
    return [f"Redo: {task}. Reviewer feedback: {review.feedback}"]


# ---------------------------------------------------------------------------
# TG7: Speculative decoding dispatch
# ---------------------------------------------------------------------------

def should_use_speculative(
    fabric: ComputeFabric,
    triage_result: TriageResult,
) -> bool:
    """Check if speculative decoding should be used for this task.

    Speculative mode triggers when:
    - system.speculative_decoding is enabled in config
    - complexity >= system.speculative_complexity_threshold (default 7)
    """
    sys_cfg = fabric.config.config.get("system", {})
    if not sys_cfg.get("speculative_decoding", False):
        return False
    threshold = int(sys_cfg.get("speculative_complexity_threshold", 7))
    return triage_result.complexity >= threshold


async def dispatch_speculative(
    fabric: ComputeFabric,
    task: str,
    context: str | None = None,
    notional_callback=None,
    correction_callback=None,
) -> dict | None:
    """Dispatch a task to the speculative decoding pipeline.

    Called from the IPE loop when ``should_use_speculative()`` returns True.
    Falls back to standard execution on failure.
    """
    try:
        result = await fabric.execute_speculative(
            task=task,
            context=context,
            notional_callback=notional_callback,
            correction_callback=correction_callback,
        )
        if result is not None:
            return result
    except Exception as exc:
        logger.warning("Speculative dispatch failed, falling back: %s", exc)

    # Fallback to standard execution
    standard_result = fabric.execute("reasoning", task)
    if standard_result is not None:
        return {
            "content": standard_result.text,
            "verified": False,
            "fallback": True,
            "model_id": standard_result.model_id,
        }
    return None


# ---------------------------------------------------------------------------
# Arbiter: collision resolution via the reasoning role
# ---------------------------------------------------------------------------

@dataclass
class ArbiterDecision:
    """Resolved execution plan from the reasoning arbiter."""

    execution_order: list[dict] = field(default_factory=list)
    reasoning: str = ""
    strategy: str = "winner_takes_all"  # "sequential" | "winner_takes_all" | "split"

    @classmethod
    def from_dict(cls, data: dict) -> ArbiterDecision:
        return cls(
            execution_order=data.get("execution_order", []),
            reasoning=data.get("reasoning", ""),
            strategy=data.get("strategy", "winner_takes_all"),
        )


def build_arbiter_prompt(
    user_request: str,
    collisions: list[tuple[AnalyzerBid, AnalyzerBid]],
    file_context: list[dict[str, str]] | None = None,
) -> str:
    """Build a static-first prompt for the reasoning role to resolve routing collisions."""
    role_instruction = (
        "You are a routing arbiter. Two or more analyzers have claimed "
        "overlapping files with high confidence. Resolve the conflict by "
        "producing a JSON execution plan.\n\n"
        "Return JSON only with this structure:\n"
        "{\n"
        '  "execution_order": [\n'
        '    {"analyzer_id": "...", "role": "...", "tasks": [...], "files": [...]}\n'
        "  ],\n"
        '  "reasoning": "brief explanation",\n'
        '  "strategy": "sequential" | "winner_takes_all" | "split"\n'
        "}"
    )

    static_workspace = ""
    if file_context:
        ws_lines = ["WORKSPACE FILES:"]
        for fc in file_context:
            lang = fc.get("language", "")
            lang_str = f" ({lang})" if lang else ""
            ws_lines.append(f"  - {fc['path']}{lang_str}")
        static_workspace = "\n".join(ws_lines)

    collision_lines = ["COLLISIONS:"]
    for idx, (a, b) in enumerate(collisions, 1):
        shared = sorted(set(a.claimed_files) & set(b.claimed_files))
        collision_lines.append(
            f"  Collision {idx}:\n"
            f"    Analyzer A: {a.analyzer_id} (confidence={a.confidence}, "
            f"files={a.claimed_files})\n"
            f"    Analyzer B: {b.analyzer_id} (confidence={b.confidence}, "
            f"files={b.claimed_files})\n"
            f"    Shared files: {shared}"
        )

    dynamic_section = f"USER REQUEST:\n{user_request}\n\n" + "\n".join(collision_lines)
    prompt, _ = build_prefix_stable_prompt(
        role_instruction=role_instruction,
        static_context=static_workspace,
        dynamic_task=dynamic_section,
    )
    return prompt


def resolve_collisions(
    fabric: ComputeFabric,
    user_request: str,
    broker_result: BrokerResult,
    file_context: list[dict[str, str]] | None = None,
) -> ArbiterDecision:
    """Invoke the reasoning role to resolve routing collisions.

    Calls ``fabric.execute("reasoning", ..., json_mode=True)`` with a
    prompt built from the collisions.  On parse failure, falls back to the
    highest-confidence bid (fail-safe).

    Appends trace entries to ``broker_result.execution_trace`` for
    collision, resolution, and fallback events.
    """
    broker_result.execution_trace.append(
        f"Arbiter: resolving {len(broker_result.collisions)} collision(s)"
    )

    prompt = build_arbiter_prompt(user_request, broker_result.collisions, file_context)

    try:
        raw = fabric.execute("reasoning", prompt, json_mode=True)
        text = raw.text if hasattr(raw, "text") else (raw if isinstance(raw, str) else "")
        if not text:
            raise ValueError("Empty response from reasoning role")

        data = json.loads(text)
        decision = ArbiterDecision.from_dict(data)
        broker_result.execution_trace.append(
            f"Arbiter: resolved — strategy={decision.strategy}, "
            f"steps={len(decision.execution_order)}"
        )
        return decision

    except Exception as exc:
        logger.warning("Arbiter failed (%s); falling back to highest-confidence bid", exc)
        broker_result.execution_trace.append(
            f"Arbiter: fallback — parse failure ({exc})"
        )

        # Fail-safe: pick the highest-confidence bid
        best = max(broker_result.bids, key=lambda b: b.confidence)
        return ArbiterDecision(
            execution_order=[{
                "analyzer_id": best.analyzer_id,
                "role": best.role,
                "tasks": best.proposed_tasks,
                "files": best.claimed_files,
            }],
            reasoning=f"Fallback: selected highest-confidence bid from {best.analyzer_id}",
            strategy="winner_takes_all",
        )


# ---------------------------------------------------------------------------
# TG10: AuraMonologue — recursive reasoning dispatch
# ---------------------------------------------------------------------------

def should_use_monologue(
    fabric: ComputeFabric,
    triage_result: TriageResult,
) -> bool:
    """Check if AuraMonologue recursive reasoning should be used.

    Monologue triggers when:
    - system.monologue is enabled in config
    - intent is COMPLEX_REASONING
    - complexity >= 8
    """
    sys_cfg = fabric.config.config.get("system", {})
    if not sys_cfg.get("monologue", False):
        return False
    if triage_result.intent != "COMPLEX_REASONING":
        return False
    return triage_result.complexity >= 8


async def dispatch_monologue(
    fabric: ComputeFabric,
    task: str,
    context: str | None = None,
    max_iterations: int = 5,
    convergence_threshold: float = 0.85,
    mas_relevancy_threshold: float = 0.4,
) -> dict | None:
    """Dispatch a task to the AuraMonologue reasoning pipeline.

    Called from the IPE loop when ``should_use_monologue()`` returns True.
    Falls back to speculative or standard execution on failure.
    """
    from aurarouter.monologue import MonologueOrchestrator

    try:
        orchestrator = MonologueOrchestrator(
            fabric=fabric,
            mcp_registry=getattr(fabric, '_mcp_registry', None),
            sovereignty_gate=getattr(fabric, '_sovereignty_gate', None),
            rag_pipeline=getattr(fabric, '_rag_pipeline', None),
        )
        result = await orchestrator.reason(
            task=task,
            context=context,
            max_iterations=max_iterations,
            convergence_threshold=convergence_threshold,
            mas_relevancy_threshold=mas_relevancy_threshold,
        )
        if result is not None and result.final_output:
            return result.to_dict()
    except Exception as exc:
        logger.warning("Monologue dispatch failed, falling back: %s", exc)

    # Fallback to speculative or standard
    if should_use_speculative(fabric, TriageResult(intent="COMPLEX_REASONING", complexity=8)):
        return await dispatch_speculative(fabric, task, context)

    standard_result = fabric.execute("reasoning", task)
    if standard_result is not None:
        return {
            "content": standard_result.text,
            "verified": False,
            "fallback": True,
            "model_id": standard_result.model_id,
        }
    return None

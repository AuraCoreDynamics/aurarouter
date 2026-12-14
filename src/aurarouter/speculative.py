"""Speculative decoding orchestrator for AuraRouter.

Coordinates drafter→verifier loop:
- Drafter model on edge node generates token candidates
- Verifier (via AuraXLM's auraxlm.verify_draft MCP tool) validates in parallel
- Sovereignty gate enforced for BOTH drafter and verifier models
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from aurarouter._logging import get_logger
from aurarouter.scorer import AuraScorer

if TYPE_CHECKING:
    from aurarouter.config import ConfigLoader
    from aurarouter.fabric import ComputeFabric
    from aurarouter.mcp_client.registry import McpClientRegistry
    from aurarouter.savings.triage import TriageRouter
    from aurarouter.sovereignty.gate import SovereigntyGate

logger = get_logger("AuraRouter.Speculative")


@dataclass
class SpeculativeSession:
    """Tracks the state of an active speculative decoding session."""

    session_id: str
    drafter_model: str
    verifier_model: str
    task: str
    accepted_tokens: list[int] = field(default_factory=list)
    rejected_count: int = 0
    acceptance_rate: float = 0.0
    notional_enabled: bool = False
    intent_confidence: float = 0.0
    status: str = "active"  # active, completed, failed
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "drafter_model": self.drafter_model,
            "verifier_model": self.verifier_model,
            "task": self.task,
            "accepted_count": len(self.accepted_tokens),
            "rejected_count": self.rejected_count,
            "acceptance_rate": self.acceptance_rate,
            "notional_enabled": self.notional_enabled,
            "intent_confidence": self.intent_confidence,
            "status": self.status,
        }


class SpeculativeOrchestrator:
    """Orchestrates speculative decoding across drafter/verifier models.

    Uses AuraXLM MCP tools for verification, sovereignty gate for both
    models, and triage router for confidence-gated notional emission.
    """

    def __init__(
        self,
        fabric: ComputeFabric,
        mcp_registry: McpClientRegistry | None,
        sovereignty_gate: SovereigntyGate | None,
        triage_router: TriageRouter | None,
    ):
        self._fabric = fabric
        self._mcp_registry = mcp_registry
        self._sovereignty_gate = sovereignty_gate
        self._triage_router = triage_router
        self._sessions: dict[str, SpeculativeSession] = {}

    @property
    def config(self) -> ConfigLoader:
        return self._fabric.config

    def _get_config_value(self, key: str, default):
        """Read a speculative config value from system.* config."""
        sys_cfg = self.config.config.get("system", {})
        return sys_cfg.get(key, default)

    def is_enabled(self) -> bool:
        """Check if speculative decoding is globally enabled."""
        return bool(self._get_config_value("speculative_decoding", False))

    @property
    def complexity_threshold(self) -> int:
        return int(self._get_config_value("speculative_complexity_threshold", 7))

    @property
    def confidence_threshold(self) -> float:
        return float(self._get_config_value("notional_confidence_threshold", 0.85))

    @property
    def session_timeout(self) -> float:
        return float(self._get_config_value("speculative_timeout", 60.0))

    @property
    def logprob_accept_threshold(self) -> float:
        raw = self._get_config_value("speculative_logprob_accept_threshold", -0.35)
        if isinstance(raw, bool):
            return -0.35
        try:
            val = float(raw)
            return val if math.isfinite(val) else -0.35
        except (TypeError, ValueError):
            return -0.35

    def _build_scorer(self) -> AuraScorer:
        fabric_scorer = getattr(self._fabric, "_scorer", None)
        if isinstance(fabric_scorer, AuraScorer):
            return fabric_scorer
        exec_cfg = self.config.config.get("execution", {})
        scorer_cfg = exec_cfg.get("scorer", {}) if isinstance(exec_cfg, dict) else {}
        return AuraScorer.from_config(scorer_cfg if isinstance(scorer_cfg, dict) else None)

    def _evaluate_local_draft_fastpath(
        self,
        drafter_result: Any,
        *,
        intent: str = "",
        response_schema: dict | str | None = None,
    ) -> dict[str, Any] | None:
        """Fast-verify a local draft with AuraScorer + token logprobs before calling a verifier.

        1. Reject structurally broken outputs (empty, repetition loop, unclosed fences,
           broken JSON/schema, invalid fenced Python syntax) immediately with 0 judge calls.
        2. Accept valid outputs immediately when finite token logprobs satisfy
           mean >= logprob_accept_threshold and min >= -2.5 (0 verifier calls).
        3. Otherwise return None to proceed to AuraXLM MCP verify_draft or single-pass judge.
        """
        text = getattr(drafter_result, "text", None) or ""
        tokens = getattr(drafter_result, "tokens", None) or []
        total_toks = max(1, len(tokens))

        schema_dict: dict[str, Any] | None = None
        if isinstance(response_schema, dict):
            schema_dict = response_schema
        elif isinstance(response_schema, str) and response_schema.strip():
            try:
                parsed_schema = json.loads(response_schema)
                if isinstance(parsed_schema, dict):
                    schema_dict = parsed_schema
            except (json.JSONDecodeError, ValueError, TypeError):
                schema_dict = None

        stripped = text.strip()
        looks_like_json = (
            stripped.startswith("{")
            or stripped.startswith("[{")
            or stripped.startswith('["')
            or stripped == "["
        )

        scorer = self._build_scorer()
        verdict = scorer.evaluate(
            text,
            intent=intent,
            json_mode=(schema_dict is not None or looks_like_json),
            response_schema=schema_dict,
        )
        if not verdict.passed:
            return {
                "accepted": False,
                "accepted_count": 0,
                "total_tokens": total_toks,
                "reason": verdict.failure_kind or "scorer_rejected",
                "diagnostic": verdict.diagnostic,
                "fastpath": "scorer_reject",
            }

        raw_logprobs = getattr(drafter_result, "logprobs", None) or []
        valid_lps = [
            float(lp)
            for lp in raw_logprobs
            if isinstance(lp, (int, float))
            and not isinstance(lp, bool)
            and math.isfinite(float(lp))
        ]
        if len(valid_lps) > 0:
            mean_lp = sum(valid_lps) / max(1, len(valid_lps))
            min_lp = min(valid_lps)
            if mean_lp >= self.logprob_accept_threshold and min_lp >= -2.5:
                accepted_token_ids = list(tokens) if tokens else list(range(len(valid_lps)))
                count = max(1, len(accepted_token_ids))
                return {
                    "accepted": True,
                    "accepted_tokens": accepted_token_ids,
                    "accepted_count": count,
                    "total_tokens": count,
                    "mean_logprob": mean_lp,
                    "fastpath": "logprob_accept",
                }

        return None

    def should_trigger(self, complexity: int) -> bool:
        """Determine if speculative mode should activate for given complexity."""
        return self.is_enabled() and complexity >= self.complexity_threshold

    def create_session(
        self,
        task: str,
        drafter_model: str,
        verifier_model: str,
        confidence: float = 0.0,
    ) -> SpeculativeSession:
        """Create and register a new speculative decoding session."""
        session_id = uuid.uuid4().hex[:16]
        session = SpeculativeSession(
            session_id=session_id,
            drafter_model=drafter_model,
            verifier_model=verifier_model,
            task=task,
            intent_confidence=confidence,
            notional_enabled=confidence >= self.confidence_threshold,
        )
        self._sessions[session_id] = session
        logger.info(
            "Speculative session %s created: drafter=%s, verifier=%s, notional=%s",
            session_id, drafter_model, verifier_model, session.notional_enabled,
        )
        return session

    def get_session(self, session_id: str) -> SpeculativeSession | None:
        return self._sessions.get(session_id)

    def get_active_sessions(self) -> list[SpeculativeSession]:
        return [s for s in self._sessions.values() if s.status == "active"]

    def complete_session(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        if session is None:
            return False
        session.status = "completed"
        return True

    async def execute_speculative(
        self,
        task: str,
        context: str | None = None,
        notional_callback: Callable[[dict], None] | None = None,
        correction_callback: Callable[[dict], None] | None = None,
        permissions: dict | None = None,
        images: Any = None,
        response_schema: dict | str | None = None,
    ) -> dict | None:
        """Execute a task using speculative decoding.

        1. Evaluate sovereignty for the task
        2. Select drafter (lighter) and verifier (heavier) models
        3. Run drafter for an initial response
        4. If notional enabled, emit draft tokens via callback
        5. Call AuraXLM verify_draft via MCP
        6. On rejection, emit correction event
        7. Return final verified result

        Returns a dict with the result, or None on failure.
        """
        from aurarouter.sovereignty.gate import SovereigntyVerdict

        # Local permissions check (Task 2.2)
        if permissions:
            logger.debug(f"Speculative execution using local permissions: {permissions}")

        # Step 1: Sovereignty enforcement
        sovereignty_result = None
        eval_text = f"{context}\n\n{task}" if context else task
        if self._sovereignty_gate is not None:
            sovereignty_result = self._sovereignty_gate.evaluate(eval_text)
            if sovereignty_result.verdict == SovereigntyVerdict.BLOCKED:
                logger.warning("Speculative execution blocked by sovereignty gate.")
                return {"error": "blocked_by_sovereignty", "reason": sovereignty_result.reason}

        # Step 2: Select drafter and verifier from config
        drafter_chain = self.config.get_role_chain("coding")
        verifier_chain = self.config.get_role_chain("reasoning")

        if images:
            from aurarouter.media import model_supports_modality
            drafter_chain = [m for m in drafter_chain if model_supports_modality(self.config.get_model_config(m), "vision")]
            verifier_chain = [m for m in verifier_chain if model_supports_modality(self.config.get_model_config(m), "vision")]
            if not drafter_chain or not verifier_chain:
                logger.info("No vision-capable drafter/verifier pair for speculative execution; falling back.")
                return None

        if sovereignty_result is not None:
            try:
                drafter_chain = self._sovereignty_gate.enforce(
                    drafter_chain, self.config, sovereignty_result
                )
                verifier_chain = self._sovereignty_gate.enforce(
                    verifier_chain, self.config, sovereignty_result
                )
            except Exception:
                logger.warning("No local models available for speculative execution after sovereignty filtering.")
                return None

        if not drafter_chain or not verifier_chain:
            logger.warning("No models available for speculative execution after sovereignty filtering.")
            return None

        drafter_model = drafter_chain[0]
        verifier_model = verifier_chain[0]

        if drafter_model == verifier_model:
            logger.debug("Drafter and verifier resolved to the same model. Short-circuiting speculative decoding.")
            return None

        # Step 3: Determine confidence from triage
        confidence = 0.0
        if self._triage_router is not None:
            # Use rule matching as confidence proxy
            role = self._triage_router.select_role(self.complexity_threshold)
            # If triage matched a rule (not default), confidence is high
            confidence = 0.9 if role != self._triage_router.default_role else 0.5

        session = self.create_session(task, drafter_model, verifier_model, confidence)

        exec_opts: dict = {}
        if images is not None:
            exec_opts["images"] = images
        if response_schema is not None:
            exec_opts["response_schema"] = response_schema

        try:
            # Step 4: Run drafter
            full_prompt = f"{context}\n\n{task}" if context else task
            drafter_kw = {"options": exec_opts} if exec_opts else {}
            drafter_result = self._fabric.execute(
                "coding", full_prompt, chain_override=[drafter_model], return_tokens=True, **drafter_kw
            )
            if drafter_result is None:
                session.status = "failed"
                return None

            # Step 5: Emit notional response if confidence is high
            if session.notional_enabled and notional_callback is not None:
                notional_callback({
                    "session_id": session.session_id,
                    "status": "notional",
                    "content": drafter_result.text,
                    "drafter_model": drafter_model,
                })

            # Step 6: Zero-LLM fastpath gate (AuraScorer + token logprobs), then MCP/judge fallback
            verification = self._evaluate_local_draft_fastpath(
                drafter_result,
                response_schema=response_schema,
            )
            if verification is None:
                verification = await self._verify_draft(
                    session, drafter_result, verifier_model, task
                )

            if verification is not None and verification.get("accepted", False):
                session.accepted_tokens.extend(
                    verification.get("accepted_tokens", [])
                )
                total = max(1, int(verification.get("total_tokens", 1) or 1))
                accepted = max(0, int(verification.get("accepted_count", 0) or 0))
                raw_rate = float(accepted) / max(1, total)
                session.acceptance_rate = (
                    min(1.0, max(0.0, raw_rate)) if math.isfinite(raw_rate) else 0.0
                )
                self.complete_session(session.session_id)
                return {
                    "session_id": session.session_id,
                    "content": drafter_result.text,
                    "verified": True,
                    "acceptance_rate": session.acceptance_rate,
                    "model_id": drafter_model,
                    "verifier_model": verifier_model,
                }

            # Step 7: Rejection — emit correction and fall back to verifier (at most 1 verifier call)
            if correction_callback is not None:
                event_payload: dict[str, Any] = {
                    "session_id": session.session_id,
                    "correction_position": verification.get("accepted_count", 0) if verification else 0,
                    "reason": "verifier_rejection",
                }
                if verification and verification.get("reason"):
                    event_payload["failure_kind"] = verification["reason"]
                correction_callback(event_payload)

            session.rejected_count += 1

            # Fall back to verifier model directly (avoiding double verifier calls)
            if verification and verification.get("correction_text"):
                from aurarouter.savings.models import GenerateResult
                verifier_result = GenerateResult(text=verification["correction_text"])
            elif verification and verification.get("judge_attempted"):
                verifier_result = None
            else:
                verifier_result = self._fabric.execute(
                    "reasoning", full_prompt, chain_override=[verifier_model], **drafter_kw
                )
            self.complete_session(session.session_id)

            if verifier_result is not None:
                return {
                    "session_id": session.session_id,
                    "content": verifier_result.text,
                    "verified": True,
                    "acceptance_rate": 0.0,
                    "model_id": verifier_model,
                    "verifier_model": verifier_model,
                    "fallback": True,
                }
            return None

        except asyncio.TimeoutError:
            session.status = "failed"
            logger.error("Speculative session %s timed out.", session.session_id)
            return None
        except Exception as exc:
            session.status = "failed"
            logger.error("Speculative session %s failed: %s", session.session_id, exc)
            return None

    async def _verify_draft(
        self,
        session: SpeculativeSession,
        drafter_result, # GenerateResult
        verifier_model: str,
        task: str,
    ) -> dict | None:
        """Verify draft via AuraXLM MCP tool or local fallback.

        Calls auraxlm.verify_draft if MCP registry is available,
        otherwise falls back to a simple local heuristic.
        """
        if self._mcp_registry is not None:
            xlm_clients = self._mcp_registry.get_clients_with_capability(
                "auraxlm.verify_draft"
            )
            if xlm_clients:
                try:
                    client = xlm_clients[0]
                    result = client.call_tool("auraxlm.verify_draft", {
                        "draft": {
                            "draft_id": f"{session.session_id}-draft",
                            "session_id": session.session_id,
                            "drafter_node_id": "local",
                            "tokens": drafter_result.tokens or [],
                            "log_probs": drafter_result.logprobs or [],
                            "kv_cache_pointer": {
                                "cache_id": "local",
                                "layer_offset": 0,
                                "sequence_length": 0,
                                "node_id": "local",
                            },
                            "timestamp": time.time(),
                        },
                        "verifier_model_id": verifier_model,
                    })
                    if result:
                        if isinstance(result, str):
                            try:
                                data = json.loads(result)
                            except (json.JSONDecodeError, ValueError) as ex:
                                logger.warning(
                                    "speculative_verify_draft_json_parse_failed",
                                    session_id=session.session_id,
                                    error=str(ex),
                                )
                                data = None
                        else:
                            data = result
                        if data is not None:
                            return {
                                "accepted": data.get("accepted_count", 0) > 0,
                                "accepted_count": data.get("accepted_count", 0),
                                "correction_token": data.get("correction_token"),
                                "total_tokens": len(data.get("tokens", [])) or 1,
                            }
                except Exception as exc:
                    logger.warning("MCP verify_draft failed, using fallback: %s", exc)

        # Local fallback: Basic Text-Based Verification (LLM-as-a-judge)
        logger.debug("Using local fallback LLM-as-a-judge verification for session %s.", session.session_id)
        
        verify_prompt = (
            f"Review the following drafted response to the original task.\n"
            f"If the draft is accurate and complete, output exactly 'ACCEPT'.\n"
            f"If it is flawed, output the corrected response instead.\n\n"
            f"--- Original Task ---\n{task}\n\n"
            f"--- Draft Response ---\n{drafter_result.text}\n"
        )
        
        judge_result = self._fabric.execute("reasoning", verify_prompt, chain_override=[verifier_model])

        if judge_result and judge_result.text and judge_result.text.strip().upper() == "ACCEPT":
            tok_len = max(1, len(drafter_result.tokens)) if drafter_result.tokens else 1
            return {
                "accepted": True,
                "accepted_tokens": list(drafter_result.tokens) if drafter_result.tokens else [],
                "accepted_count": tok_len,
                "total_tokens": tok_len,
                "judge_attempted": True,
            }
        return {
            "accepted": False,
            "accepted_count": 0,
            "total_tokens": max(1, len(drafter_result.tokens) if drafter_result.tokens else 1),
            "correction_text": judge_result.text if (judge_result and judge_result.text) else "",
            "judge_attempted": True,
        }

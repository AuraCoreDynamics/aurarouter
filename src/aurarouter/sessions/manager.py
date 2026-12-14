"""Session lifecycle management with context pressure and condensation."""

from __future__ import annotations

import time
from typing import Callable, Optional, TYPE_CHECKING

from aurarouter._logging import get_logger

from aurarouter.sessions.models import (
    Session,
    Message,
    Gist,
    TokenStats,
)
from aurarouter.tokens import count_tokens
from aurarouter.sessions.store import SessionStore
from aurarouter.sessions.gisting import (
    inject_gist_instruction,
    extract_gist,
    build_condensation_prompt,
    build_fallback_gist_prompt,
)

if TYPE_CHECKING:
    from aurarouter.fabric import ComputeFabric
    from aurarouter.savings.models import GenerateResult

logger = get_logger("AuraRouter.Sessions")


class CompactionStrategy:
    """Interface for session history compaction (Task 4.1)."""

    def condense(self, session: Session, generate_fn: Callable) -> Session:
        """Condense session history and return updated session."""
        raise NotImplementedError


class ResumeContextBuilder:
    """Interface for dynamic session resume context (Task 4.2)."""

    def build_resume_context(self, session: Session) -> str | None:
        """Build a summary of the session state for resume reminders."""
        raise NotImplementedError


class DefaultCompactionStrategy(CompactionStrategy):
    """Default tombstoning + gisting strategy."""

    def condense(self, session: Session, generate_fn: Callable) -> Session:
        if len(session.history) <= 2:
            return session

        # Split: old messages to potentially condense, recent messages to keep
        old_messages = session.history[:-2]
        recent_messages = session.history[-2:]
        
        to_gist = []
        messages_to_keep_as_tombstones = []
        
        # Identify messages for tombstoning vs gisting
        for m in old_messages:
            is_tool_output = m.role == "tool" or (m.role == "user" and (m.content.strip().startswith("{") or m.content.strip().startswith("[")))
            if is_tool_output and len(m.content) > 500:
                m.tombstoned = True
                messages_to_keep_as_tombstones.append(m)
            else:
                to_gist.append(m)

        if not to_gist:
            session.history = messages_to_keep_as_tombstones + recent_messages
            return session

        old_dicts = [{"role": m.role, "content": m.content} for m in to_gist]
        prompt = build_condensation_prompt(old_dicts)

        try:
            raw_result = generate_fn("summarizer", prompt)
            from aurarouter.savings.models import GenerateResult as GR
            summary = raw_result.text if isinstance(raw_result, GR) else str(raw_result)
            if not summary or not summary.strip():
                logger.warning("Condensation failed: summarizer returned empty response")
                return session
        except Exception as exc:
            logger.warning("Condensation failed: %s", exc)
            return session

        # Create gist from condensation
        gist = Gist(
            source_role="summarizer",
            source_model_id="",
            summary=summary.strip(),
            replaces_count=len(to_gist),
        )
        session.add_gist(gist)

        # Update history: tombstones + recent
        old_tokens_removed = sum(m.tokens for m in to_gist)
        actual_tokens = raw_result.output_tokens if isinstance(raw_result, GR) else 0
        summary_tokens = actual_tokens if actual_tokens > 0 else count_tokens(summary.strip())
        
        session.history = messages_to_keep_as_tombstones + recent_messages
        session.token_stats.input_tokens = max(
            0, session.token_stats.input_tokens - old_tokens_removed + summary_tokens
        )
        return session


class ExtractiveCompactionStrategy(CompactionStrategy):
    """Zero-LLM deterministic extractive compaction + tombstoning strategy."""

    def __init__(
        self,
        keep_recent: int = 2,
        max_summary_chars: int = 1200,
        fallback_strategy: CompactionStrategy | None = None,
    ) -> None:
        self._keep_recent = max(1, int(keep_recent))
        self._max_summary_chars = max(128, int(max_summary_chars))
        self._fallback_strategy = fallback_strategy

    @staticmethod
    def _extract_turn_snippet(msg: Message) -> str:
        if msg.gist and msg.gist.strip():
            return f"[{msg.role}] {msg.gist.strip()}"
        for raw_line in msg.content.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("```"):
                continue
            if len(stripped) > 160:
                stripped = stripped[:157] + "..."
            return f"[{msg.role}] {stripped}"
        return ""

    def condense(self, session: Session, generate_fn: Callable | None = None) -> Session:
        if len(session.history) <= self._keep_recent:
            return session

        old_messages = session.history[: -self._keep_recent]
        recent_messages = session.history[-self._keep_recent :]

        to_extract: list[Message] = []
        messages_to_keep_as_tombstones: list[Message] = []

        for m in old_messages:
            is_tool_output = m.role == "tool" or (
                m.role == "user"
                and (m.content.strip().startswith("{") or m.content.strip().startswith("["))
            )
            if is_tool_output and len(m.content) > 500:
                m.tombstoned = True
                messages_to_keep_as_tombstones.append(m)
            else:
                to_extract.append(m)

        if not to_extract:
            session.history = messages_to_keep_as_tombstones + recent_messages
            return session

        bullets: list[str] = []
        char_budget = self._max_summary_chars
        for m in to_extract:
            snippet = self._extract_turn_snippet(m)
            if not snippet:
                continue
            entry = f"- {snippet}"
            if len(entry) + 1 > char_budget and bullets:
                break
            bullets.append(entry[:char_budget])
            char_budget = max(0, char_budget - (len(entry) + 1))

        summary = "\n".join(bullets).strip()
        if not summary:
            if self._fallback_strategy is not None and generate_fn is not None:
                return self._fallback_strategy.condense(session, generate_fn)
            return session

        gist = Gist(
            source_role="extractive",
            source_model_id="",
            summary=summary,
            replaces_count=len(to_extract),
        )
        session.add_gist(gist)

        old_tokens_removed = sum(m.tokens for m in to_extract)
        summary_tokens = count_tokens(summary)
        session.history = messages_to_keep_as_tombstones + recent_messages
        session.token_stats.input_tokens = max(
            0, session.token_stats.input_tokens - old_tokens_removed + summary_tokens
        )
        return session


class SessionManager:
    """Manages session lifecycle, context pressure, and gisting.

    The manager is the sole owner of session state mutations.  ComputeFabric
    handles routing/generation and returns a ``GenerateResult``; this class
    handles all session bookkeeping (adding messages, gists, token stats,
    persistence).

    Args:
        store: SessionStore for persistence.
        condensation_threshold: Context pressure ratio (0.0-1.0) that
            triggers automatic condensation. Default: 0.8.
        auto_gist: Whether to inject gist instructions into prompts.
            Default: True.
        generate_fn: Optional callable(role, prompt) -> GenerateResult | str
            used for condensation and fallback gisting. Typically
            bound to ComputeFabric.execute() at integration time.
        compaction_strategy: Optional custom compaction strategy (Task 4.1).
    """

    _VALID_AUTO_GIST_MODES = frozenset({"always", "lazy_on_pressure", "off"})

    def __init__(
        self,
        store: SessionStore,
        condensation_threshold: float = 0.8,
        auto_gist: bool = True,
        generate_fn: Optional[Callable[[str, str], str]] = None,
        compaction_strategy: CompactionStrategy | None = None,
        resume_context_builder: ResumeContextBuilder | None = None,
        auto_gist_mode: str | None = None,
        compaction_mode: str = "default",
    ):
        self._store = store
        self._threshold = condensation_threshold
        self._auto_gist = auto_gist
        if auto_gist_mode is not None:
            norm_gist = str(auto_gist_mode).strip().lower()
            self._auto_gist_mode = (
                norm_gist if norm_gist in self._VALID_AUTO_GIST_MODES else "lazy_on_pressure"
            )
        else:
            self._auto_gist_mode = "always" if auto_gist else "off"
        self._generate_fn = generate_fn
        if compaction_strategy is not None:
            self._compaction_strategy = compaction_strategy
        elif str(compaction_mode).strip().lower() == "extractive_first":
            self._compaction_strategy = ExtractiveCompactionStrategy()
        else:
            self._compaction_strategy = DefaultCompactionStrategy()
        self._resume_context_builder = resume_context_builder

    @classmethod
    def from_config(
        cls,
        store: SessionStore,
        config: object,
        generate_fn: Optional[Callable[[str, str], str]] = None,
    ) -> SessionManager:
        """Construct a SessionManager honoring Phase 0 ``sessions`` config defaults."""
        sess_cfg = config.get_sessions_config() if hasattr(config, "get_sessions_config") else {}
        if not isinstance(sess_cfg, dict):
            sess_cfg = {}
        threshold = float(sess_cfg.get("condensation_threshold", 0.8))
        auto_gist = bool(sess_cfg.get("auto_gist", True))
        auto_gist_mode = str(
            sess_cfg.get("auto_gist_mode", "lazy_on_pressure" if auto_gist else "off")
        )
        compaction_mode = str(sess_cfg.get("compaction_mode", "extractive_first"))
        return cls(
            store=store,
            condensation_threshold=threshold,
            auto_gist=auto_gist,
            generate_fn=generate_fn,
            auto_gist_mode=auto_gist_mode,
            compaction_mode=compaction_mode,
        )

    def _should_inject_gist(self, session: Session) -> bool:
        if not self._auto_gist or self._auto_gist_mode == "off":
            return False
        if self._auto_gist_mode == "always":
            return True
        return self.check_pressure(session)

    def set_compaction_strategy(self, strategy: CompactionStrategy) -> None:
        """Set a custom compaction strategy (Task 4.1)."""
        self._compaction_strategy = strategy

    def set_resume_context_builder(self, builder: ResumeContextBuilder) -> None:
        """Set a custom resume context builder (Task 4.2)."""
        self._resume_context_builder = builder

    def bind_generator(self, generate_fn: Callable) -> None:
        """Bind a generation function for condensation/gisting."""
        self._generate_fn = generate_fn

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _result_text(result) -> str:
        """Extract plain text from a generate_fn result.

        The generate_fn may return a GenerateResult or a plain str
        (for backwards compatibility).
        """
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        # Assume GenerateResult (has .text attribute)
        return getattr(result, "text", str(result))

    @staticmethod
    def _result_output_tokens(result) -> int:
        """Extract output_tokens from a generate_fn result, or 0."""
        return getattr(result, "output_tokens", 0)

    # ------------------------------------------------------------------
    # Public accessors (avoid reaching into _store / _auto_gist)
    # ------------------------------------------------------------------

    def save_session(self, session: Session) -> None:
        """Persist the current session state."""
        self._store.save(session)

    @property
    def auto_gist(self) -> bool:
        """Whether automatic gist injection is enabled."""
        return self._auto_gist

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def create_session(self, role: str = "", context_limit: int = 0, persona_id: str = "") -> Session:
        """Create a new session and persist it.

        Args:
            role: The active role for this session (e.g., "coding").
            context_limit: The context window limit of the target model.
            persona_id: Optional ID of the persona to associate with this session.

        Returns:
            A new Session with a generated UUID.
        """
        metadata = {"active_role": role}
        if persona_id:
            metadata["persona_id"] = persona_id

        session = Session(
            token_stats=TokenStats(context_limit=context_limit),
            metadata=metadata,
        )
        self._store.save(session)
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        """Retrieve a session by ID."""
        return self._store.load(session_id)

    def add_user_message(
        self,
        session: Session,
        content: str,
        tokens: int = 0,
        images: list | None = None,
    ) -> Session:
        """Add a user message to the session.

        Args:
            session: The session to update.
            content: The user's message text.
            tokens: Token count for this message (0 if unknown).
            images: Optional list of image inputs or normalized image dicts.

        Returns:
            The updated session (also persisted).
        """
        norm_imgs: list[dict] = []
        if images:
            from aurarouter.media import normalize_images
            norm_objects = normalize_images(images)
            norm_imgs = [img.to_dict() for img in norm_objects]
            img_tokens = sum(img.estimate_tokens() for img in norm_objects)
        else:
            img_tokens = 0
        if tokens == 0:
            tokens = count_tokens(content) + img_tokens
        msg = Message(role="user", content=content, tokens=tokens, images=norm_imgs)
        session.add_message(msg)
        self._store.save(session)
        return session

    def add_assistant_message(
        self,
        session: Session,
        content: str,
        model_id: str = "",
        tokens: int = 0,
    ) -> Session:
        """Add an assistant response to the session.

        If auto_gist is enabled and the response contains a gist marker,
        the gist is extracted and stored in shared_context and attached to
        the Message for O(N) failover projection.

        Args:
            session: The session to update.
            content: The raw model response (may contain gist marker).
            model_id: The model that generated this response.
            tokens: Token count for this message.

        Returns:
            The updated session (also persisted).
        """
        clean_content, gist_text = extract_gist(content)

        msg = Message(
            role="assistant",
            content=clean_content,
            model_id=model_id,
            tokens=tokens if tokens > 0 else count_tokens(clean_content),
            gist=gist_text,
            gist_tokens=count_tokens(gist_text) if gist_text else 0,
        )
        session.add_message(msg)

        if model_id:
            session.metadata["last_model_id"] = model_id
            session.metadata["last_routed_at"] = time.time()

        if gist_text:
            gist = Gist(
                source_role=session.metadata.get("active_role", ""),
                source_model_id=model_id,
                summary=gist_text,
                replaces_count=0,
            )
            session.add_gist(gist)

        self._store.save(session)
        return session

    def prepare_messages(
        self,
        session: Session,
        persona_prompt: str = "",
        include_metadata: bool = False,
    ) -> list[dict]:
        """Prepare the message list for sending to a provider.

        If auto_gist is enabled, injects the gist instruction into the
        last user message. Prepends shared context as a system message
        if gists exist.
        
        If persona_prompt is provided, it is prepended as the first system message.
        
        Detects stale sessions and injects resume reminders (Task 1.4).

        Returns:
            List of {"role": ..., "content": ...} dicts ready for
            provider.generate_with_history().
        """
        from datetime import datetime, timezone, timedelta
        
        messages = session.get_messages_as_dicts(include_metadata=include_metadata)
        
        # Build context prefix from shared gists
        context_prefix = session.get_context_prefix()
        
        # Check for staleness (Task 1.4) using total_seconds() so >24h deltas never wrap
        now = datetime.now(timezone.utc)
        staleness_mins = 0
        try:
            updated_at = datetime.fromisoformat(session.updated_at)
            if updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=timezone.utc)
            staleness_secs = max(0.0, (now - updated_at).total_seconds())
            is_stale = staleness_secs > timedelta(minutes=20).total_seconds()
            staleness_mins = int(staleness_secs // 60)
        except (ValueError, TypeError):
            is_stale = False

        resume_block = ""
        if is_stale and messages:
            resume_block = f"[SESSION RESUME: This conversation was paused {staleness_mins}m ago.]"
            if "monologue_trace" in session.metadata:
                trace = session.metadata["monologue_trace"]
                resume_block += f"\n[REASONING STATE: {len(trace)} monologue steps archived.]"
            if "speculative_trace" in session.metadata:
                trace = session.metadata["speculative_trace"]
                resume_block += f"\n[SPECULATIVE STATE: {len(trace)} speculative steps archived.]"

        # System messages to prepend (kept free of per-minute timestamp churn for KV cache stability)
        system_messages = []
        if persona_prompt:
            system_messages.append({"role": "system", "content": persona_prompt})

        if context_prefix:
            system_messages.append({"role": "system", "content": context_prefix})

        messages = system_messages + messages

        # Place [SESSION RESUME] and/or gist instruction on the active user turn tail
        inject_gist_now = self._should_inject_gist(session)
        if messages and (resume_block or inject_gist_now):
            placed_on_user = False
            for i in range(len(messages) - 1, -1, -1):
                if messages[i]["role"] == "user":
                    updated_msg = dict(messages[i])
                    content_out = str(updated_msg.get("content", ""))
                    if resume_block:
                        content_out = f"{content_out}\n\n{resume_block}" if content_out else resume_block
                    if inject_gist_now:
                        content_out = inject_gist_instruction(content_out)
                    updated_msg["content"] = content_out
                    if "tokens" in updated_msg:
                        # Content changed; force token recount for active turn
                        updated_msg["tokens"] = 0
                    messages[i] = updated_msg
                    placed_on_user = True
                    break
            if resume_block and not placed_on_user:
                last_msg = dict(messages[-1])
                last_content = str(last_msg.get("content", ""))
                last_msg["content"] = f"{last_content}\n\n{resume_block}" if last_content else resume_block
                if "tokens" in last_msg:
                    last_msg["tokens"] = 0
                messages[-1] = last_msg

        return messages

    def send_message(
        self,
        session: Session,
        message: str,
        fabric: ComputeFabric,
        role: str = "",
        inject_gist: bool = True,
        permissions: dict | None = None,
    ) -> GenerateResult:
        """Send a message in a session.  Single entry point for session-aware execution.

        Handles all session state management: adding user/assistant messages,
        extracting gists, updating token stats, persisting, and triggering
        fallback gist generation.

        Args:
            session: The session to send the message in.
            message: The user's message text.
            fabric: ComputeFabric for routing/generation.
            role: Override role (empty = use session's active_role).
            inject_gist: Whether to inject gist instructions.
            permissions: Optional local execution permissions (Task 2.2).

        Returns:
            GenerateResult from the fabric.
        """
        from aurarouter.savings.models import GenerateResult as GR

        # 1. Add user message and auto-compact with zero-LLM extractive strategy if pressured
        tokens = count_tokens(message)
        session.add_message(Message(role="user", content=message, tokens=tokens))
        if isinstance(self._compaction_strategy, ExtractiveCompactionStrategy) and self.check_pressure(session):
            session = self.condense(session)

        # 2. Fetch persona prompt if associated
        persona_id = session.metadata.get("persona_id")
        persona_prompt = ""
        if persona_id:
            persona_data = fabric.config.catalog_get(persona_id)
            if persona_data and persona_data.get("kind") == "persona":
                persona_prompt = persona_data.get("system_prompt", "")

        # 3. Prepare messages (inject gist instruction, prepend context, prepend persona)
        messages = self.prepare_messages(session, persona_prompt=persona_prompt)

        # 4. Build system prompt from context prefix
        #    (prepare_messages already prepends context as a system message,
        #     so we pass an empty system_prompt to avoid duplication)
        system_prompt = ""

        # 4. Route through fabric (Task 3.1: support monologue/speculative)
        active_role = role or session.metadata.get("active_role", "coding")
        execution_mode = session.metadata.get("execution_mode", "standard")
        
        if execution_mode == "monologue":
            import asyncio
            task = messages[-1]["content"] if messages else ""
            context = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
            
            try:
                monologue_result = asyncio.run(fabric.execute_monologue(
                    task=task, context=context, permissions=permissions
                ))
                result = GR(
                    text=monologue_result.final_output,
                    model_id=monologue_result.reasoning_trace[-1].model_id if monologue_result.reasoning_trace else "",
                    provider="monologue",
                )
                session.metadata["monologue_trace"] = [s.to_dict() for s in monologue_result.reasoning_trace]
            except Exception as e:
                logger.error(f"Monologue execution failed: {e}")
                result = GR(text=f"ERROR: Monologue failed: {e}")
                
        elif execution_mode == "speculative":
            import asyncio
            task = messages[-1]["content"] if messages else ""
            context = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
            
            try:
                spec_result = asyncio.run(fabric.execute_speculative(
                    task=task, context=context, permissions=permissions
                ))
                result = GR(
                    text=spec_result.get("content", ""),
                    model_id=spec_result.get("model_id", ""),
                    provider="speculative",
                )
                if "session_id" in spec_result:
                    session.metadata["speculative_trace"] = spec_result
            except Exception as e:
                logger.error(f"Speculative execution failed: {e}")
                result = GR(text=f"ERROR: Speculative failed: {e}")
                
        else:
            sess_opts = {
                "session_id": session.session_id,
                "session": session,
                "last_model_id": session.metadata.get("last_model_id"),
                "last_routed_at": session.metadata.get("last_routed_at"),
            }
            try:
                result = fabric.execute_session(
                    role=active_role,
                    messages=messages,
                    system_prompt=system_prompt,
                    json_mode=False,
                    options=sess_opts,
                )
            except TypeError:
                result = fabric.execute_session(
                    role=active_role,
                    messages=messages,
                    system_prompt=system_prompt,
                    json_mode=False,
                )

        # 5. Post-process: add assistant message, update token stats
        #    result.text is already gist-extracted by fabric's execute_session
        msg = Message(
            role="assistant",
            content=result.text,
            model_id=result.model_id,
            tokens=result.output_tokens,
            gist=result.gist,
            gist_tokens=count_tokens(result.gist) if result.gist else 0,
        )
        session.add_message(msg)
        session.token_stats.output_tokens += result.output_tokens

        if result.model_id:
            session.metadata["last_model_id"] = result.model_id
            session.metadata["last_routed_at"] = time.time()

        # 6. Update context limit if provider reported it
        if result.context_limit > 0:
            session.token_stats.context_limit = result.context_limit

        # 7. Store gist if fabric extracted one
        if result.gist:
            gist = Gist(
                source_role=active_role,
                source_model_id=result.model_id,
                summary=result.gist,
                replaces_count=0,
            )
            session.add_gist(gist)

        # 8. Persist
        self.save_session(session)

        # 9. Fallback gist if needed (respecting auto_gist_mode)
        if inject_gist and self._should_inject_gist(session) and result.gist is None:
            self.generate_fallback_gist(session, result.text, result.model_id)

        return result

    def check_pressure(self, session: Session) -> bool:
        """Check if the session's context pressure exceeds the threshold.

        Returns True if condensation is needed (False when context_limit <= 0).
        """
        if session.token_stats.context_limit <= 0:
            return False
        return session.token_stats.pressure >= self._threshold

    def condense(self, session: Session) -> Session:
        """Condense the session's history using the active strategy.

        Returns:
            The updated session with condensed history.
        """
        if self._generate_fn is None and not isinstance(
            self._compaction_strategy, ExtractiveCompactionStrategy
        ):
            logger.warning("Condensation skipped: generate_fn not bound")
            return session

        session = self._compaction_strategy.condense(session, self._generate_fn)
        self._store.save(session)
        return session

    def generate_fallback_gist(
        self, session: Session, response_text: str, model_id: str = ""
    ) -> Session:
        """Generate a gist using the summarizer when the model didn't provide one.

        Requires generate_fn to be set.

        Returns:
            The updated session with the fallback gist added.
        """
        if self._generate_fn is None:
            logger.debug("Fallback gist skipped: generate_fn not bound")
            return session

        prompt = build_fallback_gist_prompt(response_text)

        try:
            raw_result = self._generate_fn("summarizer", prompt)
            summary = self._result_text(raw_result)
            if summary and summary.strip():
                clean_summary = summary.strip()
                gist = Gist(
                    source_role=session.metadata.get("active_role", ""),
                    source_model_id=model_id,
                    summary=clean_summary,
                    replaces_count=0,
                )
                session.add_gist(gist)
                # Also attach onto the latest assistant message if missing a gist
                for m in reversed(session.history):
                    if m.role == "assistant":
                        if m.gist is None:
                            m.gist = clean_summary
                            m.gist_tokens = count_tokens(clean_summary)
                        break
                self._store.save(session)
        except Exception:
            logger.debug("sessions.manager.generate_fallback_gist_error", exc_info=True)
            logger.debug("Fallback gist generation failed", exc_info=True)

        return session

    def delete_session(self, session_id: str) -> bool:
        """Delete a session from the store."""
        return self._store.delete(session_id)

    def list_sessions(self, limit: int = 50, offset: int = 0) -> list[dict]:
        """List sessions (metadata only)."""
        return self._store.list_sessions(limit=limit, offset=offset)

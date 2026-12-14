"""Deterministic zero-dependency keyword/regex fast-path intent classifier.

Stage 2 classifier (priority=150): runs before ONNXVectorAnalyzer (100) and
SLMIntentAnalyzer (0) to short-circuit obvious prompts without model inference.
Returns None on low confidence or ambiguity so downstream classifiers run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aurarouter._logging import get_logger
from aurarouter.analyzer_protocol import AnalysisResult

if TYPE_CHECKING:
    from aurarouter.config import ConfigLoader

logger = get_logger("AuraRouter.KeywordFastClassifier")


@dataclass(frozen=True)
class _IntentRule:
    """Compiled heuristic rule for a single intent."""

    intent: str
    patterns: tuple[re.Pattern[str], ...]
    confidence: float
    complexity_score: int
    reasoning: str


_GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|yo|greetings|good\s+(morning|afternoon|evening)|"
    r"thanks|thank\s+you|bye|goodbye|ok|okay|ping)[!.,?\s]*$",
    re.IGNORECASE,
)

_TRIVIAL_QA_PATTERN = re.compile(
    r"^\s*(what\s+is|who\s+is|when\s+did|where\s+is|define|explain\s+briefly)\b",
    re.IGNORECASE,
)

_INTENT_RULES: tuple[_IntentRule, ...] = (
    _IntentRule(
        intent="DIRECT",
        patterns=(_GREETING_PATTERN,),
        confidence=0.95,
        complexity_score=1,
        reasoning="Matched greeting or trivial conversational prompt",
    ),
    _IntentRule(
        intent="REVIEW",
        patterns=(
            re.compile(
                r"\b(code\s+review|review\s+(this|my|the)\s+"
                r"(code|pr|pull\s+request|diff|patch|commit|changes)|"
                r"audit\s+(this|the)\s+(code|security|implementation)|"
                r"check\s+(this|the)\s+code\s+for\s+bugs)\b",
                re.IGNORECASE,
            ),
        ),
        confidence=0.90,
        complexity_score=5,
        reasoning="Matched code review or audit request",
    ),
    _IntentRule(
        intent="COMPLEX_REASONING",
        patterns=(
            re.compile(
                r"\b(system\s+design|architect(ure)?|multi[-\s]?file|"
                r"microservices?|distributed\s+system|"
                r"end[-\s]to[-\s]end\s+(design|architecture)|"
                r"scalability\s+plan|trade[-\s]?offs?\s+between|"
                r"design\s+a\s+(scalable|distributed|fault[-\s]tolerant))\b",
                re.IGNORECASE,
            ),
        ),
        confidence=0.90,
        complexity_score=8,
        reasoning="Matched multi-file architecture or system design request",
    ),
    _IntentRule(
        intent="SIMPLE_CODE",
        patterns=(
            re.compile(
                r"\b(write\s+a\s+(?:python|javascript|typescript|rust|go|java|c\+\+|bash|sql)?\s*"
                r"(?:function|script|class|method|snippet|test|unit\s+test)|"
                r"fix\s+(?:this|the)\s+(?:bug|error|typo|function|script)|"
                r"refactor\s+(?:this|the)\s+(?:function|method|class|file|helper)|"
                r"add\s+unit\s+tests?\s+for|"
                r"implement\s+(?:a|the)\s+(?:function|helper|method))\b",
                re.IGNORECASE,
            ),
        ),
        confidence=0.90,
        complexity_score=3,
        reasoning="Matched single-file code, refactor, fix, or unit-test request",
    ),
)

_MAX_TRIVIAL_QA_LEN = 120


class KeywordFastClassifier:
    """Zero-dependency regex/keyword fast-path classifier (priority=150)."""

    _ANALYZER_ID = "keyword-fastpath"
    _PRIORITY = 150

    def __init__(
        self,
        config: ConfigLoader | None = None,
        confidence_threshold: float = 0.85,
    ) -> None:
        self._confidence_threshold = max(0.0, min(1.0, float(confidence_threshold)))
        if config is not None:
            pipeline_cfg = config.get_pipeline_config()
            self._enabled = bool(pipeline_cfg.get("keyword_fastpath_enabled", True))
        else:
            self._enabled = True

    @property
    def analyzer_id(self) -> str:
        return self._ANALYZER_ID

    @property
    def priority(self) -> int:
        return self._PRIORITY

    def supports(self, prompt: str) -> bool:
        """Return True when enabled and prompt is a non-empty string."""
        return self._enabled and isinstance(prompt, str) and bool(prompt.strip())

    def analyze(self, prompt: str, context: str = "") -> AnalysisResult | None:
        """Classify obvious prompts deterministically, or return None to abstain."""
        if not self.supports(prompt):
            return None

        try:
            text = prompt.strip()
            matches: list[tuple[str, float, int, str]] = []

            for rule in _INTENT_RULES:
                if any(pat.search(text) for pat in rule.patterns):
                    matches.append((
                        rule.intent,
                        rule.confidence,
                        rule.complexity_score,
                        rule.reasoning,
                    ))

            # Short trivial Q&A without other intent signals -> DIRECT
            if not matches and len(text) <= _MAX_TRIVIAL_QA_LEN and _TRIVIAL_QA_PATTERN.search(text):
                matches.append((
                    "DIRECT",
                    0.88,
                    2,
                    "Matched short trivial Q&A prompt",
                ))

            # Abstain if no rule matched or if multiple distinct intents matched (ambiguous)
            distinct_intents = {m[0] for m in matches}
            if len(distinct_intents) != 1:
                return None

            intent, confidence, complexity, reasoning = matches[0]
            if confidence < self._confidence_threshold:
                return None

            return AnalysisResult(
                intent=intent,
                confidence=confidence,
                complexity_score=complexity,
                analyzer_id=self._ANALYZER_ID,
                reasoning=reasoning,
                metadata={"fastpath": True},
            )
        except Exception as exc:
            logger.debug("KeywordFastClassifier.analyze failed: %s", exc)
            return None

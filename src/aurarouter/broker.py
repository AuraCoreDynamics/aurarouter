"""Federated Broker for AuraRouter.

Broadcasts routing requests to all registered analyzers, collects structured
bids, and merges non-conflicting bids into a scatter-gather plan.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aurarouter.config import ConfigLoader

logger = logging.getLogger(__name__)

BROADCAST_TIMEOUT_S = 10.0
DEFAULT_BID_DIGEST_MAX_CHARS = 1200

_DATA_URI_IMAGE_RE = re.compile(
    r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+",
    re.IGNORECASE,
)


def _compact_prompt_for_bid(
    prompt: str,
    options: dict[str, Any] | None = None,
    max_chars: int = DEFAULT_BID_DIGEST_MAX_CHARS,
) -> tuple[str, dict[str, Any] | None]:
    """Strip inline base64 images and bound prompt length to ``max_chars`` for analyzer bidding."""
    safe_max = max(128, int(max_chars))
    cleaned = _DATA_URI_IMAGE_RE.sub("[image omitted for bid]", prompt or "")
    if len(cleaned) > safe_max:
        marker = "\n...[truncated for bid]...\n"
        avail = max(32, safe_max - len(marker))
        head_len = max(16, int(avail * 0.55))
        tail_len = max(16, avail - head_len)
        cleaned = f"{cleaned[:head_len]}{marker}{cleaned[-tail_len:]}"
        if len(cleaned) > safe_max:
            cleaned = cleaned[:safe_max]

    if options is None:
        return cleaned, None

    sanitized_opts: dict[str, Any] = {}
    for key, val in options.items():
        if key == "images" and val:
            img_count = len(val) if isinstance(val, (list, tuple)) else 1
            sanitized_opts["has_images"] = True
            sanitized_opts["image_count"] = img_count
            continue
        sanitized_opts[key] = val
    return cleaned, sanitized_opts


# ---------------------------------------------------------------------------
# Bid and result schemas
# ---------------------------------------------------------------------------

@dataclass
class AnalyzerBid:
    """Structured bid from an analyzer claiming work on a task."""

    analyzer_id: str
    confidence: float  # 0.0–1.0
    claimed_files: list[str] = field(default_factory=list)
    proposed_tasks: list[dict] = field(default_factory=list)
    role: str = "coding"

    def __post_init__(self) -> None:
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError(
                f"confidence must be between 0.0 and 1.0, got {self.confidence!r}"
            )
        conf = float(self.confidence)
        if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError(
                f"confidence must be between 0.0 and 1.0, got {self.confidence}"
            )
        self.confidence = conf

    def overlaps_with(self, other: AnalyzerBid) -> bool:
        """True if both bids claim any of the same files."""
        if not self.claimed_files or not other.claimed_files:
            return False
        return bool(set(self.claimed_files) & set(other.claimed_files))


@dataclass
class BrokerResult:
    """Aggregated result from the federated broker."""

    bids: list[AnalyzerBid] = field(default_factory=list)
    collisions: list[tuple[AnalyzerBid, AnalyzerBid]] = field(default_factory=list)
    merged_plan: list[dict] | None = None
    mismatch: bool = False
    execution_trace: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Broadcast-and-collect loop
# ---------------------------------------------------------------------------

def _parse_bid(analyzer_id: str, response: dict) -> AnalyzerBid | None:
    """Try to parse a response dict into an AnalyzerBid."""
    try:
        raw_conf = response.get("confidence", 0.0)
        if isinstance(raw_conf, bool):
            raise ValueError("boolean confidence is invalid")
        confidence = float(raw_conf)
        if not math.isfinite(confidence):
            raise ValueError(f"non-finite confidence: {raw_conf!r}")
        return AnalyzerBid(
            analyzer_id=analyzer_id,
            confidence=confidence,
            claimed_files=response.get("claimed_files", []),
            proposed_tasks=response.get("proposed_tasks", []),
            role=response.get("role", "coding"),
        )
    except (ValueError, TypeError, AttributeError) as exc:
        logger.warning("Failed to parse bid from %s: %s", analyzer_id, exc)
        return None


async def _call_single_analyzer(
    endpoint: str,
    tool_name: str,
    prompt: str,
    options: dict | None,
    timeout: float,
    intent: str | None = None,
) -> dict | None:
    """Call a single remote analyzer via MCP JSON-RPC."""
    import httpx

    payload: dict = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": {"prompt": prompt},
        },
        "id": 1,
    }
    if options:
        payload["params"]["arguments"]["options"] = options
    if intent is not None:
        payload["params"]["arguments"]["intent"] = intent

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(endpoint, json=payload)
        if resp.status_code != 200:
            logger.warning(
                "broker_analyzer_http_error",
                endpoint=endpoint,
                status_code=resp.status_code,
            )
            return None
        import json
        try:
            data = resp.json()
        except Exception as ex:
            logger.warning("broker_analyzer_response_json_failed endpoint=%s error=%s", endpoint, str(ex))
            return None
        result = data.get("result", {})
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError as ex:
                logger.warning("broker_analyzer_result_parse_failed endpoint=%s error=%s", endpoint, str(ex))
                return None
        return result


async def broadcast_to_analyzers(
    config: ConfigLoader,
    prompt: str,
    options: dict | None = None,
    timeout: float = BROADCAST_TIMEOUT_S,
    intent: str | None = None,
    *,
    trace_out: list[str] | None = None,
) -> list[AnalyzerBid]:
    """Broadcast compact bid digest to all registered analyzers and collect bids.

    Discovers analyzers via ``config.catalog_query(kind="analyzer")``,
    skips ``aurarouter-default`` and analyzers without ``mcp_endpoint``,
    and collects structured bids concurrently.
    """
    analyzers = config.catalog_query(kind="analyzer")
    trace: list[str] = []

    max_digest_chars = DEFAULT_BID_DIGEST_MAX_CHARS
    if hasattr(config, "get_system_guardrails_config"):
        try:
            g_cfg = config.get_system_guardrails_config()
            if isinstance(g_cfg, dict):
                max_digest_chars = max(128, int(g_cfg.get("broker_digest_max_chars", DEFAULT_BID_DIGEST_MAX_CHARS)))
        except Exception:
            max_digest_chars = DEFAULT_BID_DIGEST_MAX_CHARS

    compact_prompt, compact_opts = _compact_prompt_for_bid(
        prompt, options, max_chars=max_digest_chars
    )

    # Filter to remote analyzers (exclude broker itself)
    targets: list[dict] = []
    for a in analyzers:
        aid = a.get("artifact_id", "")
        if aid == "aurarouter-default":
            continue
        if not a.get("mcp_endpoint"):
            continue
        targets.append(a)

    trace.append(f"Broker: broadcast to {len(targets)} analyzers")
    logger.info("Broker: broadcasting to %d analyzers", len(targets))

    if not targets:
        if trace_out is not None:
            trace_out.extend(trace)
        setattr(broadcast_to_analyzers, "_last_trace", list(trace))
        return []

    async def _collect(analyzer: dict) -> AnalyzerBid | None:
        aid = analyzer["artifact_id"]
        endpoint = analyzer["mcp_endpoint"]
        tool_name = analyzer.get("mcp_tool_name", "")
        try:
            call_coro = (
                _call_single_analyzer(
                    endpoint,
                    tool_name,
                    compact_prompt,
                    compact_opts,
                    timeout,
                    intent=intent,
                )
                if intent is not None
                else _call_single_analyzer(
                    endpoint,
                    tool_name,
                    compact_prompt,
                    compact_opts,
                    timeout,
                )
            )
            result = await asyncio.wait_for(
                call_coro,
                timeout=timeout,
            )
            if result is None:
                trace.append(f"Broker: {aid} returned empty response")
                return None
            bid = _parse_bid(aid, result)
            if bid is not None:
                trace.append(
                    f"Broker: {aid} responded (confidence={bid.confidence})"
                )
            else:
                trace.append(f"Broker: {aid} returned unparseable data")
            return bid
        except asyncio.TimeoutError:
            trace.append(f"Broker: {aid} timed out")
            logger.warning("Broker: analyzer %s timed out", aid)
            return None
        except Exception as exc:
            trace.append(f"Broker: {aid} failed ({exc})")
            logger.warning("Broker: analyzer %s failed: %s", aid, exc)
            return None

    results = await asyncio.gather(
        *[_collect(a) for a in targets],
        return_exceptions=True,
    )

    bids: list[AnalyzerBid] = []
    for r in results:
        if isinstance(r, AnalyzerBid):
            bids.append(r)
        elif isinstance(r, Exception):
            trace.append(f"Broker: gather exception: {r}")

    if trace_out is not None:
        trace_out.extend(trace)
    setattr(broadcast_to_analyzers, "_last_trace", list(trace))

    return bids


# ---------------------------------------------------------------------------
# Bid merging with hint validation
# ---------------------------------------------------------------------------

def merge_bids(
    bids: list[AnalyzerBid],
    routing_hints: list[str] | None = None,
    intent: str | None = None,
    analyzer_role_bindings: dict[str, dict[str, str]] | None = None,
    *,
    broadcast_trace: list[str] | None = None,
) -> BrokerResult:
    """Merge non-conflicting bids into a scatter-gather plan."""
    trace: list[str] = []

    # Prefer caller-scoped broadcast_trace over shared function attribute
    source_trace = (
        list(broadcast_trace)
        if broadcast_trace is not None
        else list(getattr(broadcast_to_analyzers, "_last_trace", []))
    )
    trace.extend(source_trace)

    trace.append(f"Broker: {len(bids)} bids received")

    if not bids:
        return BrokerResult(bids=[], execution_trace=trace)

    # --- Intent-aware confidence bonus ---
    if intent and analyzer_role_bindings:
        for bid in bids:
            bindings = analyzer_role_bindings.get(bid.analyzer_id, {})
            if intent in bindings:
                old_conf = float(bid.confidence) if math.isfinite(float(bid.confidence)) else 0.0
                bid.confidence = min(1.0, max(0.0, old_conf + 0.1))
                trace.append(
                    f"Broker: intent bonus for {bid.analyzer_id} "
                    f"({old_conf:.2f} -> {bid.confidence:.2f})"
                )
        trace.append(f"Broker: intent-aware scoring applied for intent={intent}")
    elif intent:
        trace.append(f"Broker: intent={intent} provided but no role_bindings available")

    # Hint validation
    mismatch = False
    if routing_hints is not None and len(routing_hints) > 0:
        hint_set = {h.lower() for h in routing_hints}
        # A bid matches hints if its role matches any hint, or if any of its
        # claimed_files extensions match, or if the analyzer_id contains a hint
        matched = False
        for bid in bids:
            bid_tokens = {bid.role.lower(), bid.analyzer_id.lower()}
            # Also check claimed file extensions
            for f in bid.claimed_files:
                ext = f.rsplit(".", 1)[-1].lower() if "." in f else ""
                if ext:
                    bid_tokens.add(ext)
            if hint_set & bid_tokens:
                matched = True
                break
        if not matched:
            mismatch = True
            trace.append("Broker: hint validation failed")
        else:
            trace.append("Broker: hint validation passed")
    else:
        trace.append("Broker: hint validation skipped (no hints)")

    # Detect collisions: pairs of bids claiming same files both with confidence > 0.5
    collisions: list[tuple[AnalyzerBid, AnalyzerBid]] = []
    for i in range(len(bids)):
        for j in range(i + 1, len(bids)):
            if (
                bids[i].confidence > 0.5
                and bids[j].confidence > 0.5
                and bids[i].overlaps_with(bids[j])
            ):
                collisions.append((bids[i], bids[j]))
                trace.append(
                    f"Broker: collision detected between "
                    f"{bids[i].analyzer_id} and {bids[j].analyzer_id}"
                )

    # Merge plan if no collisions
    merged_plan: list[dict] | None = None
    if not collisions:
        sorted_bids = sorted(bids, key=lambda b: b.confidence, reverse=True)
        merged_plan = []
        for bid in sorted_bids:
            merged_plan.append({
                "analyzer_id": bid.analyzer_id,
                "role": bid.role,
                "confidence": bid.confidence,
                "claimed_files": bid.claimed_files,
                "proposed_tasks": bid.proposed_tasks,
            })
        trace.append("Broker: fast-path merge")

    return BrokerResult(
        bids=bids,
        collisions=collisions,
        merged_plan=merged_plan,
        mismatch=mismatch,
        execution_trace=trace,
    )

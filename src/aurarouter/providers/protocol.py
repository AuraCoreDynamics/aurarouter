"""MCP Provider Protocol -- constants and validation for provider MCP servers.

Defines the tool names, metadata structure, and validation logic that
external provider packages must implement to integrate with AuraRouter
as MCP servers.

Protocol tools:
    Required:
        - ``provider.generate`` -- Single-shot text or multimodal generation
        - ``provider.list_models`` -- Enumerate available models

    Optional:
        - ``provider.generate_with_history`` -- Multi-turn generation (supports per-message ``images``)
        - ``provider.health_check`` -- Liveness/readiness probe
        - ``provider.capabilities`` -- Advertise provider features
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Tool name constants
# ---------------------------------------------------------------------------

TOOL_GENERATE: str = "provider.generate"
TOOL_LIST_MODELS: str = "provider.list_models"
TOOL_GENERATE_WITH_HISTORY: str = "provider.generate_with_history"
TOOL_HEALTH_CHECK: str = "provider.health_check"
TOOL_CAPABILITIES: str = "provider.capabilities"

REQUIRED_TOOLS: set[str] = {TOOL_GENERATE, TOOL_LIST_MODELS}
OPTIONAL_TOOLS: set[str] = {
    TOOL_GENERATE_WITH_HISTORY,
    TOOL_HEALTH_CHECK,
    TOOL_CAPABILITIES,
}
ALL_TOOLS: set[str] = REQUIRED_TOOLS | OPTIONAL_TOOLS

# Envelope keys for cross-MCP telemetry & typed error propagation (v2.0 §3.4)
RATE_LIMIT_ENVELOPE_KEY: str = "rate_limit"
TTFT_ENVELOPE_KEY: str = "ttft_s"
CACHED_INPUT_TOKENS_KEY: str = "cached_input_tokens"
CACHE_CREATION_TOKENS_KEY: str = "cache_creation_tokens"
REASONING_TOKENS_KEY: str = "reasoning_tokens"
ERROR_TYPE_KEY: str = "error_type"
ERROR_TYPE_RATE_LIMIT: str = "rate_limit_exceeded"
ERROR_TYPE_CONTEXT_LENGTH: str = "context_length_exceeded"
ERROR_TYPE_TRANSIENT: str = "provider_transient_error"

# Optional request argument keys for provider.generate / provider.generate_with_history
JSON_MODE_ARG: str = "json_mode"
RESPONSE_SCHEMA_ARG: str = "response_schema"
IMAGES_ARG: str = "images"
PROMPT_CACHE_KEY_ARG: str = "prompt_cache_key"

OPTIONAL_GENERATE_ARGS: frozenset[str] = frozenset(
    {
        JSON_MODE_ARG,
        RESPONSE_SCHEMA_ARG,
        IMAGES_ARG,
        PROMPT_CACHE_KEY_ARG,
    }
)

USAGE_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {
        "input_tokens",
        "output_tokens",
        CACHED_INPUT_TOKENS_KEY,
        CACHE_CREATION_TOKENS_KEY,
        REASONING_TOKENS_KEY,
        TTFT_ENVELOPE_KEY,
        RATE_LIMIT_ENVELOPE_KEY,
    }
)


# ---------------------------------------------------------------------------
# Provider metadata
# ---------------------------------------------------------------------------

@dataclass
class ProviderMetadata:
    """Metadata returned by an external provider's entry point.

    Attributes:
        name: Human-readable provider name (e.g. ``"gemini"``).
        provider_type: Short identifier used in config (e.g. ``"mcp"``).
        version: Semantic version of the provider package.
        description: One-line description of what the provider offers.
        command: Command-line tokens to launch the provider MCP server
                 (e.g. ``["python", "-m", "aurarouter_gemini.server"]``).
        requires_config: Config keys the provider expects (e.g. ``["api_key"]``).
        homepage: URL to provider documentation or repository.
    """

    name: str
    provider_type: str
    version: str
    description: str
    command: list[str] = field(default_factory=list)
    requires_config: list[str] = field(default_factory=list)
    homepage: str = ""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_provider_tools(tools: list[dict]) -> tuple[bool, list[str]]:
    """Check whether a tool list satisfies the MCP Provider Protocol.

    Args:
        tools: List of tool dicts as returned by MCP ``tools/list``.
               Each dict must have at least a ``"name"`` key.

    Returns:
        A ``(valid, errors)`` tuple.  *valid* is ``True`` when all
        required tools are present and no unrecognised tool names
        appear under the ``provider.*`` namespace.  *errors* is a list
        of human-readable problem descriptions (empty when valid).
    """
    errors: list[str] = []
    tool_names: set[str] = set()

    for tool in tools:
        name = tool.get("name", "")
        if name:
            tool_names.add(name)

    # Check required tools are present
    missing = REQUIRED_TOOLS - tool_names
    if missing:
        errors.append(
            f"Missing required tools: {', '.join(sorted(missing))}"
        )

    # Check for unrecognised provider.* tools
    for name in tool_names:
        if name.startswith("provider.") and name not in ALL_TOOLS:
            errors.append(f"Unrecognised provider tool: {name}")

    return (len(errors) == 0, errors)

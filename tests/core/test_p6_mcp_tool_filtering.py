"""P6 tests for intent-based MCP tool-schema filtering, data categories, and server profiles."""

from __future__ import annotations

import math

from aurarouter.config import ConfigLoader
from aurarouter.mcp_tools import (
    filter_and_compact_tool_schemas,
    get_allowed_tools_for_context,
)
from aurarouter.server import (
    MCP_PROFILE_ALLOWLISTS,
    _clamp_unit_float,
    _guard_reset_seconds,
    create_mcp_server,
)


def test_config_data_categories_and_intent_tool_filtering() -> None:
    cfg = ConfigLoader(allow_missing=True)
    cfg.config = {
        "models": {"m1": {"provider": "ollama", "model_name": "m1", "endpoint": "http://x"}},
        "roles": {"coding": ["m1"]},
        "role_tools": {"coding": ["*"]},
        "mcp_servers": {
            "old_rag": {
                "allowed_data_categories": ["PII", "GENERAL"],
                "tools": {
                    "search_archive": {"allowed_data_categories": ["PII", "PERSONAL"]},
                },
            }
        },
        "mcp": {
            "intent_tool_bindings": {
                "DIRECT": [],
                "SIMPLE_CODE": ["filesystem.*", "git.diff"],
            }
        },
    }

    assert cfg.get_mcp_tool_allowed_data_categories("old_rag.search_archive") == ["PII", "PERSONAL"]
    assert cfg.get_mcp_tool_allowed_data_categories("old_rag.other") == ["PII", "GENERAL"]

    direct_tools, _ = get_allowed_tools_for_context("coding", "m1", cfg, intent="DIRECT")
    assert direct_tools == []

    code_tools, _ = get_allowed_tools_for_context("coding", "m1", cfg, intent="SIMPLE_CODE")
    assert code_tools == ["filesystem.*", "git.diff"]


def test_filter_and_compact_tool_schemas_strips_noise_and_filters_globs() -> None:
    raw_schemas = [
        {
            "name": "read_file",
            "service": "filesystem",
            "description": "Read a file from disk.\n\nLong multi-paragraph boilerplate.",
            "examples": [{"path": "a.py"}],
            "inputSchema": {
                "type": "object",
                "title": "ReadFileInput",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to file. Extra details ignored.",
                        "default": "README.md",
                    }
                },
            },
        },
        {
            "name": "delete_cluster",
            "service": "cloud",
            "description": "Dangerous operation.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]

    filtered = filter_and_compact_tool_schemas(
        raw_schemas,
        allowed_patterns=["filesystem.*"],
        compact=True,
    )
    assert len(filtered) == 1
    tool = filtered[0]
    assert tool["name"] == "read_file"
    assert tool["description"] == "Read a file from disk."
    assert "examples" not in tool
    assert "title" not in tool["inputSchema"]
    assert "default" not in tool["inputSchema"]["properties"]["path"]


def test_server_mcp_profiles_and_ratelimit_header_guards() -> None:
    for profile in ("routing_only", "standard"):
        cfg = ConfigLoader(allow_missing=True)
        cfg.config = {
            "models": {"m1": {"provider": "ollama", "model_name": "m1", "endpoint": "http://x"}},
            "roles": {"router": ["m1"], "coding": ["m1"], "reasoning": ["m1"]},
            "mcp": {"profile": profile, "compact_descriptions": True},
        }
        srv = create_mcp_server(cfg)
        names = {t.name for t in srv._tool_manager.list_tools()}
        assert names == set(MCP_PROFILE_ALLOWLISTS[profile])

    for bad_val in (float("nan"), float("inf"), float("-inf"), -10.0, 99.0):
        clamped = _clamp_unit_float(bad_val)
        rst = _guard_reset_seconds(bad_val)
        assert math.isfinite(clamped) and 0.0 <= clamped <= 1.0
        assert math.isfinite(rst) and rst >= 1.0

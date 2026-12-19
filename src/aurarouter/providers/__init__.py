from __future__ import annotations

from aurarouter.providers.base import BaseProvider
from aurarouter.providers.cloud_base import CloudProviderBase
from aurarouter.providers.claude import ClaudeProvider
from aurarouter.providers.gemini import GeminiProvider
from aurarouter.providers.openai import OpenAIProvider
from aurarouter.providers.antigravity import AntigravityProvider
from aurarouter.providers.ollama import OllamaProvider
from aurarouter.providers.llamacpp import LlamaCppProvider
from aurarouter.providers.llamacpp_server import LlamaCppServerProvider
from aurarouter.providers.openapi import OpenAPIProvider
from aurarouter.providers.mcp_provider import McpProvider
from aurarouter.providers.onnx import ONNXProvider


PROVIDER_REGISTRY: dict[str, type[BaseProvider]] = {
    "ollama": OllamaProvider,
    "llamacpp": LlamaCppProvider,
    "llamacpp-server": LlamaCppServerProvider,
    "openapi": OpenAPIProvider,
    "mcp": McpProvider,
    "onnx": ONNXProvider,
    "claude": ClaudeProvider,
    "gemini": GeminiProvider,
    "openai": OpenAIProvider,
    "antigravity": AntigravityProvider,
}

__all__ = [
    "BaseProvider",
    "CloudProviderBase",
    "ClaudeProvider",
    "GeminiProvider",
    "OpenAIProvider",
    "AntigravityProvider",
    "OllamaProvider",
    "LlamaCppProvider",
    "LlamaCppServerProvider",
    "OpenAPIProvider",
    "McpProvider",
    "ONNXProvider",
    "PROVIDER_REGISTRY",
    "get_provider",
]


def get_provider(name: str, model_config: dict) -> BaseProvider:
    """Return a provider instance."""
    cls = PROVIDER_REGISTRY.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown provider: '{name}'. "
            f"Available: {', '.join(PROVIDER_REGISTRY)}"
        )
    return cls(model_config)

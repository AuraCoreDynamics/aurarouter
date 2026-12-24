"""Transport-blind AuraRouter MAS service class (zero ``aurasprout`` / ``auragrid`` imports).

Hosted by the environment's proxy worker via ``pythonConfig.serviceClass``
(``aurarouter.service:AuraRouterService``). Wires ``host.get_secret`` and
``host.get_service("BenchWarmerService")`` when injected by the host runtime.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from aurarouter.benchmarks import get_benchwarmer_source, set_host_benchwarmer_proxy
from aurarouter.providers.base import set_host_secret_resolver
from aurarouter.recommender import recommend_models


class AuraRouterService:
    """Plain Python service exposing AuraRouter routing and recommendation methods."""

    def __init__(
        self,
        *,
        config_path: Optional[str] = None,
        host: Any = None,
    ) -> None:
        self._config_path = config_path
        self._host = host
        self._config: Any = None
        self._fabric: Any = None

        if host is not None:
            get_secret_fn = getattr(host, "get_secret", None)
            if callable(get_secret_fn):
                set_host_secret_resolver(get_secret_fn)

            get_service_fn = getattr(host, "get_service", None)
            if callable(get_service_fn):
                set_host_benchwarmer_proxy(get_service_fn("BenchWarmerService"))

    def _get_config(self) -> Any:
        if self._config is None:
            from aurarouter.config import ConfigLoader

            self._config = ConfigLoader(config_path=self._config_path)
        return self._config

    def _get_fabric(self) -> Any:
        if self._fabric is None:
            from aurarouter.fabric import ComputeFabric

            self._fabric = ComputeFabric(self._get_config())
        return self._fabric

    def health(self) -> Dict[str, Any]:
        """Return service health and active BenchWarmer discovery source."""
        return {
            "status": "ok",
            "benchwarmer_source": get_benchwarmer_source(),
            "host_injected": self._host is not None,
        }

    def recommend(
        self,
        roles: Optional[List[str]] = None,
        quant: str = "q4_k_m",
        context_headroom: float = 0.85,
        allow_online_metadata: bool = False,
    ) -> Dict[str, Any]:
        """Return availability-aware, BenchWarmer-enriched model recommendations."""
        cfg = None
        try:
            cfg = self._get_config()
        except Exception:
            cfg = None
        return recommend_models(
            roles=roles,
            quant=quant,
            context_headroom=context_headroom,
            allow_online_metadata=allow_online_metadata,
            config=cfg,
        )

    def list_models(self) -> List[str]:
        """Return configured model identifiers."""
        try:
            return list(self._get_config().get_all_model_ids())
        except Exception:
            return []

    def list_routes(self) -> Dict[str, List[str]]:
        """Return configured role -> fallback model chain mapping."""
        cfg = self._get_config()
        roles: Dict[str, List[str]] = {}
        raw_roles = getattr(cfg, "config", {}).get("roles", {}) if hasattr(cfg, "config") else {}
        if isinstance(raw_roles, dict):
            for role_name, chain in raw_roles.items():
                if isinstance(chain, list):
                    roles[str(role_name)] = [str(m) for m in chain]
        return roles

    def route(
        self,
        role: str,
        prompt: str,
        json_mode: bool = False,
    ) -> Dict[str, Any]:
        """Execute a prompt against the configured fallback chain for ``role``."""
        result = self._get_fabric().execute(role, prompt, json_mode=bool(json_mode))
        if hasattr(result, "text"):
            return {
                "text": result.text,
                "model_id": getattr(result, "model_id", None),
                "provider": getattr(result, "provider", None),
            }
        return {"text": str(result) if result is not None else ""}

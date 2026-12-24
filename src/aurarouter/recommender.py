"""Availability-aware standalone + BenchWarmer-enriched model recommender."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict
from typing import Any

from aurarouter.benchmarks import BenchWarmerClient, get_benchwarmer_client
from aurarouter.hardware import HardwareInfo, detect_hardware, detect_ollama
from aurarouter.providers.base import resolve_secret_value

logger = logging.getLogger("AuraRouter.Recommender")

DEFAULT_ROLES: tuple[str, ...] = ("router", "coding", "reasoning", "reviewer")

_ROLE_TO_DOMAIN: dict[str, str] = {
    "router": "edge",
    "coding": "coding",
    "reasoning": "math_science",
    "reviewer": "coding",
}

# Conservative built-in VRAM-tier GGUF fallback catalog (works 100% offline/standalone)
_FALLBACK_MODELS: list[dict[str, Any]] = [
    {
        "display_name": "Qwen 2.5 Coder 1.5B (tiny, fast)",
        "repo": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-coder-1.5b-instruct-q8_0.gguf",
        "size_gb": 1.6,
        "min_vram_mb": 0,
        "max_vram_mb": 4096,
        "reason": "Lightweight model that runs on any hardware",
        "roles": ["router", "coding", "reasoning", "reviewer"],
    },
    {
        "display_name": "Qwen 2.5 Coder 7B (balanced)",
        "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "filename": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        "size_gb": 4.7,
        "min_vram_mb": 4096,
        "max_vram_mb": 12288,
        "reason": "Best balance of quality and speed for 6-8 GB VRAM",
        "roles": ["router", "coding", "reasoning", "reviewer"],
    },
    {
        "display_name": "Qwen 2.5 Coder 14B (capable)",
        "repo": "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
        "filename": "qwen2.5-coder-14b-instruct-q4_k_m.gguf",
        "size_gb": 9.0,
        "min_vram_mb": 12288,
        "max_vram_mb": 24576,
        "reason": "High-quality code generation for 12+ GB VRAM",
        "roles": ["coding", "reasoning", "reviewer"],
    },
    {
        "display_name": "Qwen 2.5 Coder 32B (frontier)",
        "repo": "Qwen/Qwen2.5-Coder-32B-Instruct-GGUF",
        "filename": "qwen2.5-coder-32b-instruct-q4_k_m.gguf",
        "size_gb": 20.0,
        "min_vram_mb": 24576,
        "max_vram_mb": 999999,
        "reason": "Near-frontier code quality for 24+ GB VRAM",
        "roles": ["coding", "reasoning", "reviewer"],
    },
]

_CLOUD_ENV_PROVIDERS: list[dict[str, str]] = [
    {"env_key": "NVIDIA_API_KEY", "provider": "nvidia", "model_id": "nvidia/llama-3.3-70b-instruct"},
    {"env_key": "GEMINI_API_KEY", "provider": "gemini", "model_id": "gemini-2.5-flash"},
    {"env_key": "GOOGLE_API_KEY", "provider": "gemini", "model_id": "gemini-2.5-flash"},
    {"env_key": "ANTHROPIC_API_KEY", "provider": "claude", "model_id": "claude-sonnet-4-20250514"},
    {"env_key": "OPENAI_API_KEY", "provider": "openai", "model_id": "gpt-4o-mini"},
]


def _parse_size_gb(size_str: str | None) -> float | None:
    if not size_str or not isinstance(size_str, str):
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(gb|gib|mb|mib)", size_str, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    return val / 1024.0 if unit in ("mb", "mib") else val


def _probe_ollama_endpoint(endpoint: str) -> list[dict[str, Any]]:
    """Query an Ollama /api/tags endpoint and return normalized model records."""
    import httpx

    base = endpoint.rstrip("/")
    tags_url = base if base.endswith("/api/tags") else f"{base}/api/tags"
    try:
        resp = httpx.get(tags_url, timeout=2.5)
        if resp.status_code != 200:
            return []
        data = resp.json()
        out: list[dict[str, Any]] = []
        for m in data.get("models", []):
            name = m.get("name", "")
            if not name:
                continue
            size_bytes = m.get("size", 0)
            size_gb = round(size_bytes / (1024**3), 2) if size_bytes else None
            out.append({"name": name, "size_gb": size_gb})
        return out
    except Exception:
        return []


def discover_available_models(
    config: Any | None = None,
    *,
    ollama_discovery: Any | None = None,
) -> list[dict[str, Any]]:
    """Inventory reachable models across local Ollama, grid peers, config, and cloud env keys."""
    discovered: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(entry: dict[str, Any]) -> None:
        key = (str(entry.get("provider", "")), str(entry.get("model_id", "")))
        if not key[1] or key in seen:
            return
        seen.add(key)
        discovered.append(entry)

    # 1. Local Ollama
    local_ollama = detect_ollama()
    if local_ollama.get("available"):
        ep = local_ollama.get("endpoint")
        for m in local_ollama.get("models", []):
            name = m.get("name", "")
            _add(
                {
                    "model_id": name,
                    "provider": "ollama",
                    "source": "ollama_local",
                    "endpoint": ep,
                    "size_gb": _parse_size_gb(m.get("size")),
                    "env_key": None,
                    "tier": "local",
                }
            )

    # 2. Grid-discovered Ollama peers
    if ollama_discovery is not None:
        try:
            endpoints = ollama_discovery.get_available_endpoints() or []
        except Exception:
            endpoints = []
        for ep in endpoints:
            if not ep:
                continue
            for m in _probe_ollama_endpoint(ep):
                _add(
                    {
                        "model_id": m["name"],
                        "provider": "ollama",
                        "source": "ollama_grid",
                        "endpoint": ep,
                        "size_gb": m.get("size_gb"),
                        "env_key": None,
                        "tier": "grid",
                    }
                )

    # 3. Configured models in auraconfig.yaml
    if config is not None:
        try:
            model_ids = config.get_all_model_ids()
        except Exception:
            model_ids = []
        for mid in model_ids:
            try:
                mcfg = config.get_model_config(mid) or {}
            except Exception:
                mcfg = {}
            provider = str(mcfg.get("provider", "local"))
            hosting = str(mcfg.get("hosting_tier", "")).lower()
            is_cloud = hosting == "cloud" or provider in ("gemini", "claude", "openai", "nvidia", "anthropic")
            _add(
                {
                    "model_id": str(mcfg.get("model_name") or mid),
                    "config_id": mid,
                    "provider": provider,
                    "source": "config",
                    "endpoint": mcfg.get("endpoint"),
                    "size_gb": mcfg.get("size_gb"),
                    "env_key": mcfg.get("env_key"),
                    "tier": "cloud" if is_cloud else "local",
                }
            )

    # 4. Detected cloud provider keys (host secret resolver / vault / env; names only)
    for spec in _CLOUD_ENV_PROVIDERS:
        val = resolve_secret_value(spec["env_key"])
        if val and val.strip():
            _add(
                {
                    "model_id": spec["model_id"],
                    "provider": spec["provider"],
                    "source": "cloud_env",
                    "endpoint": None,
                    "size_gb": None,
                    "env_key": spec["env_key"],
                    "tier": "cloud",
                }
            )

    return discovered


def get_fallback_models_for_hardware(hw: HardwareInfo) -> list[dict[str, Any]]:
    """Return built-in VRAM-tier GGUF recommendations compatible with OnboardingWizard."""
    vram = hw.vram_mb
    results: list[dict[str, Any]] = []

    for model in _FALLBACK_MODELS:
        clean = {k: v for k, v in model.items() if k != "roles"}
        if vram == 0:
            if model["min_vram_mb"] == 0:
                results.append({**clean, "recommended": True})
            break
        elif model["min_vram_mb"] <= vram <= model["max_vram_mb"]:
            results.append({**clean, "recommended": True})
        elif model["min_vram_mb"] <= vram:
            results.append({**clean, "recommended": False})

    if results and not any(r["display_name"].startswith("Qwen 2.5 Coder 1.5B") for r in results):
        tiny = {k: v for k, v in _FALLBACK_MODELS[0].items() if k != "roles"}
        results.append({**tiny, "recommended": False})

    return results


def _build_suggested_config(
    recommendations_by_role: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Build a valid secret-free auraconfig.yaml dict using env_key references only."""
    models_section: dict[str, dict[str, Any]] = {}
    roles_section: dict[str, list[str]] = {}

    for role, recs in recommendations_by_role.items():
        chain: list[str] = []
        for rec in recs:
            mid = rec.get("config_id") or rec.get("model_id") or rec.get("repo")
            if not mid:
                continue
            slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(mid)).strip("_").lower()
            if not slug:
                continue
            if slug not in models_section:
                provider = rec.get("provider") or "llamacpp-server"
                m_entry: dict[str, Any] = {
                    "provider": provider,
                    "model_name": str(rec.get("model_id") or mid),
                }
                if rec.get("endpoint"):
                    m_entry["endpoint"] = rec["endpoint"]
                if rec.get("env_key"):
                    m_entry["env_key"] = rec["env_key"]
                if rec.get("tier"):
                    m_entry["hosting_tier"] = "cloud" if rec["tier"] == "cloud" else "local"
                models_section[slug] = m_entry
            if slug not in chain:
                chain.append(slug)
        roles_section[role] = chain

    return {"models": models_section, "roles": roles_section}


def recommend_models(
    hw: HardwareInfo | None = None,
    *,
    roles: list[str] | None = None,
    quant: str = "q4_k_m",
    context_headroom: float = 0.85,
    allow_online_metadata: bool = False,
    config: Any | None = None,
    ollama_discovery: Any | None = None,
    client: BenchWarmerClient | None = None,
) -> dict[str, Any]:
    """Produce availability-aware, optionally BenchWarmer-enriched model recommendations."""
    hw_info = hw if hw is not None else detect_hardware()
    target_roles = [r.strip().lower() for r in (roles or list(DEFAULT_ROLES)) if r.strip()]
    quant_norm = quant.lower().strip() or "q4_k_m"
    headroom = max(0.1, min(1.0, float(context_headroom)))

    if hw_info.vram_mb > 0:
        usable_vram_gb = round((hw_info.vram_mb / 1024.0) * headroom, 2)
    elif hw_info.ram_mb > 0:
        usable_vram_gb = round((hw_info.ram_mb / 1024.0) * headroom * 0.5, 2)
    else:
        usable_vram_gb = 0.0

    available_models = discover_available_models(
        config=config,
        ollama_discovery=ollama_discovery,
    )

    bw_client = client if client is not None else get_benchwarmer_client()
    bw_source = bw_client.source
    contaminated_ids: set[str] = set()

    if bw_client.available:
        for entry in available_models:
            mid = entry["model_id"]
            meta = bw_client.resolve_model_metadata(mid, allow_online=allow_online_metadata)
            if meta is not None:
                entry["metadata_source"] = meta.get("source")
                entry["params_b"] = meta.get("params_b")
                entry["architecture"] = meta.get("architecture")
                entry["domain_scores"] = meta.get("domain_scores") or {}
                est_map = meta.get("estimated_vram_gb") or {}
                entry["estimated_vram_gb"] = est_map.get(quant_norm)
            anomaly = bw_client.detect_anomalies(mid)
            if isinstance(anomaly, dict):
                status = str(anomaly.get("status", "CLEAN"))
                entry["contamination_status"] = status
                if status != "CLEAN":
                    contaminated_ids.add(mid)

    fallback_models = get_fallback_models_for_hardware(hw_info)

    recommendations_by_role: dict[str, list[dict[str, Any]]] = {}
    for role in target_roles:
        domain = _ROLE_TO_DOMAIN.get(role, "coding")
        scored: list[tuple[float, dict[str, Any]]] = []

        for entry in available_models:
            mid = entry["model_id"]
            if bw_client.available and mid in contaminated_ids:
                continue

            tier = entry.get("tier", "local")
            est_vram = entry.get("estimated_vram_gb")
            size_gb = est_vram if est_vram is not None else entry.get("size_gb")

            # Check hardware fit for local models
            fits = True
            if tier == "local" and size_gb is not None and usable_vram_gb > 0:
                fits = size_gb <= usable_vram_gb
            elif tier == "local" and size_gb is not None and usable_vram_gb == 0:
                fits = size_gb <= 2.5

            if not fits:
                continue

            # Availability-first base score (local > grid > cloud)
            score = {"local": 50.0, "grid": 45.0, "cloud": 35.0}.get(tier, 30.0)

            d_scores = entry.get("domain_scores") or {}
            domain_score = None
            if isinstance(d_scores, dict):
                domain_score = d_scores.get(domain)
                if domain_score is None and role == "reasoning":
                    domain_score = d_scores.get("reasoning")
            if domain_score is not None:
                score += float(domain_score) * 0.6
            elif size_gb is not None and usable_vram_gb > 0:
                # Standalone heuristic: prefer models that use hardware headroom well without exceeding it
                utilization = min(1.0, size_gb / max(0.5, usable_vram_gb))
                score += (15.0 * (1.0 - utilization)) if role == "router" else (25.0 * utilization)

            if role == "router" and size_gb is not None and size_gb <= 6.0:
                score += 10.0

            rec_item = {
                **entry,
                "role": role,
                "domain": domain,
                "fits_hardware": fits,
                "recommendation_score": round(score, 2),
                "recommended": True,
            }
            scored.append((score, rec_item))

        scored.sort(key=lambda item: item[0], reverse=True)
        role_recs = [item[1] for item in scored[:3]]

        if not role_recs:
            for fb in fallback_models:
                if fb.get("recommended"):
                    role_recs.append(
                        {
                            "model_id": fb["repo"],
                            "display_name": fb["display_name"],
                            "provider": "llamacpp-server",
                            "source": "builtin_fallback",
                            "tier": "local",
                            "size_gb": fb["size_gb"],
                            "role": role,
                            "domain": domain,
                            "fits_hardware": True,
                            "reason": fb["reason"],
                            "recommended": True,
                        }
                    )
        recommendations_by_role[role] = role_recs

    suggested_pulls: list[dict[str, Any]] = []
    if bw_client.available and usable_vram_gb > 0:
        suggested_pulls = bw_client.rank_for_hardware(
            max_vram_gb=usable_vram_gb,
            quant=quant_norm,
            limit=5,
            exclude_contaminated=True,
        )

    return {
        "benchwarmer_source": bw_source,
        "hardware": asdict(hw_info),
        "usable_vram_gb": usable_vram_gb,
        "quant": quant_norm,
        "context_headroom": headroom,
        "available_models": available_models,
        "recommendations_by_role": recommendations_by_role,
        "suggested_pulls": suggested_pulls,
        "fallback_models": fallback_models,
        "suggested_config": _build_suggested_config(recommendations_by_role),
    }


__all__ = [
    "DEFAULT_ROLES",
    "discover_available_models",
    "get_fallback_models_for_hardware",
    "recommend_models",
]

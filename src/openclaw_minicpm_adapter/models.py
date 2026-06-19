from __future__ import annotations

import os
import re

# OpenClaw may request quantized model ids; the adapter always talks to whatever
# MiniCPM-o-Demo gateway is running (typically bf16). Map client ids to the
# configured canonical model name.
_STATIC_ALIASES: dict[str, str] = {
    "openbmb/MiniCPM-o-4_5-awq": "openbmb/MiniCPM-o-4_5",
    "openbmb/MiniCPM-o-4_5-bf16": "openbmb/MiniCPM-o-4_5",
    "openbmb/MiniCPM-o-4_5-int4": "openbmb/MiniCPM-o-4_5",
    "MiniCPM-o-4_5-awq": "openbmb/MiniCPM-o-4_5",
    "MiniCPM-o-4_5-bf16": "openbmb/MiniCPM-o-4_5",
}

_SUFFIX_RE = re.compile(r"-(?:awq|bf16|int4|gguf)$", re.IGNORECASE)


def _extra_aliases() -> dict[str, str]:
    """Optional REALTIME_MODEL_ALIASES=alias1=canonical,alias2=canonical"""
    raw = os.getenv("REALTIME_MODEL_ALIASES", "").strip()
    if not raw:
        return {}
    out: dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if "=" not in part:
            continue
        alias, canonical = part.split("=", 1)
        alias = alias.strip()
        canonical = canonical.strip()
        if alias and canonical:
            out[alias] = canonical
    return out


def all_aliases(canonical: str) -> dict[str, str]:
    aliases = {k: v for k, v in _STATIC_ALIASES.items() if v == canonical}
    for alias, target in _extra_aliases().items():
        if target == canonical:
            aliases[alias] = target
    return aliases


def resolve_client_model(requested: str | None, canonical: str) -> str:
    """Map client ?model= / session.update model to the configured backend id."""
    if not requested or requested == canonical:
        return canonical

    aliases = all_aliases(canonical)
    if requested in aliases:
        return canonical

    if _SUFFIX_RE.search(requested):
        base = _SUFFIX_RE.sub("", requested)
        if base == canonical or base.endswith("MiniCPM-o-4_5"):
            return canonical

    # Unknown id: still serve the configured gateway model (OpenAI-compat passthrough).
    return canonical


def advertised_model_ids(canonical: str) -> list[str]:
    """Models returned by GET /v1/models (canonical first, then aliases)."""
    ids = [canonical]
    for alias in sorted(all_aliases(canonical)):
        if alias not in ids:
            ids.append(alias)
    return ids

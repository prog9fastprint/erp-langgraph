"""Manifest-backed FastPrint tool catalog loader and fallback definitions."""

import json
from pathlib import Path
from typing import Any

from app.framework.spec import KNOWLEDGE_TOOL_NAME, ToolDefinition
from app.services.tool_registry_service import get_tool_registry_service

BUNDLED_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "data" / "fallback_tool_manifest.json"
_MAX_USAGE_GUIDANCE_CHARS = 400


def load_bundled_manifest_data(path: Path = BUNDLED_MANIFEST_PATH) -> dict[str, Any]:
    """Load the bundled Manifest Contract v1 snapshot from disk."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        return payload["data"]
    return payload


def manifest_entry_to_definitions(
    entry: dict[str, Any],
    *,
    connector: str = "fastprint_erp",
) -> tuple[ToolDefinition, dict[str, Any]]:
    """Convert one Manifest Contract v1 tool entry into (ToolDefinition, registry_def)."""
    name = entry["name"]
    domain = entry["domain"].strip()
    description = entry["description"].strip()
    retrieval = entry.get("retrieval") or {}
    keywords = tuple(str(k).strip() for k in (retrieval.get("keywords") or []) if str(k).strip())
    sample_queries = tuple(str(q).strip() for q in (retrieval.get("sample_queries") or []) if str(q).strip())
    negative_hints = str(retrieval.get("negative_hints") or "").strip()
    usage_guidance = str(entry.get("usage_guidance") or "").strip()[:_MAX_USAGE_GUIDANCE_CHARS]
    capabilities = dict(entry.get("capabilities") or {})
    version = str(entry.get("version") or "1.0.0").strip() or "1.0.0"
    req_perm = entry.get("required_permission")
    is_write = bool(entry.get("is_write", False))
    params_schema = entry["params_schema"]

    tool_def = ToolDefinition(
        name=name,
        domain=domain,
        description=description,
        schema=None,
        json_schema=params_schema,
        connector=connector,
        required_permission=req_perm,
        is_write=is_write,
        keywords=keywords,
        sample_queries=sample_queries,
        negative_hints=negative_hints,
        usage_guidance=usage_guidance,
        capabilities=capabilities,
        version=version,
    )
    reg_def = {
        "tool_name": name,
        "domain": domain,
        "description": description,
        "params_schema": params_schema,
        "required_permission": req_perm,
        "is_write": is_write,
        "keywords": list(keywords),
        "sample_queries": list(sample_queries),
        "negative_hints": negative_hints,
    }
    return tool_def, reg_def


_bundled_entries = [
    entry for entry in (load_bundled_manifest_data().get("tools") or [])
    if isinstance(entry, dict) and entry.get("name") != KNOWLEDGE_TOOL_NAME
]
_paired = [manifest_entry_to_definitions(entry) for entry in _bundled_entries]

FASTPRINT_TOOLS: tuple[ToolDefinition, ...] = tuple(tool for tool, _ in _paired)
FASTPRINT_TOOL_MAP: dict[str, ToolDefinition] = {tool.name: tool for tool in FASTPRINT_TOOLS}
FASTPRINT_TOOL_NAMES: tuple[str, ...] = tuple(tool.name for tool in FASTPRINT_TOOLS)
BUNDLED_TOOL_DEFINITIONS: list[dict[str, Any]] = [reg_def for _, reg_def in _paired]
FASTPRINT_TOOL_DOMAIN_MAP: dict[str, str] = {tool.name: tool.domain for tool in FASTPRINT_TOOLS}
TOOL_DOMAIN_MAP: dict[str, str] = dict(FASTPRINT_TOOL_DOMAIN_MAP)


def register_tool_domain(tool_name: str, domain: str) -> None:
    """Register an extension tool domain at runtime."""
    TOOL_DOMAIN_MAP[tool_name] = domain


async def rank_fastprint_tools(query: str, eligible: tuple[str, ...]) -> list[str]:
    registry = get_tool_registry_service(tool_definitions=BUNDLED_TOOL_DEFINITIONS)
    results = await registry.search_tools_hybrid(query, top_k=max(len(eligible), len(FASTPRINT_TOOLS), 1))
    allowed = set(eligible)
    return [row["tool_name"] for row in results if row.get("tool_name") in allowed]

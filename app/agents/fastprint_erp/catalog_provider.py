"""Dynamic HTTP Tool Manifest provider with Hybrid Overlay, quarantine, and LKG fallback."""

import asyncio
from collections.abc import Sequence
import json
import logging
from pathlib import Path
import re
from threading import Lock
from typing import Any

import httpx

from app.agents.fastprint_erp.branches import sync_companies_from_manifest
from app.agents.fastprint_erp.catalog import CORE_TOOL_DEFINITIONS
from app.agents.fastprint_erp.tools import FASTPRINT_TOOLS
from app.core.config import settings
from app.core.metrics import MetricsRegistry, metrics as global_metrics
from app.framework.json_schema_validator import validate_schema_definition
from app.framework.spec import KNOWLEDGE_TOOL_NAME, ToolDefinition
from app.services.tool_registry_service import ToolRegistryService, get_tool_registry_service

logger = logging.getLogger("fastprint_catalog_provider")

PILOT_MANIFEST_TOOLS = frozenset({
    "get_purchase_orders",
    "get_purchase_order_detail",
    "get_po_three_way_match",
    "get_mth_history",
})

_VALID_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_DEFAULT_FALLBACK_MANIFEST_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "fallback_tool_manifest.json"
)
_VALID_MULTI_COMPANY_MODES = frozenset({"fan_out", "native", "single"})
_MAX_USAGE_GUIDANCE_CHARS = 400
_BOOL_CAPABILITY_KEYS = (
    "supports_relative_dates",
    "document_probe",
    "sales_hq_probe",
    "emits_entity_links",
)
_LIST_STR_CAPABILITY_KEYS = ("date_fields", "product_identifier_fields")


def _extract_entry_name(entry: Any) -> str:
    if isinstance(entry, dict) and entry.get("name") is not None:
        return str(entry.get("name")).strip() or "<unnamed>"
    return "<malformed>"


def validate_manifest_tool_entry(
    entry: Any,
    *,
    seen_names: set[str] | None = None,
) -> tuple[bool, str | None]:
    """Validate one Manifest Contract v1 tool entry; returns (is_valid, error_reason)."""
    if not isinstance(entry, dict):
        return False, "Tool entry must be a JSON object"
    name = entry.get("name")
    if not isinstance(name, str) or not _VALID_TOOL_NAME_RE.fullmatch(name):
        return False, f"Invalid tool name {name!r}"
    if name == KNOWLEDGE_TOOL_NAME:
        return False, f"Reserved tool name {KNOWLEDGE_TOOL_NAME!r}"
    if seen_names is not None and name in seen_names:
        return False, f"Duplicate tool name {name!r}"

    domain = entry.get("domain")
    if not isinstance(domain, str) or not domain.strip():
        return False, "Missing or empty domain"
    description = entry.get("description")
    if not isinstance(description, str) or not description.strip():
        return False, "Missing or empty description"

    is_write = entry.get("is_write", False)
    if type(is_write) is not bool:
        return False, "is_write must be a boolean"

    req_perm = entry.get("required_permission")
    if req_perm is not None and (not isinstance(req_perm, str) or not req_perm.strip()):
        return False, "required_permission must be null or a non-empty string"

    usage_guidance = entry.get("usage_guidance", "")
    if usage_guidance is not None and not isinstance(usage_guidance, str):
        return False, "usage_guidance must be a string"
    if isinstance(usage_guidance, str) and len(usage_guidance.strip()) > _MAX_USAGE_GUIDANCE_CHARS:
        return False, f"usage_guidance exceeds {_MAX_USAGE_GUIDANCE_CHARS} characters"

    try:
        validate_schema_definition(entry.get("params_schema"))
    except ValueError as exc:
        return False, str(exc)

    capabilities = entry.get("capabilities")
    if capabilities is not None:
        if not isinstance(capabilities, dict):
            return False, "capabilities must be an object"
        mc_mode = capabilities.get("multi_company_mode")
        if mc_mode is not None and mc_mode not in _VALID_MULTI_COMPANY_MODES:
            return False, f"Invalid capabilities.multi_company_mode {mc_mode!r}"
        for key in _BOOL_CAPABILITY_KEYS:
            if key in capabilities and type(capabilities[key]) is not bool:
                return False, f"capabilities.{key} must be a boolean"
        for key in _LIST_STR_CAPABILITY_KEYS:
            val = capabilities.get(key)
            if val is not None and (not isinstance(val, list) or any(not isinstance(item, str) for item in val)):
                return False, f"capabilities.{key} must be a list of strings"

    retrieval = entry.get("retrieval")
    if retrieval is not None:
        if not isinstance(retrieval, dict):
            return False, "retrieval must be an object"
        for key in ("keywords", "sample_queries"):
            val = retrieval.get(key)
            if val is not None and (not isinstance(val, list) or any(not isinstance(item, str) for item in val)):
                return False, f"retrieval.{key} must be a list of strings"
        neg = retrieval.get("negative_hints")
        if neg is not None and not isinstance(neg, str):
            return False, "retrieval.negative_hints must be a string"

    return True, None


class DynamicToolCatalogProvider:
    """Pulls ERP Manifest Contract v1 via ETag polling, validates contracts, and swaps snapshots."""

    def __init__(
        self,
        *,
        agent_id: str = "fastprint_erp",
        erp_base_url: str | None = None,
        service_key: str | None = None,
        fallback_tools: tuple[ToolDefinition, ...] = FASTPRINT_TOOLS,
        legacy_catalog: Sequence[dict[str, Any]] = CORE_TOOL_DEFINITIONS,
        pilot_tools: frozenset[str] = PILOT_MANIFEST_TOOLS,
        overlay_legacy: bool = True,
        tool_registry_service: ToolRegistryService | None = None,
        http_client: httpx.AsyncClient | None = None,
        lkg_path: str | Path | None = None,
        timeout_sec: float | None = None,
        metrics_registry: MetricsRegistry | None = None,
    ):
        self._agent_id = agent_id
        self._erp_base_url = (erp_base_url or settings.ERP_BASE_URL).rstrip("/")
        self._service_key = (
            service_key
            if service_key is not None
            else (settings.INTERNAL_SERVICE_KEY or settings.ERP_API_TOKEN or "")
        ).strip()
        self._legacy_by_name = {item["tool_name"]: item for item in legacy_catalog}
        self._pilot_tools = pilot_tools
        self._overlay_legacy = overlay_legacy
        self._registry_service = tool_registry_service or get_tool_registry_service(
            tool_definitions=list(legacy_catalog)
        )
        self._external_client = http_client is not None
        self._http_client = http_client
        raw_lkg = lkg_path if lkg_path is not None else settings.TOOL_CATALOG_LKG_PATH
        self._lkg_path = Path(raw_lkg) if raw_lkg else None
        self._timeout_sec = float(
            timeout_sec if timeout_sec is not None else settings.TOOL_CATALOG_HTTP_TIMEOUT_SEC
        )
        self._metrics = metrics_registry or global_metrics

        self._snapshot: tuple[str, tuple[ToolDefinition, ...]] = ("static-fallback", tuple(fallback_tools))
        self._tool_map: dict[str, ToolDefinition] = {t.name: t for t in fallback_tools}
        self._etag: str | None = None
        self._has_synced = False
        self._sync_state = "initializing"
        self._last_sync_error: str | None = None
        self._quarantined_tools: dict[str, str] = {}
        self._loop_lock = Lock()
        self._async_lock: asyncio.Lock | None = None
        self._async_lock_loop: asyncio.AbstractEventLoop | None = None

    @property
    def has_synced(self) -> bool:
        return self._has_synced

    def _get_lock(self) -> asyncio.Lock:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._loop_lock:
            if self._async_lock is None or (loop is not None and self._async_lock_loop is not loop):
                self._async_lock = asyncio.Lock()
                self._async_lock_loop = loop
            return self._async_lock

    def get_tools(self) -> tuple[ToolDefinition, ...]:
        return self._snapshot[1]

    def get_tools_snapshot(self) -> tuple[str, tuple[ToolDefinition, ...]]:
        return self._snapshot

    def get_tool(self, tool_name: str) -> ToolDefinition | None:
        return self._tool_map.get(tool_name)

    def get_tool_domain(self, tool_name: str) -> str | None:
        tool = self._tool_map.get(tool_name)
        return tool.domain if tool else None

    def status(self) -> dict[str, Any]:
        catalog_hash, tools = self._snapshot
        return {
            "sync_state": self._sync_state,
            "catalog_hash": catalog_hash,
            "tools_count": len(tools),
            "quarantined_tools": dict(self._quarantined_tools),
            "last_sync_error": self._last_sync_error,
            "has_synced": self._has_synced,
        }

    async def aclose(self) -> None:
        if not self._external_client and self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=self._timeout_sec)
        return self._http_client

    def _build_tool_and_registry_def(self, entry: dict[str, Any]) -> tuple[ToolDefinition, dict[str, Any]]:
        name = entry["name"]
        domain = entry["domain"].strip()
        legacy = self._legacy_by_name.get(name)
        use_legacy_card = bool(self._overlay_legacy and legacy is not None and name not in self._pilot_tools)

        retrieval = entry.get("retrieval") or {}
        manifest_keywords = tuple(str(k).strip() for k in (retrieval.get("keywords") or []) if str(k).strip())
        manifest_samples = tuple(str(q).strip() for q in (retrieval.get("sample_queries") or []) if str(q).strip())
        manifest_neg = str(retrieval.get("negative_hints") or "").strip()
        usage_guidance = str(entry.get("usage_guidance") or "").strip()[:_MAX_USAGE_GUIDANCE_CHARS]
        capabilities = dict(entry.get("capabilities") or {})
        version = str(entry.get("version") or "1.0.0").strip() or "1.0.0"

        if use_legacy_card:
            assert legacy is not None
            keywords = tuple(legacy.get("keywords") or manifest_keywords)
            sample_queries = tuple(legacy.get("sample_queries") or manifest_samples)
            negative_hints = str(legacy.get("negative_hints") or manifest_neg).strip()
            description = str(legacy.get("description") or entry["description"])
            req_perm = legacy.get("required_permission", entry.get("required_permission"))
            is_write = bool(legacy.get("is_write", entry.get("is_write", False)))
            schema_cls = legacy.get("schema_cls")
            tool_def = ToolDefinition(
                name=name,
                domain=domain,
                description=description,
                schema=schema_cls,
                json_schema=None if schema_cls is not None else entry["params_schema"],
                connector=self._agent_id,
                required_permission=req_perm,
                is_write=is_write,
                always_include=bool(legacy.get("always_include", False)),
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
                "schema_cls": schema_cls,
                "params_schema": entry["params_schema"],
                "required_permission": req_perm,
                "is_write": is_write,
                "keywords": list(keywords),
                "sample_queries": list(sample_queries),
                "negative_hints": negative_hints,
            }
            return tool_def, reg_def

        req_perm = entry.get("required_permission")
        is_write = bool(entry.get("is_write", False))
        description = entry["description"].strip()
        tool_def = ToolDefinition(
            name=name,
            domain=domain,
            description=description,
            schema=None,
            json_schema=entry["params_schema"],
            connector=self._agent_id,
            required_permission=req_perm,
            is_write=is_write,
            keywords=manifest_keywords,
            sample_queries=manifest_samples,
            negative_hints=manifest_neg,
            usage_guidance=usage_guidance,
            capabilities=capabilities,
            version=version,
        )
        reg_def = {
            "tool_name": name,
            "domain": domain,
            "description": description,
            "params_schema": entry["params_schema"],
            "required_permission": req_perm,
            "is_write": is_write,
            "keywords": list(manifest_keywords),
            "sample_queries": list(manifest_samples),
            "negative_hints": manifest_neg,
        }
        return tool_def, reg_def

    async def _apply_manifest_data(
        self,
        data: dict[str, Any],
        *,
        sync_db: bool,
        persist_lkg: bool,
        state_label: str,
    ) -> dict[str, Any]:
        manifest_version = str(data.get("manifest_version") or "").strip()
        if not manifest_version.startswith("1."):
            raise ValueError(f"Unsupported manifest_version {manifest_version!r}")

        raw_tools = data.get("tools")
        if not isinstance(raw_tools, list):
            raise ValueError("Manifest payload missing 'tools' list")

        seen_names: set[str] = set()
        quarantined: dict[str, str] = {}
        active_tools: list[ToolDefinition] = []
        registry_defs: list[dict[str, Any]] = []
        valid_entries: list[dict[str, Any]] = []

        for entry in raw_tools:
            is_valid, reason = validate_manifest_tool_entry(entry, seen_names=seen_names)
            if not is_valid:
                bad_name = _extract_entry_name(entry)
                quarantined[bad_name] = reason or "invalid manifest contract"
                logger.warning("Quarantined manifest tool %r: %s", bad_name, quarantined[bad_name])
                continue
            seen_names.add(entry["name"])
            valid_entries.append(entry)
            tool_def, reg_def = self._build_tool_and_registry_def(entry)
            active_tools.append(tool_def)
            registry_defs.append(reg_def)

        if quarantined:
            self._metrics.record_quarantined_tool(self._agent_id, len(quarantined))

        companies = data.get("companies")
        if isinstance(companies, list) and companies:
            sync_companies_from_manifest(companies)

        if sync_db:
            await self._registry_service.sync_definitions(registry_defs, prune_removed=True)
        else:
            self._registry_service.definitions = list(registry_defs)
            self._registry_service._build_in_memory_catalog()

        catalog_hash = str(data.get("catalog_hash") or f"manifest:{len(active_tools)}")
        tools_tuple = tuple(active_tools)
        self._snapshot = (catalog_hash, tools_tuple)
        self._tool_map = {t.name: t for t in tools_tuple}
        self._quarantined_tools = quarantined
        self._has_synced = True
        self._sync_state = state_label
        if state_label == "synced":
            self._etag = catalog_hash
            self._last_sync_error = None

        if persist_lkg and self._lkg_path is not None:
            try:
                self._lkg_path.parent.mkdir(parents=True, exist_ok=True)
                self._lkg_path.write_text(
                    json.dumps(
                        {
                            "manifest_version": manifest_version,
                            "catalog_hash": catalog_hash,
                            "companies": companies if isinstance(companies, list) else [],
                            "tools": valid_entries,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            except Exception as exc:
                logger.warning("Failed to persist LKG manifest cache to %s: %s", self._lkg_path, exc)

        return {
            "status": state_label,
            "catalog_hash": catalog_hash,
            "tools_count": len(tools_tuple),
            "quarantined_count": len(quarantined),
        }

    async def load_lkg_fallback(self) -> bool:
        """Load last-known-good manifest from local LKG file or PostgreSQL ai_tool_catalog."""
        if self._lkg_path is not None and self._lkg_path.exists():
            try:
                cached = json.loads(self._lkg_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and isinstance(cached.get("tools"), list):
                    await self._apply_manifest_data(
                        cached, sync_db=False, persist_lkg=False, state_label="stale",
                    )
                    return True
            except Exception as exc:
                logger.warning("Failed to read LKG manifest file %s: %s", self._lkg_path, exc)

        persisted = await self._registry_service.load_persisted_catalog()
        if persisted:
            pseudo_manifest = {
                "manifest_version": "1.0",
                "catalog_hash": "lkg:postgres",
                "companies": [],
                "tools": [
                    {
                        "name": row["tool_name"],
                        "domain": row["domain"],
                        "description": row["description"],
                        "params_schema": row["params_schema"] or {"type": "object", "properties": {}},
                        "required_permission": row["required_permission"],
                        "is_write": row["is_write"],
                    }
                    for row in persisted
                ],
            }
            await self._apply_manifest_data(
                pseudo_manifest, sync_db=False, persist_lkg=False, state_label="stale",
            )
            return True

        if _DEFAULT_FALLBACK_MANIFEST_PATH.exists():
            try:
                bundled = json.loads(_DEFAULT_FALLBACK_MANIFEST_PATH.read_text(encoding="utf-8"))
                if isinstance(bundled, dict) and isinstance(bundled.get("tools"), list):
                    await self._apply_manifest_data(
                        bundled, sync_db=False, persist_lkg=False, state_label="stale",
                    )
                    return True
            except Exception as exc:
                logger.warning(
                    "Failed to read bundled fallback manifest %s: %s",
                    _DEFAULT_FALLBACK_MANIFEST_PATH,
                    exc,
                )
        return False

    async def sync_once(self) -> dict[str, Any]:
        """Fetch ERP tool manifest with ETag support; preserve LKG snapshot on outage."""
        async with self._get_lock():
            url = f"{self._erp_base_url}/ai/tools/manifest/"
            headers: dict[str, str] = {"X-AI-Source": "LangGraph"}
            if self._service_key:
                headers["X-Internal-Service-Key"] = self._service_key
            if self._etag:
                headers["If-None-Match"] = f'"{self._etag}"'

            try:
                client = self._get_http_client()
                resp = await client.get(url, headers=headers, timeout=self._timeout_sec)
                if resp.status_code == 304:
                    self._sync_state = "synced"
                    self._last_sync_error = None
                    self._metrics.record_catalog_sync(self._agent_id, "not_modified")
                    return {
                        "status": "not_modified",
                        "catalog_hash": self._etag,
                        "tools_count": len(self._snapshot[1]),
                    }
                if resp.status_code >= 400:
                    raise RuntimeError(f"ERP manifest HTTP {resp.status_code}")

                payload = resp.json()
                if isinstance(payload, dict) and "success" in payload:
                    if not payload.get("success"):
                        raise RuntimeError(str(payload.get("error") or "ERP manifest returned success=false"))
                    data = payload.get("data")
                else:
                    data = payload
                if not isinstance(data, dict):
                    raise ValueError("ERP manifest response 'data' must be an object")

                summary = await self._apply_manifest_data(
                    data, sync_db=True, persist_lkg=True, state_label="synced",
                )
                self._metrics.record_catalog_sync(self._agent_id, "synced")
                return summary
            except Exception as exc:
                self._last_sync_error = str(exc)
                if not self._has_synced:
                    await self.load_lkg_fallback()
                self._sync_state = "stale"
                self._metrics.record_catalog_sync(self._agent_id, "stale")
                logger.warning("Dynamic catalog sync failed; serving LKG snapshot: %s", exc)
                return {
                    "status": "stale",
                    "catalog_hash": self._snapshot[0],
                    "tools_count": len(self._snapshot[1]),
                    "error": self._last_sync_error,
                }

    async def run_periodic_sync(self, interval_sec: float | None = None) -> None:
        """Background ETag polling loop for lifespan task."""
        delay = max(5.0, float(interval_sec or settings.TOOL_CATALOG_REFRESH_INTERVAL_SEC))
        while True:
            await asyncio.sleep(delay)
            await self.sync_once()

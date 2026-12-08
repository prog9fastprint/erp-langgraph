"""FastPrint ERP deterministic follow-up builders and shared chip validator."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import logging
import re
from typing import Any

from app.agents.fastprint_erp.branches import COMPANY_NAME_MAP, resolve_all_branch_company_ids
from app.agents.fastprint_erp.connector import DOCUMENT_NUMBER
from app.agents.fastprint_erp.text_utils import is_analytical_thinking_query, resolve_tool_record_count
from app.agents.fastprint_erp.tools import BUNDLED_TOOL_DEFINITIONS
from app.framework.spec import FollowupContext, ToolRunEvidence
from app.schemas.chat import FollowupSuggestion

logger = logging.getLogger(__name__)

_MAX_FOLLOWUPS = 4
_DEFAULT_ICON = "fa-arrow-right"
_SAFE_ICON_RE = re.compile(r"^fa-[a-z0-9-]+$", re.IGNORECASE)
_INVALID_CHIP = re.compile(r"\b\w+_ID\b|\b\w+\s*=\s*[A-Za-z_]+\b", re.IGNORECASE)
_TEMPLATE_PLACEHOLDER_RE = re.compile(r"\[[^\]]+\]|\{[^}]+\}|<[^>]+>")
_RAW_TOOL = re.compile(r"\b(?:get|fetch|search|reconcile)_[a-z_]+\b", re.IGNORECASE)
_CODE_TOKEN_RE = re.compile(
    r"\b(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b"
)
_EXPLICIT_CODE_RE = re.compile(
    r"\b(?:sku|kode(?:\s+akun)?)\s+([A-Za-z0-9][A-Za-z0-9_/-]*\d[A-Za-z0-9_/-]*)\b",
    re.IGNORECASE,
)

_SAMPLES: dict[str, tuple[str, ...]] = {
    definition["tool_name"]: tuple(definition.get("sample_queries") or ())
    for definition in BUNDLED_TOOL_DEFINITIONS
    if definition.get("sample_queries")
}
_TOOL_PERMISSIONS: dict[str, str | None] = {
    definition["tool_name"]: definition.get("required_permission")
    for definition in BUNDLED_TOOL_DEFINITIONS
}

_CAPABILITY_PERMISSIONS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:laba\s+rugi|profit\s+and\s+loss|p&l|neraca|balance\s+sheet)\b", re.I), ("get_profit_and_loss", "get_balance_sheet")),
    (re.compile(r"\b(?:jurnal|buku\s+besar|general\s+ledger|gl)\b", re.I), ("get_journal_entries", "get_general_ledger")),
    (re.compile(r"\b(?:rekonsiliasi|rekening\s+koran|bank\s+recon)\b", re.I), ("get_bank_reconciliation_summary", "reconcile_bank_statement")),
    (re.compile(r"\b(?:vendor\s+bill|tagihan\s+vendor|tagihan\s+supplier|hutang\s+vendor)\b", re.I), ("get_vendor_bills",)),
    (re.compile(r"\b(?:faktur\s+pembelian|voucher\s+pembelian)\b", re.I), ("get_journal_entries", "get_vendor_bills")),
    (re.compile(r"\b(?:stok\s+opname|stock\s+adjustment|penyesuaian\s+stok)\b", re.I), ("get_stock_adjustments",)),
    (re.compile(r"\b(?:scrap|barang\s+rusak|pemusnahan)\b", re.I), ("get_scrap_records",)),
)

_ENTITY_CONTAINERS = (
    "alerts",
    "entries",
    "products",
    "items",
    "fast_moving",
    "slow_moving",
    "restock_recommendations",
    "forecasts",
    "velocity",
    "records",
    "orders",
    "root_cause_findings", "unmatched_erp_entries", "same_account_contra_entries",
    "cross_account_suspects", "ambiguous_matches", "unreconciled_gl_lines", "erp_accounts_used", "candidates",
)
_ENTITY_VALUE_KEYS = (
    "sku",
    "erp_sku",
    "code",
    "product_code",
    "default_code",
    "product_name",
    "erp_name",
    "name",
    "number",
    "entry_number",
    "so_number",
    "account_code",
    "erp_number",
    "erp_account_code",
    "bank_account_code",
    "document_identifier",
    "ref",
    "warehouse_name",
    "location_name",
    "vendor_name",
    "partner_name",
    "search",
)


def make_followup_chip(
    label: str,
    query: str,
    *,
    target_tool: str | None = None,
    icon: str = _DEFAULT_ICON,
    multi_company: bool = False,
    company_ids: Iterable[int] = (),
    entities: Iterable[str] = (),
) -> dict[str, Any]:
    """Build a candidate follow-up dict carrying internal validation metadata."""
    meta: dict[str, Any] = {}
    if target_tool:
        meta["target_tool"] = target_tool
    if multi_company:
        meta["multi_company"] = True
    cids = tuple(cid for cid in company_ids if type(cid) is int and cid > 0)
    if cids:
        meta["company_ids"] = cids
    cleaned_entities = tuple(str(val).strip() for val in entities if str(val or "").strip())
    if cleaned_entities:
        meta["entities"] = cleaned_entities
    chip: dict[str, Any] = {"label": label, "query": query, "icon": icon}
    if meta:
        chip["_meta"] = meta
    return chip


def _extract_entity_strings(mapping: Mapping[str, Any], out: set[str]) -> None:
    for key in _ENTITY_VALUE_KEYS:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            out.add(val.strip().casefold())
    for nested_key in ("product", "erp_product"):
        nested = mapping.get(nested_key)
        if isinstance(nested, Mapping):
            _extract_entity_strings(nested, out)


def _collect_grounded_tokens(context: FollowupContext) -> set[str]:
    tokens: set[str] = set()
    if context.query:
        tokens.add(context.query.casefold())
        for match in DOCUMENT_NUMBER.findall(context.query):
            tokens.add(match.casefold())
        for match in _CODE_TOKEN_RE.findall(context.query):
            tokens.add(match.casefold())
        for match in _EXPLICIT_CODE_RE.findall(context.query):
            tokens.add(match.casefold())
    for link in context.entity_links:
        if isinstance(link, Mapping):
            label = link.get("label")
            if isinstance(label, str) and label.strip():
                tokens.add(label.strip().casefold())
    for run in context.tool_runs:
        if isinstance(run.args, Mapping):
            _extract_entity_strings(run.args, tokens)
        if isinstance(run.result, Mapping):
            _scan_result_entities(run.result, tokens)
    return tokens


def _scan_result_entities(result: Mapping[str, Any], out: set[str], depth: int = 0) -> None:
    if depth > 4:
        return
    _extract_entity_strings(result, out)
    for key in _ENTITY_CONTAINERS:
        rows = result.get(key)
        if isinstance(rows, list):
            for row in rows[:50]:
                if isinstance(row, Mapping):
                    _scan_result_entities(row, out, depth + 1)
    multi = result.get("multi_company_results")
    if isinstance(multi, Mapping):
        for branch_payload in multi.values():
            if isinstance(branch_payload, Mapping):
                _scan_result_entities(branch_payload, out, depth + 1)


def _passes_rbac(query: str, meta: Mapping[str, Any], context: FollowupContext) -> bool:
    if context.eligible_tools is None:
        return True
    target_tool = meta.get("target_tool")
    if isinstance(target_tool, str) and target_tool and target_tool not in context.eligible_tools:
        return False
    if not target_tool:
        for pattern, required_tools in _CAPABILITY_PERMISSIONS:
            if pattern.search(query) and not any(tool in context.eligible_tools for tool in required_tools):
                return False
    return True


def _passes_company_scope(query: str, meta: Mapping[str, Any], context: FollowupContext) -> bool:
    if context.authorized_company_ids is None:
        return True
    authorized = set(context.authorized_company_ids)
    if meta.get("multi_company") and len(authorized) <= 1:
        return False
    explicit_cids = meta.get("company_ids")
    if explicit_cids and not set(explicit_cids).issubset(authorized):
        return False
    mentioned_ids, is_all = resolve_all_branch_company_ids(query)
    if is_all:
        return len(authorized) > 1
    if mentioned_ids and not set(mentioned_ids).issubset(authorized):
        return False
    return True


def _passes_entity_grounding(
    query: str,
    meta: Mapping[str, Any],
    grounded_tokens: set[str] | None,
) -> bool:
    if grounded_tokens is None:
        return True
    for entity in meta.get("entities") or ():
        normalized = str(entity).strip().casefold()
        if not normalized or normalized not in grounded_tokens:
            return False
    for doc_number in DOCUMENT_NUMBER.findall(query):
        if doc_number.casefold() not in grounded_tokens:
            return False
    for code in _CODE_TOKEN_RE.findall(query):
        if code.casefold() not in grounded_tokens:
            return False
    for code in _EXPLICIT_CODE_RE.findall(query):
        if code.casefold() not in grounded_tokens:
            return False
    return True


def _resolve_raw_tool_query(
    tool_name: str,
    context: FollowupContext | None,
    grounded_tokens: set[str] | None,
) -> str:
    if context is not None and context.eligible_tools is not None and tool_name not in context.eligible_tools:
        return ""
    for candidate in _SAMPLES.get(tool_name, ()):
        if context is None:
            return candidate
        if _passes_company_scope(candidate, {}, context) and _passes_entity_grounding(candidate, {}, grounded_tokens):
            return candidate
    return ""


def sanitize_fastprint_followups(
    items: Iterable[Mapping[str, Any]] | None,
    context: FollowupContext | None = None,
) -> list[dict[str, str]]:
    """Validate and sanitize both deterministic and LLM-generated follow-up chips."""
    if not items:
        return []
    grounded_tokens = _collect_grounded_tokens(context) if context is not None else None
    clean: list[dict[str, str]] = []
    seen_queries: set[str] = set()

    for item in items:
        if not isinstance(item, Mapping):
            continue
        label = str(item.get("label") or "").strip()
        query = str(item.get("query") or "").strip()
        if not label or not query:
            continue
        combined = f"{label} {query}"
        if _INVALID_CHIP.search(combined) or _TEMPLATE_PLACEHOLDER_RE.search(combined):
            continue
        meta = item.get("_meta") if isinstance(item.get("_meta"), Mapping) else {}

        hits = _RAW_TOOL.findall(query)
        if hits:
            if len(hits) != 1:
                continue
            query = _resolve_raw_tool_query(hits[0].lower(), context, grounded_tokens)
            if not query:
                continue
        if _RAW_TOOL.search(label):
            label = query[:60]

        if context is not None:
            if not _passes_rbac(query, meta, context):
                continue
            if not _passes_company_scope(query, meta, context):
                continue
            if not _passes_entity_grounding(query, meta, grounded_tokens):
                continue

        raw_icon = str(item.get("icon") or "").strip()
        icon = raw_icon if _SAFE_ICON_RE.match(raw_icon) else _DEFAULT_ICON
        try:
            validated = FollowupSuggestion(label=label[:100], query=query[:500], icon=icon)
        except Exception:
            continue
        key = validated.query.casefold()
        if key in seen_queries:
            continue
        seen_queries.add(key)
        clean.append(validated.model_dump())
        if len(clean) >= _MAX_FOLLOWUPS:
            break

    return clean


def _authorized_companies(user_context: Mapping[str, Any]) -> tuple[int, ...]:
    raw = user_context.get("authorized_company_ids")
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return ()
    return tuple(cid for cid in raw if type(cid) is int and cid > 0)


def _is_multi_company(args: Mapping[str, Any], result: Mapping[str, Any]) -> bool:
    return bool(result.get("is_multi_company") or args.get("company_ids") or len(result.get("company_ids") or ()) > 1)


def _expand_all_branches_chip(
    label: str,
    query: str,
    *,
    target_tool: str,
    args: Mapping[str, Any],
    result: Mapping[str, Any],
    user_context: Mapping[str, Any],
) -> dict[str, Any] | None:
    if _is_multi_company(args, result):
        return None
    if len(_authorized_companies(user_context)) <= 1:
        return None
    return make_followup_chip(label, query, target_tool=target_tool, multi_company=True)


def _first_product_token(result: Mapping[str, Any]) -> str:
    for container in ("alerts", "restock_recommendations", "fast_moving", "forecasts", "velocity", "products", "items"):
        rows = result.get(container)
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                for sub_key in ("product", "erp_product"):
                    sub = row.get(sub_key)
                    if isinstance(sub, Mapping):
                        token = sub.get("code") or sub.get("sku") or sub.get("name")
                        if isinstance(token, str) and token.strip():
                            return token.strip()
                token = (
                    row.get("code")
                    or row.get("erp_sku")
                    or row.get("sku")
                    or row.get("product_code")
                    or row.get("default_code")
                    or row.get("product_name")
                    or row.get("name")
                )
                if isinstance(token, str) and token.strip():
                    return token.strip()
    multi = result.get("multi_company_results")
    if isinstance(multi, Mapping):
        for branch_payload in multi.values():
            if isinstance(branch_payload, Mapping):
                token = _first_product_token(branch_payload)
                if token:
                    return token
    return ""


def _first_journal_number(args: Mapping[str, Any], result: Mapping[str, Any]) -> str:
    for candidate in (result.get("entry_number"), args.get("entry_number")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    entries = result.get("entries")
    if isinstance(entries, list):
        for row in entries:
            if isinstance(row, Mapping):
                number = row.get("number") or row.get("entry_number")
                if isinstance(number, str) and number.strip():
                    return number.strip()
    return ""


def _active_branch_suffix(session_context: Mapping[str, Any], result: Mapping[str, Any]) -> str:
    cid = result.get("company_id") or session_context.get("company_id")
    if type(cid) is int and cid in COMPANY_NAME_MAP and not result.get("is_multi_company"):
        return f" di {COMPANY_NAME_MAP[cid]}"
    return ""


def _build_pnl_followups(
    query: str,
    args: Mapping[str, Any],
    result: Mapping[str, Any],
    user_context: Mapping[str, Any],
    session_context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    chips: list[dict[str, Any]] = []
    date_to = args.get("date_to")
    as_of_suffix = f" per {date_to}" if isinstance(date_to, str) and date_to.strip() else ""
    branch_suffix = _active_branch_suffix(session_context, result)

    chips.append(
        make_followup_chip(
            "Cek Neraca",
            f"Tampilkan laporan neraca keuangan{branch_suffix}{as_of_suffix}",
            target_tool="get_balance_sheet",
        )
    )
    expand = _expand_all_branches_chip(
        "Semua cabang",
        "Bandingkan laporan laba rugi untuk semua cabang",
        target_tool="get_profit_and_loss",
        args=args,
        result=result,
        user_context=user_context,
    )
    if expand is not None:
        chips.append(expand)
    chips.append(
        make_followup_chip(
            "Ringkasan penjualan",
            f"Tampilkan ringkasan total omzet penjualan{branch_suffix}",
            target_tool="get_sales_summary",
        )
    )
    if not is_analytical_thinking_query(query):
        chips.append(
            make_followup_chip(
                "Analisis penyebab",
                f"Analisis penyebab perubahan laba rugi{branch_suffix}",
                target_tool="get_profit_and_loss",
            )
        )
    return chips


def _build_journal_followups(
    _query: str,
    args: Mapping[str, Any],
    result: Mapping[str, Any],
    _user_context: Mapping[str, Any],
    session_context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    chips: list[dict[str, Any]] = []
    branch_suffix = _active_branch_suffix(session_context, result)
    number = _first_journal_number(args, result)
    if number:
        chips.append(
            make_followup_chip(
                f"Detail {number[:24]}",
                f"Tampilkan rincian baris jurnal {number}",
                target_tool="get_journal_entries",
                entities=(number,),
            )
        )
    if str(args.get("status") or "").lower() != "unpaid":
        chips.append(
            make_followup_chip(
                "Belum dibayar",
                f"Tampilkan faktur atau jurnal yang belum dibayar{branch_suffix}",
                target_tool="get_journal_entries",
            )
        )
    chips.append(
        make_followup_chip(
            "Cek Buku Besar",
            f"Tampilkan mutasi buku besar kas dan bank{branch_suffix}",
            target_tool="get_general_ledger",
        )
    )
    return chips


def _build_inventory_followups(
    tool_name: str,
    args: Mapping[str, Any],
    result: Mapping[str, Any],
    user_context: Mapping[str, Any],
    session_context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    chips: list[dict[str, Any]] = []
    branch_suffix = _active_branch_suffix(session_context, result)
    product = _first_product_token(result)
    if product:
        chips.append(
            make_followup_chip(
                f"Stok {product[:22]}",
                f"Cek detail stok produk {product}{branch_suffix}",
                target_tool="get_stock_level",
                entities=(product,),
            )
        )
    if tool_name == "get_low_stock_alerts":
        chips.append(
            make_followup_chip(
                "Forecast restock",
                f"Cek analisis fast moving dan rekomendasi restock{branch_suffix}",
                target_tool="get_inventory_velocity_forecast",
            )
        )
    else:
        chips.append(
            make_followup_chip(
                "Stok menipis",
                f"Daftar produk yang stoknya menipis atau habis{branch_suffix}",
                target_tool="get_low_stock_alerts",
            )
        )
        expand = _expand_all_branches_chip(
            "Semua cabang",
            "Cek forecast restock dan dead stock untuk semua cabang",
            target_tool="get_inventory_velocity_forecast",
            args=args,
            result=result,
            user_context=user_context,
        )
        if expand is not None:
            chips.append(expand)
    chips.append(
        make_followup_chip(
            "Produk terlaris",
            f"Tampilkan 10 produk terlaris bulan ini{branch_suffix}",
            target_tool="get_top_selling_products",
        )
    )
    return chips


def _build_top_selling_followups(
    _query: str,
    args: Mapping[str, Any],
    result: Mapping[str, Any],
    user_context: Mapping[str, Any],
    session_context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    chips: list[dict[str, Any]] = []
    branch_suffix = _active_branch_suffix(session_context, result)
    product = _first_product_token(result)
    if product:
        chips.append(
            make_followup_chip(
                f"Stok {product[:22]}",
                f"Cek detail stok produk {product}{branch_suffix}",
                target_tool="get_stock_level",
                entities=(product,),
            )
        )
    chips.append(
        make_followup_chip(
            "Forecast restock",
            f"Cek analisis perputaran stok dan rekomendasi restock{branch_suffix}",
            target_tool="get_inventory_velocity_forecast",
        )
    )
    expand = _expand_all_branches_chip(
        "Semua cabang",
        "Tampilkan 10 produk terlaris di semua cabang",
        target_tool="get_top_selling_products",
        args=args,
        result=result,
        user_context=user_context,
    )
    if expand is not None:
        chips.append(expand)
    else:
        chips.append(
            make_followup_chip(
                "Ringkasan omzet",
                f"Tampilkan ringkasan total omzet penjualan{branch_suffix}",
                target_tool="get_sales_summary",
            )
        )
    return chips


def _build_reconciliation_followups(query, args, result, user_context, session_context):
    if (result.get("mode") == "inspect" or result.get("status") == "ACCOUNT_OUTSIDE_SCOPE"
            or result.get("cross_company_restricted") or result.get("unauthorized_companies")):
        return []
    chips = []
    if not is_analytical_thinking_query(query):
        chips.append(make_followup_chip(
            "Analisis selisih", "Analisis penyebab selisih rekonsiliasi bank berdasarkan hasil ini",
            target_tool="reconcile_bank_statement" if result.get("statement_meta") else "get_bank_reconciliation_summary",
        ))
    for key in ("unmatched_erp_entries", "same_account_contra_entries", "cross_account_suspects", "unreconciled_gl_lines"):
        rows = result.get(key)
        if not isinstance(rows, list):
            continue
        number = next((row.get("number") or row.get("erp_number") for row in rows
                       if isinstance(row, Mapping) and (row.get("number") or row.get("erp_number"))), None)
        if isinstance(number, str) and number.strip():
            chips.append(make_followup_chip(f"Detail {number[:24]}", f"Tampilkan rincian jurnal {number}",
                                            target_tool="get_journal_entries", entities=(number,)))
            break
    code = result.get("bank_account_code")
    if not code:
        accounts = result.get("erp_accounts_used") or []
        code = next((row.get("account_code") for row in accounts if isinstance(row, Mapping)
                     and row.get("account_code")), None)
    if isinstance(code, str) and code.strip():
        chips.append(make_followup_chip(f"Cek buku besar {code[:20]}", f"Tampilkan buku besar akun {code}",
                                        target_tool="get_general_ledger", entities=(code,)))
    return chips


POC_FOLLOWUP_BUILDERS = {
    "get_profit_and_loss": _build_pnl_followups,
    "get_journal_entries": _build_journal_followups,
    "get_low_stock_alerts": lambda q, a, r, u, s: _build_inventory_followups("get_low_stock_alerts", a, r, u, s),
    "get_inventory_velocity_forecast": lambda q, a, r, u, s: _build_inventory_followups(
        "get_inventory_velocity_forecast", a, r, u, s
    ),
    "get_top_selling_products": _build_top_selling_followups,
    "reconcile_bank_statement": _build_reconciliation_followups,
    "get_bank_reconciliation_summary": _build_reconciliation_followups,
}


def build_hook_followup_context(
    query: str,
    user_context: Mapping[str, Any],
    session_context: Mapping[str, Any],
    *,
    entity_links: Iterable[Mapping[str, Any]] = (),
    tool_name: str | None = None,
    args: Mapping[str, Any] | None = None,
    result: Mapping[str, Any] | None = None,
) -> FollowupContext:
    """Build a FollowupContext from hook inputs for immediate shared validation."""
    raw_roles = user_context.get("user_roles") if "user_roles" in user_context else None
    eligible: frozenset[str] | None = None
    if raw_roles is not None:
        roles_set = set(raw_roles)
        eligible = frozenset(
            name
            for name, perm in _TOOL_PERMISSIONS.items()
            if perm is None or "admin" in roles_set or perm in roles_set
        )
    raw_authorized = user_context.get("authorized_company_ids")
    authorized = (
        tuple(cid for cid in raw_authorized if type(cid) is int and cid > 0)
        if isinstance(raw_authorized, (list, tuple, set, frozenset))
        else None
    )
    raw_active = session_context.get("company_ids")
    if isinstance(raw_active, (list, tuple, set, frozenset)):
        active = tuple(cid for cid in raw_active if type(cid) is int and cid > 0)
    else:
        cid = session_context.get("company_id")
        active = (cid,) if type(cid) is int and cid > 0 else ()
    runs = (
        (ToolRunEvidence(tool_name=tool_name, args=dict(args or {}), result=dict(result or {})),)
        if tool_name and isinstance(result, Mapping)
        else ()
    )
    return FollowupContext(
        query=query,
        eligible_tools=eligible,
        user_roles=tuple(raw_roles) if raw_roles is not None else None,
        authorized_company_ids=authorized,
        active_company_ids=active,
        entity_links=tuple(dict(link) for link in entity_links if isinstance(link, Mapping)),
        tool_runs=runs,
    )


def build_fastprint_followups(
    query: str,
    tool_name: str,
    args: Mapping[str, Any],
    result: Mapping[str, Any],
    user_context: Mapping[str, Any],
    session_context: Mapping[str, Any],
    *,
    entity_links: Iterable[Mapping[str, Any]] = (),
) -> list[dict[str, str]]:
    """Build and validate deterministic PoC follow-ups for supported ERP tools, failing safely to []."""
    builder = POC_FOLLOWUP_BUILDERS.get(tool_name)
    if builder is None or not isinstance(result, Mapping) or result.get("error"):
        return []
    payloads = (result.get("multi_company_results") or {}).values()
    count = resolve_tool_record_count(result) or sum(resolve_tool_record_count(row) for row in payloads)
    if tool_name == "reconcile_bank_statement":
        count = count or (result.get("statement_meta") or {}).get("total_rows") or 0
    elif tool_name == "get_bank_reconciliation_summary" and result.get("statement_found") is True:
        count = count or 1
    if count <= 0:
        return []
    try:
        candidates = list(builder(query, args, result, user_context, session_context) or ())
        ctx = build_hook_followup_context(
            query,
            user_context,
            session_context,
            entity_links=entity_links,
            tool_name=tool_name,
            args=args,
            result=result,
        )
        return sanitize_fastprint_followups(candidates, ctx)
    except Exception:
        logger.warning("Deterministic follow-up generation failed for tool %s", tool_name, exc_info=True)
        return []

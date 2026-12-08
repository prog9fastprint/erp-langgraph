"""Self-contained domain helpers for the FastPrint ERP V2 plugin."""
import asyncio
import calendar
from datetime import date, timedelta
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.agents.fastprint_erp.branches import COMPANY_NAME_MAP, strip_company_scope_keywords
from app.agents.fastprint_erp.catalog import TOOL_DOMAIN_MAP
from app.agents.fastprint_erp.text_utils import sanitize_tool_params
from app.core.context import get_current_erp_date

logger = logging.getLogger("fastprint_helpers")

MAX_GL_CATEGORY_ACCOUNTS = 5

_MONTH_NAME_MAP: Dict[str, int] = {
    "januari": 1, "jan": 1,
    "februari": 2, "feb": 2,
    "maret": 3, "mar": 3,
    "april": 4, "apr": 4,
    "mei": 5,
    "juni": 6, "jun": 6,
    "juli": 7, "jul": 7,
    "agustus": 8, "agu": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9,
    "oktober": 10, "okt": 10, "oct": 10,
    "november": 11, "nov": 11,
    "desember": 12, "des": 12, "dec": 12,
}

_PAGINATED_TABLE_TOOLS_META: Dict[str, str] = {
    "get_low_stock_alerts": "alerts",
    "get_product_info": "products",
    "get_locations": "locations",
    "get_stock_history": "history",
    "get_transfers": "transfers",
    "get_stock_adjustments": "adjustments",
    "get_scrap_records": "scraps",
    "get_warehouses": "warehouses",
    "get_product_categories": "categories",
    "get_account_balance": "accounts",
    "get_journal_entries": "entries",
    "get_general_ledger": "accounts",
    "get_vendor_bills": "bills",
    "get_sales_orders": "orders",
    "get_purchase_orders": "orders",
    "get_po_three_way_match": "orders",
    "get_mth_history": "items",
    "get_contacts": "contacts",
    "get_customer_analytics": "customers",
    "get_frequently_bought_out_of_stock": "items",
    "get_branch_rebalancing_suggestions": "suggestions",
    "get_stockout_recurrence": "items",
    "simulate_promo_stock": "items",
    "get_marketplace_orders": "orders",
}

_NATIVE_MC_TABLE_TOOLS = {
    "get_sales_orders",
    "get_contacts",
    "get_customer_analytics",
    "get_customer_product_recommendations",
    "get_frequently_bought_out_of_stock",
    "get_branch_rebalancing_suggestions",
    "get_stockout_recurrence",
    "simulate_promo_stock",
    "get_marketplace_orders",
    "get_kilat_order_diagnostics",
    "get_product_mapping_status",
    "get_stock_sync_simulation",
    "get_price_comparison",
    "get_fee_and_escrow_anomalies",
    "get_competitor_insights",
}


def _extract_standalone_year(text_low: str) -> Optional[int]:
    """Extract explicit 4-digit calendar year while ignoring document paths and SKU codes."""
    m_kw = re.search(r"\b(?:tahun|thn|periode)\s+(20\d\d)\b", text_low)
    if m_kw:
        return int(m_kw.group(1))
    for m_yr in re.finditer(r"(?<![/\-\.#])\b(20[2-3]\d)\b(?![/\-])", text_low):
        prefix = text_low[:m_yr.start()].rstrip()
        if re.search(r"\b(?:sku|kode|barcode)\s*[:#]?$", prefix):
            continue
        return int(m_yr.group(1))
    return None


def resolve_relative_dates(
    text: str,
    ref_date: Optional[date] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve Indonesian relative temporal expressions, quarters, months, and years to ISO dates."""
    today = ref_date or get_current_erp_date()
    cleaned = (text or "").lower()

    explicit_dates: List[str] = []
    for m in re.finditer(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", cleaned):
        try:
            explicit_dates.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))).strftime("%Y-%m-%d"))
        except ValueError:
            pass
    if not explicit_dates:
        for m in re.finditer(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b", cleaned):
            try:
                explicit_dates.append(date(int(m.group(3)), int(m.group(2)), int(m.group(1))).strftime("%Y-%m-%d"))
            except ValueError:
                pass

    if len(explicit_dates) >= 2:
        return explicit_dates[0], explicit_dates[1]
    if len(explicit_dates) == 1:
        return explicit_dates[0], None

    if "bulan ini" in cleaned:
        first_day = today.replace(day=1).strftime("%Y-%m-%d")
        _, last_day_num = calendar.monthrange(today.year, today.month)
        return first_day, today.replace(day=last_day_num).strftime("%Y-%m-%d")

    if "bulan lalu" in cleaned or "bulan kemarin" in cleaned:
        prev_month_end = today.replace(day=1) - timedelta(days=1)
        return prev_month_end.replace(day=1).strftime("%Y-%m-%d"), prev_month_end.strftime("%Y-%m-%d")

    n_months_match = re.search(r"\b(\d+)\s+bulan\s+terakhir\b", cleaned)
    if n_months_match:
        months = max(1, int(n_months_match.group(1)))
        month_index = today.year * 12 + today.month - 1 - (months - 1)
        year, month = divmod(month_index, 12)
        start_month = date(year, month + 1, 1)
        return start_month.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")

    if "hari ini" in cleaned:
        today_str = today.strftime("%Y-%m-%d")
        return today_str, today_str

    if "kemarin" in cleaned:
        yesterday_str = (today - timedelta(days=1)).strftime("%Y-%m-%d")
        return yesterday_str, yesterday_str

    if "minggu ini" in cleaned:
        start_week = today - timedelta(days=today.weekday())
        end_week = start_week + timedelta(days=6)
        return start_week.strftime("%Y-%m-%d"), end_week.strftime("%Y-%m-%d")

    n_days_match = re.search(r"\b(\d+)\s+hari\s+(?:terakhir|kebelakang|lalu)\b", cleaned)
    if n_days_match:
        n_days = int(n_days_match.group(1))
        start_date = today - timedelta(days=max(0, n_days - 1))
        return start_date.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")

    q_match = re.search(r"\b(?:q|kuartal|triwulan)\s*[- ]?([1-4])\b", cleaned)
    if q_match:
        q_num = int(q_match.group(1))
        yr = _extract_standalone_year(cleaned) or today.year
        return {
            1: (f"{yr}-01-01", f"{yr}-03-31"),
            2: (f"{yr}-04-01", f"{yr}-06-30"),
            3: (f"{yr}-07-01", f"{yr}-09-30"),
            4: (f"{yr}-10-01", f"{yr}-12-31"),
        }[q_num]

    s_match = re.search(r"\b(?:semester|smt)\s*[- ]?([12])\b", cleaned)
    if s_match:
        s_num = int(s_match.group(1))
        yr = _extract_standalone_year(cleaned) or today.year
        return (f"{yr}-01-01", f"{yr}-06-30") if s_num == 1 else (f"{yr}-07-01", f"{yr}-12-31")

    month_pat = "|".join(sorted(_MONTH_NAME_MAP.keys(), key=len, reverse=True))
    m_month = re.search(rf"\b({month_pat})\b", cleaned)
    if m_month:
        mo = _MONTH_NAME_MAP[m_month.group(1)]
        yr = _extract_standalone_year(cleaned) or today.year
        _, last_day_num = calendar.monthrange(yr, mo)
        return f"{yr}-{mo:02d}-01", f"{yr}-{mo:02d}-{last_day_num:02d}"

    standalone_yr = _extract_standalone_year(cleaned)
    if standalone_yr is not None:
        return f"{standalone_yr}-01-01", f"{standalone_yr}-12-31"

    if "tahun ini" in cleaned:
        return f"{today.year}-01-01", f"{today.year}-12-31"

    if "tahun lalu" in cleaned or "tahun kemarin" in cleaned:
        prev_yr = today.year - 1
        return f"{prev_yr}-01-01", f"{prev_yr}-12-31"

    return None, None


def extract_gl_account_hint(query: Optional[str]) -> Optional[Dict[str, str]]:
    """Extract a generic accounting category or bank/cash keyword hint for General Ledger queries."""
    if not query:
        return None
    q_low = query.lower().strip()
    m_bank_brand = re.search(
        r"\b(bca|mandiri|bri|bni|cimb(?:\s+niaga)?|permata|danamon|ocbc|bsi|btn|mega|panin|uob|maybank|hsbc|dbs|icbc|seabank)\b",
        q_low,
    )
    if m_bank_brand:
        brand = m_bank_brand.group(1).strip()
        return {
            "account_type": "Bank and Cash",
            "search": brand.upper() if len(brand) <= 4 else brand.title(),
            "mode": "bank_brand",
        }
    if re.search(r"\bkas\s+kecil\b", q_low):
        return {"account_type": "Bank and Cash", "search": "KAS KECIL", "mode": "kas"}
    has_kas = bool(re.search(r"\b(?:kas|cash)\b", q_low))
    has_bank = bool(re.search(r"\b(?:bank|rekening)\b", q_low))
    if has_kas and has_bank:
        return {"account_type": "Bank and Cash", "mode": "bank_and_cash"}
    if has_kas:
        return {"account_type": "Bank and Cash", "search": "KAS", "mode": "kas"}
    if has_bank:
        return {"account_type": "Bank and Cash", "mode": "bank"}
    if re.search(r"\bpiutang\b", q_low):
        return {"account_type": "Receivable", "mode": "receivable"}
    if re.search(r"\b(?:hutang|utang)\b", q_low):
        return {"account_type": "Payable", "mode": "payable"}
    return None


def match_marketplace_accounts(
    accounts: List[Dict[str, Any]],
    user_query: str = "",
    marketplace_filter: Optional[str] = None,
    require_order_config: bool = False,
) -> List[Dict[str, Any]]:
    """Filter active marketplace accounts by optional store name mention or platform."""
    candidates = [
        a for a in accounts
        if isinstance(a, dict)
        and a.get("account_id") is not None
        and a.get("is_active", True)
        and (not require_order_config or a.get("has_order_config", False))
    ]
    if marketplace_filter:
        mp_low = marketplace_filter.strip().lower()
        plat_matched = [a for a in candidates if mp_low in str(a.get("marketplace") or "").lower()]
        if plat_matched:
            candidates = plat_matched

    q_low = (user_query or "").lower()
    if q_low and candidates:
        name_matched = [
            a for a in candidates
            if a.get("account_name") and str(a["account_name"]).strip().lower() in q_low
        ]
        if name_matched:
            return name_matched
    return candidates


async def resolve_and_execute_gl_category(
    clean_params: Dict[str, Any],
    erp_client: Any,
    user_token: Optional[str],
    target_company_id: Optional[int],
    user_query: str,
    gl_handler: Any,
) -> Optional[Tuple[Any, Optional[str]]]:
    """Pre-resolve matching active accounts for broad General Ledger category queries."""
    if not user_query or not hasattr(erp_client, "fetch_account_balance"):
        return None
    hint = extract_gl_account_hint(strip_company_scope_keywords(user_query))
    if not hint:
        return None

    bal_params: Dict[str, Any] = {
        "non_zero_only": True,
        "include_breakdown": True,
    }
    if hint.get("account_type"):
        bal_params["account_type"] = hint["account_type"]
    if hint.get("search"):
        bal_params["search"] = hint["search"]
    if clean_params.get("date_from"):
        bal_params["date_from"] = clean_params["date_from"]
    if clean_params.get("date_to"):
        bal_params["date_to"] = clean_params["date_to"]

    try:
        bal_res = await erp_client.fetch_account_balance(
            params=bal_params,
            user_token=user_token,
            company_id=target_company_id,
        )
    except Exception as exc:
        logger.debug("GL account category pre-lookup skipped: %s", exc)
        return None

    if not isinstance(bal_res, dict) or not isinstance(bal_res.get("accounts"), list):
        return None

    raw_accounts = [a for a in bal_res["accounts"] if isinstance(a, dict)]
    if not raw_accounts and bal_params.get("non_zero_only"):
        retry_params = dict(bal_params)
        retry_params["non_zero_only"] = False
        try:
            bal_res_retry = await erp_client.fetch_account_balance(
                params=retry_params,
                user_token=user_token,
                company_id=target_company_id,
            )
            if isinstance(bal_res_retry, dict) and isinstance(bal_res_retry.get("accounts"), list):
                raw_accounts = [a for a in bal_res_retry["accounts"] if isinstance(a, dict)]
        except Exception:
            pass

    if not raw_accounts:
        return None

    mode = hint.get("mode", "")
    filtered = raw_accounts
    if mode == "kas":
        kas_only = [
            a for a in raw_accounts
            if "kas" in str(a.get("account_name") or "").lower()
            and "bank" not in str(a.get("account_name") or "").lower()
        ]
        if kas_only:
            filtered = kas_only
    elif mode == "bank":
        bank_only = [
            a for a in raw_accounts
            if "bank" in str(a.get("account_name") or "").lower()
        ]
        if bank_only:
            filtered = bank_only

    def _activity_score(acc: Dict[str, Any]) -> Tuple[float, float]:
        p_deb = abs(float(acc.get("period_debit", acc.get("total_debit", 0.0)) or 0.0))
        p_cred = abs(float(acc.get("period_credit", acc.get("total_credit", 0.0)) or 0.0))
        end_b = abs(float(acc.get("ending_balance", acc.get("net_balance", 0.0)) or 0.0))
        return (p_deb + p_cred, end_b)

    ranked = sorted(filtered, key=_activity_score, reverse=True)
    selected: List[Dict[str, Any]] = []
    seen_ids = set()
    for acc in ranked:
        acc_key = acc.get("account_id") or acc.get("account_code")
        if not acc_key or acc_key in seen_ids:
            continue
        seen_ids.add(acc_key)
        selected.append(acc)
        if len(selected) >= MAX_GL_CATEGORY_ACCOUNTS:
            break

    if not selected:
        return None

    if len(selected) == 1:
        single = selected[0]
        if single.get("account_code"):
            clean_params["account_code"] = str(single["account_code"]).strip()
        elif single.get("account_id") is not None:
            clean_params["account_id"] = int(single["account_id"])
        return None

    async def _fetch_one_gl(acc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sub_params = dict(clean_params)
        if acc.get("account_code"):
            sub_params["account_code"] = str(acc["account_code"]).strip()
        elif acc.get("account_id") is not None:
            sub_params["account_id"] = int(acc["account_id"])
        try:
            res = await gl_handler(
                params=sub_params,
                user_token=user_token,
                company_id=target_company_id,
            )
            return res if isinstance(res, dict) else None
        except Exception as sub_err:
            logger.debug("Sub-GL fetch failed for account %s: %s", acc.get("account_code"), sub_err)
            return None

    sub_results = await asyncio.gather(*[_fetch_one_gl(a) for a in selected])
    valid_subs = [r for r in sub_results if isinstance(r, dict)]
    if not valid_subs:
        return None

    merged_accounts: List[Dict[str, Any]] = []
    seen_codes = set()
    for r in valid_subs:
        for item in r.get("accounts") or []:
            if not isinstance(item, dict):
                continue
            key = item.get("account_id") or item.get("account_code")
            if key and key in seen_codes:
                continue
            if key:
                seen_codes.add(key)
            merged_accounts.append(item)

    if not merged_accounts:
        return None

    first_valid = valid_subs[0]
    merged_payload: Dict[str, Any] = {
        "date_from": first_valid.get("date_from") or clean_params.get("date_from"),
        "date_to": first_valid.get("date_to") or clean_params.get("date_to"),
        "accounts": merged_accounts,
    }
    if target_company_id is not None:
        try:
            cid_int = int(target_company_id)
            merged_payload["company_id"] = cid_int
            if cid_int in COMPANY_NAME_MAP:
                merged_payload["company_name"] = COMPANY_NAME_MAP[cid_int]
        except (TypeError, ValueError):
            pass
    return merged_payload, None


def _extract_total_count(tool_result: Any, displayed_count: int) -> int:
    """Resolve pre-truncation record count from total_count or total_found."""
    if isinstance(tool_result, dict):
        if tool_result.get("total_count") is not None:
            return int(tool_result["total_count"])
        if tool_result.get("total_found") is not None:
            return int(tool_result["total_found"])
    return displayed_count


def build_table_query_meta(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Build lightweight query metadata for remote table pagination/export when rows are truncated."""
    if state.get("verification_status") != "VALID":
        return None
    if state.get("is_multi_tool"):
        return None
    active_tools = state.get("active_tools") or []
    if len(active_tools) > 1:
        return None

    tool = state.get("detected_tool") or (
        active_tools[0].get("tool")
        if active_tools and isinstance(active_tools[0], dict)
        else None
    )
    if not tool:
        return None

    tool_result = state.get("tool_result")
    if not isinstance(tool_result, dict):
        return None

    tool_caps = state.get("tool_capabilities") or {}
    is_native_mc_single_call = bool(
        state.get("is_multi_company")
        and not (state.get("multi_company_results") or {})
        and (
            tool in _NATIVE_MC_TABLE_TOOLS
            or tool_caps.get("multi_company_mode") == "native"
            or isinstance(tool_result.get("company_ids"), list)
        )
    )
    if state.get("is_multi_company") and not is_native_mc_single_call:
        return None

    list_key = tool_caps.get("paginated_list_key") or _PAGINATED_TABLE_TOOLS_META.get(tool)
    if tool == "get_stock_level" and tool_result.get("mode") in ("location_scan", "company_scan"):
        list_key = "items"
    if not list_key:
        return None

    rows = tool_result.get(list_key)
    if not isinstance(rows, list):
        return None

    displayed_count = len(rows)
    total_count = _extract_total_count(tool_result, displayed_count)
    if displayed_count <= 0 or total_count <= displayed_count:
        return None

    raw_params = (
        (active_tools[0].get("params") if active_tools and isinstance(active_tools[0], dict) else None)
        or state.get("extracted_params")
        or {}
    )
    clean_params = sanitize_tool_params(raw_params)
    clean_params.pop("offset", None)
    clean_params.pop("limit", None)
    if is_native_mc_single_call and not clean_params.get("company_ids"):
        eff_cids = [int(c) for c in (state.get("company_ids") or tool_result.get("company_ids") or []) if c]
        if len(eff_cids) > 1:
            clean_params["company_ids"] = eff_cids
    if tool == "get_stock_level":
        if tool_result.get("location_id") is not None and not clean_params.get("location_id"):
            clean_params["location_id"] = tool_result["location_id"]
        if tool_result.get("warehouse_id") is not None and not clean_params.get("warehouse_id"):
            clean_params["warehouse_id"] = tool_result["warehouse_id"]

    domain = (
        state.get("detected_domain")
        or (active_tools[0].get("domain") if active_tools and isinstance(active_tools[0], dict) else None)
        or TOOL_DOMAIN_MAP.get(tool)
        or "inventory"
    )
    resolved_cid = (
        tool_result.get("company_id")
        or clean_params.get("company_id")
        or state.get("company_id")
    )

    return {
        "domain": domain,
        "tool": tool,
        "company_id": int(resolved_cid) if resolved_cid is not None else None,
        "params": clean_params,
        "total_count": total_count,
        "displayed_count": displayed_count,
    }

"""
Canonical FastPrint ERP Branch / Company Registry and Resolution Helpers.

Single source of truth for branch-to-company_id mappings, display names,
multi-company rollup keywords, and branch scope resolution shared across
router, extractor, tool_node, synthesizer, and workflow.
"""
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
try:
    from langchain_core.messages import HumanMessage
except ImportError:
    class HumanMessage:  # type: ignore
        """Fallback lightweight HumanMessage stub when langchain_core is not present."""
        pass

from app.agents.fastprint_erp.text_utils import has_anaphoric_reference

# Canonical mapping from Indonesian branch/city names to FastPrint ERP company_id
BRANCH_COMPANY_MAP: Dict[str, int] = {
    "kantor pusat": 1,
    "toko pusat": 2,
    "head office": 3,
    "head-office": 3,
    "headoffice": 3,
    "ho": 3,
    "main store": 4,
    "main-store": 4,
    "mainstore": 4,
    "ms": 4,
    "makasar": 5,
    "makassar": 5,
    "fp makasar": 5,
    "fp makassar": 5,
    "mks": 5,
    "bandung": 6,
    "fp bandung": 6,
    "bdg": 6,
    "surabaya": 7,
    "fp surabaya": 7,
    "surabaya mt": 7,
    "surabaya mth": 7,
    "sby": 7,
    "jakarta": 8,
    "fp jakarta": 8,
    "jkt": 8,
    "toko fast print surabaya": 9,
    "toko surabaya": 9,
    "medan": 10,
    "fp medan": 10,
    "mdn": 10,
    "hr": 11,
    "sandy": 12,
    "bekasi": 13,
    "fp bekasi": 13,
    "bks": 13,
    "tangerang": 14,
    "fp tangerang": 14,
    "tgr": 14,
    "malang": 15,
    "fp malang": 15,
    "mlg": 15,
    "fastmart": 17,
    "pusat": 1,
}

# Canonical human-readable display names for company IDs
COMPANY_NAME_MAP: Dict[int, str] = {
    1: "Kantor Pusat",
    2: "Toko Pusat",
    3: "Head Office",
    4: "Main Store",
    5: "Makassar",
    6: "Bandung",
    7: "Surabaya",
    8: "Jakarta",
    9: "Toko Fast Print Surabaya",
    10: "Medan",
    11: "HR",
    12: "Sandy",
    13: "Bekasi",
    14: "Tangerang",
    15: "Malang",
    17: "Fastmart",
}

def format_scope_label(
    company_ids: Iterable[int],
    *,
    all_branches_requested: bool = False,
    missing_company_ids: Iterable[int] = (),
) -> str:
    """Describe the selected branches and any that could not be checked."""
    targets = dict.fromkeys(company_ids)
    missing = set(missing_company_ids)
    if missing:
        return f"Sebagian Cabang ({len(targets.keys() - missing)}/{len(targets.keys() | missing)} berhasil)"
    if not targets:
        return "Cabang"
    if all_branches_requested:
        if COMPANY_NAME_MAP.keys() <= targets.keys():
            return "Semua Cabang"
        return f"Semua Cabang Terakses ({len(targets)} cabang)"
    if len(targets) > 5:
        return f"{len(targets)} Cabang Terpilih"
    return ", ".join(COMPANY_NAME_MAP.get(cid, f"Cabang {cid}") for cid in targets)


ALL_COMPANIES_KEYWORDS = (
    "semua cabang",
    "seluruh cabang",
    "masing-masing cabang",
    "masing masing cabang",
    "tiap cabang",
    "setiap cabang",
    "semua perusahaan",
    "seluruh perusahaan",
    "semua toko",
    "seluruh toko",
    "konsolidasi",
    "semua branch",
    "seluruh branch",
    "all branches",
    "all branch",
    "all companies",
    "all company",
    "seluruh company",
    "lintas cabang",
    "lintas company",
    "antar cabang",
    "antarcabang",
    "antar company",
    "semua outlet",
    "total nasional",
)

_ALL_COMPANIES_RE = re.compile(
    r"\b(?:di\s*)?(?:" + "|".join(map(re.escape, ALL_COMPANIES_KEYWORDS))
    + r"|(?:semua|seluruh|setiap|tiap|masing[- ]masing)\s+compan(?:y|ies))\b",
    re.IGNORECASE,
)
_COMPARATIVE_ALL_SCOPE_RE = re.compile(
    r"\b(?:(?:lintas|antar)\s+(?:cabang|compan(?:y|ies))|antarcabang)\b",
    re.IGNORECASE,
)
_PER_BRANCH_SCOPE_RE = re.compile(
    r"\b(?:"
    r"per\s+(?:cabang|compan(?:y|ies)|toko|branch)"
    r"|cabang\s+mana(?:\s+(?:yang|yg|saja))?"
    r"|compan(?:y|ies)\s+mana(?:\s+(?:yang|yg|saja))?"
    r"|(?:bandingkan|perbandingan|compare)\s+(?:antar\s+|tiap\s+|semua\s+)?(?:cabang|toko|compan(?:y|ies)|branch(?:es)?)"
    r")\b",
    re.IGNORECASE,
)

LOCATION_STOP_WORDS = {
    "setiap", "semua", "seluruh", "tiap", "masing-masing", "all", "every", "each", "gudang", "rak",
}

_PREFIX_ONLY_BRANCH_KEYS = {"hr", "sandy"}
_BRANCH_PREFIX = r"(?:di\s*cabang|dicabang|cabang|di\s*toko|toko|di\s*kantor|kantor|company|pt|di)\s+"
_NON_BRANCH_MS_FOLLOW_RE = re.compile(
    r"^\s+(?:word|excel|office|powerpoint|access|sql|teams|windows|dos|edge|outlook|project|visio)\b"
)
_CONTRASTIVE_NEGATED_BRANCH_RE = re.compile(
    r"(?:\b(?:kenapa|mengapa|kok)\s+(?:masih|tetap|malah)|"
    r"\b(?:bukan|jangan|selain)(?:\s+(?:di|cabang|toko|kantor))?)\s*$",
    re.IGNORECASE,
)

# Canonical branch suffix tokens embedded in FastPrint COA account codes (e.g. '11204HO', '40000MS')
BRANCH_ACCOUNT_SUFFIX_MAP: Dict[str, int] = {
    "HO": 3,
    "MS": 4,
    "MKS": 5,
    "BDG": 6,
    "SBY": 7,
    "JKT": 8,
    "MDN": 10,
    "BKS": 13,
    "TGR": 14,
    "MLG": 15,
}
_ACCOUNT_BRANCH_SUFFIX_RE = re.compile(r"\d([A-Za-z]{2,3})(?:$|[-\.\s])")
_AI_REPORT_BRANCH_HEADER_RE = re.compile(
    r"(?:\(\s*Cabang\s*:\s*([^,\)\n]+?)(?:\s*,|\s*\))|"
    r"###\s+Laporan\s+(?:Laba\s+Rugi|Neraca\s+Keuangan)[^\n\(]*\([^)]+\)\s*\(([^,\)\n]+?)\))",
    re.IGNORECASE,
)


class BranchRegistry:
    """
    Dynamic Registry for Multi-Tenant / Dynamic Branch and Company Mapping.
    Permits external systems (Odoo, ERPs, Retail POS) to register their branches dynamically.
    """
    def __init__(self) -> None:
        self._tenants: Dict[str, Dict[str, Any]] = {}
        self._default_branch_map = BRANCH_COMPANY_MAP
        self._default_name_map = COMPANY_NAME_MAP

    def register_tenant(
        self,
        tenant_id: str,
        branch_map: Dict[str, int],
        name_map: Dict[int, str],
    ) -> None:
        self._tenants[tenant_id] = {
            "branch_map": {k.lower().strip(): int(v) for k, v in branch_map.items()},
            "name_map": {int(k): str(v) for k, v in name_map.items()},
        }

    def get_branch_map(self, tenant_id: Optional[str] = None) -> Dict[str, int]:
        if tenant_id and tenant_id in self._tenants:
            return self._tenants[tenant_id]["branch_map"]
        return self._default_branch_map

    def get_name_map(self, tenant_id: Optional[str] = None) -> Dict[int, str]:
        if tenant_id and tenant_id in self._tenants:
            return self._tenants[tenant_id]["name_map"]
        return self._default_name_map

    def add_branch(
        self,
        branch_key: str,
        company_id: int,
        display_name: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> None:
        b_map = self.get_branch_map(tenant_id)
        n_map = self.get_name_map(tenant_id)
        b_map[branch_key.lower().strip()] = int(company_id)
        if display_name:
            n_map[int(company_id)] = str(display_name)


branch_registry = BranchRegistry()


def is_cross_branch_account_code(
    account_code: Optional[str],
    target_company_id: Optional[int],
) -> bool:
    """Return True if account_code carries an explicit branch suffix belonging to another company."""
    if not account_code or target_company_id is None:
        return False
    m = _ACCOUNT_BRANCH_SUFFIX_RE.search(str(account_code).strip())
    if not m:
        return False
    suffix = m.group(1).upper()
    owner_cid = BRANCH_ACCOUNT_SUFFIX_MAP.get(suffix)
    if owner_cid is None:
        return False
    try:
        return owner_cid != int(target_company_id)
    except (TypeError, ValueError):
        return False


def resolve_all_branch_company_ids(
    text: Optional[str],
    tenant_id: Optional[str] = None,
) -> Tuple[List[int], bool]:
    """
    Resolve multiple branch/city mentions or 'semua cabang' into a list of company_ids.
    Filters out contrastive/negated branches (e.g. 'kenapa masih ho bukanya aku minta mainstore')
    when at least one positive target branch is present in the same text.

    Returns:
        Tuple of (list_of_company_ids, is_all_companies_flag)
    """
    if not text:
        return [], False
    cleaned = text.lower().strip()

    active_name_map = branch_registry.get_name_map(tenant_id)
    active_branch_map = branch_registry.get_branch_map(tenant_id)

    # Named branches narrow comparative requests such as "antar cabang Bandung
    # dan Surabaya". Other network-wide phrases keep their all-branch priority.
    all_matches = [
        match for match in _ALL_COMPANIES_RE.finditer(cleaned)
        if not _CONTRASTIVE_NEGATED_BRANCH_RE.search(cleaned[max(0, match.start() - 32):match.start()])
    ]
    comparative_matches = list(_COMPARATIVE_ALL_SCOPE_RE.finditer(cleaned))
    has_explicit_all_phrase = any(
        not any(max(match.start(), comparative.start()) < min(match.end(), comparative.end())
                for comparative in comparative_matches)
        for match in all_matches
    )
    all_requested = bool(all_matches)
    if all_requested and (not comparative_matches or has_explicit_all_phrase):
        return sorted(list(active_name_map.keys())), True

    matched_spans: List[Tuple[int, int, int, bool]] = []  # (start_idx, end_idx, company_id, is_negated)
    for branch_key in sorted(active_branch_map.keys(), key=lambda k: -len(k)):
        esc_key = re.escape(branch_key)
        if branch_key in _PREFIX_ONLY_BRANCH_KEYS:
            pattern = rf"\b{_BRANCH_PREFIX}{esc_key}\b"
        else:
            pattern = rf"(?:\b{_BRANCH_PREFIX})?\b{esc_key}\b"
        for m in re.finditer(pattern, cleaned):
            if branch_key == "ms":
                if re.search(r"\d\s*$", cleaned[:m.start()]):
                    continue
                if _NON_BRANCH_MS_FOLLOW_RE.match(cleaned[m.end():]):
                    continue
            start, end = m.span()
            if not any(max(start, s) < min(end, e) for s, e, _, _ in matched_spans):
                prefix_window = cleaned[max(0, start - 32):start]
                is_negated = bool(_CONTRASTIVE_NEGATED_BRANCH_RE.search(prefix_window))
                matched_spans.append((start, end, active_branch_map[branch_key], is_negated))

    matched_spans.sort(key=lambda x: x[0])
    positive_spans = [item for item in matched_spans if not item[3]]
    effective_spans = positive_spans if positive_spans else matched_spans

    seen = set()
    ordered_ids: List[int] = []
    for _, _, cid, _ in effective_spans:
        if cid not in seen:
            seen.add(cid)
            ordered_ids.append(cid)

    if ordered_ids:
        return ordered_ids, False

    if all_requested:
        return sorted(list(active_name_map.keys())), True

    if not ordered_ids and _PER_BRANCH_SCOPE_RE.search(cleaned):
        return sorted(list(active_name_map.keys())), True

    return ordered_ids, False


def resolve_branch_company_id(
    text: Optional[str],
    tenant_id: Optional[str] = None,
) -> Optional[int]:
    """
    Resolve single Indonesian city or branch mention into official company_id.
    Matches phrases like 'cabang bandung', 'dicabang bandung', 'di bandung', 'kantor pusat', etc.
    """
    if not text:
        return None
    ids, is_all = resolve_all_branch_company_ids(text, tenant_id=tenant_id)
    if is_all:
        return None
    return ids[0] if ids else None


def resolve_prior_multi_company_scope(
    messages: Optional[Sequence[Any]],
    query: str,
) -> Optional[List[int]]:
    """
    Recover prior multi-company scope on continuation/breakdown follow-ups when
    upstream session state did not persist is_multi_company across turns.
    Stops immediately if the latest explicit HumanMessage narrowed to a single branch.
    """
    if not messages:
        return None
    q_low = (query or "").lower().strip()
    is_continuation = has_anaphoric_reference(q_low) or bool(
        re.search(r"\b(?:breakdown|jabarkan|rincian(?:nya)?|tabel|table|datanya|detail(?:nya)?|list|daftar)\b", q_low)
    )
    if not is_continuation:
        return None

    prior_msgs = (
        list(messages[:-1])
        if (q_low and q_low in str(getattr(messages[-1], "content", "") or "").lower())
        else list(messages)
    )
    for msg in reversed(prior_msgs[-6:]):
        content = str(getattr(msg, "content", "") or "").strip()
        if not content:
            continue
        msg_type = getattr(msg, "type", "")
        if isinstance(msg, HumanMessage) or msg_type in ("human", "user"):
            cids, is_all = resolve_all_branch_company_ids(content)
            if is_all:
                return cids
            if len(cids) > 1:
                return cids
            if len(cids) == 1 or resolve_branch_company_id(content) is not None:
                return None
        else:
            if any(
                marker in content
                for marker in (
                    "Multi-Perusahaan",
                    "Multi-Cabang",
                    "Lintas Cabang",
                    "TOTAL GABUNGAN",
                    "TOTAL NASIONAL",
                )
            ):
                return sorted(list(COMPANY_NAME_MAP.keys()))
    return None


def strip_company_scope_keywords(text: Optional[str]) -> str:
    """
    Strip multi-company rollup expressions ('semua cabang', 'seluruh cabang', '+ headoffice')
    and explicit branch mentions from a prior query so a fresh follow-up branch scope
    can be cleanly applied without keyword conflict.
    """
    if not text:
        return ""
    cleaned = text
    # 1. Strip ALL_COMPANIES_KEYWORDS
    cleaned = re.sub(r"(?:\buntuk\s+)?" + _ALL_COMPANIES_RE.pattern, "", cleaned, flags=re.IGNORECASE)
    # 2. Strip "+ headoffice" / "+ head office" / "+ ho" / "+ pusat"
    cleaned = re.sub(r"\+\s*(?:head\s*office|headoffice|ho|kantor\s*pusat|pusat)\b", "", cleaned, flags=re.IGNORECASE)
    # 3. Strip individual branch mentions (e.g. "di bandung", "cabang surabaya")
    for branch_key in sorted(BRANCH_COMPANY_MAP.keys(), key=lambda k: -len(k)):
        pattern = rf"(?:\b(?:di\s*cabang|dicabang|cabang|di\s*toko|di\s*kantor|kantor|di)\s+)?\b{re.escape(branch_key)}\b"
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    # Clean up leftover punctuation and excessive whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def resolve_sticky_branch_from_history(
    prior_messages: Optional[Sequence[Any]],
) -> Optional[int]:
    """
    Recover the latest explicit single-branch override from conversation history
    during stateless hydration (e.g. after server reload or checkpoint eviction).
    Returns None if a newer assistant report explicitly rendered a different branch
    or a newer user turn requested multi-company scope.
    """
    if not prior_messages:
        return None

    latest_ai_cid: Optional[int] = None
    for msg in reversed(list(prior_messages)):
        content = str(getattr(msg, "content", "") or "").strip()
        if not content:
            continue
        msg_type = getattr(msg, "type", "")
        if isinstance(msg, HumanMessage) or msg_type in ("human", "user"):
            cids, is_all = resolve_all_branch_company_ids(content)
            if is_all or len(cids) > 1:
                return None
            if len(cids) == 1:
                human_cid = cids[0]
                if latest_ai_cid is not None and latest_ai_cid != human_cid:
                    return None
                return human_cid
        elif latest_ai_cid is None:
            m_hdr = _AI_REPORT_BRANCH_HEADER_RE.search(content)
            if m_hdr:
                branch_lbl = (m_hdr.group(1) or m_hdr.group(2) or "").strip()
                ai_cid = resolve_branch_company_id(branch_lbl)
                if ai_cid is not None:
                    latest_ai_cid = ai_cid
    return None


TOOL_MENU_MAP: Dict[str, str] = {
    # Accounting
    "get_journal_entries": "Accounting > Jurnal Transaksi",
    "get_vendor_bills": "Accounting > Vendor Bills",
    "get_account_balance": "Accounting > Chart of Accounts (Bagan Akun)",
    "get_general_ledger": "Accounting > Buku Besar (General Ledger)",
    "get_profit_and_loss": "Accounting > Laporan Laba Rugi",
    "get_balance_sheet": "Accounting > Neraca Keuangan",
    "get_bank_reconciliation_summary": "Accounting > Rekonsiliasi Bank",
    "reconcile_bank_statement": "Accounting > Rekonsiliasi Bank",
    # Inventory
    "get_stock_level": "Inventory > Stok Produk",
    "get_product_info": "Inventory > Master Produk / Product Variants",
    "get_locations": "Inventory > Lokasi Stok",
    "get_stock_history": "Inventory > Riwayat / Kartu Stok",
    "get_transfers": "Inventory > Internal Transfers",
    "get_low_stock_alerts": "Inventory > Peringatan Stok Minimum",
    "get_stock_adjustments": "Inventory > Penyesuaian Stok (Stock Adjustment)",
    "get_scrap_records": "Inventory > Pemusnahan Barang (Scrap)",
    "get_warehouses": "Inventory > Master Gudang",
    "get_product_categories": "Inventory > Kategori Produk",
    "get_inventory_velocity_forecast": "Inventory > Estimasi Kecepatan Stok",
    "get_frequently_bought_out_of_stock": "Inventory > Permintaan Produk Stok Kosong",
    "get_branch_rebalancing_suggestions": "Inventory > Saran Rebalancing Stok Cabang",
    "get_stockout_recurrence": "Inventory > Frekuensi Stockout Berulang",
    "simulate_promo_stock": "Inventory > Simulasi Stok Promo & Clearance",
    "get_price_history": "Inventory > Riwayat Harga Produk",
    # Sales
    "get_sales_orders": "Sales > Sales Orders",
    "get_sales_order_detail": "Sales > Sales Orders",
    "get_sales_summary": "Sales > Laporan Penjualan",
    "get_customer_analytics": "Sales > Analitik Customer",
    "get_customer_product_recommendations": "Sales > Rekomendasi Produk Customer",
    "get_top_selling_products": "Sales > Top Selling Products",
    "get_contacts": "Contacts > Master Kontak / Rekanan",
    # Marketplace
    "get_account_health": "Marketplace > Kesehatan Toko",
    "get_marketplace_orders": "Marketplace > Daftar Pesanan Marketplace",
    "get_kilat_order_diagnostics": "Marketplace > Diagnostik Pesanan Kilat",
    "get_product_mapping_status": "Marketplace > Mapping Produk SKU",
    "get_stock_sync_simulation": "Marketplace > Simulasi Sinkronisasi Stok",
    "get_sync_execution_logs": "Marketplace > Log Eksekusi Sinkronisasi",
    "get_price_comparison": "Marketplace > Perbandingan Harga",
    "get_fee_and_escrow_anomalies": "Marketplace > Anomali Fee & Potongan",
    "get_deduction_and_settlement_summary": "Marketplace > Ringkasan Settlement / Pencairan",
    "get_cashflow_and_balance_summary": "Marketplace > Arus Kas & Saldo Dompet",
    "get_competitor_insights": "Marketplace > Wawasan Kompetitor",
}


def get_tool_erp_menu(
    tool_name: Optional[str],
    capabilities: Optional[Mapping[str, Any]] = None,
) -> str:
    """Return canonical ERP navigation menu string from capabilities or legacy TOOL_MENU_MAP."""
    if isinstance(capabilities, Mapping):
        cap_menu = str(capabilities.get("erp_menu") or "").strip()
        if cap_menu:
            return cap_menu
    if not tool_name:
        return "Menu Transaksi Terkait"
    return TOOL_MENU_MAP.get(str(tool_name).strip(), "Menu Transaksi Terkait")


def sync_companies_from_manifest(companies: Iterable[Dict[str, Any]]) -> Dict[int, str]:
    """Merge active ERP companies into branch maps while keeping existing abbreviation aliases."""
    updated: Dict[int, str] = {}
    for item in companies or ():
        if not isinstance(item, dict):
            continue
        cid = item.get("id")
        name = str(item.get("name") or "").strip()
        if type(cid) is not int or cid <= 0 or not name:
            continue
        COMPANY_NAME_MAP[cid] = name
        BRANCH_COMPANY_MAP[name.casefold()] = cid
        updated[cid] = name
    return updated


__all__ = [
    "BRANCH_COMPANY_MAP",
    "BRANCH_ACCOUNT_SUFFIX_MAP",
    "COMPANY_NAME_MAP",
    "TOOL_MENU_MAP",
    "get_tool_erp_menu",
    "ALL_COMPANIES_KEYWORDS",
    "LOCATION_STOP_WORDS",
    "BranchRegistry",
    "branch_registry",
    "format_scope_label",
    "is_cross_branch_account_code",
    "resolve_all_branch_company_ids",
    "resolve_branch_company_id",
    "resolve_prior_multi_company_scope",
    "resolve_sticky_branch_from_history",
    "strip_company_scope_keywords",
]

"""FastPrint ERP text, parameter sanitization, and record-count helper utilities."""

import re
from typing import Any, Dict, Optional, Set


ATTACHMENT_MARKER = re.compile(r"\[Berkas\s+Dilampirkan:([^\]]+)\]", re.IGNORECASE)


def strip_attachment_marker(query: str) -> str:
    return ATTACHMENT_MARKER.sub("", query).strip()


SENSITIVE_PARAM_KEYS: Set[str] = {
    "user_token",
    "token",
    "access_token",
    "password",
    "secret",
    "service_key",
    "api_key",
    "authorization",
    "client_secret",
}


def clean_product_identifier(value: Optional[str]) -> Optional[str]:
    """
    Strip conversational noise or leading prefixes like 'product', 'produk', 'barang', 'item', 'sku', 'kode'.
    Preserves hyphenated SKU codes (e.g. 'SKU-UNKNOWN-999') and clean product names.
    """
    if not value or not isinstance(value, str):
        return value
    cleaned = value.strip().strip("'\"").rstrip("?!.,;: '\"")
    res = re.sub(
        r"^(?:(?:nama\s+(?:produk|barang|product|item)|product|produk|barang|item|sku|kode)(?:\s*:\s*|\s+-\s+|\s+))+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip().rstrip("?!.,;: '\"")
    return res if res else cleaned


def sanitize_tool_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Sanitize ERP tool input parameters for safe client-facing metadata emission.
    Removes authentication tokens, passwords, secrets, internal keys, and empty values.
    """
    if not isinstance(params, dict):
        return {}
    sanitized: Dict[str, Any] = {}
    for k, v in params.items():
        if k in SENSITIVE_PARAM_KEYS or k.startswith("_"):
            continue
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        sanitized[k] = v
    return sanitized


_RECORD_COUNT_KEYS = (
    "total_count",
    "total_found",
    "total_suggestions",
    "count",
    "records_count",
    "total_products",
)

_CLEAN_AUDIT_SCANNED_KEYS = (
    "total_accounts",
    "total_evaluated",
    "total_kilat_scanned",
    "total_lines",
    "total_orders",
    "active_competitors",
)

_LOG_TOTAL_KEYS = (
    "stock_logs_total",
    "price_logs_total",
    "pcls_logs_total",
    "cashflow_logs_total",
)

_COLLECTION_LIST_KEYS = (
    "entries",
    "items",
    "accounts",
    "products",
    "stocks",
    "bills",
    "records",
    "lines",
    "locations",
    "transfers",
    "history",
    "adjustments",
    "scraps",
    "warehouses",
    "categories",
    "alerts",
    "orders",
    "contacts",
    "mappings",
    "exceptions",
    "simulations",
    "stock_logs",
    "price_logs",
    "pcls_logs",
    "anomalies",
    "by_store",
    "by_deduction_category",
    "cashflow_logs",
    "competitors",
    "fast_moving",
    "slow_moving",
    "restock_recommendations",
    "suggestions",
    "changes",
)

_BALANCE_METRIC_KEYS = {
    "net_balance",
    "total_debit",
    "total_credit",
    "grand_net_balance",
    "grand_total_debit",
    "grand_total_credit",
    "total_revenue",
    "total_assets",
    "bank_statement_balance",
}

_KNOWN_RECORD_ATTRS = {
    "id",
    "product_id",
    "product_name",
    "sku",
    "code",
    "default_code",
    "barcode",
    "account_id",
    "account_code",
    "account_name",
    "location_id",
    "location_name",
    "partner_id",
    "partner_name",
    "vendor_id",
    "vendor_name",
    "invoice_id",
    "journal_id",
    "move_id",
    "reference",
    "name",
    "uom",
    "qty_on_hand",
    "quantity",
    "available_quantity",
    "virtual_available",
    "incoming_qty",
    "outgoing_qty",
    "net_balance",
    "total_debit",
    "total_credit",
    "grand_net_balance",
    "amount_total",
    "price_unit",
    "list_price",
    "standard_price",
    "debit",
    "credit",
    "balance",
    "total_revenue",
    "gross_profit",
    "net_profit",
    "cogs",
    "operating_profit",
    "gross_margin_percent",
    "total_assets",
    "total_liabilities",
    "total_equity",
    "total_liabilities_and_equity",
    "bank_statement_balance",
    "erp_book_balance",
    "residual_balance",
    "bill_date",
    "due_date",
    "due_status",
    "closing_balance",
    "running_balance",
    "statement_meta",
}


def resolve_tool_record_count(
    tool_result: Any,
    capabilities: Optional[Dict[str, Any]] = None,
) -> int:
    """
    Compute total record count found in ERP tool response envelope.
    Prefers `_meta.record_count` and `capabilities.paginated_list_key` before legacy fallbacks.
    """
    if tool_result is None:
        return 0
    if isinstance(tool_result, list):
        return len(tool_result)
    if not isinstance(tool_result, dict) or not tool_result:
        return 0

    if (
        tool_result.get("error") is not None
        or tool_result.get("detail") is not None
        or tool_result.get("errors") is not None
        or tool_result.get("success") is False
    ):
        return 0

    if (
        tool_result.get("exclude_zero") is True
        and isinstance(tool_result.get("out_of_stock_count"), (int, float))
        and not isinstance(tool_result.get("out_of_stock_count"), bool)
        and int(tool_result["out_of_stock_count"]) > 0
    ):
        alerts_list = tool_result.get("alerts")
        if isinstance(alerts_list, list) and len(alerts_list) > 0:
            return len(alerts_list)
        return 1

    meta = tool_result.get("_meta")
    if isinstance(meta, dict):
        rc = meta.get("record_count")
        if rc is not None and not isinstance(rc, bool):
            try:
                return max(0, int(rc))
            except (ValueError, TypeError):
                pass

    for count_key in _RECORD_COUNT_KEYS:
        val = tool_result.get(count_key)
        if val is not None and not isinstance(val, bool):
            try:
                c_int = int(val)
                if c_int > 0:
                    return c_int
                summary_blk = tool_result.get("summary")
                if isinstance(summary_blk, dict) and summary_blk:
                    if any(
                        int(summary_blk.get(sk) or 0) > 0
                        for sk in _CLEAN_AUDIT_SCANNED_KEYS
                    ) or ("total_anomalies" in summary_blk and ("date_window" in tool_result or "filters" in tool_result)):
                        return 1
                return 0
            except (ValueError, TypeError):
                pass

    log_totals = [
        tool_result.get(k)
        for k in _LOG_TOTAL_KEYS
        if tool_result.get(k) is not None and not isinstance(tool_result.get(k), bool)
    ]
    has_log_summary = any(
        isinstance(tool_result.get(sk), dict) and tool_result[sk]
        for sk in ("stock_summary", "price_summary")
    )
    if log_totals or has_log_summary:
        try:
            log_sum = sum(int(v) for v in log_totals)
            if log_sum > 0:
                return log_sum
            if any(
                isinstance(tool_result.get(sk), dict) and int(tool_result[sk].get("total") or 0) > 0
                for sk in ("stock_summary", "price_summary")
            ):
                return 1
            return 0
        except (ValueError, TypeError):
            pass

    cap_list_key = capabilities.get("paginated_list_key") if isinstance(capabilities, dict) else None
    if isinstance(cap_list_key, str) and cap_list_key.strip():
        cap_collection = tool_result.get(cap_list_key.strip())
        if isinstance(cap_collection, list):
            if len(cap_collection) > 0:
                return len(cap_collection)
            summary_blk = tool_result.get("summary")
            if isinstance(summary_blk, dict) and any(
                int(summary_blk.get(sk) or 0) > 0 for sk in _CLEAN_AUDIT_SCANNED_KEYS
            ):
                return 1
            return 0

    for list_key in _COLLECTION_LIST_KEYS:
        collection = tool_result.get(list_key)
        if isinstance(collection, list):
            if len(collection) > 0:
                return len(collection)
            if list_key in ("fast_moving", "slow_moving", "restock_recommendations"):
                for velocity_key in ("fast_moving", "slow_moving", "restock_recommendations"):
                    velocity_rows = tool_result.get(velocity_key)
                    if isinstance(velocity_rows, list) and velocity_rows:
                        return len(velocity_rows)
            summary_blk = tool_result.get("summary")
            if isinstance(summary_blk, dict) and any(
                int(summary_blk.get(sk) or 0) > 0 for sk in _CLEAN_AUDIT_SCANNED_KEYS
            ):
                return 1
            return 0

    if any(
        isinstance(tool_result.get(k), dict) and tool_result[k]
        for k in ("summary", "totals", "confirmed_metrics", "stock_summary", "price_summary", "statement_meta")
    ):
        return 1

    if "data" in tool_result and isinstance(tool_result["data"], (dict, list)):
        return resolve_tool_record_count(tool_result["data"], capabilities=capabilities)

    if any(k in _BALANCE_METRIC_KEYS for k in tool_result.keys()):
        has_value = any(
            float(v or 0) != 0.0
            for v in tool_result.values()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        )
        return 1 if has_value else 0

    has_business_attr = any(k in _KNOWN_RECORD_ATTRS for k in tool_result.keys())
    has_non_none_value = any(v is not None for v in tool_result.values())
    if has_business_attr and has_non_none_value:
        return 1

    return 0


ANAPHORA_TOKENS = {"itu", "tersebut", "tadi", "ini", "terkait", "dia", "nya", "sana", "situ"}
ANAPHORIC_CLITICS = (
    "stoknya", "harganya", "barangnya", "produknya", "saldonya",
    "tagihannya", "fakturnya", "invoicenya", "lokasinya", "detailnya",
    "transaksinya", "jurnalnya", "omzetnya", "omsetnya", "ruginya",
    "labanya", "neracanya", "kasnya", "sisanya",
)


def has_anaphoric_reference(text: str) -> bool:
    """Check if text contains Indonesian anaphoric clitics, pronouns, or elliptical clauses."""
    cleaned = (text or "").lower()
    if any(clitic in cleaned for clitic in ANAPHORIC_CLITICS):
        return True
    if any(re.search(rf"\b{re.escape(token)}\b", cleaned) for token in ANAPHORA_TOKENS):
        return True
    if re.search(r"\b(?:berapa|gimana|bagaimana|mana|ada berapa)\s+(?:stok|harga|saldo|tagihan|faktur|detail)\b", cleaned):
        return True
    return False


_ANALYTICAL_CAUSAL_RE = re.compile(
    r"(?:\b(?:kenapa|mengapa|kok)\b|"
    r"\b(?:penyebab(?:nya)?|alasan(?:nya)?|pemicu(?:nya)?|faktor\s+(?:penyebab|utama|pendorong))\b|"
    r"\bapa\s+(?:penyebab|alasan|masalah|kendala|pemicu|faktor)(?:nya)?\b|"
    r"\b(?:jelas(?:kan|in)|urai(?:kan)?|analisis|analisa|evaluasi|kesimpulan(?:nya)?|simpulan|insight|diagnosa)\b|"
    r"\b(?:pos|akun|biaya|beban|komponen|kategori|item|produk|cabang|channel)\s+(?:apa|mana)(?:\s+(?:saja|aja))?\s+.*?\b(?:paling|terbesar|tertinggi|dominan|menggerus|membebani|menyebabkan|berpengaruh|bermasalah)\b|"
    r"\bmana\s+(?:yang|yg)\s+paling\s+(?:besar|tinggi|berpengaruh|dominan|membebani|menggerus|bermasalah|menyebabkan)\b|"
    r"\bapakah\s+.*?\b(?:wajar|normal|sehat|bagus|signifikan|bermasalah|aman)\b)",
    re.IGNORECASE,
)

_EXPLICIT_TABULAR_LIST_RE = re.compile(
    r"\b(?:tampilkan|berikan|lihat(?:kan)?|list|daftar|jabarkan)\s+.*?\b(?:tabel|table|daftar|list|per\s+akun|rincian\s+akun|detail\s+akun)\b",
    re.IGNORECASE,
)


def is_analytical_thinking_query(query: Optional[str]) -> bool:
    """
    Return True when the user asks a causal, diagnostic, explanatory, or analytical
    ("thinking") question rather than a plain data-lookup or table-dump command.
    """
    text = (query or "").strip()
    if not text:
        return False
    if not _ANALYTICAL_CAUSAL_RE.search(text):
        return False
    if _EXPLICIT_TABULAR_LIST_RE.search(text) and not re.search(
        r"\b(?:kenapa|mengapa|kok|penyebab|alasan|jelas|urai|analisis|analisa|evaluasi|kesimpulan|simpulan|insight)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    return True

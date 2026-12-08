"""User-facing references for the ERP data and knowledge fed into an answer."""

from app.agents.fastprint_erp.branches import COMPANY_NAME_MAP, get_tool_erp_menu
from app.agents.fastprint_erp.entity_links import build_entity_links_for_tool, is_safe_erp_path
from app.framework.spec import KNOWLEDGE_TOOL_NAME, ToolDefinition


_FILTER_LABELS = {
    "date_from": "Mulai", "date_to": "Sampai", "as_of_date": "Per tanggal",
    "compare_date_from": "Pembanding mulai", "compare_date_to": "Pembanding sampai",
    "compare_months": "Bulan pembanding", "days": "Jumlah hari", "months": "Jumlah bulan",
    "year": "Tahun", "month": "Bulan", "period": "Periode", "date": "Tanggal",
    "search": "Pencarian", "entry_number": "Nomor jurnal", "number": "Nomor dokumen",
    "order_ref": "Referensi pesanan", "status": "Status", "state": "Status dokumen",
    "account_code": "Kode akun", "account_codes": "Daftar kode akun", "account_id": "ID akun",
    "account_type": "Jenis akun",
    "non_zero_only": "Hanya saldo nonnol", "journal_id": "ID jurnal", "customer_id": "ID pelanggan",
    "vendor_id": "ID vendor", "contact_id": "ID kontak", "product_id": "ID produk",
    "category_id": "ID kategori", "group_id": "ID grup", "code": "Kode", "codes": "Kode produk",
    "sku": "SKU", "warehouse_id": "ID gudang", "location_id": "ID lokasi",
    "source_location_id": "ID lokasi asal", "location_name": "Lokasi",
    "marketplace": "Marketplace", "pricelist_id": "ID daftar harga", "limit": "Batas hasil",
    "offset": "Offset", "group_by": "Pengelompokan", "sort_by": "Urutan", "mode": "Mode laporan",
    "channel": "Kanal", "channel_filter": "Filter kanal", "category": "Kategori", "order_status": "Status pesanan",
    "include_branch_breakdown": "Rincian per cabang", "include_deleted": "Termasuk data terhapus",
}


def _ids(values) -> list[int]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        return []
    return list(dict.fromkeys(value for value in values if type(value) is int and value > 0))


def _label(value) -> str:
    return " ".join(value.split())[:240] if isinstance(value, str) else ""


def _filter_value(value):
    if isinstance(value, str):
        return _label(value)
    if type(value) in (int, float, bool):
        return value
    if isinstance(value, list):
        return [_filter_value(item) for item in value[:50] if type(item) in (str, int, float, bool)]
    return None


def attachment_source(filename: str | None, company_id: int) -> dict:
    label = _label(filename).replace("\\", "/").rsplit("/", 1)[-1]
    return {
        "kind": "attachment", "label": label or "Rekening koran (PDF)",
        "company_ids": [company_id], "tool_name": "reconcile_bank_statement",
    }


def collect_fastprint_sources(tool: ToolDefinition, args: dict, result: dict, context: dict) -> list[dict]:
    if result.get("error") or result.get("cross_company_restricted") or result.get("status") == "ACCOUNT_OUTSIDE_SCOPE":
        return []
    grants = context.get("authorized_company_ids")
    authorized = set(_ids(grants)) if grants is not None else None
    blocked = set(_ids(result.get("missing_company_ids")) + _ids(result.get("unauthorized_companies")))
    default_scope = _ids([result.get("company_id") or context.get("company_id")])
    scope = [cid for cid in (_ids(result.get("company_ids")) or default_scope)
             if cid not in blocked and (authorized is None or cid in authorized)]
    if not scope:
        return []
    if tool.name == KNOWLEDGE_TOOL_NAME:
        sources = []
        rows = result.get("results")
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict) or not row.get("content"):
                continue
            metadata = row.get("metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            title = _label(row.get("title")) or _label(metadata.get("source_file"))
            if not title:
                continue
            section = _label(metadata.get("section"))
            if not section and type(metadata.get("chunk_index")) is int and metadata["chunk_index"] > 0:
                section = f"Bagian {metadata['chunk_index']}"
            url = metadata.get("source_url") or row.get("url")
            sources.append({
                "kind": "knowledge", "label": title, "company_ids": scope,
                "section": section or None, "url": url.strip() if is_safe_erp_path(url) else None,
                "tool_name": tool.name,
            })
        return sources

    multi = result.get("multi_company_results")
    groups = (
        [([cid], multi.get(cid, multi.get(str(cid)))) for cid in scope]
        if isinstance(multi, dict) and multi else [(scope, result)]
    )
    menu = get_tool_erp_menu(tool.name, tool.capabilities)
    label = menu if menu != "Menu Transaksi Terkait" else tool.name.replace("_", " ").removeprefix("get ").capitalize()
    attachment = context.get("bank_statement_attachment")
    sources = []
    if tool.name == "reconcile_bank_statement" and isinstance(attachment, dict) and default_scope:
        if default_scope[0] in scope:
            sources.append(attachment_source(attachment.get("filename"), default_scope[0]))
        if result.get("mode", args.get("mode")) == "inspect":
            return sources
    for company_scope, payload in groups:
        if not isinstance(payload, dict) or payload.get("error"):
            continue
        params = payload.get("_query_params", args)
        params = params if isinstance(params, dict) else args
        period = payload.get("period")
        period = period if isinstance(period, dict) else {}
        returned_dates = {
            key: value
            for key in ("date_from", "date_to", "as_of_date", "compare_date_from", "compare_date_to")
            if isinstance(value := payload.get(key) or period.get(key), str)
        }
        filters = {}
        for key, value in {**params, **returned_dates}.items():
            if key in _FILTER_LABELS and (display := _filter_value(value)) is not None:
                filters[_FILTER_LABELS[key]] = display
        links = build_entity_links_for_tool(tool.name, payload, company_id=company_scope[0])
        link = links[0] if len(links) == 1 and len(company_scope) == 1 else {}
        if link.get("company_id") != company_scope[0]:
            link = {}
        sources.append({
            "kind": "erp", "label": label, "company_ids": company_scope,
            "branches": [COMPANY_NAME_MAP.get(cid, f"Cabang {cid}") for cid in company_scope],
            "filters": filters, "section": _label(link.get("label")) or None, "url": link.get("url"),
            "tool_name": tool.name,
        })
    return sources

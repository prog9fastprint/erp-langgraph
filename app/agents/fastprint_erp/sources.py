"""User-facing references for the ERP data and knowledge fed into an answer."""

import re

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
    "warehouse_name": "Gudang", "vendor_name": "Pemasok", "customer_name": "Pelanggan",
    "journal_name": "Jurnal", "bank_name": "Bank", "account_name": "Nama akun",
}

_MENU_LABELS = {
    "Chart of Accounts (Bagan Akun)": "Bagan Akun",
    "Buku Besar (General Ledger)": "Buku Besar",
    "Vendor Bills": "Tagihan Pemasok",
    "Riwayat Order MTH": "Riwayat Pesanan Impor",
    "Saran Rebalancing Stok Cabang": "Saran Pemindahan Stok Antarcabang",
    "Frekuensi Stockout Berulang": "Riwayat Kehabisan Stok",
    "Master Produk / Product Variants": "Daftar Produk dan Varian",
    "Pemusnahan Barang (Scrap)": "Pemusnahan Barang",
    "Penyesuaian Stok (Stock Adjustment)": "Penyesuaian Stok",
    "Internal Transfers": "Pemindahan Barang Internal",
    "Master Gudang": "Daftar Gudang",
    "Ringkasan Settlement / Pencairan": "Ringkasan Pencairan Dana",
    "Anomali Fee & Potongan": "Biaya dan Potongan Tidak Wajar",
    "Mapping Produk SKU": "Pemetaan Kode Produk",
    "Log Eksekusi Sinkronisasi": "Riwayat Sinkronisasi",
    "Rekonsiliasi 3-Way PO": "Pencocokan Pesanan, Penerimaan, dan Tagihan",
    "Purchase Orders": "Pesanan Pembelian",
    "Master Kontak / Rekanan": "Daftar Kontak dan Rekanan",
    "Analitik Customer": "Analisis Pelanggan",
    "Rekomendasi Produk Customer": "Rekomendasi Produk untuk Pelanggan",
    "Sales Orders": "Pesanan Penjualan",
    "Top Selling Products": "Produk Terlaris",
}

_DOMAIN_LABELS = {
    "accounting": "Data akuntansi ERP",
    "fastpos": "Data FastPOS",
    "inventory": "Data persediaan ERP",
    "marketplace": "Data marketplace",
    "purchase": "Data pembelian ERP",
    "sales": "Data penjualan ERP",
}

_FILTER_ENTITIES = {
    "warehouse_id": ("warehouse", "Gudang"),
    "location_id": ("location", "Lokasi"),
    "source_location_id": ("location", "Lokasi asal"),
    "product_id": ("product", "Produk"),
    "account_id": ("account", "Akun"),
    "journal_id": ("accounting_journal", "Jurnal"),
}


def _ids(values) -> list[int]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        return []
    return list(dict.fromkeys(value for value in values if type(value) is int and value > 0))


def _label(value) -> str:
    return " ".join(value.split())[:240] if isinstance(value, str) else ""


def _erp_label(tool: ToolDefinition) -> str:
    menu = get_tool_erp_menu(tool.name, tool.capabilities)
    label = _label(menu.rsplit(">", 1)[-1])
    if label == "Menu Transaksi Terkait" or not label or "_" in label or label == tool.name:
        return _DOMAIN_LABELS.get(tool.domain, "Data ERP")
    return _MENU_LABELS.get(label, label)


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
            title = _label(row.get("title"))
            if not title:
                filename = _label(metadata.get("source_file")).replace("\\", "/").rsplit("/", 1)[-1]
                title = re.sub(r"\.(md|txt|pdf)$", "", filename, flags=re.IGNORECASE).replace("_", " ")
            if not title:
                continue
            section = _label(metadata.get("section"))
            if part := re.search(r"\s+\(Part (\d+)\)$", title, flags=re.IGNORECASE):
                title = title[:part.start()]
                section = section or f"Bagian {part[1]}"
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
    label = _erp_label(tool)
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
        for key, (entity_type, filter_label) in _FILTER_ENTITIES.items():
            if key not in params or filter_label in filters:
                continue
            match = next((item for item in links if item.get("type") == entity_type
                          and item.get("id") == params[key] and item.get("company_id") in company_scope), None)
            if match and (name := _label(match.get("label"))):
                filters[filter_label] = name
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

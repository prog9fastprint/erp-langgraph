"""Deterministic reports based on FastPrint ERP payloads."""

import json
from decimal import Decimal, InvalidOperation

from app.agents.fastprint_erp.branches import COMPANY_NAME_MAP, format_scope_label
from app.framework.graph.telemetry import scrub_secrets

P_AND_L = (
    ("total_revenue", "Pendapatan Usaha"), ("cogs", "Beban Pokok Penjualan"),
    ("gross_profit", "Laba Kotor"), ("gross_margin_percent", "Margin Kotor"),
    ("operating_expenses", "Beban Operasional"), ("operating_profit", "Laba Operasional"),
    ("other_net", "Pendapatan / Beban Lain-Lain Bersih"), ("net_profit", "Laba Bersih"),
)
BALANCE_SHEET = (
    ("total_assets", "Total Aset"), ("total_liabilities", "Total Kewajiban"),
    ("total_equity", "Total Ekuitas"), ("total_liabilities_and_equity", "Total Kewajiban & Ekuitas"),
)
BANK = (
    ("bank_statement_balance", "Saldo Rekening Koran Bank"), ("erp_book_balance", "Saldo Buku Besar ERP"),
    ("difference", "Selisih Rekonsiliasi"), ("unreconciled_statement_lines_count", "Mutasi bank belum cocok"),
    ("unreconciled_gl_lines_count", "Jurnal ERP belum cocok"),
)
REPORTS = {
    "get_profit_and_loss": ("Laporan Laba Rugi (Profit & Loss)", P_AND_L),
    "get_balance_sheet": ("Laporan Neraca Keuangan (Balance Sheet)", BALANCE_SHEET),
    "get_bank_reconciliation_summary": ("Ringkasan Rekonsiliasi Bank", BANK),
    "get_sales_summary": ("Ringkasan Penjualan", (
        ("orders_count", "Pesanan"), ("realized_revenue", "Omzet Terealisasi"),
    )),
    "get_account_balance": ("Saldo Akun", (("ending_balance", "Saldo Akhir"), ("net_balance", "Saldo Bersih"))),
}
CRITICAL = {"get_profit_and_loss", "get_balance_sheet", "get_bank_reconciliation_summary", "reconcile_bank_statement"}
INCOMPLETE_TOTAL_NOTE = "Total tidak dapat dihitung (sebagian data metrik/cabang tidak tersedia)"
MULTI_BRANCH_INVENTORY_TOOLS = {
    "get_low_stock_alerts": (("alerts", "Peringatan Stok Kritis"),),
    "get_transfers": (("transfers", "Transfer"),),
    "get_stock_adjustments": (("adjustments", "Penyesuaian Stok"),),
    "get_inventory_velocity_forecast": (
        ("fast_moving", "Fast Moving"),
        ("slow_moving", "Slow Moving"),
        ("restock_recommendations", "Rekomendasi Restock"),
    ),
}
MULTI_BRANCH_INVENTORY_TITLES = {
    "get_low_stock_alerts": "Peringatan Stok Kritis",
    "get_transfers": "Transfer Barang",
    "get_stock_adjustments": "Penyesuaian Stok",
    "get_inventory_velocity_forecast": "Analisis Perputaran Stok",
}


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _value(value, key="amount") -> str:
    number = _number(value)
    if number is None:
        return "—"
    if key.endswith("_percent"):
        return f"{number:.1f}%"
    if key.endswith("_count"):
        return f"{number:,}".replace(",", ".")
    return "Rp " + f"{number:,.2f}".translate(str.maketrans(",.", ".,"))


def _qty(value) -> str:
    number = _number(value)
    if number is None:
        return "—"
    normalized = number.normalize()
    if normalized == normalized.to_integral_value():
        return f"{int(normalized):,}".replace(",", ".")
    return f"{normalized:,.2f}".rstrip("0").rstrip(".").translate(str.maketrans(",.", ".,"))


def _missing_companies(data, targets, branches):
    missing = dict.fromkeys((
        *(data.get("missing_company_ids") or ()),
        *(data.get("unauthorized_companies") or ()),
        *(data.get("company_errors") or {}),
    ))
    if branches:
        missing.update(dict.fromkeys(cid for cid in targets if cid not in branches))
    return list(dict.fromkeys(
        int(cid) for cid in missing
        if type(cid) is int or (isinstance(cid, str) and cid.isdecimal())
    ))


def _scope_title(data, targets, missing) -> str:
    return format_scope_label(
        targets, all_branches_requested=data.get("all_branches_requested") is True, missing_company_ids=missing,
    )


def _cell(value) -> str:
    return "—" if value is None or value == "" else str(value).replace("|", "\\|").replace("\n", " ")


def _table(lines, columns, rows):
    lines.extend(("", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)))
    lines.extend("| " + " | ".join(_cell(item) for item in row) + " |" for row in rows)


def _list(data, key):
    value = data.get(key)
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _company(data, fallback=None):
    cid = data.get("company_id", fallback)
    return data.get("company_name") or COMPANY_NAME_MAP.get(cid) or ("Cabang " + str(cid) if cid else "Cabang")


def _append_inventory_sections(lines, tool, source):
    for key, label in MULTI_BRANCH_INVENTORY_TOOLS[tool]:
        records = _list(source, key)
        lines.append(f"\n##### {label} ({len(records)} data)")
        if not records:
            lines.append("Tidak ada data pada cabang ini.")
            continue
        safe_records = [scrub_secrets(record) for record in records]
        columns = list(dict.fromkeys(
            field for record in safe_records for field in record
            if not field.startswith("_") and field not in {"company_id", "company_name"}
        ))
        _table(lines, columns, [
            tuple(
                json.dumps(record.get(field), ensure_ascii=False, default=str)
                if isinstance(record.get(field), (dict, list)) else record.get(field)
                for field in columns
            )
            for record in safe_records
        ])


def _multi_branch_inventory_report(tool, data, branches):
    targets = data.get("company_ids") or list(branches)
    missing = _missing_companies(data, targets, branches)
    title = MULTI_BRANCH_INVENTORY_TITLES[tool]
    lines = [f"### {title} ({_cell(_scope_title(data, targets, missing))})"]
    denied = {int(cid) for cid in (data.get("unauthorized_companies") or ())
              if type(cid) is int or (isinstance(cid, str) and cid.isdecimal())}
    # Native consolidated multi-company payloads (e.g. velocity group_by="consolidated")
    # carry top-level section lists without per-branch breakdown dicts.
    if not branches and any(isinstance(data.get(key), list) for key, _ in MULTI_BRANCH_INVENTORY_TOOLS[tool]):
        _append_inventory_sections(lines, tool, data)
        if missing or data.get("partial_scope") or data.get("company_errors") or denied:
            lines.append("\nSebagian hasil cabang tidak tersedia; total lintas cabang tidak dihitung.")
        return "\n".join(lines)

    row_ids = list(dict.fromkeys((*targets, *missing)))

    for cid in row_ids:
        if cid in denied:
            lines.extend(("", f"#### {_cell(_company({}, cid))}", "Akses ke cabang ini tidak tersedia."))
            continue
        branch = branches.get(cid, branches.get(str(cid)))
        if not isinstance(branch, dict):
            lines.extend(("", f"#### {_cell(_company({}, cid))}", "Data cabang gagal diambil."))
            continue

        lines.extend(("", f"#### {_cell(_company(branch, cid))}"))
        _append_inventory_sections(lines, tool, branch)

        if any(branch.get(key) is not None for key in ("total_found", "total_count")):
            total = branch.get("total_found", branch.get("total_count"))
            lines.append(f"\nJumlah menurut ERP: {_cell(total)}")

    if missing or data.get("partial_scope") or data.get("company_errors") or denied:
        lines.append("\nSebagian hasil cabang tidak tersedia; total lintas cabang tidak dihitung.")
    return "\n".join(lines)


def format_stock_by_company(data):
    """Render ERP stock quantities and report whether every company returned usable data."""
    results = data["multi_company_results"]
    denied = data["unauthorized_companies"]
    codes = data["requested_stock_codes"]
    has_availability = any(
        any(product.get(k) is not None for k in ("free_qty", "reserved_qty", "incoming_qty", "days_of_cover", "priority"))
        for result in results.values()
        if isinstance(result, dict)
        for product in result.get("products", [result])
        if isinstance(product, dict)
    )
    rows = []
    checked = 0
    has_stock_record = False

    def _row(company, code, qty_text, status_text, product=None):
        if not has_availability:
            return (company, code, qty_text, status_text)
        if not product:
            return (company, code, qty_text, None, None, None, None, None, status_text)
        return (
            company,
            code,
            qty_text,
            _qty(product.get("reserved_qty")),
            _qty(product.get("free_qty")),
            _qty(product.get("incoming_qty")),
            _qty(product.get("days_of_cover")),
            product.get("priority") or "—",
            status_text,
        )

    for cid in dict.fromkeys([*data["company_ids"], *denied]):
        result = results.get(cid)
        company = _company(result or {}, cid)
        if result is None:
            message = "Akses ditolak" if cid in denied else "Gagal dicek"
            rows.extend(_row(company, code, None, message) for code in codes or [None])
            continue

        products = result.get("products", [result])
        if not isinstance(products, list) or any(not isinstance(product, dict) for product in products):
            rows.append(_row(company, None, None, "Data stok tidak lengkap"))
            continue
        seen_codes = set()
        complete = True
        for product in products:
            code = product.get("code")
            if code:
                seen_codes.add(code)
            qty = _number(product.get("qty_on_hand"))
            if qty is None or not code:
                rows.append(_row(company, code, None, "Data stok tidak lengkap"))
                complete = False
                continue
            locations = []
            for item in _list(product, "breakdown"):
                label = " / ".join(
                    item[key] for key in ("warehouse_name", "location_name") if isinstance(item.get(key), str)
                )
                if label and label not in locations:
                    locations.append(label)
            rows.append(_row(company, code, format(qty, "f").removesuffix(".0"), ", ".join(locations), product=product))
            has_stock_record = True
        missing = [code for code in codes if code not in seen_codes]
        if missing or not products:
            rows.extend(_row(company, code, None, "Produk tidak ditemukan") for code in missing or [None])
        checked += complete

    total = len(set(data["company_ids"]) | set(denied))
    heading = f"Stok fisik per cabang ({checked}/{total} berhasil dicek)"
    if checked < total:
        heading += " · Hasil parsial" if checked else " · Pengecekan gagal"
    lines = [f"**{heading}**"]
    headers = (
        ("Cabang", "SKU", "Stok fisik", "Reserved", "Bebas", "Incoming", "Cover (hari)", "Prioritas", "Lokasi atau status")
        if has_availability
        else ("Cabang", "SKU", "Stok fisik", "Lokasi atau status")
    )
    _table(lines, headers, rows)
    status = "ERROR" if checked < total else ("VALID" if has_stock_record else "EMPTY")
    return "\n".join(lines), status


def _summary(data):
    summary = dict(data)
    for key in ("summary", "confirmed_metrics"):
        if isinstance(data.get(key), dict):
            summary.update(data[key])
    return summary


_NO_BANK_STATEMENT = "Data BankStatement belum tersedia di ERP untuk jurnal dan periode ini."
_BANK_STATEMENT_METRICS = {"bank_statement_balance", "difference"}


def _report(name, data, title=None, *, partial_scope=False):
    label, metrics = REPORTS[name]
    lines = [f"### {label} ({_cell(title or _company(data))})"]
    period = data.get("period")
    if isinstance(period, dict):
        data = {**period, **data}
    if data.get("as_of_date"):
        lines.append(f"Posisi per {_cell(data['as_of_date'])}")
    elif data.get("date_from") or data.get("date_to"):
        lines.append(f"Periode {_cell(data.get('date_from'))} s/d {_cell(data.get('date_to'))}")
    values = _summary(data)
    if name == "get_bank_reconciliation_summary" and values.get("balance_basis") == "cumulative_as_of_date_to":
        lines.append(f"Basis Saldo: Kumulatif s/d {_cell(data.get('date_to'))}")
    if name == "get_bank_reconciliation_summary" and data.get("statement_scope") == "selected_company_journal":
        lines.append("Saldo rekening koran berasal dari jurnal cabang terpilih; saldo ERP mencakup akun yang dikonsolidasikan.")
    if name == "get_bank_reconciliation_summary" and values.get("statement_found") is False:
        lines.append(_NO_BANK_STATEMENT)
        values = {key: value for key, value in values.items() if key not in _BANK_STATEMENT_METRICS}
    parsed = {key: _number(values.get(key)) for key, _ in metrics}
    has_malformed = any(values.get(key) is not None and parsed[key] is None for key, _ in metrics)
    has_any_valid = any(val is not None for val in parsed.values())
    incomplete = bool(data.get("is_multi_company")) and (
        partial_scope or has_malformed or not has_any_valid
    )
    _table(lines, ("Metrik", "Nilai"), [
        (metric, _value(None if incomplete else parsed[key], key)) for key, metric in metrics
    ])
    if name == "get_bank_reconciliation_summary" and not incomplete:
        flow = values.get("period_flow")
        if isinstance(flow, dict):
            lines.append("\n#### Arus Mutasi Periode")
            _table(lines, ("Sisi", "Mutasi BankStatement", "Buku Besar ERP"), [
                ("Uang masuk", _value(flow.get("statement_period_inflow")), _value(flow.get("erp_period_debit"))),
                ("Uang keluar", _value(flow.get("statement_period_outflow")), _value(flow.get("erp_period_credit"))),
            ])
        if not isinstance(flow, dict) or any(
            flow.get(key) is None for key in ("statement_period_inflow", "statement_period_outflow")
        ):
            lines.append("\nArus masuk dan keluar bank dari data BankStatement belum tersedia. "
                         "Unggah PDF rekening koran untuk membandingkannya dengan buku besar ERP.")
        statement_rows = _list(values, "unreconciled_statement_lines")
        if statement_rows:
            lines.append("\n#### Mutasi BankStatement Belum Cocok")
            _table(lines, ("Tanggal", "Referensi", "Nominal", "Status"), [
                (_pdf_date(row.get("date")), row.get("reference") or row.get("name"),
                 _value(row.get("amount")), row.get("status")) for row in statement_rows
            ])
        gl_rows = _list(values, "unreconciled_gl_lines")
        if gl_rows:
            lines.append("\n#### Jurnal ERP Belum Cocok")
            _table(lines, ("Tanggal", "Nomor Jurnal", "Kode Akun", "Debit", "Kredit", "Keterangan"), [
                (_pdf_date(row.get("date")), row.get("number"), row.get("account_code"),
                 _value(row.get("debit")), _value(row.get("credit")), row.get("reference")) for row in gl_rows
            ])
    if name == "get_sales_summary":
        for key, column, identify in (
            ("by_branch", "Cabang", _company),
            ("monthly_breakdown", "Bulan", lambda row: row.get("month")),
        ):
            entries = _list(data, key)
            if entries and (not incomplete or key == "by_branch"):
                has_customer_metrics = key == "by_branch" and any(
                    row.get("active_customers_count") is not None for row in entries
                )
                headers = (column, "Pesanan", "Customer Aktif", "Customer Baru (CB)", "Customer Lama (CL)", "Omzet") if has_customer_metrics else (column, "Pesanan", "Omzet")
                table_rows = []
                for row in entries:
                    base = (identify(row), _value(row.get("order_count"), "orders_count"))
                    if has_customer_metrics:
                        base += (_value(row.get("active_customers_count")), _value(row.get("new_customers_count")), _value(row.get("repeat_customers_count")), _value(row.get("total_revenue")))
                    else:
                        base += (_value(row.get("total_revenue")),)
                    table_rows.append(base)
                _table(lines, headers, table_rows)

    breakdown = []
    for group in _list(data, "breakdown"):
        for account_type in _list(group, "types"):
            kind = account_type.get("type_name") or account_type.get("name")
            for account in _list(account_type, "accounts"):
                category = group.get("group_name") or group.get("name")
                if name == "get_profit_and_loss" and str(category).casefold() in {"other", "lain-lain"}:
                    account_kind = str(account.get("account_type") or kind or "").casefold()
                    if any(word in account_kind for word in ("expense", "cost", "beban")):
                        category = "Beban Lain-Lain"
                    elif any(word in account_kind for word in ("income", "revenue", "pendapatan")):
                        category = "Pendapatan Lain-Lain"
                breakdown.append((category, kind, account.get("account_code"), account.get("account_name"),
                                  _value(account.get("balance"))))
    if breakdown:
        _table(lines, ("Grup", "Tipe", "Kode Akun", "Nama Akun", "Saldo"), breakdown)

    accounts = _list(data, "accounts")
    if name == "get_account_balance" and accounts:
        _table(lines, ("Kode Akun", "Nama Akun", "Saldo Akhir"), [
            (row.get("account_code"), row.get("account_name"), _value(row.get("ending_balance", row.get("net_balance"))))
            for row in accounts
        ])
    check = values.get("net_balance_check")
    if isinstance(check, dict) and not incomplete:
        flag = check.get("is_balanced")
        balance = "Seimbang" if flag is True else "Tidak seimbang" if flag is False else "Status belum tersedia"
        lines.append(f"\n**{balance}** · Selisih {_value(check.get('difference'))}")
    unbalanced = _list(data, "unbalanced_entries") or _list(values, "unbalanced_entries")
    if unbalanced:
        lines.append("\n#### Jurnal tidak seimbang")
        _table(lines, ("Nomor Jurnal", "Tanggal", "Debit", "Kredit", "Selisih"), [
            (row.get("entry_number") or row.get("number"), row.get("date") or row.get("entry_date"),
             _value(row.get("total_debit")), _value(row.get("total_credit")), _value(row.get("difference")))
            for row in unbalanced
        ])
    if incomplete:
        lines.append(f"\n{INCOMPLETE_TOTAL_NOTE}")
    return "\n".join(lines)


def _multi_report(name, data, branches):
    label, metrics = REPORTS[name]
    targets = data.get("company_ids") or list(branches)
    missing = _missing_companies(data, targets, branches)
    scope = _scope_title(data, targets, missing)
    lines = [f"### {label} ({_cell(scope)})"]
    for key in ("as_of_date", "date_from", "date_to"):
        matches = {row.get(key) for row in branches.values() if row.get(key)}
        if len(matches) == 1:
            lines.append(f"{ {'as_of_date': 'Posisi per', 'date_from': 'Dari', 'date_to': 'Sampai'}[key] } {_cell(next(iter(matches)))}")
    summaries = {cid: _summary(branch) for cid, branch in branches.items()}
    without_statement = {
        cid for cid, summary in summaries.items()
        if name == "get_bank_reconciliation_summary" and summary.get("statement_found") is False
    }
    for cid in without_statement:
        summaries[cid] = {
            key: value for key, value in summaries[cid].items() if key not in _BANK_STATEMENT_METRICS
        }
    row_ids = list(dict.fromkeys((*targets, *missing)))
    amounts = {
        cid: {key: _number(summaries.get(cid, {}).get(key)) for key, _ in metrics}
        for cid in row_ids
    }
    rows = [
        (_company(branches.get(cid, {}), cid), *(_value(row[key], key) for key, _ in metrics))
        for cid, row in amounts.items()
    ]
    summable_keys = [key for key, _ in metrics if not key.endswith("_percent")]
    if name == "get_account_balance":
        required_keys = [
            key for key in summable_keys
            if any(summaries.get(cid, {}).get(key) is not None for cid in row_ids)
        ] or summable_keys
    else:
        required_keys = summable_keys
    has_malformed_percent = any(
        summaries.get(cid, {}).get(key) is not None and amounts[cid][key] is None
        for cid in row_ids for key, _ in metrics if key.endswith("_percent")
    )
    incomplete = (
        bool(missing)
        or has_malformed_percent
        or any(
            amounts[cid][key] is None for cid in row_ids for key in required_keys
            if not (cid in without_statement and key in _BANK_STATEMENT_METRICS)
        )
    )
    if not incomplete and amounts and name != "get_bank_reconciliation_summary":
        totals = [
            "—" if key not in required_keys else _value(sum(row[key] for row in amounts.values()), key)
            for key, _ in metrics
        ]
        rows.append(("Total", *totals))
    _table(lines, ("Cabang", *(metric for _, metric in metrics)), rows)
    if without_statement:
        names = ", ".join(_cell(_company(branches[cid], cid)) for cid in row_ids if cid in without_statement)
        lines.append(f"\n{_NO_BANK_STATEMENT} Cabang {names}.")
    if name == "get_bank_reconciliation_summary":
        lines.append("\nRingkasan ini menggunakan data BankStatement dan buku besar ERP. "
                     "Unggah PDF rekening koran untuk membandingkan arus bank dengan buku besar.")
    if name in {"get_profit_and_loss", "get_balance_sheet", "get_account_balance"}:
        for cid, result in branches.items():
            if any(result.get(key) for key in ("breakdown", "unbalanced_entries", "accounts")):
                lines.extend(("", _report(name, result, _company(result, cid))))
    if incomplete:
        lines.append(f"\n{INCOMPLETE_TOTAL_NOTE}")
    return "\n".join(lines)


def _format_mc_get_bank_reconciliation_summary(data, branches):
    return _multi_report("get_bank_reconciliation_summary", data, branches)


def _pdf_branch_names(branches):
    return ", ".join(_cell(_company(branch)) for branch in branches)


def _pdf_date(value):
    raw = str(value or "")
    if len(raw) == 10 and raw[4] == raw[7] == "-":
        return f"{raw[8:10]}/{raw[5:7]}/{raw[:4]}"
    return _cell(value)


def _pdf_finding_item(row):
    if "debit" in row and "credit" in row:
        amount = f"Debit {_value(row['debit'])} · Kredit {_value(row['credit'])}"
    else:
        amount = _value(row.get("amount"))
    details = [
        _pdf_date(row.get("date") or row.get("bank_date")),
        amount,
        _cell(row.get("clean_label") or row.get("description") or row.get("bank_desc") or row.get("reference")),
    ]
    for value in (
        row.get("number") or row.get("erp_number"),
        row.get("account_code") or row.get("erp_account_code"),
        row.get("company_name") or row.get("erp_company"),
        row.get("direction"),
    ):
        if value:
            details.append(_cell(value))
    if row.get("reference") and row["reference"] != row.get("number"):
        details.append(_cell(row["reference"]))
    return " · ".join(details)


def format_pdf(data, *, partial_scope=False):
    meta = data.get("statement_meta") or {}
    balance = f"Saldo awal {_value(meta.get('saldo_awal'))} · Saldo akhir {_value(meta.get('saldo_akhir'))}"
    account = f"{_cell(meta.get('bank_code'))} `{_cell(meta.get('account_number'))}`"
    lines = [f"### Rekening Koran {account}", f"Periode {_cell(meta.get('statement_period'))}", balance]
    gate = (data.get("checksum_gate") or {}).get("passed")
    if gate is not None:
        lines.append(f"Validasi pembacaan PDF: {'Lulus' if gate is True else 'Perlu diperiksa'}")
    if gate is False:
        lines.append("Perbandingan belum terverifikasi karena validasi PDF gagal; periksa berkas sumber.")
    if gate is False:
        failed = [row for row in _list(data.get("checksum_gate") or {}, "checks")
                  if row.get("status") == "FAIL" or row.get("passed") is False]
        if failed:
            lines.append("\n#### Detail Kegagalan Validasi PDF")
            _table(lines, ("Pemeriksaan", "Lokasi", "Seharusnya", "Terbaca", "Selisih", "Detail"), [
                (row.get("check_name"), row.get("location"), row.get("expected"), row.get("actual"),
                 row.get("delta"), row.get("details")) for row in failed
            ])
    state = data.get("status")
    access_note = "Centang cabang terkait melalui dropdown *Select Company* di navbar jika Anda memiliki akses."
    if state == "ACCOUNT_OUTSIDE_SCOPE" or data.get("cross_company_restricted"):
        lines.append("\n#### Akun Di Luar Cakupan Cabang Aktif")
        if branches := _list(data, "detected_branches"):
            lines.append(f"Cabang pemilik rekening di ERP: {_pdf_branch_names(branches)}.")
        lines.append(access_note)
        return "\n".join(lines)
    if data.get("mode") == "inspect":
        detection = data.get("account_detection") or {}
        if accounts := _list(detection, "matched_accounts"):
            _table(lines, ("Kode Akun", "Akun ERP", "Cabang"), [
                (row.get("code"), row.get("name"), _pdf_branch_names(_list(row, "companies")))
                for row in accounts
            ])
        branches = _list(detection, "detected_branches")
        authorized = _list(detection, "authorized_branches")
        if branches:
            lines.append(f"Cabang pemilik rekening di ERP: {_pdf_branch_names(branches)}.")
            if detection.get("active_company_has_account") is False:
                lines.append("Rekening ini tidak terdaftar pada cabang aktif.")
            if len(branches) > len(authorized):
                lines.append(access_note)
        if authorized or "authorized_branches" not in detection:
            lines.append("\nPilih cakupan cabang untuk mencocokkan mutasi dengan buku besar ERP.")
        return "\n".join(lines)
    if accounts := _list(data, "erp_accounts_used"):
        _table(lines, ("Kode Akun", "Akun ERP", "Cabang"), [
            (row.get("account_code"), row.get("account_name"), _company(row)) for row in accounts
        ])
    basis = data.get("comparison_basis")
    if isinstance(basis, dict):
        lines.append(f"Sumber arus bank: PDF rekening koran · Sumber pembanding: buku besar ERP · "
                     f"Periode perbandingan: {_cell(basis.get('date_from'))} s/d {_cell(basis.get('date_to'))}")
    else:
        lines.append("Sumber arus bank: PDF rekening koran · Sumber pembanding: buku besar ERP")
    if state and not partial_scope:
        status = ('KLOP 100%' if gate is True else 'BELUM TERVERIFIKASI') if state == 'KLOP_100' else _cell(state)
        lines.append(f"Status rekonsiliasi: {status}")
    s = {} if partial_scope else _summary(data)
    bridge = data.get("variance_bridge") if not partial_scope else None
    if isinstance(bridge, dict):
        if bridge.get("opening_basis_status") == "ODOO_OPENING_REQUIRES_REVIEW":
            lines.append("Saldo awal ERP belum dapat dihitung: terdapat jurnal pembukaan Odoo yang perlu diverifikasi "
                         "terhadap saldo awal akun.")
        elif bridge.get("opening_basis_status") == "ACCOUNT_SCOPE_UNAVAILABLE":
            lines.append("Saldo awal ERP belum tersedia untuk akun dan cakupan yang dipilih.")
        elif bridge.get("opening_basis_status") == "INITIAL_PLUS_PRE_PERIOD_GL":
            lines.append("Saldo awal ERP menggunakan saldo awal akun ditambah jurnal aktif sebelum periode; "
                         "verifikasi basis saldo awal akun di ERP.")
        elif bridge.get("opening_basis_status") == "ODOO_JOURNAL_MATCHES_INITIAL":
            lines.append("Jurnal pembukaan Odoo sesuai dengan saldo awal akun setelah pembulatan; "
                         "saldo dihitung satu kali menggunakan nilai jurnal.")
        lines.append("\n#### Jembatan Saldo & Mutasi")
        _table(lines, ("Komponen", "Rekening Koran", "Buku Besar ERP", "Selisih"), [
            ("Saldo awal", _value(meta.get("saldo_awal")), _value(bridge.get("erp_opening_balance")),
             _value(bridge.get("opening_balance_diff"))),
            ("Uang masuk", _value(s.get("bank_total_cr")), _value(s.get("erp_total_debit")),
             _value(s.get("difference_inflow"))),
            ("Uang keluar", _value(s.get("bank_total_db")), _value(s.get("erp_total_credit")),
             _value(s.get("difference_outflow"))),
            ("Saldo akhir", _value(meta.get("saldo_akhir")), _value(bridge.get("erp_closing_balance")),
             _value(bridge.get("closing_balance_diff"))),
        ])
        lines.append("\n#### Pembuktian Selisih")
        _table(lines, ("Sisi Mutasi", "Selisih Total", "Terjelaskan", "Belum Terjelaskan"), [
            ("Uang masuk", _value(s.get("difference_inflow")), _value(bridge.get("explained_inflow_diff")),
             _value(bridge.get("unexplained_inflow_diff"))),
            ("Uang keluar", _value(s.get("difference_outflow")), _value(bridge.get("explained_outflow_diff")),
             _value(bridge.get("unexplained_outflow_diff"))),
        ])
        components = bridge.get("components")
        if isinstance(components, dict):
            lines.append("Nilai negatif mengurangi selisih; kandidat ambigu dan selisih periode tetap dalam sisa.")
            _table(lines, ("Sisi", "Bank belum cocok", "Salah rekening", "ERP belum cocok", "Selisih pasangan"), [
                (label, *(_value((components.get(side) or {}).get(key)) for key in
                          ("unmatched_bank", "cross_account", "unmatched_erp", "matched_delta")))
                for side, label in (("inflow", "Uang masuk"), ("outflow", "Uang keluar"))
            ])
    else:
        _table(lines, ("Mutasi", "Rekening Koran", "Buku Besar ERP", "Selisih"), [
            ("Uang masuk", _value(s.get("bank_total_cr")), _value(s.get("erp_total_debit")), _value(s.get("difference_inflow"))),
            ("Uang keluar", _value(s.get("bank_total_db")), _value(s.get("erp_total_credit")), _value(s.get("difference_outflow"))),
        ])
    counts = [
        f"{label} {_value(s[key], key)}"
        for key, label in (
            ("matched_count", "Cocok"),
            ("unmatched_bank_inflows_count", "Uang masuk tanpa jurnal"),
            ("unmatched_bank_outflows_count", "Uang keluar tanpa jurnal"),
            ("unmatched_erp_count", "Jurnal tanpa mutasi"),
            ("same_account_contra_count", "Jurnal contra"),
            ("cross_account_suspects_count", "Dugaan salah rekening"),
        )
        if s.get(key) is not None
    ]
    if counts:
        lines.extend(("", " · ".join(counts)))
    breakdown = data.get("matched_breakdown") if not partial_scope else None
    if isinstance(breakdown, dict):
        parts = [f"{label} {_value(breakdown[key], key)}" for key, label in (
            ("exact_ref_count", "Referensi tepat"), ("exact_amount_date_count", "Nominal dan tanggal"),
            ("net_mdr_count", "NET MDR"), ("qris_batch_count", "QRIS batch"),
            ("bundled_n_to_1_count", "Baris setoran gabungan"), ("cross_account_count", "Lintas akun"),
        ) if _number(breakdown.get(key)) not in (None, 0)]
        if parts:
            lines.extend(("", "Cocok menurut aturan: " + " · ".join(parts)))
        if breakdown.get("net_mdr_count") and breakdown.get("net_mdr_total_delta") is not None:
            lines.append(f"Selisih NET MDR (bank dikurangi ERP): {_value(breakdown['net_mdr_total_delta'])}")
    if ambiguous := _list(data, "ambiguous_matches"):
        lines.append("\n#### Kandidat Ambigu Perlu Konfirmasi")
        _table(lines, ("Tanggal", "Arah", "Nominal", "Keterangan Bank", "Alasan", "Kandidat Jurnal ERP"), [
            (_pdf_date(row.get("date")), row.get("direction"), _value(row.get("amount")),
             row.get("description"), row.get("reason"),
             " / ".join(" · ".join(str(c.get(k)) for k in ("number", "account_code", "company_name") if c.get(k))
                        for c in _list(row, "candidates")))
            for row in ambiguous
        ])
    if findings := _list(data, "root_cause_findings"):
        lines.extend(("", "#### Temuan Akar Masalah (Penyebab Selisih)", ""))
        for number, finding in enumerate(findings, 1):
            total = _value(finding.get("total_amount"))
            if finding.get("type") == "SAME_ACCOUNT_CONTRA":
                total = f"Debit {total} · Kredit {_value(finding.get('total_credit'))}"
            lines.append(f"{number}. **{_cell(finding.get('title'))}** ({total})")
            if finding.get("type") == "SAME_ACCOUNT_CONTRA":
                lines.append("   - Jurnal ini menambah total debit dan kredit buku besar.")
            items = _list(finding, "items")
            if items:
                _table(lines, ("Tanggal", "Nominal", "Keterangan", "Jurnal", "Akun", "Cabang", "Arah"), [
                    (_pdf_date(row.get("date") or row.get("bank_date")),
                     f"Debit {_value(row['debit'])} · Kredit {_value(row['credit'])}"
                     if "debit" in row and "credit" in row else _value(row.get("amount")),
                     row.get("clean_label") or row.get("description") or row.get("bank_desc") or row.get("reference"),
                     row.get("number") or row.get("erp_number"),
                     row.get("account_code") or row.get("erp_account_code"),
                     row.get("company_name") or row.get("erp_company"), row.get("direction"))
                    for row in items
                ])
            total_count = finding.get("total_count")
            omitted = finding.get("omitted_count")
            if isinstance(total_count, int) and total_count > len(items):
                omitted = max(omitted if isinstance(omitted, int) else 0, total_count - len(items))
            if isinstance(omitted, int) and omitted > 0:
                amount = finding.get("omitted_amount")
                suffix = f" senilai {_value(amount)}" if amount is not None else ""
                lines.append(f"\n*Menampilkan {len(items)} dari {total_count or len(items) + omitted} item · "
                             f"Sisa {omitted} item{suffix} tidak ditampilkan di chat.*")
    elif "root_cause_findings" not in data:
        for key, title in (
            ("unmatched_bank_inflows", "Uang masuk tanpa jurnal cocok"),
            ("unmatched_bank_outflows", "Uang keluar tanpa jurnal cocok"),
            ("unmatched_erp_entries", "Jurnal ERP tanpa mutasi cocok"),
            ("cross_account_suspects", "Dugaan tercatat di rekening lain"),
        ):
            if rows := _list(data, key):
                lines.append(f"\n#### {title}")
                _table(lines, ("Tanggal", "Referensi", "Nominal", "Keterangan"), [
                    (row.get("date") or row.get("bank_date"), row.get("number") or row.get("erp_number"),
                     _value(row.get("amount")), row.get("description") or row.get("diagnosis") or row.get("rule"))
                    for row in rows
                ])
    if adjustments := _list(data, "recommended_adjustments"):
        lines.append("\n#### Rekomendasi Jurnal Penyesuaian")
        _table(lines, ("Tanggal", "Status", "Jenis", "Akun Debit", "Akun Kredit", "Nominal", "Keterangan"), [
            (row.get("tanggal"), {"READY": "Siap Jurnal", "NEEDS_REVIEW": "Perlu Review COA"}.get(row.get("readiness")),
             row.get("tipe_penyesuaian"), row.get("akun_debit_code") or row.get("akun_debit"),
             row.get("akun_kredit_code") or row.get("akun_kredit"), _value(row.get("nominal")), row.get("keterangan"))
            for row in adjustments
        ])
    return "\n".join(lines)


def _top_products_meta(data, branches):
    sort_by = data.get("sort_by")
    channel_filter = data.get("channel_filter")
    period = data.get("period") if isinstance(data.get("period"), dict) else {}
    limit = data.get("limit")
    for branch in branches.values():
        if not isinstance(branch, dict):
            continue
        sort_by = sort_by or branch.get("sort_by")
        channel_filter = channel_filter or branch.get("channel_filter")
        if not period and isinstance(branch.get("period"), dict):
            period = branch["period"]
        if limit is None and isinstance(branch.get("_query_params"), dict):
            limit = branch["_query_params"].get("limit")
    return "qty" if sort_by == "qty" else "revenue", channel_filter, period, limit


def _top_product_order(row, sort_by):
    first, second = (
        ("total_qty", "total_revenue") if sort_by == "qty" else ("total_revenue", "total_qty")
    )
    return (row[first] is not None, row[first], row[second] is not None, row[second])


def _complete_product_metrics(products):
    return isinstance(products, list) and all(
        isinstance(row, dict)
        and _number(row.get("total_qty")) is not None
        and _number(row.get("total_revenue")) is not None
        for row in products
    )


def _aggregate_top_products(data, branches):
    effective_sort, channel_filter, period, limit = _top_products_meta(data, branches)
    wants_dist = bool(data.get("include_branch_breakdown"))
    merged = {}
    for cid, branch in branches.items():
        if not isinstance(branch, dict):
            continue
        for row in _list(branch, "products"):
            pid = row.get("product_id")
            key = ("id", int(pid)) if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else (
                "sku", str(row.get("code") or ""), str(row.get("name") or ""),
            )
            bucket = merged.setdefault(key, {
                "code": row.get("code"),
                "name": row.get("name"),
                "category": row.get("category"),
                "total_qty": Decimal("0"),
                "total_revenue": Decimal("0"),
                "by_branch": [],
            })
            qty_val = _number(row.get("total_qty"))
            rev_val = _number(row.get("total_revenue"))
            for field, value in (("total_qty", qty_val), ("total_revenue", rev_val)):
                subtotal = bucket[field]
                bucket[field] = subtotal + value if subtotal is not None and value is not None else None
            if wants_dist:
                bucket["by_branch"].append({
                    "company_id": branch.get("company_id", cid),
                    "company_name": _company(branch, cid),
                    "total_qty": qty_val,
                    "total_revenue": rev_val,
                })
    ranked = sorted(
        merged.values(),
        key=lambda item: _top_product_order(item, effective_sort),
        reverse=True,
    )
    cap = limit if isinstance(limit, int) and limit > 0 else 10
    top = ranked[:cap]
    if wants_dist:
        for item in top:
            item["by_branch"].sort(
                key=lambda branch: _top_product_order(branch, effective_sort),
                reverse=True,
            )
    else:
        for item in top:
            item.pop("by_branch", None)
    return top, effective_sort, channel_filter, period


def _append_top_products_block(lines, products, *, show_total, show_empty_note=None):
    if show_empty_note is None:
        show_empty_note = show_total
    if not products:
        if show_empty_note:
            lines.append("\nTidak ada penjualan produk pada periode dan cakupan ini.")
        return
    rows = [
        (
            row.get("rank") or idx,
            row.get("code"),
            row.get("name"),
            row.get("category"),
            _qty(row.get("total_qty")),
            _value(row.get("total_revenue")),
        )
        for idx, row in enumerate(products, start=1)
    ]
    _table(lines, ("Peringkat", "SKU", "Produk", "Kategori", "Qty Terjual", "Omzet"), rows)
    if show_total:
        top_qty = sum(_number(row.get("total_qty")) for row in products)
        top_rev = sum(_number(row.get("total_revenue")) for row in products)
        lines.append(f"\nTotal Top {len(products)} produk: {_qty(top_qty)} unit · {_value(top_rev)}")


def _format_top_selling_products(data, branches):
    targets = data.get("company_ids") or list(branches) or ([data["company_id"]] if data.get("company_id") else [])
    missing = _missing_companies(data, targets, branches)
    scope = _scope_title(data, targets, missing) if targets or missing else _company(data)
    per_branch = data.get("group_by") == "per_branch" and bool(branches)
    sources = branches.values() if branches else (data,)
    show_total = not missing and all(
        _complete_product_metrics(source.get("products")) for source in sources
    )

    if branches and not per_branch:
        products, sort_by, channel_filter, period = _aggregate_top_products(data, branches)
    else:
        sort_by, channel_filter, period, _ = _top_products_meta(data, branches)
        products = _list(data, "products")
        show_total = show_total and all(
            _complete_product_metrics(row["by_branch"]) for row in products if row.get("by_branch") is not None
        )

    heading = "Produk Terlaris per Cabang" if per_branch else "Produk Terlaris"
    lines = [f"### {heading} ({_cell(scope)})"]
    date_from = period.get("date_from") or data.get("date_from")
    date_to = period.get("date_to") or data.get("date_to")
    if date_from or date_to:
        lines.append(f"Periode {_cell(date_from)} s/d {_cell(date_to)}")
    basis = "kuantitas terjual" if sort_by == "qty" else "omzet"
    subtitle = f"Urutan berdasarkan {basis}"
    if channel_filter:
        subtitle += f" · Channel {_cell(channel_filter)}"
    lines.append(subtitle)

    if per_branch:
        denied = set(data.get("unauthorized_companies") or ())
        for cid in dict.fromkeys([*targets, *missing]):
            branch = branches.get(cid)
            lines.append(f"\n#### {_cell(_company(branch or {}, cid))}")
            if branch is None:
                lines.append("Akses ke cabang ini tidak tersedia." if cid in denied else "Data cabang gagal diambil.")
            else:
                _append_top_products_block(
                    lines,
                    _list(branch, "products"),
                    show_total=show_total,
                    show_empty_note=isinstance(branch.get("products"), list),
                )
    else:
        _append_top_products_block(
            lines,
            products,
            show_total=show_total,
            show_empty_note=not missing and all(isinstance(source.get("products"), list) for source in sources),
        )
        dist_rows = [
            (
                row.get("code"),
                row.get("name"),
                _company(b_row, b_row.get("company_id")),
                _qty(b_row.get("total_qty")),
                _value(b_row.get("total_revenue")),
            )
            for row in products
            for b_row in _list(row, "by_branch")
        ]
        if dist_rows:
            lines.append("\n#### Distribusi per Cabang")
            _table(lines, ("SKU", "Produk", "Cabang", "Qty Terjual", "Omzet"), dist_rows)

    if not show_total:
        lines.append(f"\n{INCOMPLETE_TOTAL_NOTE}")
    return "\n".join(lines)


def format_report(tool, data) -> str | None:
    branches = data.get("multi_company_results") or {}
    if not isinstance(branches, dict):
        branches = {}
    if not branches and isinstance(data.get("branches"), list):
        branches = {
            b["company_id"]: b
            for b in data["branches"]
            if isinstance(b, dict) and b.get("company_id") is not None
        }
    if tool in MULTI_BRANCH_INVENTORY_TOOLS and (data.get("is_multi_company") or branches):
        return _multi_branch_inventory_report(tool, data, branches)
    if tool == "reconcile_bank_statement":
        targets = data.get("company_ids") or list(branches)
        missing = _missing_companies(data, targets, branches)
        report = "\n\n".join(
            f"#### {_company(result, cid)}\n{format_pdf(result)}" for cid, result in branches.items()
        ) if branches else format_pdf(data, partial_scope=bool(missing))
        if missing:
            return f"**{_scope_title(data, targets, missing)}**\n\n{report}\n\n{INCOMPLETE_TOTAL_NOTE}"
        return report
    if tool == "get_top_selling_products" and data.get("is_multi_company"):
        return _format_top_selling_products(data, branches)
    if tool not in CRITICAL and not (tool in REPORTS and data.get("is_multi_company")):
        return None
    if branches:
        if tool == "get_bank_reconciliation_summary":
            return _format_mc_get_bank_reconciliation_summary(data, branches)
        return _multi_report(tool, data, branches)
    if data.get("is_multi_company"):
        targets = data.get("company_ids") or []
        missing = _missing_companies(data, targets, branches)
        scope = _scope_title(data, targets, missing)
        return _report(tool, data, scope, partial_scope=bool(missing))
    return _report(tool, data)

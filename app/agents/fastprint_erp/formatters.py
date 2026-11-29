"""Deterministic reports based on FastPrint ERP payloads."""

from decimal import Decimal, InvalidOperation

from app.agents.fastprint_erp.branches import COMPANY_NAME_MAP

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


def _scope_title(targets) -> str:
    return "Semua Cabang" if len(targets) > 3 else ", ".join(_company({}, cid) for cid in targets)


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


def format_stock_by_company(data):
    """Render ERP stock quantities and report whether every company returned usable data."""
    results = data["multi_company_results"]
    denied = data["unauthorized_companies"]
    codes = data["requested_stock_codes"]
    rows = []
    checked = 0
    has_stock_record = False
    for cid in dict.fromkeys([*data["company_ids"], *denied]):
        result = results.get(cid)
        company = _company(result or {}, cid)
        if result is None:
            message = "Akses ditolak" if cid in denied else "Gagal dicek"
            rows.extend((company, code, None, message) for code in codes or [None])
            continue

        products = result.get("products", [result])
        if not isinstance(products, list) or any(not isinstance(product, dict) for product in products):
            rows.append((company, None, None, "Data stok tidak lengkap"))
            continue
        seen_codes = set()
        complete = True
        for product in products:
            code = product.get("code")
            if code:
                seen_codes.add(code)
            qty = _number(product.get("qty_on_hand"))
            if qty is None or not code:
                rows.append((company, code, None, "Data stok tidak lengkap"))
                complete = False
                continue
            locations = []
            for item in _list(product, "breakdown"):
                label = " / ".join(
                    item[key] for key in ("warehouse_name", "location_name") if isinstance(item.get(key), str)
                )
                if label and label not in locations:
                    locations.append(label)
            rows.append((company, code, format(qty, "f").removesuffix(".0"), ", ".join(locations)))
            has_stock_record = True
        missing = [code for code in codes if code not in seen_codes]
        if missing or not products:
            rows.extend((company, code, None, "Produk tidak ditemukan") for code in missing or [None])
        checked += complete

    total = len(set(data["company_ids"]) | set(denied))
    heading = f"Stok fisik per cabang ({checked}/{total} berhasil dicek)"
    if checked < total:
        heading += " · Hasil parsial" if checked else " · Pengecekan gagal"
    lines = [f"**{heading}**"]
    _table(lines, ("Cabang", "SKU", "Stok fisik", "Lokasi atau status"), rows)
    status = "ERROR" if checked < total else ("VALID" if has_stock_record else "EMPTY")
    return "\n".join(lines), status


def _summary(data):
    summary = dict(data)
    for key in ("summary", "confirmed_metrics"):
        if isinstance(data.get(key), dict):
            summary.update(data[key])
    return summary


def _report(name, data, title=None):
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
    _table(lines, ("Metrik", "Nilai"), [(metric, _value(values.get(key), key)) for key, metric in metrics])
    if name == "get_sales_summary":
        for key, column, identify in (
            ("by_branch", "Cabang", _company),
            ("monthly_breakdown", "Bulan", lambda row: row.get("month")),
        ):
            entries = _list(data, key)
            if entries:
                _table(lines, (column, "Pesanan", "Omzet"), [
                    (identify(row), _value(row.get("order_count"), "orders_count"), _value(row.get("total_revenue")))
                    for row in entries
                ])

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
    if isinstance(check, dict):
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
    return "\n".join(lines)


def _multi_report(name, data, branches):
    label, metrics = REPORTS[name]
    targets = data.get("company_ids") or list(branches)
    scope = _scope_title(targets)
    lines = [f"### {label} ({scope})"]
    for key in ("as_of_date", "date_from", "date_to"):
        matches = {row.get(key) for row in branches.values() if row.get(key)}
        if len(matches) == 1:
            lines.append(f"{ {'as_of_date': 'Posisi per', 'date_from': 'Dari', 'date_to': 'Sampai'}[key] } {_cell(next(iter(matches)))}")
    rows = [(_company(branches.get(cid, {}), cid), *(
        _value(_summary(branches.get(cid, {})).get(key), key) for key, _ in metrics
    )) for cid in targets]
    if name != "get_bank_reconciliation_summary" and all(cid in branches for cid in targets):
        totals = []
        for key, _ in metrics:
            amounts = [_number(_summary(branches[cid]).get(key)) for cid in targets]
            totals.append(_value(sum(amounts), key) if all(amount is not None for amount in amounts)
                          and not key.endswith("_percent") else "—")
        rows.append(("Total", *totals))
    _table(lines, ("Cabang", *(metric for _, metric in metrics)), rows)
    if name in {"get_profit_and_loss", "get_balance_sheet", "get_account_balance"}:
        for cid, result in branches.items():
            if any(result.get(key) for key in ("breakdown", "unbalanced_entries", "accounts")):
                lines.extend(("", _report(name, result, _company(result, cid))))
    if data.get("company_errors") or data.get("unauthorized_companies"):
        lines.append("\nData sebagian cabang tidak tersedia.")
    return "\n".join(lines)


def _format_mc_get_bank_reconciliation_summary(data, branches):
    return _multi_report("get_bank_reconciliation_summary", data, branches)


def format_pdf(data):
    meta = data.get("statement_meta") or {}
    balance = f"Saldo awal {_value(meta.get('saldo_awal'))} · Saldo akhir {_value(meta.get('saldo_akhir'))}"
    account = f"{_cell(meta.get('bank_code'))} `{_cell(meta.get('account_number'))}`"
    lines = [f"### Rekening Koran {account}", f"Periode {_cell(meta.get('statement_period'))}", balance]
    gate = (data.get("checksum_gate") or {}).get("passed")
    if gate is not None:
        lines.append(f"Validasi pembacaan PDF: {'Lulus' if gate is True else 'Perlu diperiksa'}")
    if data.get("mode") == "inspect":
        lines.append("\nPilih cakupan cabang untuk mencocokkan mutasi dengan buku besar ERP.")
        return "\n".join(lines)
    state = data.get("status")
    if state:
        lines.append(f"Status rekonsiliasi: {'KLOP 100%' if state == 'KLOP_100' else _cell(state)}")
    s = _summary(data)
    _table(lines, ("Mutasi", "Rekening Koran", "Buku Besar ERP", "Selisih"), [
        ("Uang masuk", _value(s.get("bank_total_cr")), _value(s.get("erp_total_debit")), _value(s.get("difference_inflow"))),
        ("Uang keluar", _value(s.get("bank_total_db")), _value(s.get("erp_total_credit")), _value(s.get("difference_outflow"))),
    ])
    for key, title in (
        ("unmatched_bank_inflows", "Uang masuk tanpa jurnal cocok"),
        ("unmatched_bank_outflows", "Uang keluar tanpa jurnal cocok"),
        ("unmatched_erp_entries", "Jurnal ERP tanpa mutasi cocok"),
        ("cross_account_suspects", "Dugaan tercatat di rekening lain"),
    ):
        rows = _list(data, key)
        if rows:
            lines.append(f"\n#### {title}")
            _table(lines, ("Tanggal", "Referensi", "Nominal", "Keterangan"), [
                (row.get("date") or row.get("bank_date"), row.get("number") or row.get("erp_number"),
                 _value(row.get("amount")), row.get("description") or row.get("diagnosis") or row.get("rule"))
                for row in rows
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
            qty_val = _number(row.get("total_qty")) or Decimal("0")
            rev_val = _number(row.get("total_revenue")) or Decimal("0")
            bucket["total_qty"] += qty_val
            bucket["total_revenue"] += rev_val
            if wants_dist:
                bucket["by_branch"].append({
                    "company_id": branch.get("company_id", cid),
                    "company_name": _company(branch, cid),
                    "total_qty": qty_val,
                    "total_revenue": rev_val,
                })
    ranked = sorted(
        merged.values(),
        key=lambda item: (
            item["total_qty"] if effective_sort == "qty" else item["total_revenue"],
            item["total_revenue"] if effective_sort == "qty" else item["total_qty"],
        ),
        reverse=True,
    )
    cap = limit if isinstance(limit, int) and limit > 0 else 10
    top = ranked[:cap]
    if wants_dist:
        for item in top:
            item["by_branch"].sort(
                key=lambda b: (b["total_qty"], b["total_revenue"]) if effective_sort == "qty" else (b["total_revenue"], b["total_qty"]),
                reverse=True,
            )
    else:
        for item in top:
            item.pop("by_branch", None)
    return top, effective_sort, channel_filter, period


def _append_top_products_block(lines, products):
    if not products:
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
    top_qty = sum((_number(row.get("total_qty")) or Decimal("0")) for row in products)
    top_rev = sum((_number(row.get("total_revenue")) or Decimal("0")) for row in products)
    lines.append(f"\nTotal Top {len(products)} produk: {_qty(top_qty)} unit · {_value(top_rev)}")


def _format_top_selling_products(data, branches):
    targets = data.get("company_ids") or list(branches) or ([data["company_id"]] if data.get("company_id") else [])
    scope = _scope_title(targets) if targets else _company(data)
    per_branch = data.get("group_by") == "per_branch" and bool(branches)

    if branches and not per_branch:
        products, sort_by, channel_filter, period = _aggregate_top_products(data, branches)
    else:
        sort_by, channel_filter, period, _ = _top_products_meta(data, branches)
        products = _list(data, "products")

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
        for cid in dict.fromkeys([*targets, *denied]):
            branch = branches.get(cid)
            lines.append(f"\n#### {_cell(_company(branch or {}, cid))}")
            if branch is None:
                lines.append("Akses ke cabang ini tidak tersedia." if cid in denied else "Data cabang gagal diambil.")
            else:
                _append_top_products_block(lines, _list(branch, "products"))
    else:
        _append_top_products_block(lines, products)
        dist_rows = [
            (
                row.get("code"),
                row.get("name"),
                _company(b_row, b_row.get("company_id")),
                _qty(b_row.get("total_qty")),
                _value(b_row.get("total_revenue")),
            )
            for row in products
            for b_row in (row.get("by_branch") or [])
            if isinstance(b_row, dict)
        ]
        if dist_rows:
            lines.append("\n#### Distribusi per Cabang")
            _table(lines, ("SKU", "Produk", "Cabang", "Qty Terjual", "Omzet"), dist_rows)

    if data.get("company_errors") or data.get("unauthorized_companies"):
        lines.append("\nData sebagian cabang tidak tersedia.")
    return "\n".join(lines)


def format_report(tool, data) -> str | None:
    branches = data.get("multi_company_results") or {}
    if tool == "reconcile_bank_statement":
        if branches:
            return "\n\n".join(
                f"#### {_company(result, cid)}\n{format_pdf(result)}" for cid, result in branches.items()
            )
        return format_pdf(data)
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
        scope = _scope_title(targets)
        return _report(tool, data, scope)
    return _report(tool, data)

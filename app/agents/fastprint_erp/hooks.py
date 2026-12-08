"""FastPrint scope, uploaded bank statements, and tool presentation hooks."""

import re
from collections.abc import Collection, Mapping
from functools import partial

from langchain_core.messages import AIMessage, HumanMessage

from app.agents.fastprint_erp.branches import (
    COMPANY_NAME_MAP,
    format_scope_label,
    resolve_all_branch_company_ids,
    resolve_sticky_branch_from_history,
)
from app.agents.fastprint_erp.connector import DOCUMENT_NUMBER, HQ_COMPANIES, FastPrintConnectorV2, company_ids
from app.agents.fastprint_erp.entity_links import build_entity_links
from app.agents.fastprint_erp.followups import (
    build_fastprint_followups,
    build_hook_followup_context,
    make_followup_chip,
    sanitize_fastprint_followups,
)
from app.agents.fastprint_erp.formatters import (
    INCOMPLETE_TOTAL_NOTE, MULTI_BRANCH_INVENTORY_TOOLS, format_report, format_stock_by_company,
)
from app.agents.fastprint_erp.helpers import build_table_query_meta
from app.agents.fastprint_erp.sources import attachment_source
from app.agents.fastprint_erp.text_utils import (
    ATTACHMENT_MARKER,
    is_analytical_thinking_query,
    resolve_tool_record_count,
    strip_attachment_marker,
)
from app.core.config import settings
from app.core.context import get_current_erp_date
from app.framework.spec import PostToolResult, PreflightResult, PreRunResult, ToolDefinition

_CLARIFICATION = {"verification_status": "CLARIFICATION", "needs_clarification": True, "query_mode": "clarification"}
_PRODUCTION_NEED = re.compile(r"\b(?:(?:butuh|perlu|membutuhkan)\s+produksi|(?:harus|belum)\s+diproduksi)\b", re.I)
_ORDER_REFERENCE = re.compile(r"\b(?:pesanan|order|so)\b", re.I)
_PDF_INTENT = re.compile(
    r"\b(?:rekonsil(?:iasi)?|rekonseiliasi|rekon|reconcil(?:e|iation)?|rekening\s*koran|bank\s*statement|"
    r"cocok(?:kan|in)?|sesuai|klop|detail(?:nya)?|rincian(?:nya)?|tab(?:el|le)|bandingkan|"
    r"dokumen|penyebab|mutasi|selisih|audit|gl|salah\s*(?:pilih\s*rekening|kamar)|checksum|"
    r"belum\s+(?:dijurnal|dicatat|cocok)|pdf|lampiran|berkas)\b",
    re.IGNORECASE,
)
_PDF_CAPABILITY_QUERY = re.compile(
    r"\b(?:pdf|upload|unggah|lampir(?:kan|an)?|berkas|rekening\s*koran|bank\s*statement|"
    r"rekonsil(?:iasi)?|rekonseiliasi|rekon|reconcil(?:e|iation)?)\b",
    re.IGNORECASE,
)
_UNRELATED_PDF_DOMAIN = re.compile(
    r"\b(?:stok|stock|sku|warehouse|gudang|sales\s*order|shopee|tiktok|tokopedia|lazada|"
    r"laba\s+rugi|neraca|vendor\s*bill|tagihan\s+vendor|produk\s+terlaris)\b",
    re.IGNORECASE,
)
_DB_ONLY_RECON = re.compile(
    r"\b(?:tanpa\s+(?:file\s+)?(?:pdf|lampiran|berkas)|(?:hanya|cukup|khusus)\s+(?:dari\s+)?(?:database|db)|"
    r"(?:database|db)\s+(?:saja|sahaja))\b", re.I,
)
_BRANCH_SWITCH = re.compile(r"^(?:coba\s+)?(?:cek\s+)?(?:untuk|di|ke)\s+cabang\s+[a-z -]+[?.!]*$", re.I)
_REUSE_FILTERS = {"date_from", "date_to", "as_of_date", "status", "due_status", "search", "entry_number"}
_BALANCE_SHEET_HISTORY = re.compile(r"\b(?:neraca|balance\s+sheet|jurnal\s+tidak\s+seimbang|tidak\s+seimbang|aset|liabilitas|ekuitas)\b", re.I)
_UNBALANCED_FOLLOWUP = re.compile(r"\b(?:tidak\s+balance|unbalance(?:d)?|tidak\s+seimbang|selisih)\b", re.I)
_EXPLICIT_RECON = re.compile(r"\b(?:rekonsiliasi|rekening\s+koran|bank\s+recon|mutasi\s+bank|pdf)\b", re.I)


def _history(messages):
    result = []
    for item in messages or []:
        role = item.get("role") if isinstance(item, dict) else item.role
        content = item.get("content") if isinstance(item, dict) else item.content
        if role in {"user", "assistant"} and isinstance(content, str):
            result.append((HumanMessage if role == "user" else AIMessage)(content=content))
    return result


def resolve_requested_scope(query, user_context, session_context):
    query = strip_attachment_marker(query)
    named, all_branches = resolve_all_branch_company_ids(query)
    payload_id = user_context.get("company_id") or settings.DEFAULT_COMPANY_ID
    payload_ids = company_ids(user_context.get("company_ids"))
    raw_allowed = user_context.get("authorized_company_ids")
    allowed = company_ids(raw_allowed) if raw_allowed is not None else None
    document_number = bool(DOCUMENT_NUMBER.search(query))

    if all_branches:
        requested = company_ids(allowed) if allowed is not None else [payload_id]
        pinned = True
    elif named:
        requested = company_ids(named)
        pinned = True
    elif document_number and not payload_ids:
        hq = payload_id if payload_id in HQ_COMPANIES else settings.DEFAULT_COMPANY_ID
        choices = [hq, *(cid for cid in sorted(HQ_COMPANIES) if cid != hq)]
        if allowed is not None:
            choices = [cid for cid in choices if cid in allowed]
        requested = choices[:1] or [payload_id]
        pinned = False
    else:
        prior_ids = company_ids(session_context.get("payload_company_ids"))
        prior_id = session_context.get("payload_company_id")
        navbar_changed = (
            "payload_company_id" in session_context and payload_id != prior_id
        ) or (
            "payload_company_ids" in session_context and payload_ids != prior_ids
        )
        has_sticky_scope = bool(session_context.get("company_ids") or session_context.get("company_id"))

        if has_sticky_scope and not navbar_changed and not document_number:
            sticky_ids = company_ids(session_context.get("company_ids"))
            sticky_id = session_context.get("company_id")
            requested = sticky_ids or ([sticky_id] if type(sticky_id) is int and sticky_id > 0 else [])
            pinned = bool(session_context.get("branch_pinned"))
        elif payload_ids:
            requested = payload_ids
            pinned = False
        else:
            sticky = (session_context.get("company_id")
                      or resolve_sticky_branch_from_history(_history(user_context.get("history"))))
            if not sticky and not user_context.get("company_id_explicit") and allowed and payload_id not in allowed:
                payload_id = allowed[0]
            requested = [sticky or payload_id]
            pinned = False

    return company_ids(requested), pinned


async def fastprint_erp_preflight_hook(query: str, user_context: dict) -> PreflightResult:
    grants = user_context.get("authorized_company_ids")
    if grants:
        requested, _ = resolve_requested_scope(query, user_context, {})
        if set(requested).intersection(grants):
            return PreflightResult()
    return PreflightResult(
        allowed=False, status_code=403, detail="Anda tidak memiliki akses ke cabang yang diminta.",
    )


async def fastprint_branch_scope_pre_hook(query, user_context, session_context):
    requested, pinned = resolve_requested_scope(query, user_context, session_context)
    grants = user_context.get("authorized_company_ids")
    _, all_branches = resolve_all_branch_company_ids(strip_attachment_marker(query))
    if all_branches and grants is None:
        return PreRunResult(
            ui_metadata=_CLARIFICATION.copy(),
            short_circuit_answer="Daftar akses company belum tersedia. Sebutkan cabang yang ingin dicek.",
        )
    allowed = [cid for cid in requested if grants is None or cid in grants]
    if not allowed:
        return PreRunResult(
            ui_metadata={"verification_status": "ERROR"},
            short_circuit_answer="Anda tidak memiliki akses ke cabang yang diminta.",
        )
    denied = [cid for cid in requested if cid not in allowed]
    names = format_scope_label(requested, all_branches_requested=all_branches, missing_company_ids=denied)
    warnings = " Sebagian cabang yang diminta tidak dapat diakses." if denied else ""
    tool_context = {
        "branch_pinned": pinned, "scope_denied": denied,
        "all_branches_requested": all_branches, "requested_company_ids": requested,
    }
    branch_switch_note = ""
    if pinned and _BRANCH_SWITCH.fullmatch(query) and user_context.get("prior_tool_calls"):
        prior = {}
        for call in user_context["prior_tool_calls"]:
            prior.setdefault(call["name"], {k: v for k, v in call["args"].items() if k in _REUSE_FILTERS})
        tool_context.update(prior_branch_filters=prior, prior_branch_query=user_context.get("prior_user_query"))
        if prior:
            branch_switch_note = (
                f" Ini permintaan ganti cabang dari pertanyaan sebelumnya; panggil ulang alat yang sama "
                f"({', '.join(prior)}) dengan cakupan cabang baru tanpa memasukkan nama cabang ke parameter search."
            )
    bank_comparison = re.search(r"\bmutasi\s+cr\b", query, re.I) and re.search(r"\bmutasi\s+db\b", query, re.I)
    prior_names = {call.get("name") for call in (user_context.get("prior_tool_calls") or ())}
    recent_history_text = " ".join(
        msg.content for msg in _history(user_context.get("history"))[-4:]
        if isinstance(getattr(msg, "content", None), str)
    )
    in_balance_sheet_flow = (
        "get_balance_sheet" in prior_names
        or bool(_BALANCE_SHEET_HISTORY.search(recent_history_text))
    )
    balance_sheet_followup = (
        in_balance_sheet_flow
        and bool(_UNBALANCED_FOLLOWUP.search(query))
        and not bool(_EXPLICIT_RECON.search(query))
    )
    pinned_tools = (
        ("get_account_balance", "get_general_ledger")
        if bank_comparison
        else ("get_balance_sheet", "get_journal_entries")
        if balance_sheet_followup
        else ()
    )
    excluded_tools = ("get_bank_reconciliation_summary",) if balance_sheet_followup else ()
    balance_note = (
        " Konteks percakapan sebelumnya membahas Neraca (Balance Sheet). Pertanyaan lanjutan tentang data/jurnal yang "
        "'tidak balance' mengacu pada ketidakseimbangan Debit vs Kredit di Neraca/Jurnal — gunakan "
        "get_journal_entries(only_unbalanced=true, journal_name=...) atau get_balance_sheet, BUKAN rekonsiliasi bank."
        if balance_sheet_followup
        else ""
    )
    return PreRunResult(
        session_context={
            "company_id": allowed[0], "company_ids": allowed,
            "payload_company_id": user_context.get("company_id") or settings.DEFAULT_COMPANY_ID,
            "payload_company_ids": company_ids(user_context.get("company_ids")),
            "branch_pinned": pinned,
            "tool_context": tool_context,
        },
        prompt_context=f"Tanggal saat ini (WIB): {get_current_erp_date().isoformat()}. Cabang aktif: {names}.{warnings}{branch_switch_note}{balance_note}",
        pinned_tools=pinned_tools,
        excluded_tools=excluded_tools,
        ui_metadata={"company_id": allowed[0], "company_ids": allowed},
    )


async def fastprint_production_pre_hook(query, user_context, session_context):
    query = strip_attachment_marker(query)
    if _ORDER_REFERENCE.search(query) and _PRODUCTION_NEED.search(query):
        return PreRunResult(
            ui_metadata={"query_mode": "general"},
            short_circuit_answer=(
                "Saya belum bisa memastikan pesanan mana yang membutuhkan produksi. "
                "Data pesanan yang tersedia di chat ini hanya memuat status packing."
            ),
        )
    return PreRunResult()


def _pdf(item):
    if not isinstance(item, dict):
        return False
    ext = str(item.get("ext") or "").strip().casefold().lstrip(".")
    mime = str(item.get("mime_type") or "").strip().casefold()
    if ext == "pdf" or mime == "application/pdf":
        return True
    return any(
        str(item.get(key) or "").strip().casefold().endswith(".pdf")
        for key in ("filename", "file_path")
    )


def _is_default_attachment_prompt(query: str) -> bool:
    return query.casefold().rstrip(".") in {"", "mohon periksa dan bantu analisis berkas ini"}


def _attachment_references(item: dict) -> set[str]:
    return {
        str(value).strip().casefold()
        for value in (
            item.get("filename"),
            item.get("attachment_id"),
            str(item.get("file_path") or "").replace("\\", "/").rsplit("/", 1)[-1],
        )
        if value
    }


def _is_manual_text_recon(query: str, attachment: dict) -> bool:
    if re.search(r"\bmutasi\s+(?:cr|db)\s*(?:[:=]\s*|(?:rp\.?\s*)?\d)", query, re.I):
        return True
    if re.search(r"\bmutasi\s+cr\b", query, re.I) and re.search(r"\bmutasi\s+db\b", query, re.I):
        return True
    filename_numbers = {
        number for label in _attachment_references(attachment) for number in re.findall(r"\b\d{6,}\b", label)
    }
    account_numbers = re.findall(
        r"\b(?:rekening(?:\s+(?:koran|bank))?|bca|mandiri|norek)\b[^\d\n]{0,40}\b(\d{6,})\b",
        query, re.I,
    )
    return any(number not in filename_numbers for number in account_numbers)


def _select_pdf_attachment(query: str, current: list[dict], pdfs: list[dict], active_id: str | None) -> dict:
    """Pick newly uploaded PDF or filename-matched PDF from thread history, falling back to latest."""
    q_low = (query or "").strip().casefold()
    candidates = current or pdfs
    if q_low:
        for item in reversed(candidates):
            if any(ref in q_low for ref in _attachment_references(item)):
                return item
    if not current and active_id:
        for item in pdfs:
            if (item.get("attachment_id") or item.get("file_path")) == active_id:
                return item
    return candidates[-1]


def _extract_marker_pdf_names(query: str) -> list[str]:
    """Extract PDF filenames referenced in BFF '[Berkas Dilampirkan: ...]' text markers."""
    names: list[str] = []
    for match in ATTACHMENT_MARKER.finditer(query or ""):
        for part in match.group(1).split(","):
            cleaned = part.strip()
            if cleaned.casefold().endswith(".pdf"):
                names.append(cleaned)
    return names


def _no_pdf_capability_hint(query: str, *, has_bank_role: bool, has_ledger_role: bool = False) -> str:
    """Return role-aware guidance when the user asks about PDF reconciliation without an attachment."""
    if not query or not _PDF_CAPABILITY_QUERY.search(query):
        return ""
    if has_bank_role:
        alt_tools = (
            "get_account_balance dan get_general_ledger"
            if has_ledger_role
            else "get_account_balance dan get_bank_reconciliation_summary"
        )
        return (
            "Belum ada file PDF rekening koran pada percakapan ini. Pengguna memiliki izin akses bank: "
            "jika menanyakan cara atau dukungan unggah PDF, jelaskan bahwa FastPrint ERP mendukung unggah PDF "
            "rekening koran (BCA / Bank Mandiri) langsung di chat ini; jika pengguna memberikan teks mutasi tanpa PDF, "
            f"cocokkan lewat {alt_tools}."
        )
    ledger_rule = (
        "Jika pengguna meminta alternatif pengecekan mutasi ERP, Anda boleh menawarkan pemeriksaan jurnal/buku besar bila periode tersedia."
        if has_ledger_role
        else "Akun ini juga tidak memiliki izin buku besar (accounting.view_ledger); JANGAN menawarkan cek jurnal atau buku besar."
    )
    return (
        "Fitur unggah PDF rekening koran tersedia di FastPrint ERP (BCA / Bank Mandiri), "
        "namun akun pengguna saat ini belum memiliki izin akses bank (accounting.view_bank). "
        f"Jelaskan kekurangan izin tersebut secara langsung. {ledger_rule} "
        "DILARANG mengalihkan pertanyaan rekonsiliasi PDF ke alat domain lain seperti marketplace atau inventori."
    )


def _pdf_choices(payload, scope, grants, user_context=None):
    ctx = build_hook_followup_context(
        "",
        user_context if user_context is not None else ({"authorized_company_ids": grants} if grants is not None else {}),
        {"company_id": scope} if type(scope) is int else {},
    )
    chips = sanitize_fastprint_followups(payload.get("suggested_clarifications") or [], ctx)
    if chips or "detected_branches" in (payload.get("account_detection") or {}):
        return chips
    label = COMPANY_NAME_MAP.get(scope, f"cabang {scope}")
    suggestions = [
        make_followup_chip(
            f"Rekonsiliasi {label}",
            f"Rekonsiliasi rekening koran untuk cabang {label}",
            target_tool="reconcile_bank_statement",
            company_ids=(scope,) if type(scope) is int else (),
        )
    ]
    if len(grants or ()) > 1:
        suggestions.append(
            make_followup_chip(
                "Semua cabang",
                "Rekonsiliasi rekening koran untuk semua cabang",
                target_tool="reconcile_bank_statement",
                multi_company=True,
            )
        )
    return sanitize_fastprint_followups(suggestions, ctx)


async def fastprint_attachment_pre_hook(query, user_context, session_context, *, connector: FastPrintConnectorV2):
    attachments = user_context.get("attachments") or []
    current = [item for item in attachments if _pdf(item)]
    instruction = strip_attachment_marker(query)
    inspect = bool(current and _is_default_attachment_prompt(instruction))
    pdf_intent = bool(_PDF_INTENT.search(instruction))
    explicit_pdf = bool(re.search(r"\b(?:pdf|lampiran|berkas)\b", instruction, re.I))
    unrelated = bool(_UNRELATED_PDF_DOMAIN.search(instruction)) and not explicit_pdf
    marker_pdf_names = _extract_marker_pdf_names(query)
    attached_pdf_action = inspect or bool(current and not unrelated)
    excluded = ("reconcile_bank_statement",)
    if user_context.get("attachments_trusted") is not True:
        if attached_pdf_action or marker_pdf_names:
            return PreRunResult(
                short_circuit_answer="Unggah rekening koran melalui chat ERP untuk memeriksanya.",
                ui_metadata={"verification_status": "ERROR"},
                excluded_tools=excluded,
            )
        return PreRunResult(
            excluded_tools=excluded,
            prompt_context=_no_pdf_capability_hint(query, has_bank_role=False, has_ledger_role=False),
        )
    roles = user_context.get("user_roles")
    has_bank_role = bool(roles and {"accounting.view_bank", "admin"}.intersection(roles))
    has_ledger_role = bool(roles and {"accounting.view_ledger", "admin"}.intersection(roles))
    if not has_bank_role:
        if attached_pdf_action or marker_pdf_names:
            return PreRunResult(
                short_circuit_answer="Anda tidak memiliki izin akses bank (accounting.view_bank) untuk memeriksa rekening koran.",
                ui_metadata={"verification_status": "ERROR", "detected_domain": "accounting"},
                excluded_tools=excluded,
            )
        return PreRunResult(
            excluded_tools=excluded,
            prompt_context=_no_pdf_capability_hint(query, has_bank_role=False, has_ledger_role=has_ledger_role),
        )
    files = {}
    for item in (
        *(session_context.get("thread_attachments") or []),
        *(user_context.get("thread_attachments") or []), *attachments,
    ):
        if _pdf(item):
            identifier = item.get("attachment_id") or item.get("file_path")
            if identifier:
                files[identifier] = item
    pdfs = list(files.values())[-50:]
    updates = {"thread_attachments": pdfs}
    if marker_pdf_names and not current:
        known_names = {ref for item in pdfs for ref in _attachment_references(item)}
        if not pdfs or not any(name.casefold() in known_names for name in marker_pdf_names):
            missing_label = ", ".join(marker_pdf_names)
            return PreRunResult(
                session_context=updates,
                short_circuit_answer=(
                    f"File PDF rekening koran ({missing_label}) belum diterima atau tidak ditemukan pada percakapan ini. "
                    "Silakan lampirkan ulang file PDF melalui tombol lampiran lalu kirim kembali."
                ),
                ui_metadata={"verification_status": "ERROR", "detected_domain": "accounting"},
                excluded_tools=excluded,
            )
    if not pdfs:
        return PreRunResult(
            session_context=updates,
            excluded_tools=excluded,
            prompt_context=_no_pdf_capability_hint(query, has_bank_role=True, has_ledger_role=has_ledger_role),
        )
    attachment = _select_pdf_attachment(query, current, pdfs, session_context.get("active_bank_statement_id"))
    attachment_key = attachment.get("attachment_id") or attachment.get("file_path")
    tool_context = {**session_context.get("tool_context", {}), "bank_statement_attachment": attachment}
    updates["tool_context"] = tool_context
    if _DB_ONLY_RECON.search(instruction):
        return PreRunResult(session_context=updates, excluded_tools=excluded)
    if marker_pdf_names and _is_default_attachment_prompt(instruction):
        inspect = True
    if not inspect:
        if not (current or marker_pdf_names or explicit_pdf) and _is_manual_text_recon(instruction, attachment):
            return PreRunResult(session_context=updates, excluded_tools=excluded)
        previous_answer = next(
            (message.content for message in reversed(_history(user_context.get("history")))
             if isinstance(message, AIMessage)),
            "",
        )
        pdf_continuation = (
            "### Rekening Koran " in previous_answer
            or "Pilih cakupan cabang untuk mencocokkan mutasi dengan buku besar ERP." in previous_answer
        )
        if marker_pdf_names or (not unrelated and (current or pdf_intent or pdf_continuation)):
            updates["active_bank_statement_id"] = attachment_key
            label = attachment.get("filename") or "rekening.pdf"
            return PreRunResult(
                session_context=updates, pinned_tools=("reconcile_bank_statement",),
                excluded_tools=("get_bank_reconciliation_summary",),
                prompt_context=(
                    f"PDF rekening koran aktif ({label}). WAJIB panggil reconcile_bank_statement "
                    "dengan mode reconcile. JANGAN panggil get_bank_reconciliation_summary. "
                    "Kosongkan pdf_path dan attachment_id karena sistem mengisinya dari lampiran."
                ),
            )
        return PreRunResult(session_context=updates, excluded_tools=excluded if unrelated else ())

    company_id = session_context.get("company_id")
    grants = user_context.get("authorized_company_ids")
    if (
        type(company_id) is not int
        or company_id < 1
        or not isinstance(grants, Collection)
        or isinstance(grants, (str, bytes, bytearray, Mapping))
        or any(type(value) is not int or value < 1 for value in grants)
        or company_id not in grants
    ):
        return PreRunResult(
            short_circuit_answer="Anda tidak memiliki akses ke cabang untuk memeriksa rekening koran.",
            ui_metadata={"verification_status": "ERROR"},
            excluded_tools=excluded,
        )
    updates["active_bank_statement_id"] = attachment_key
    result = await connector.execute_tool("reconcile_bank_statement", {"mode": "inspect"}, {
        **user_context, **tool_context, "company_id": company_id, "company_ids": [company_id], "query": query,
    })
    if result.get("error"):
        return PreRunResult(
            session_context=updates, short_circuit_answer=result["error"], ui_metadata={"verification_status": "ERROR"},
        )
    return PreRunResult(
        session_context=updates,
        short_circuit_answer=format_report("reconcile_bank_statement", {**result, "mode": "inspect"}),
        ui_metadata={
            **_CLARIFICATION,
            "detected_domain": "accounting",
            "sources": [attachment_source(attachment.get("filename"), company_id)],
            "suggested_followups": _pdf_choices(
                result, company_id, user_context.get("authorized_company_ids"), user_context,
            ),
        },
    )


def attachment_hook_for(connector):
    return partial(fastprint_attachment_pre_hook, connector=connector)


async def fastprint_post_tool_hook(
    query: str, tool: ToolDefinition, args: dict, result: dict, user_context: dict, session_context: dict,
) -> PostToolResult:
    if result.get("error") == "DUPLICATE_DOCUMENT_BRANCHES":
        number = result["entry_number"]
        branches = [COMPANY_NAME_MAP.get(cid, f"Cabang {cid}") for cid in result["matching_company_ids"]]
        raw_chips = [
            make_followup_chip(
                branch,
                f"Cek jurnal {number} di cabang {branch}",
                target_tool="get_journal_entries",
                company_ids=(cid,) if type(cid) is int else (),
                entities=(number,),
            )
            for cid, branch in zip(result["matching_company_ids"], branches, strict=False)
        ]
        ctx = build_hook_followup_context(
            query, user_context, session_context, tool_name=tool.name, args=args, result=result,
        )
        chips = sanitize_fastprint_followups(raw_chips, ctx)
        return PostToolResult(
            {**_CLARIFICATION, "suggested_followups": chips},
            f"Jurnal `{number}` ditemukan di {', '.join(branches)}. Pilih cabang untuk melihat detailnya.",
        )
    if tool.name == "reconcile_bank_statement" and (
        result.get("status") == "ACCOUNT_OUTSIDE_SCOPE" or result.get("cross_company_restricted")
    ):
        return PostToolResult(
            {"verification_status": "EMPTY", "entity_links": []},
            format_report(tool.name, result),
        )
    if result.get("cross_company_restricted"):
        found_name = result["found_company_name"]
        orig_name = result["original_company_name"]
        menu = result.get("erp_menu") or "Menu Terkait"
        doc = result.get("document_identifier") or ""
        doc_str = f" `{doc}`" if doc else ""
        msg = (
            f"### Dokumen Ditemukan di Cabang Lain (Akses Terbatas)\n\n"
            f"Dokumen/data transaksi{doc_str} tidak ditemukan pada cabang **{orig_name}**.\n\n"
            f"Namun, data tersebut tercatat berada di:\n"
            f"- **Perusahaan / Cabang**: **{found_name}**\n"
            f"- **Menu ERP**: **{menu}**\n\n"
            f"> **Pemberitahuan Hak Akses**:\n"
            f"> Akun ERP Anda belum memiliki hak akses untuk cabang {found_name}. "
            f"Hubungi administrator ERP bila memerlukan akses cabang ini.\n"
            f"> Sesuai kebijakan keamanan ERP, rincian transaksi dan tautan redirect langsung tidak dapat ditampilkan."
        )
        return PostToolResult(
            {
                "verification_status": "EMPTY",
                "entity_links": [],
                "company_id": result["original_company_id"],
                "cross_company_match": {
                    "original_company_id": result["original_company_id"],
                    "found_company_id": result["found_company_id"],
                    "is_authorized": False,
                },
            },
            msg,
        )
    stock_report = result.get("stock_company_report")
    if result.get("error") and not stock_report:
        return PostToolResult({"verification_status": "ERROR", "error_message": result["error"]})
    cid = result.get("company_id") or session_context.get("company_id")
    scope = result.get("company_ids") or ([cid] if cid else None)
    filters = {key: value for key, value in result.get("_query_params", args).items() if key not in {
        "company_id", "company_ids", "pdf_path", "attachment_id", "confirm",
    }}
    if result.get("entry_number"):
        filters.update(entry_number=result["entry_number"], search=result["entry_number"])
    tool_caps = dict(getattr(tool, "capabilities", None) or {})
    state = {
        "detected_tool": tool.name, "detected_domain": tool.domain, "tool_result": result,
        "extracted_params": filters, "company_id": cid, "company_ids": scope,
        "authorized_company_ids": user_context.get("authorized_company_ids"),
        "is_multi_company": bool(result.get("is_multi_company")), "verification_status": "VALID",
        "multi_company_results": result.get("multi_company_results"),
        "tool_capabilities": tool_caps,
    }
    payloads = (result.get("multi_company_results") or {}).values()
    count = (
        resolve_tool_record_count(result, capabilities=tool_caps)
        or sum(resolve_tool_record_count(row, capabilities=tool_caps) for row in payloads)
    )
    if tool.name == "reconcile_bank_statement":
        count = (result.get("statement_meta") or {}).get("total_rows") or count
    elif tool.name == "get_bank_reconciliation_summary" and result.get("statement_found") is False:
        count = 0
    metadata = {
        "company_id": cid, "company_ids": scope,
        "verification_status": "VALID" if count else "EMPTY",
        "error_message": None,
        "query_mode": "live_erp" if tool.domain != "knowledge" else "vector_rag",
        "entity_links": build_entity_links(state), "table_query_meta": build_table_query_meta(state),
    }
    if (tool.name == "reconcile_bank_statement" and result.get("mode") == "reconcile"
            and result.get("status") != "ACCOUNT_OUTSIDE_SCOPE" and not result.get("cross_company_restricted")
            and not result.get("unauthorized_companies") and not result.get("company_errors")
            and not result.get("partial_scope")):
        attachment = (session_context.get("tool_context") or {}).get("bank_statement_attachment") or {}
        attachment_id = attachment.get("attachment_id") if isinstance(attachment, dict) else None
        if isinstance(attachment_id, str) and re.fullmatch(r"[0-9a-f]{12}", attachment_id) and cid:
            params = {key: filters[key] for key in ("account_codes", "include_cross_check", "window_days", "mdr_rate")
                      if key in filters}
            metadata["table_query_meta"] = {
                "export_mode": "reconciliation_working_paper",
                "export_endpoint": "/aiassistant/reconciliation-export/",
                "attachment_id": attachment_id, "company_id": cid, "company_ids": scope, "params": params,
            }
            if result.get("recommended_adjustments"):
                metadata["table_query_meta"]["create_journal_url"] = "/accounting/journal_entries_add"
    if stock_report:
        answer, status = format_stock_by_company(result)
        metadata["verification_status"] = status
        followups = build_fastprint_followups(
            query, tool.name, args, result, user_context, session_context, entity_links=metadata["entity_links"],
        )
        if followups:
            metadata["suggested_followups"] = followups
        return PostToolResult(metadata, answer)
    if tool.name == "reconcile_bank_statement" and result.get("mode") == "inspect":
        metadata.update(_CLARIFICATION)
        metadata["suggested_followups"] = _pdf_choices(
            result, cid, user_context.get("authorized_company_ids"), user_context,
        )
    analytical = is_analytical_thinking_query(query)
    sales_matrix = tool.name == "get_sales_summary" and bool(
        re.search(r"\bcabang\s*\|\s*(?:jan|feb|mar|apr|mei|jun|jul|agu|sep|okt|nov|des)", query, re.I)
    )
    unbalanced = tool.name == "get_balance_sheet" and re.search(r"tidak (?:seimbang|balance)|unbalanced", query, re.I)
    pdf = tool.name == "reconcile_bank_statement"
    answer = format_report(tool.name, result)
    deterministic_inventory_report = tool.name in MULTI_BRANCH_INVENTORY_TOOLS and result.get("is_multi_company")
    if result.get("cross_company_found"):
        orig_name = result.get("original_company_name") or f"Cabang {result.get('original_company_id')}"
        found_name = result.get("found_company_name") or f"Cabang {result.get('found_company_id')}"
        doc = result.get("document_identifier") or ""
        doc_str = f" `{doc}`" if doc else ""
        prefix = (
            f"Dokumen/transaksi{doc_str} tidak ditemukan pada cabang **{orig_name}**, "
            f"tetapi berhasil ditemukan pada cabang **{found_name}** (cabang aktif terverifikasi):\n\n"
        )
        answer = prefix + (answer or "")
    recon = tool.name in {"reconcile_bank_statement", "get_bank_reconciliation_summary"}
    incomplete = bool(answer and answer.endswith(INCOMPLETE_TOTAL_NOTE))
    recon_analytical_ok = (
        recon and analytical and result.get("mode") != "inspect"
        and (not pdf or (isinstance(result.get("llm_digest"), dict) and bool(result["llm_digest"])
                         and isinstance(result.get("checksum_gate"), dict)
                         and result["checksum_gate"].get("passed") is True))
        and result.get("status") != "ACCOUNT_OUTSIDE_SCOPE"
        and not result.get("cross_company_restricted") and not result.get("partial_scope")
        and not result.get("unauthorized_companies") and not incomplete
    )
    if recon_analytical_ok or (
        not deterministic_inventory_report and not recon and (analytical or sales_matrix)
        and not (unbalanced or pdf or incomplete)
    ):
        answer = None
    if "suggested_followups" not in metadata:
        followups = build_fastprint_followups(
            query, tool.name, args, result, user_context, session_context, entity_links=metadata["entity_links"],
        )
        if followups:
            metadata["suggested_followups"] = followups
    return PostToolResult(metadata, answer)

"""Request-scoped FastPrint ERP tool dispatch for the V2 agent."""

import asyncio
import json
import logging
import re

from app.agents.fastprint_erp.branches import (
    COMPANY_NAME_MAP,
    LOCATION_STOP_WORDS,
    format_scope_label,
    get_tool_erp_menu,
    resolve_all_branch_company_ids,
    strip_company_scope_keywords,
)
from app.agents.fastprint_erp.catalog import FASTPRINT_TOOL_NAMES
from app.agents.fastprint_erp.django_client import (
    DjangoCoreClient,
    DjangoCoreClientError,
    DjangoPermissionError,
    aclose_shared_django_client,
)
from app.agents.fastprint_erp.helpers import (
    match_marketplace_accounts,
    resolve_and_execute_gl_category,
    resolve_relative_dates,
)
from app.agents.fastprint_erp.catalog import TOOL_DOMAIN_MAP
from app.agents.fastprint_erp.text_utils import (
    clean_product_identifier,
    resolve_tool_record_count,
    strip_attachment_marker,
)
from app.connectors.fastprint import FastPrintConnector
from app.core.config import settings
from app.framework.spec import KNOWLEDGE_TOOL_NAME

logger = logging.getLogger(__name__)

_COMPANY_SCOPE_TERM = re.compile(r"\b(?:cabang|branch(?:es)?|compan(?:y|ies)|perusahaan|toko)\b", re.I)
_BROAD_SCOPE_TERM = re.compile(r"\b(?:se(?:mua|luruh|tiap)|tiap|lintas|masing-masing|all|every)\b", re.I)
_LOCATION_TERM = r"(?:gudang|lokasi|rak|warehouse|location)"
_ALL_LOCATIONS = re.compile(
    rf"\b(?:semua|seluruh|setiap|all|tanpa\s+filter)\s+{_LOCATION_TERM}\b", re.I
)
_LOCATION_ID = {
    "warehouse_id": r"(?:warehouse_id|(?:id\s+)?gudang)",
    "location_id": r"(?:location_id|(?:id\s+)?(?:lokasi|rak))",
}


def _location_mention(query: str, label: str):
    return re.search(rf"\b({_LOCATION_TERM})\s+[\"']?{re.escape(label)}(?!\w)", query, re.I)

HQ_COMPANIES = {1, 3}
DOCUMENT_NUMBER = re.compile(r"\b(?:[A-Za-z0-9_-]+/)+\d{4}/\d+\b")
SALES_PROBE_TOOLS = {"get_contacts", "get_sales_orders", "get_top_selling_products", "get_customer_analytics", "get_customer_product_recommendations"}
NATIVE_MULTI_TOOLS = {
    "get_contacts", "get_sales_orders", "get_sales_summary", "get_top_selling_products",
    "get_inventory_velocity_forecast", "get_price_history", "reconcile_bank_statement",
    "get_customer_analytics", "get_customer_product_recommendations", "get_frequently_bought_out_of_stock",
    "get_branch_rebalancing_suggestions", "get_stockout_recurrence", "simulate_promo_stock",
}
_PRODUCT_TOOLS = {
    "get_product_info", "get_stock_level", "get_stock_history", "get_price_history",
    "get_product_mapping_status", "get_price_comparison",
}
# Legacy fallbacks for unmigrated tools until Phase 4 domain backfill
_RELATIVE_DATE_TOOLS = {
    "get_journal_entries", "get_vendor_bills", "get_profit_and_loss",
    "get_bank_reconciliation_summary", "get_sales_summary", "get_fee_and_escrow_anomalies",
    "get_customer_analytics", "get_frequently_bought_out_of_stock",
}
_DOCUMENT_PROBE_TOOLS = {
    "get_journal_entries", "get_vendor_bills",
    "get_sales_orders", "get_sales_order_detail", "get_purchase_orders",
    "get_purchase_order_detail", "get_transfers",
}
_RELATIVE_PERIOD = re.compile(r"\b(?:bulan (?:lalu|kemarin|ini)|\d+\s+bulan\s+terakhir|hari ini|kemarin|minggu ini)\b", re.I)
_GENERIC_BANK_CASH_TERMS = {
    "kas", "cash", "bank", "bca", "mandiri", "bri", "bni", "cimb", "danamon", "permata",
    "kas kecil", "petty cash", "uang kas", "bank bca", "bank mandiri", "bank bri", "bank bni",
    "bank and cash", "kas dan bank", "bank dan kas",
}
_CASH_ALIAS_RE = re.compile(r"\b(?:kas\s+kecil|petty\s+cash|uang\s+kas)\b", re.I)
_COMBINED_BANK_CASH_RE = re.compile(r"\b(?:bca|mandiri|bri|bni|bank)\b.*\b(?:kas|cash)\b|\b(?:kas|cash)\b.*\b(?:bca|mandiri|bri|bni|bank)\b", re.I)
_ACCOUNT_NUMBER_RE = re.compile(r"\b\d{6,}\b")
_GENERIC_UNPAID_SEARCH_RE = re.compile(
    r"^(?:faktur|tagihan|bill|unpaid|belum\s+(?:di\s*bayar|lunas)|(?:invoice|faktur|tagihan)\s+(?:yang\s+)?belum\s+(?:di\s*bayar|lunas))$",
    re.I,
)
_PER_BRANCH_TOP_RE = re.compile(
    r"\b(?:masing[- ]masing|tiap|setiap)\s+(?:cabang|compan(?:y|ies)|toko|branch)\b|\bper\s+(?:cabang|compan(?:y|ies)|toko|branch)\b",
    re.I,
)
_BRANCH_DIST_TOP_RE = re.compile(
    r"\b(?:rincian|distribusi|breakdown|sebaran|kontribusi|detail)\b.*\b(?:per\s+cabang|tiap\s+cabang|masing[- ]masing\s+cabang|cabang)\b"
    r"|\b(?:beserta|dengan)\b.*\b(?:per\s+cabang|distribusi\s+cabang|rincian\s+cabang)\b",
    re.I,
)


def _resolve_top_products_mode(query: str, args: dict) -> tuple[bool, bool]:
    raw_group_by = args.pop("group_by", None)
    wants_dist = bool(args.get("include_branch_breakdown")) or bool(query and _BRANCH_DIST_TOP_RE.search(query))
    if raw_group_by == "per_branch":
        args.pop("include_branch_breakdown", None)
        return True, False
    per_branch = raw_group_by is None and not wants_dist and bool(query and _PER_BRANCH_TOP_RE.search(query))
    if per_branch:
        args.pop("include_branch_breakdown", None)
        return True, False
    if wants_dist:
        args["include_branch_breakdown"] = True
    return False, wants_dist


def _is_specific_account_search(search: str, query: str) -> bool:
    clean = " ".join(search.strip().casefold().split())
    if not clean or clean in _GENERIC_BANK_CASH_TERMS:
        return False
    if _ACCOUNT_NUMBER_RE.search(clean):
        return True
    if re.search(r"\b(?:bca|mandiri|bri|bni)\b", clean, re.I) and len(clean.split()) > 1:
        return True
    if re.search(r"\b(?:bca|mandiri|bri|bni)\b", query or "", re.I) or _ACCOUNT_NUMBER_RE.search(query or ""):
        return True
    return False


def company_ids(values) -> list[int]:
    return list(dict.fromkeys(value for value in (values or []) if type(value) is int and value > 0))


def _denied() -> dict:
    return {"error": "Anda tidak memiliki akses ke cabang yang diminta.", "status_code": 403}


class FastPrintConnectorV2(FastPrintConnector):
    def __init__(self, client: DjangoCoreClient | None = None, tool_provider=None):
        super().__init__(
            name="fastprint_erp",
            client=client if client is not None else DjangoCoreClient(
                require_user_token=settings.is_strict_user_token_required(),
            ),
        )
        self._owned_client = client is None
        self._tool_provider = tool_provider

    def get_supported_tools(self) -> list[str]:
        if self._tool_provider is not None:
            provider_names = [tool.name for tool in self._tool_provider.get_tools()]
            if getattr(self._tool_provider, "has_synced", False):
                return list(dict.fromkeys([*provider_names, KNOWLEDGE_TOOL_NAME]))
            return list(dict.fromkeys([*FASTPRINT_TOOL_NAMES, *provider_names, KNOWLEDGE_TOOL_NAME]))
        return [*FASTPRINT_TOOL_NAMES, KNOWLEDGE_TOOL_NAME]

    async def aclose(self) -> None:
        if self._owned_client:
            await self.client.aclose()
            await aclose_shared_django_client()
        if self._tool_provider is not None and hasattr(self._tool_provider, "aclose"):
            await self._tool_provider.aclose()

    def _resolve_tool_domain(self, tool_name: str, fallback: str | None = None) -> str | None:
        provider_domain = (
            self._tool_provider.get_tool_domain(tool_name)
            if self._tool_provider is not None
            else None
        )
        return provider_domain or fallback or TOOL_DOMAIN_MAP.get(tool_name)

    async def execute_tool(self, tool_name: str, params: dict, context: dict | None = None) -> dict:
        ctx = context or {}
        token = ctx.get("user_token")
        if settings.is_strict_user_token_required() and (not isinstance(token, str) or not token.strip()):
            return {"error": "Token pengguna diperlukan.", "status_code": 401}
        grants = ctx.get("authorized_company_ids")
        allowed = company_ids(grants)
        primary = ctx.get("company_id", settings.DEFAULT_COMPANY_ID)
        requested = company_ids(ctx.get("company_ids") or [primary])
        targets = [cid for cid in requested if grants is None or cid in allowed]
        if not targets:
            return _denied()
        blocked = company_ids([
            *(ctx.get("scope_denied") or []), *(cid for cid in requested if cid not in targets),
        ])

        tool_meta = self._tool_provider.get_tool(tool_name) if self._tool_provider is not None else None
        tool_caps = (getattr(tool_meta, "capabilities", None) if tool_meta is not None else None) or ctx.get("_tool_capabilities") or {}
        tool_domain = self._resolve_tool_domain(tool_name, ctx.get("_tool_domain"))
        if tool_name not in self.get_supported_tools() and not tool_domain:
            return {"error": "Tool FastPrint tidak tersedia."}
        args = {key: value for key, value in params.items() if value is not None and key not in {
            "company_id", "company_ids", "authorized_company_ids", "confirm", "user_token", "auth_token",
            "pdf_path", "attachment_id", "display_filename",
        }}
        codes = [args.get("account_code"), *(args.get("account_codes") or [])]
        if any(code and not re.search(r"\d", str(code)) for code in codes):
            return {
                "error": (
                    "Kode COA tidak valid. Kosongkan account_code untuk resolusi otomatis "
                    "atau cari lewat get_account_balance agar mendapat kode COA ERP sebenarnya."
                ),
            }

        if tool_name == "reconcile_bank_statement":
            attachment = ctx.get("bank_statement_attachment") or {}
            if not (attachment.get("file_path") or attachment.get("attachment_id")):
                return {"error": "Lampirkan PDF rekening koran terlebih dahulu."}
            for source, target in (("file_path", "pdf_path"), ("attachment_id", "attachment_id"),
                                   ("filename", "display_filename")):
                if attachment.get(source):
                    args[target] = attachment[source]

        query = str(ctx.get("query") or "")
        prior_filters = (ctx.get("prior_branch_filters") or {}).get(tool_name, {})
        if prior_filters:
            args.update(prior_filters)
        if ctx.get("prior_branch_query") and isinstance(args.get("search"), str):
            if not strip_company_scope_keywords(args["search"]):
                args.pop("search", None)
        period_query = ctx.get("prior_branch_query") or query
        if _RELATIVE_PERIOD.search(period_query) or ctx.get("prior_branch_query"):
            start, end = resolve_relative_dates(period_query)
            if start and (tool_caps.get("supports_relative_dates") or tool_name in _RELATIVE_DATE_TOOLS):
                period_compare_auto = (
                    tool_name == "get_customer_analytics"
                    and args.get("mode") == "period_comparison"
                    and args.get("compare_months")
                    and not args.get("compare_date_from")
                    and not args.get("compare_date_to")
                )
                if not period_compare_auto:
                    date_fields = tool_caps.get("date_fields") or []
                    if date_fields == ["as_of_date"]:
                        args["as_of_date"] = end or start
                    else:
                        start_key = date_fields[0] if len(date_fields) >= 1 else "date_from"
                        end_key = date_fields[1] if len(date_fields) >= 2 else "date_to"
                        args[start_key] = start
                        if end:
                            args[end_key] = end
            elif start and tool_name == "get_balance_sheet":
                args["as_of_date"] = end or start
        if tool_name == "get_journal_entries" and args.get("status") == "posted":
            args["status"] = "post"
        if tool_name == "get_journal_entries" and args.get("status") == "unpaid":
            raw_je_search = str(args.get("search") or "").strip()
            if raw_je_search and _GENERIC_UNPAID_SEARCH_RE.fullmatch(raw_je_search):
                args.pop("search", None)
        named_branches, all_branches = resolve_all_branch_company_ids(strip_attachment_marker(query))
        branch_pinned = bool(ctx.get("branch_pinned") or named_branches)
        if tool_name == "reconcile_bank_statement":
            active = primary if primary in targets else targets[0]
            if args.get("mode") == "inspect":
                targets = [active]
                if allowed:
                    args["authorized_company_ids"] = allowed
            elif not branch_pinned and len(allowed) > 1:
                targets = [active, *(cid for cid in allowed if cid != active)]
            args["consolidate_branches"] = len(targets) > 1
        scope_phrase = str(args.pop("all_companies_phrase", "")).strip()
        if (
            tool_name == "get_stock_level" and not (ctx.get("branch_pinned") or named_branches)
            and _COMPANY_SCOPE_TERM.search(scope_phrase) and _BROAD_SCOPE_TERM.search(scope_phrase)
            and not _ALL_LOCATIONS.search(scope_phrase)
            and re.search(rf"(?<!\w){re.escape(scope_phrase)}(?!\w)", query, re.I)
        ):
            if not allowed:
                return {"error": "Daftar akses company belum tersedia. Sebutkan cabang yang ingin dicek."}
            targets = allowed
            all_branches = True

        all_branches = all_branches or ctx.get("all_branches_requested") is True

        def with_scope(result, scope):
            requested_scope = scope
            if tool_name == "reconcile_bank_statement" and not branch_pinned:
                evaluated = set(company_ids(result.get("erp_company_ids")))
                scope = [cid for cid in scope if cid in evaluated] or scope
            denied = company_ids([*blocked, *(result.get("unauthorized_companies") or [])])
            errors = result.get("company_errors") or {}
            missing = [
                cid for cid in scope
                if result.get("error") or cid in errors or str(cid) in errors
            ]
            actual = result.get("company_ids") if tool_name != "reconcile_bank_statement" else None
            if isinstance(actual, list):
                returned_ids = set(company_ids(actual))
                missing.extend(cid for cid in scope if cid not in returned_ids)
            missing = company_ids([*denied, *missing])
            return {
                **result,
                "company_name": format_scope_label(
                    scope, all_branches_requested=all_branches, missing_company_ids=missing,
                ),
                "company_ids": scope,
                "requested_company_ids": company_ids([
                    *(ctx.get("requested_company_ids") or requested_scope), *blocked,
                ]),
                "all_branches_requested": all_branches,
                "unauthorized_companies": denied,
                "missing_company_ids": missing,
            }

        stock_lookup = tool_name == "get_stock_level" and bool(
            any(args.get(key) for key in ("code", "codes", "sku", "search", "product_code", "product_id", "product_ids"))
        )
        stock_report = stock_lookup and (all_branches or len(targets) > 1 or bool(blocked))
        if stock_lookup and query and (stock_report or _ALL_LOCATIONS.search(query)):
            location = str(args.pop("location_name", "")).strip()
            if (
                location and not _ALL_LOCATIONS.search(query)
                and _location_mention(query, location)
            ):
                args["location_name"] = location
            for key, prefix in _LOCATION_ID.items():
                value = args.pop(key, None)
                if value and not _ALL_LOCATIONS.search(query) and re.search(
                    rf"\b{prefix}(?:\s*[:=]\s*|\s+){re.escape(str(value))}\b", query, re.I
                ):
                    if len(targets) > 1:
                        return {"error": "Sebutkan nama gudang atau lokasi untuk pengecekan lintas cabang."}
                    args[key] = value

        auto_probe = len(targets) == 1 and targets[0] in HQ_COMPANIES and not (
            ctx.get("branch_pinned") or named_branches or all_branches
        )
        can_probe = auto_probe and any(cid not in HQ_COMPANIES for cid in allowed)
        marketplace = tool_domain == "marketplace"

        exact = DOCUMENT_NUMBER.search(query) if tool_name == "get_journal_entries" else None
        if exact:
            args.update(entry_number=exact[0], search=exact[0], offset=0)
            if can_probe:
                targets = list(dict.fromkeys([*targets, *allowed]))

        if can_probe and marketplace:
            targets = list(dict.fromkeys([*targets, *allowed]))

        async def run_one(cid, scoped_ids=()):
            scoped = {**args, "company_id": cid}
            if scoped_ids:
                scoped["company_ids"] = list(scoped_ids)
            elif tool_name in {"get_bank_reconciliation_summary", "reconcile_bank_statement"}:
                scoped["consolidate_branches"] = False
            try:
                result = await self._execute_one(
                    tool_name, scoped, token, cid, query,
                    fallback_domain=tool_domain, tool_caps=tool_caps,
                )
            except DjangoPermissionError:
                result = _denied()
            except DjangoCoreClientError as exc:
                details = exc.details
                if stock_lookup and isinstance(details, str):
                    try:
                        details = json.loads(details)
                    except ValueError:
                        details = None
                error = details.get("error") if isinstance(details, dict) else None
                if stock_lookup and isinstance(error, dict) and error.get("code") == "PRODUCT_NOT_FOUND":
                    result = {"mode": "batch", "products": []}
                else:
                    result = _denied() if exc.status_code == 403 else {
                        "error": "ERP tidak dapat mengambil data untuk cabang ini.", "status_code": exc.status_code,
                    }
            if stock_report:
                logger.info(
                    "Stock lookup request_id=%s company_id=%s scope=%s denied=%s warehouse_id=%s location_id=%s outcome=%s",
                    ctx.get("request_id"), cid, targets, blocked, scoped.get("warehouse_id"), scoped.get("location_id"),
                    result.get("status_code") or ("error" if result.get("error") else "success")
                    if isinstance(result, dict) else "invalid_response",
                )
            if isinstance(result, list):
                result = {"results": result}
            if not isinstance(result, dict):
                return {"error": "Format respons ERP tidak didukung."}
            if exact and not result.get("error"):
                result = self._exact_journal(result, exact[0])
            company_name = result.get("company_name") or COMPANY_NAME_MAP.get(cid)
            return {
                **result, "company_id": cid, "company_name": company_name,
                "_query_params": {key: value for key, value in scoped.items() if key not in {
                    "pdf_path", "attachment_id", "company_id", "company_ids", "authorized_company_ids",
                }},
            }

        per_branch = False
        wants_dist = False
        if tool_name == "get_top_selling_products":
            per_branch, wants_dist = _resolve_top_products_mode(query, args)

        native = (
            marketplace
            or tool_caps.get("multi_company_mode") == "native"
            or tool_name in NATIVE_MULTI_TOOLS
            or (tool_name == "get_bank_reconciliation_summary" and args.get("consolidate_branches"))
        )
        if tool_caps.get("multi_company_mode") == "single" and not native and len(targets) > 1:
            targets = [primary if primary in targets else targets[0]]

        gl_code_probe = False
        if len(targets) == 1 and not stock_report:
            first = await run_one(targets[0])
            empty = not first.get("error") and resolve_tool_record_count(first, capabilities=tool_caps) == 0
            document_probe = bool(
                exact
                or (
                    (tool_caps.get("document_probe") or tool_name in _DOCUMENT_PROBE_TOOLS)
                    and (args.get("entry_number") or args.get("number") or args.get("order_ref") or args.get("search") or exact)
                )
            )
            account_probe = (
                tool_name == "get_account_balance" and not (named_branches or all_branches or ctx.get("branch_pinned"))
                and not (args.get("account_code") or args.get("account_id"))
                and _is_specific_account_search(str(args.get("search") or ""), query)
            )
            gl_code_probe = (
                tool_name == "get_general_ledger" and not (named_branches or all_branches or ctx.get("branch_pinned"))
                and bool(args.get("account_code") or args.get("account_id"))
            )
            if document_probe and empty:
                other_cids = [cid for cid in COMPANY_NAME_MAP.keys() if cid != targets[0]]
                other_cids_ordered = sorted(other_cids, key=lambda c: 0 if c in (allowed or ()) else 1)
                semaphore = asyncio.Semaphore(max(1, settings.ERP_MULTI_COMPANY_CONCURRENCY))

                async def limited_probe(cid):
                    async with semaphore:
                        return await run_one(cid)

                probe_results = dict(zip(other_cids_ordered, await asyncio.gather(*(limited_probe(cid) for cid in other_cids_ordered)), strict=True))
                matches = [
                    cid for cid, row in probe_results.items()
                    if not row.get("error") and resolve_tool_record_count(row, capabilities=tool_caps) > 0
                ]
                if matches:
                    doc_ident = exact[0] if exact else (
                        args.get("entry_number") or args.get("number") or args.get("order_ref") or args.get("search")
                    )
                    auth_matches = [cid for cid in matches if cid in (allowed or ())]
                    if auth_matches:
                        best_cid = auth_matches[0]
                        found_row = probe_results[best_cid]
                        return {
                            **found_row,
                            "cross_company_found": True,
                            "original_company_id": targets[0],
                            "original_company_name": COMPANY_NAME_MAP.get(targets[0], f"Cabang {targets[0]}"),
                            "found_company_id": best_cid,
                            "found_company_name": COMPANY_NAME_MAP.get(best_cid, f"Cabang {best_cid}"),
                            "document_identifier": doc_ident,
                        }
                    else:
                        best_cid = matches[0]
                        return {
                            "cross_company_restricted": True,
                            "original_company_id": targets[0],
                            "original_company_name": COMPANY_NAME_MAP.get(targets[0], f"Cabang {targets[0]}"),
                            "found_company_id": best_cid,
                            "found_company_name": COMPANY_NAME_MAP.get(best_cid, f"Cabang {best_cid}"),
                            "document_identifier": doc_ident,
                            "erp_menu": get_tool_erp_menu(tool_name, tool_caps),
                            "unauthorized_companies": [best_cid],
                        }
            if can_probe and (tool_caps.get("sales_hq_probe") or tool_name in SALES_PROBE_TOOLS) and empty:
                targets = [cid for cid in allowed if cid not in HQ_COMPANIES]
            elif (account_probe or gl_code_probe) and empty and (others := [cid for cid in allowed if cid != targets[0]]):
                targets = others
            else:
                if blocked or all_branches:
                    return with_scope({**first, "is_multi_company": True}, targets)
                return first

        if native and len(targets) > 1 and not per_branch:
            result = await run_one(targets[0], targets)
            if result.get("status_code") != 403 or tool_name == "reconcile_bank_statement":
                return with_scope({**result, "is_multi_company": True, "multi_company_results": {}}, targets)

        top_requested_limit = None
        if tool_name == "get_top_selling_products" and not per_branch:
            top_requested_limit = args.get("limit", 10)
            args["limit"] = 100
            args.pop("include_branch_breakdown", None)

        semaphore = asyncio.Semaphore(max(1, settings.ERP_MULTI_COMPANY_CONCURRENCY))

        async def limited(cid):
            async with semaphore:
                return await run_one(cid)

        results = dict(zip(targets, await asyncio.gather(*(limited(cid) for cid in targets)), strict=True))
        if exact:
            matches = [cid for cid, row in results.items() if row.get("entries")]
            if len(matches) > 1:
                return {"error": "DUPLICATE_DOCUMENT_BRANCHES", "entry_number": exact[0], "matching_company_ids": matches}
            if matches:
                return {**results[matches[0]], "unauthorized_companies": [
                    *blocked, *(cid for cid, row in results.items() if row.get("status_code") == 403),
                ]}

        errors = {cid: row for cid, row in results.items() if row.get("error")}
        unauthorized = [*blocked, *(cid for cid, row in errors.items() if row.get("status_code") == 403)]
        successes = {cid: row for cid, row in results.items() if cid not in errors}
        if gl_code_probe:
            non_empty = [
                cid for cid, row in successes.items()
                if resolve_tool_record_count(row, capabilities=tool_caps) > 0
            ]
            if len(non_empty) == 1:
                return {**successes[non_empty[0]], "unauthorized_companies": unauthorized} if unauthorized else successes[non_empty[0]]
        extra_top = {}
        if tool_name == "get_top_selling_products":
            if per_branch:
                extra_top = {"group_by": "per_branch"}
            else:
                extra_top = {"limit": top_requested_limit, **({"include_branch_breakdown": True} if wants_dist else {})}
        return with_scope({
            "company_id": next(iter(successes), targets[0]), "is_multi_company": True,
            "multi_company_results": successes, "unauthorized_companies": unauthorized,
            "company_errors": {cid: row["error"] for cid, row in errors.items()},
            **extra_top,
            **({
                "stock_company_report": True,
                "requested_stock_codes": [clean_product_identifier(code) for code in args.get("codes") or []],
            } if stock_report else {}),
            **({"error": "Data ERP tidak tersedia untuk cabang yang diminta."} if not successes else {}),
        }, targets)

    @staticmethod
    def _exact_journal(payload, number):
        raw = payload.get("entries") or payload.get("journal_entries") or payload.get("results") or []
        entries = [row for row in raw if isinstance(row, dict) and
                   str(row.get("number") or row.get("entry_number") or "").casefold() == number.casefold()]
        return {"entries": entries, "count": len(entries), "entry_number": number}

    @staticmethod
    def _normalize_product_identifiers(name: str, args: dict, tool_caps: dict) -> None:
        if name == "get_stock_level" and not args.get("code"):
            code = args.get("sku") or args.get("product_code") or args.get("search")
            if code:
                args["code"] = code
        id_fields = {"code", "sku", "product_code", *(tool_caps.get("product_identifier_fields") or ())}
        if name in _PRODUCT_TOOLS:
            id_fields.add("search")
        for key in id_fields:
            val = args.get(key)
            if isinstance(val, str):
                args[key] = clean_product_identifier(val)
            elif isinstance(val, list):
                args[key] = [clean_product_identifier(item) for item in val if isinstance(item, str)]
        if "codes" not in id_fields and isinstance(args.get("codes"), list):
            args["codes"] = [clean_product_identifier(code) for code in args["codes"] if isinstance(code, str)]

    @staticmethod
    async def _pre_balance_sheet(args: dict, **_kwargs) -> dict | None:
        if not args.get("as_of_date") and args.get("date_to"):
            args["as_of_date"] = args["date_to"]
        return None

    @staticmethod
    async def _pre_stock_level(args: dict, query: str, fetch, **_kwargs) -> dict | None:
        if not args.get("location_name") or args.get("location_id") or args.get("warehouse_id"):
            return None
        label = args["location_name"].strip()
        if label.casefold() in LOCATION_STOP_WORDS:
            return None
        location = ("get_locations", "locations", "location_id")
        warehouse = ("get_warehouses", "warehouses", "warehouse_id")
        mention = _location_mention(query, label)
        if mention:
            lookups = (warehouse,) if mention[1].casefold() in ("gudang", "warehouse") else (location,)
        else:
            lookups = (location, warehouse)
        for tool, collection, field in lookups:
            candidates = (await fetch(tool, {"search": label})).get(collection, [])
            if mention:
                candidates = [candidate for candidate in candidates if label.casefold() in (
                    str(candidate.get("name", "")).casefold(), str(candidate.get("full_name", "")).casefold()
                )]
                if len(candidates) != 1:
                    break
            if candidates and candidates[0].get("id") is not None:
                args[field] = candidates[0]["id"]
                break
        if not (args.get("location_id") or args.get("warehouse_id")):
            return {"error": "Lokasi atau gudang yang diminta belum bisa dipastikan."}
        return None

    async def _pre_general_ledger(self, args: dict, token: str, cid: int, query: str, fetch, **_kwargs) -> dict | None:
        if args.get("account_id") or args.get("account_code"):
            return None

        async def ledger(params, user_token, company_id):
            return await fetch("get_general_ledger", params, company_id)

        resolved = await resolve_and_execute_gl_category(
            clean_params=args, erp_client=self.client, user_token=token,
            target_company_id=cid, user_query=query, gl_handler=ledger,
        )
        if resolved is not None:
            data, error = resolved
            return {"error": "ERP tidak dapat mengambil buku besar."} if error else data
        return None

    @staticmethod
    async def _pre_marketplace_account(name: str, args: dict, cid: int, query: str, fetch, **_kwargs) -> dict | None:
        auto_price = name == "get_price_comparison" and not args.get("pricelist_id")
        named_store = re.search(r"\b(?:toko|akun)\s+[\w-]+", query, re.IGNORECASE)
        if args.get("account_id") or not (auto_price or (name != "get_account_health" and named_store)):
            return None
        filters = {key: args[key] for key in ("company_ids", "marketplace") if args.get(key)}
        health = await fetch("get_account_health", filters)
        accounts = match_marketplace_accounts(
            health.get("accounts", []), query, args.get("marketplace"), require_order_config=auto_price,
        )
        allowed = set(args.get("company_ids") or [cid])
        matches = [a for a in accounts if (a.get("company_id") or cid) in allowed]
        if auto_price:
            if not matches:
                return {"error": "Pilih akun marketplace dengan konfigurasi pricelist yang aktif."}
            results = await asyncio.gather(*(fetch(
                name, {**args, "account_id": account["account_id"]}, account.get("company_id") or cid,
            ) for account in matches[:5]))
            return results[0] if len(results) == 1 else {"by_account": results}
        explicit = [a for a in matches if a.get("account_name") and a["account_name"].casefold() in query.casefold()]
        if len(explicit) == 1:
            args["account_id"] = explicit[0]["account_id"]
        return None

    @staticmethod
    async def _post_account_balance(name: str, args: dict, result: dict, fetch) -> dict:
        if not isinstance(result, dict):
            return result
        accounts = result.get("accounts") or []
        raw_search = str(args.get("search") or "")
        if not accounts:
            if _COMBINED_BANK_CASH_RE.search(raw_search):
                broadened = {k: v for k, v in args.items() if k != "search"}
                broadened["account_type"] = "Bank and Cash"
                broadened.setdefault("non_zero_only", True)
                return await fetch(name, broadened)
            if _CASH_ALIAS_RE.search(raw_search):
                return await fetch(name, {**args, "search": "kas"})
        elif (
            len(accounts) >= 100 and not raw_search
            and not (args.get("account_code") or args.get("account_id"))
            and args.get("non_zero_only") is None
        ):
            narrowed = await fetch(name, {**args, "non_zero_only": True})
            if isinstance(narrowed, dict) and narrowed.get("accounts"):
                return narrowed
        return result

    _BESPOKE_PRE_HANDLERS = {
        "get_balance_sheet": "_pre_balance_sheet",
        "get_stock_level": "_pre_stock_level",
        "get_general_ledger": "_pre_general_ledger",
        "get_price_comparison": "_pre_marketplace_account",
    }
    _BESPOKE_POST_HANDLERS = {
        "get_account_balance": "_post_account_balance",
    }

    async def _execute_one(
        self,
        name,
        args,
        token,
        cid,
        query,
        *,
        fallback_domain: str | None = None,
        tool_caps: dict | None = None,
    ):
        async def fetch(tool, parameters, company=cid):
            resolved_domain = self._resolve_tool_domain(tool, fallback_domain if tool == name else None)
            if not resolved_domain:
                raise DjangoCoreClientError(f"Unknown domain for tool {tool!r}")
            return await self.client.execute_tool(
                domain=resolved_domain, tool_name=tool, params=parameters,
                company_id=company, user_token=token,
            )

        if name == "search_knowledge_base":
            return await self.client.fetch_knowledge(params=args, user_token=token, company_id=cid)

        caps = tool_caps or {}
        self._normalize_product_identifiers(name, args, caps)

        pre_attr = self._BESPOKE_PRE_HANDLERS.get(name)
        if pre_attr is not None:
            short_circuit = await getattr(self, pre_attr)(
                name=name, args=args, token=token, cid=cid, query=query, fetch=fetch,
            )
            if short_circuit is not None:
                return short_circuit
        elif self._resolve_tool_domain(name, fallback_domain) == "marketplace":
            await self._pre_marketplace_account(name=name, args=args, cid=cid, query=query, fetch=fetch)

        result = await fetch(name, args)

        post_attr = self._BESPOKE_POST_HANDLERS.get(name)
        if post_attr is not None:
            result = await getattr(self, post_attr)(name=name, args=args, result=result, fetch=fetch)
        return result

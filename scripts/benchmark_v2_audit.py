"""Replay the November 27 FastPrint audit against local or staging chat endpoints."""

import argparse
from dataclasses import dataclass
import json
import os
import re
from statistics import median, quantiles
from time import perf_counter, sleep
from uuid import uuid4

import httpx

CHAT_PATH = "/api/v1/chat"
_RAW_TOOL = re.compile(r"\b(?:get|fetch|search|reconcile)_[a-z_]+\b", re.I)
_PLACEHOLDER = re.compile(r"\b\w+_ID\b|\b\w+\s*=\s*[A-Za-z_]+\b", re.I)


@dataclass(frozen=True)
class AuditTurn:
    number: int
    thread: str
    company: int
    query: str
    evidence: tuple[str, ...] = ()
    critical: bool = False
    scenario: str = "general"


# Fixed dates preserve the audited data window when the replay runs after November 2026.
AUDIT_TURNS = (
    AuditTurn(1, "marketplace-help", 3, "halo", scenario="greeting_clarification"),
    AuditTurn(2, "marketplace-help", 3, "saya mau cek data marketplace", scenario="greeting_clarification"),
    AuditTurn(3, "marketplace-help", 3, "Cek kesehatan akun marketplace pada 2026-11-27.", ("marketplace",),
              scenario="marketplace"),
    AuditTurn(4, "journal", 3, "redirect ke nomer jurnal ini BSH/2026/02010", ("BSH/2026/02010",), True,
              scenario="accounting_lookup"),
    AuditTurn(5, "accounting", 3, "berapa total rekonsil dari bank shopee bulan oktober 2026 di mainstore dan surabaya",
              ("1.028.448.418", "112.963"), True, scenario="reconciliation"),
    AuditTurn(6, "accounting", 3, "Berapa saldo rekening Bank BCA dan kas kecil pada 2026-11-27 di mainstore",
              ("11200MS-A", "11217MS"), True, scenario="accounting_lookup"),
    AuditTurn(7, "accounting", 3, "Bca dwi di semua cabang", ("DWI", "1121"), True, scenario="accounting_lookup"),
    AuditTurn(8, "accounting", 3, "Tampilkan mutasi general ledger untuk kas mainstore", ("11200MS-A",), True,
              scenario="accounting_lookup"),
    AuditTurn(9, "accounting", 3, "Tampilkan laporan laba rugi Oktober 2026 untuk Head Office", ("82.765.375",), True,
              scenario="financial_report"),
    AuditTurn(10, "accounting", 3, "Dari laporan tersebut mana yang mengalami kerugian", ("82.765.375",),
              scenario="followup_analysis"),
    AuditTurn(11, "accounting", 3, "dari balance sheet bisa di cek mana yang sekiranya tidak balance per 2026-11-30",
              ("369.665.128", "jurnal"), scenario="financial_report"),
    AuditTurn(12, "accounting", 3, "Faktor yang membuat tidak seimbang apa ??", ("jurnal",),
              scenario="followup_analysis"),
    AuditTurn(13, "accounting", 3, "Mana saja invoice yang belum di bayar pada Oktober 2026 ??", ("15",), True,
              scenario="accounting_lookup"),
    AuditTurn(14, "accounting", 3, "coba cek untuk cabang jakarta", ("jakarta", "19"), True, scenario="branch_switch"),
    AuditTurn(15, "accounting", 3, "BSH/2026/02010\n\nCek detail dari jurnal ini ?? dia menjurnal apa",
              ("BSH/2026/02010", "11207MS"), True, scenario="accounting_lookup"),
    AuditTurn(16, "accounting", 3,
              "tolong di rekonsil bank bca LIM A TJUA 5120627653 untuk Oktober 2026\n"
              "di rekening koran\nMUTASI CR : 189,053,054.72\nMUTASI DB : 195,312,500.00\n"
              "cek apakah sudah sesuai dengan yang ada di erp",
              ("16.500.018", "195.312.500"), True, scenario="reconciliation"),
    AuditTurn(17, "sales-marketplace", 1,
              "Cek anomali potongan marketplace shopee di atas 20% pada November 2026.", ("bandung", "4.338"),
              scenario="marketplace"),
    AuditTurn(18, "sales-marketplace", 1, "buat q4 tahun 2026 list omzet nya di semua cabang ya",
              ("semua cabang", "2.938.450.685"), scenario="multi_branch_sales"),
    AuditTurn(19, "sales-marketplace", 1, "buat table nya begini\ncabang | oktober | november | desember",
              ("oktober", "november", "desember"), True, scenario="followup_analysis"),
)


def _normal(text):
    # Ignore markdown emphasis and common decimal/thousands separators in expected amounts.
    clean = text.casefold().replace("*", "").replace("`", "")
    return re.sub(r"(?<=\d)[,.](?=\d)", "", clean)


def assess(turn: AuditTurn, body: dict) -> list[str]:
    problems = []
    answer = body.get("final_answer")
    if not isinstance(answer, str) or not answer.strip():
        return ["jawaban kosong"]
    if body.get("error_message") or body.get("verification_status") == "ERROR":
        problems.append("workflow melaporkan error")
    for phrase in turn.evidence:
        if _normal(phrase) not in _normal(answer):
            problems.append(f"bukti hilang ({phrase})")
    chips = body.get("suggested_followups") or []
    for chip in chips:
        text = " ".join(str(chip.get(key, "")) for key in ("label", "query"))
        if _RAW_TOOL.search(text) or _PLACEHOLDER.search(text):
            problems.append("chip berisi nama tool atau placeholder")
            break
    if turn.number == 2 and (not body.get("needs_clarification") or not chips):
        problems.append("klarifikasi marketplace tanpa pilihan")
    if turn.number == 3 and re.search(r"(?:error[^\n]{0,25}\b27\b|\b27\b[^\n]{0,15}error|15[.,]88\s*%)", answer, re.I):
        problems.append("log aktivitas dihitung sebagai error")
    if turn.number in {4, 15} and not any(
        link.get("company_id") == 4 and link.get("label") == "BSH/2026/02010"
        for link in body.get("entity_links") or []
    ):
        problems.append("tautan jurnal Main Store hilang")
    if turn.number == 8 and "MAINSTORE_CASH" in answer:
        problems.append("kode COA sintetis tampil")
    if turn.number == 14 and body.get("resolved_company_id") != 8:
        problems.append("cakupan Jakarta tidak diterapkan")
    if turn.number == 19 and "|" not in answer and not re.search(
        r"belum tersedia|tidak tersedia|tidak cukup|perlu.*data", answer, re.I,
    ):
        problems.append("matriks atau penjelasan data yang belum tersedia hilang")
    return problems


def request_body(turn: AuditTurn, prefix: str, grants=None, roles=None) -> dict:
    payload = {"query": turn.query, "company_id": turn.company, "thread_id": f"{prefix}-{turn.thread}"}
    if grants is not None:
        payload["authorized_company_ids"] = grants
    if roles is not None:
        payload["user_roles"] = roles
    return payload


def _parse_int_header(headers, name: str) -> int | None:
    raw = str(headers.get(name, "")).strip()
    return int(raw) if raw.isdecimal() else None


def _percentile_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return round(values[0], 2)
    return round(quantiles(values, n=100, method="inclusive")[94], 2)


def _sum_optional(values: list[int | None]) -> int | None:
    observed = [v for v in values if v is not None]
    return sum(observed) if observed else None


def _summarize_rows(rows: list[dict]) -> dict:
    times = [row["elapsed_ms"] for row in rows]
    passed = sum(row["passed"] for row in rows)
    llm_values = [row["llm_calls"] for row in rows if row["llm_calls"] is not None]
    return {
        "total": len(rows),
        "passed": passed,
        "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
        "p50_ms": round(median(times), 2) if times else 0.0,
        "p95_ms": _percentile_p95(times),
        "llm_calls_total": sum(llm_values) if llm_values else None,
        "llm_calls_avg": round(sum(llm_values) / len(llm_values), 2) if llm_values else None,
        "input_tokens_total": _sum_optional([row["input_tokens"] for row in rows]),
        "output_tokens_total": _sum_optional([row["output_tokens"] for row in rows]),
        "total_tokens_total": _sum_optional([row["total_tokens"] for row in rows]),
    }


def replay(client, base_url, engine, headers, grants, roles, delay=0.0):
    prefix = f"audit-{engine}-{uuid4().hex}"
    rows = []
    for index, turn in enumerate(AUDIT_TURNS):
        if delay > 0 and index > 0:
            sleep(delay)
        started = perf_counter()
        llm_calls = None
        input_tokens = None
        output_tokens = None
        total_tokens = None
        try:
            response = client.post(
                base_url.rstrip("/") + CHAT_PATH, headers=headers,
                json=request_body(turn, prefix, grants, roles),
            )
            response.raise_for_status()
            body = response.json()
            problems = assess(turn, body)
            llm_calls = _parse_int_header(response.headers, "X-Orchestrator-LLM-Calls")
            input_tokens = _parse_int_header(response.headers, "X-Orchestrator-Input-Tokens")
            output_tokens = _parse_int_header(response.headers, "X-Orchestrator-Output-Tokens")
            if input_tokens is not None or output_tokens is not None:
                total_tokens = (input_tokens or 0) + (output_tokens or 0)
            if (llm_calls is not None) != (engine == "v2"):
                problems.append("endpoint menjalankan engine yang berbeda dari label benchmark")
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            problems = [f"HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError)
                        else type(exc).__name__]
        rows.append({
            "turn": turn.number, "scenario": turn.scenario, "passed": not problems, "p0": turn.critical,
            "elapsed_ms": round((perf_counter() - started) * 1000, 2),
            "llm_calls": llm_calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "problems": problems,
        })
    overall = _summarize_rows(rows)
    p0 = sum(row["p0"] and not row["passed"] for row in rows)
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["scenario"], []).append(row)
    scenario_breakdown = {name: _summarize_rows(items) for name, items in sorted(grouped.items())}
    return {
        "engine": engine,
        **overall,
        "p0_failures": p0,
        "empty_answers": sum("jawaban kosong" in row["problems"] for row in rows),
        "scenario_breakdown": scenario_breakdown,
        "turns": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-url", help="Base URL deployment dengan ORCHESTRATOR_ENGINE=v1")
    parser.add_argument("--v2-url", help="Base URL deployment dengan ORCHESTRATOR_ENGINE=v2")
    parser.add_argument("--dry-run", action="store_true", help="Cetak payload tanpa network")
    parser.add_argument("--authorized-company-ids", nargs="+", type=int)
    parser.add_argument("--role", action="append", dest="roles")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--delay", type=float, default=0.0, help="Jeda detik antar turn untuk menghindari 429 RPM")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps([request_body(turn, "audit-dry", args.authorized_company_ids, args.roles)
                          for turn in AUDIT_TURNS], ensure_ascii=False, indent=2))
        return 0
    if not (args.v1_url or args.v2_url):
        parser.error("isi --v1-url dan/atau --v2-url, atau gunakan --dry-run")
    token = os.getenv("AUDIT_USER_TOKEN", "").strip()
    key = os.getenv("AUDIT_INTERNAL_SERVICE_KEY", "").strip()
    if not token:
        parser.error("set AUDIT_USER_TOKEN")
    if (args.authorized_company_ids is not None or args.roles is not None) and not key:
        parser.error("company grants / roles memerlukan AUDIT_INTERNAL_SERVICE_KEY")
    headers = {"Authorization": f"Bearer {token}"}
    if key:
        headers["X-Internal-Service-Key"] = key
    summaries = []
    with httpx.Client(timeout=args.timeout) as client:
        for engine, url in (("v1", args.v1_url), ("v2", args.v2_url)):
            if url:
                summaries.append(replay(client, url, engine, headers, args.authorized_company_ids, args.roles, delay=args.delay))
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    v2 = next((report for report in summaries if report["engine"] == "v2"), None)
    if v2 and (v2["passed"] < 18 or v2["p50_ms"] > 10_000 or v2["p0_failures"] or v2["empty_answers"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

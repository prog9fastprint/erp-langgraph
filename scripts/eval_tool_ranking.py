"""Evaluate tool ranking Recall@10, MRR, and latency for lexical-only vs hybrid PGVector+FTS RRF."""

import argparse
import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean, median, quantiles
import sys
from time import perf_counter


def _ensure_repo_root_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


@dataclass(frozen=True)
class RankingCase:
    query: str
    expected_tools: tuple[str, ...]
    category: str


# Representative evaluation corpus covering all 4 FastPrint ERP domains across the 37-tool catalog.
EVAL_CASES: tuple[RankingCase, ...] = (
    # Accounting (9 tools)
    RankingCase("Tampilkan daftar tagihan supplier atau vendor invoice bulan ini", ("get_vendor_bills",), "accounting"),
    RankingCase("Cek detail jurnal BSH/2026/02010 dan invoice yang belum dibayar Oktober 2026", ("get_journal_entries",), "accounting"),
    RankingCase("Berapa saldo rekening Bank BCA dan kas kecil di Main Store", ("get_account_balance",), "accounting"),
    RankingCase("Tampilkan mutasi buku besar general ledger untuk kas Main Store", ("get_general_ledger",), "accounting"),
    RankingCase("Tampilkan laporan laba rugi profit and loss Oktober 2026 untuk Head Office", ("get_profit_and_loss",), "accounting"),
    RankingCase("Cek neraca balance sheet per 2026-11-30 apakah seimbang", ("get_balance_sheet",), "accounting"),
    RankingCase("Daftar tagihan vendor bills hutang pembelian bulan lalu", ("get_vendor_bills",), "accounting"),
    RankingCase("Berapa total rekonsiliasi bank Shopee Oktober 2026 di Main Store dan Surabaya", ("get_bank_reconciliation_summary",), "accounting"),
    RankingCase("Rekonsiliasi PDF rekening koran bank BCA bulan Oktober 2026", ("reconcile_bank_statement",), "accounting"),
    # Inventory (12 tools)
    RankingCase("Cek stok tersedia tinta sublimation di semua cabang", ("get_stock_level",), "inventory"),
    RankingCase("Informasi spesifikasi dan detail produk kode SKU FP-INK-100", ("get_product_info",), "inventory"),
    RankingCase("Daftar lokasi rak penyimpanan gudang di cabang Surabaya", ("get_locations",), "inventory"),
    RankingCase("Riwayat mutasi keluar masuk stok produk minggu ini", ("get_stock_history",), "inventory"),
    RankingCase("Daftar pengiriman dan transfer barang antar gudang", ("get_transfers",), "inventory"),
    RankingCase("Produk apa saja yang stoknya menipis atau low stock alert", ("get_low_stock_alerts",), "inventory"),
    RankingCase("Cek riwayat stock opname dan penyesuaian stok adjustment", ("get_stock_adjustments",), "inventory"),
    RankingCase("Daftar barang rusak scrap dan barang dibuang bulan ini", ("get_scrap_records",), "inventory"),
    RankingCase("Daftar gudang warehouse yang aktif di Head Office", ("get_warehouses",), "inventory"),
    RankingCase("Tampilkan daftar kategori produk di ERP", ("get_product_categories",), "inventory"),
    RankingCase("Prediksi kebutuhan stok velocity forecast dan berapa hari lagi stok habis", ("get_inventory_velocity_forecast",), "inventory"),
    RankingCase("Cek riwayat perubahan harga jual dan harga modal produk", ("get_price_history",), "inventory"),
    RankingCase("Saran rebalancing stok antarcabang untuk transfer kelebihan stok ke cabang defisit", ("get_branch_rebalancing_suggestions",), "inventory"),
    RankingCase("Produk apa yang paling sering mengalami stockout berulang di cabang", ("get_stockout_recurrence",), "inventory"),
    RankingCase("Simulasi kesiapan stok promo uplift 50% dan kelayakan diskon clearance margin floor", ("simulate_promo_stock",), "inventory"),
    # Sales (5 tools)
    RankingCase("Produk terlaris top selling products bulan Oktober 2026 di semua cabang", ("get_top_selling_products",), "sales"),
    RankingCase("Daftar pesanan penjualan sales orders bulan ini", ("get_sales_orders",), "sales"),
    RankingCase("Cek rincian detail nomor order penjualan SO/2026/00123", ("get_sales_order_detail",), "sales"),
    RankingCase("Ringkasan total omzet penjualan sales summary Q4 2026 di semua cabang", ("get_sales_summary",), "sales"),
    RankingCase("Cari data kontak customer dan supplier PT Maju Jaya", ("get_contacts",), "sales"),
    # Marketplace (11 tools)
    RankingCase("Cek kesehatan akun marketplace Shopee dan Tokopedia hari ini", ("get_account_health",), "marketplace"),
    RankingCase("Daftar pesanan order marketplace Shopee bulan November 2026", ("get_marketplace_orders",), "marketplace"),
    RankingCase("Diagnosa kendala order kilat marketplace yang terlambat atau gagal", ("get_kilat_order_diagnostics",), "marketplace"),
    RankingCase("Cek status mapping SKU produk ERP dengan toko marketplace", ("get_product_mapping_status",), "marketplace"),
    RankingCase("Simulasi sinkronisasi stok ke marketplace sebelum push", ("get_stock_sync_simulation",), "marketplace"),
    RankingCase("Tampilkan log eksekusi sinkronisasi marketplace terbaru", ("get_sync_execution_logs",), "marketplace"),
    RankingCase("Bandingkan harga jual ERP dengan harga di marketplace Shopee dan Tokopedia", ("get_price_comparison",), "marketplace"),
    RankingCase("Cek anomali potongan biaya admin fee dan escrow marketplace Shopee di atas 20%", ("get_fee_and_escrow_anomalies",), "marketplace"),
    RankingCase("Ringkasan potongan biaya dan settlement pencairan dana marketplace", ("get_deduction_and_settlement_summary",), "marketplace"),
    RankingCase("Ringkasan arus kas cashflow dan saldo dompet marketplace", ("get_cashflow_and_balance_summary",), "marketplace"),
    RankingCase("Analisis harga dan insight kompetitor produk di marketplace", ("get_competitor_insights",), "marketplace"),
)


def recall_at_k(ranked: Sequence[str], expected: Sequence[str], k: int = 10) -> float:
    """Compute fraction of expected tool names appearing within the top-k ranked results."""
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    hits = expected_set & set(ranked[:k])
    return len(hits) / len(expected_set)


def reciprocal_rank(ranked: Sequence[str], expected: Sequence[str], k: int | None = None) -> float:
    """Compute reciprocal rank of the first expected tool within ranked[:k]."""
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    window = ranked[:k] if k is not None else ranked
    for index, tool_name in enumerate(window, start=1):
        if tool_name in expected_set:
            return 1.0 / index
    return 0.0


def _percentile(values: list[float], pct: int) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return round(values[0], 3)
    return round(quantiles(values, n=100, method="inclusive")[pct - 1], 3)


async def evaluate_ranker(
    mode: str,
    cases: Sequence[RankingCase] = EVAL_CASES,
    *,
    rank_tools: Callable[[str, tuple[str, ...]], Awaitable[list[str]]] | None = None,
    top_k: int = 10,
    tools=None,
    roles: tuple[str, ...] = ("admin",),
) -> dict:
    """Evaluate tool retrieval Recall@k, MRR, and latency across the 37-tool FastPrint catalog."""
    _ensure_repo_root_on_path()
    from app.agents.fastprint_erp.tools import FASTPRINT_TOOLS, rank_fastprint_tools
    from app.core.config import settings
    from app.framework.spec import AgentSpec
    from app.framework.tool_registry import ScopedToolRetriever

    active_tools = tuple(tools) if tools is not None else FASTPRINT_TOOLS
    if mode == "lexical":
        effective_ranker = None
    elif mode == "hybrid":
        effective_ranker = rank_tools if rank_tools is not None else rank_fastprint_tools
    else:
        raise ValueError(f"Unsupported ranking mode: {mode!r}")

    class _NoopConnector:
        name = "fastprint_erp"

        def get_supported_tools(self) -> list[str]:
            return [tool.name for tool in active_tools]

        async def execute_tool(self, tool_name: str, params: dict, context: dict | None = None) -> dict:
            return {}

        async def aclose(self) -> None:
            return None

    spec = AgentSpec(
        agent_id=f"eval_{mode}",
        system_prompt="eval",
        tools=active_tools,
        connectors={"fastprint_erp": _NoopConnector()},
        enable_rag=False,
        dynamic_tool_retrieval_threshold=0,
        tool_retrieval_top_k=top_k,
        rank_tools=effective_ranker,
    )
    retriever = ScopedToolRetriever(spec)

    rows = []
    for case in cases:
        started = perf_counter()
        ranked = await retriever.select(case.query, roles=roles)
        elapsed_ms = round((perf_counter() - started) * 1000.0, 3)
        r_at_k = recall_at_k(ranked, case.expected_tools, k=top_k)
        rr = reciprocal_rank(ranked, case.expected_tools, k=top_k)
        rows.append({
            "query": case.query,
            "category": case.category,
            "expected_tools": list(case.expected_tools),
            "top_k_results": ranked[:top_k],
            "recall_at_k": round(r_at_k, 4),
            "reciprocal_rank": round(rr, 4),
            "elapsed_ms": elapsed_ms,
            "hit": r_at_k == 1.0,
        })

    latencies = [row["elapsed_ms"] for row in rows]
    avg_recall = round(mean(row["recall_at_k"] for row in rows), 4) if rows else 0.0
    avg_mrr = round(mean(row["reciprocal_rank"] for row in rows), 4) if rows else 0.0

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["category"], []).append(row)
    by_category = {
        cat: {
            "total": len(items),
            "recall_at_k": round(mean(item["recall_at_k"] for item in items), 4),
            "mrr": round(mean(item["reciprocal_rank"] for item in items), 4),
            "p50_ms": round(median([item["elapsed_ms"] for item in items]), 3),
            "p95_ms": _percentile([item["elapsed_ms"] for item in items], 95),
        }
        for cat, items in sorted(grouped.items())
    }

    report = {
        "mode": mode,
        "catalog_size": len(active_tools),
        "top_k": top_k,
        "total_cases": len(rows),
        "recall_at_k": avg_recall,
        f"recall_at_{top_k}": avg_recall,
        "mrr": avg_mrr,
        "p50_ms": round(median(latencies), 3) if latencies else 0.0,
        "p95_ms": _percentile(latencies, 95),
        "mean_ms": round(mean(latencies), 3) if latencies else 0.0,
        "by_category": by_category,
        "misses": [row for row in rows if not row["hit"]],
        "cases": rows,
    }
    if mode == "hybrid":
        report["pgvector_configured"] = bool(settings.DYNAMIC_TOOL_RETRIEVAL_ENABLED and (settings.VECTOR_DB_URL or "").strip())
    return report


def compare_modes(lexical_report: dict, hybrid_report: dict) -> dict:
    """Summarize Recall@k, MRR, and latency deltas between lexical-only and hybrid ranking."""
    lex_hits = {row["query"] for row in lexical_report.get("cases", []) if row.get("hit")}
    hyb_hits = {row["query"] for row in hybrid_report.get("cases", []) if row.get("hit")}
    return {
        "recall_at_k_delta": round(hybrid_report["recall_at_k"] - lexical_report["recall_at_k"], 4),
        "mrr_delta": round(hybrid_report["mrr"] - lexical_report["mrr"], 4),
        "p50_ms_delta": round(hybrid_report["p50_ms"] - lexical_report["p50_ms"], 3),
        "p95_ms_delta": round(hybrid_report["p95_ms"] - lexical_report["p95_ms"], 3),
        "hybrid_only_hits": sorted(hyb_hits - lex_hits),
        "lexical_only_hits": sorted(lex_hits - hyb_hits),
    }


def _strip_cases(report: dict) -> dict:
    return {key: value for key, value in report.items() if key != "cases"}


async def _load_manifest_eval_inputs(manifest_path: str):
    _ensure_repo_root_on_path()
    from app.agents.fastprint_erp.catalog_provider import DynamicToolCatalogProvider
    from app.services.tool_registry_service import ToolRegistryService

    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    data = payload.get("data") if isinstance(payload, dict) and isinstance(payload.get("data"), dict) else payload
    registry = ToolRegistryService(tool_definitions=[])
    provider = DynamicToolCatalogProvider(overlay_legacy=False, tool_registry_service=registry)
    await provider._apply_manifest_data(data, sync_db=False, persist_lkg=False, state_label="synced")
    tools = provider.get_tools()

    async def rank_manifest(query: str, eligible: tuple[str, ...]) -> list[str]:
        rows = await registry.search_tools_hybrid(query, top_k=max(len(eligible), len(tools), 1))
        allowed = set(eligible)
        return [row["tool_name"] for row in rows if row.get("tool_name") in allowed]

    return tools, rank_manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lexical", "hybrid", "compare"), default="compare")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--compact", action="store_true", help="Omit full per-case rows from JSON output")
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional Manifest Contract v1 JSON path to evaluate instead of static catalog.py",
    )
    args = parser.parse_args(argv)

    async def _run():
        eval_tools = None
        eval_ranker = None
        if args.manifest:
            eval_tools, eval_ranker = await _load_manifest_eval_inputs(args.manifest)

        if args.mode in ("lexical", "hybrid"):
            report = await evaluate_ranker(
                args.mode, top_k=args.top_k, tools=eval_tools, rank_tools=eval_ranker,
            )
            return _strip_cases(report) if args.compact else report

        lexical = await evaluate_ranker("lexical", top_k=args.top_k, tools=eval_tools)
        hybrid = await evaluate_ranker(
            "hybrid", top_k=args.top_k, tools=eval_tools, rank_tools=eval_ranker,
        )
        comparison = compare_modes(lexical, hybrid)
        return {
            "lexical": _strip_cases(lexical) if args.compact else lexical,
            "hybrid": _strip_cases(hybrid) if args.compact else hybrid,
            "comparison": comparison,
        }

    result = asyncio.run(_run())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

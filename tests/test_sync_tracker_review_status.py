import unittest

from scripts.sync_tracker_review_status import evaluate_rows, extract_declared_tools


class SyncTrackerReviewStatusTests(unittest.TestCase):
    def test_skips_perlu_revisi_from_progres_or_status_review(self) -> None:
        header = [
            "ID Kasus",
            "Tab Sumber",
            "Pertanyaan",
            "Selesai",
            "Progres",
            "Status Akhir",
            "Modul",
            "Detail Implementasi / Kendala",
            "Terakhir Diubah",
            "Link Sumber",
            "Status Review",
            "Kategori Masalah",
            "Feedback User",
        ]
        rows = [
            header,
            [
                "keuangan-001",
                "keuangan",
                "omset?",
                "FALSE",
                "Perlu Revisi",
                "Perlu Revisi",
                "sales",
                "Sudah ada tool: get_sales_summary (cek omset)",
                "2026-12-08 20:15",
                "link",
                "Perlu Revisi",
                "Data/Angka Salah",
                "Cabang Surabaya belum masuk",
            ],
            [
                "keuangan-002",
                "keuangan",
                "stok?",
                "FALSE",
                "Sedang Dikerjakan",
                "Perlu Revisi",
                "inventory",
                "Sudah ada tool: get_stock_level (cek stok)",
                "2026-12-08 20:15",
                "link",
                "Perlu Revisi",
                "Format/Bahasa Jawaban",
                "Tolong tampilkan per gudang",
            ],
            [
                "Dewi - Sales-001",
                "Dewi - Sales",
                "rfm?",
                "FALSE",
                "Sedang Dikerjakan",
                "Sedang Dikerjakan",
                "sales",
                "Sudah ada tool: get_customer_analytics (RFM)",
                "2026-12-08 20:15",
                "link",
                "Menunggu Review",
                "",
                "",
            ],
        ]
        manifest = {"get_sales_summary", "get_stock_level", "get_customer_analytics"}
        updates, skipped = evaluate_rows(rows, manifest)

        self.assertEqual([u.case_id for u in updates], ["Dewi - Sales-001"])
        self.assertEqual(
            skipped["perlu_revisi"],
            [
                "keuangan-001 (Data/Angka Salah - Cabang Surabaya belum masuk)",
                "keuangan-002 (Format/Bahasa Jawaban - Tolong tampilkan per gudang)",
            ],
        )

    def test_extract_declared_tools_ignores_parenthetical_notes(self) -> None:
        tools = extract_declared_tools(
            "Sudah ada tool: get_sales_summary, get_bank_reconciliation_summary (cek omset & mutasi)"
        )
        self.assertEqual(tools, ("get_sales_summary", "get_bank_reconciliation_summary"))

    def test_skips_terhambat_kendala_and_missing_manifest(self) -> None:
        rows = [
            ["ID", "Tab", "Q", "Selesai", "Progres", "Akhir", "Modul", "Detail"],
            ["c-1", "t", "q", "TRUE", "Siap Review", "Selesai", "m", "Sudah ada tool: a_b"],
            ["c-2", "t", "q", "FALSE", "Terhambat", "Terhambat", "m", "Sudah ada tool: a_b"],
            ["c-3", "t", "q", "FALSE", "Belum Mulai", "Belum Mulai", "m", "Sudah ada tool: a_b; kendala: x"],
            ["c-4", "t", "q", "FALSE", "Belum Mulai", "Belum Mulai", "m", "Sudah ada tool: unknown_tool"],
        ]
        updates, skipped = evaluate_rows(rows, {"a_b"})

        self.assertEqual(updates, [])
        self.assertEqual(skipped["already_done_or_review"], ["c-1"])
        self.assertEqual(skipped["terhambat"], ["c-2"])
        self.assertEqual(skipped["has_kendala"], ["c-3"])
        self.assertEqual(skipped["missing_in_manifest"], ["c-4 (unknown_tool)"])


if __name__ == "__main__":
    unittest.main()

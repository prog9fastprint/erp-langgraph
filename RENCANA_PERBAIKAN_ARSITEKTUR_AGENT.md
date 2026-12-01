# Rencana Perbaikan Arsitektur AI Agent FastPrint ERP (`erp-langgraph`)

> **Status Dokumen:** Terkunci (Hasil `/grill-me`) — Scope Aktif Selesai, Menunggu verifikasi Gate 3 (16/16 Step Aktif Done; Step 17–20 `Deferred`; verifikasi staging Gate 1–3 masih terbuka)
> **Branch Eksekusi:** `feat/agent-architecture-hardening` (cabang dari `master`)
> **Scope Aktif:** Phase 1–6 (`Step 1` s/d `Step 16`) — Memperkuat FastPrint ERP modular (`app/framework/` + `app/agents/fastprint_erp/`)
> **Scope Ditunda (`Deferred`):** Phase 7 (`Step 17–19`: HR Policy & Talenta Personal) dan Phase 8 (`Step 20`: Scale-out Multi-Worker & Ekstraksi Shared Runtime)
> **Sumber Referensi:** [docs/ASSESSMENT_ARSITEKTUR_AGENT.md](docs/ASSESSMENT_ARSITEKTUR_AGENT.md), [docs/ARCHITECTURE_MAP.md](docs/ARCHITECTURE_MAP.md), [docs/AI_WORKFLOW.md](docs/AI_WORKFLOW.md)

---

## 1. Aturan Pengerjaan Step-by-Step & Protokol Commit (WAJIB DIPATUHI)

Rencana ini **TIDAK BOLEH dikerjakan sekaligus bersamaan dalam satu batch besar**. Setiap developer/agent yang mengeksekusi rencana ini wajib mematuhi protokol berikut agar progres mudah dilacak dan regresi mudah diisolasi:

1. **Kerjakan strictly 1 Step pada satu waktu (berurutan `Step 1 → Step 2 → ... → Step 16`).**
   - Jangan menggabungkan beberapa step dalam satu perubahan atau satu commit.
   - Setiap step adalah unit atomik dengan cakupan file jelas dan verifikasi mandiri.
2. **Kerjakan di branch `feat/agent-architecture-hardening`.**
   - Pastikan seluruh commit step (`arch(step-01)` s/d `arch(step-16)`) berada di branch `feat/agent-architecture-hardening` sehingga `master` tetap bersih hingga siap merge per milestone/gate.
3. **Update status sebelum mulai dan setelah selesai.**
   - Saat mulai mengerjakan sebuah step, ubah statusnya di **Progress Tracker (Bagian 3)** menjadi `In Progress`.
   - Setelah implementasi & verifikasi step tersebut lulus, ubah statusnya menjadi `Done`, isi **Tanggal**, **Verifikasi (Tests & Ruff)**, serta tambahkan 1 entri ringkas pada **Log Progres Eksekusi (Bagian 7)** **sebelum** melakukan commit.
4. **Wajib lulus verifikasi terfokus + lint pada setiap step.**
   - Setiap step baru boleh ditandai `Done` bila seluruh unit test fokus step tersebut lulus (`unittest`) dan `ruff check` mengembalikan **0 error**.
   - Pada setiap **Checkpoint Gate** (akhir Milestone: Step 6, Step 14, Step 16), wajib jalankan full suite (`unittest discover tests`) + lint penuh (`ruff check app cli.py scripts tests`).
   - Jangan pernah mengklaim lulus jika tes tidak benar-benar dijalankan.
   - Perintah Python/Ruff:
     - **Windows:** `.\.venv\Scripts\python.exe` dan `.\.venv\Scripts\ruff.exe`
     - **macOS / Linux:** `.venv/bin/python` dan `ruff` (atau `.venv/bin/ruff`)
5. **Wajib 1 commit lokal per step dengan format standar (untuk tracking).**
   - Setelah verifikasi lulus dan **Bagian 3 + Bagian 7** dokumen ini diperbarui, buat **tepat 1 commit lokal** yang mencakup perubahan kode, test, dan pembaruan `RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md` untuk step tersebut.
   - Format pesan commit wajib:
     ```text
     arch(step-NN): <ringkasan singkat perubahan>
     ```
   - Biarkan commit tetap lokal (`git push` hanya dilakukan bila diminta eksplisit oleh user).
   - Untuk melacak seluruh progres di Git kapan saja:
     ```bash
     git log --oneline --grep="arch(step-"
     ```
6. **Wajib berhenti di setiap Checkpoint Gate.**
   - **Gate 1 (setelah Step 6 — seluruh P0 selesai):** verifikasi full suite + uji staging BFF & angka ERP sebelum lanjut ke P1.
   - **Gate 2 (setelah Step 14 — seluruh P1 selesai):** uji deploy exact SHA, `smoke_staging.py`, & latihan `rollback.sh` sebelum lanjut ke P2.
   - **Gate 3 (setelah Step 16 — seluruh Scope Aktif P0–P2 selesai):** review metrik token/payload/ranking & kesiapan merge ke `master`.
   - **Step 17–20 (`Deferred`):** tidak dikerjakan sampai user membuka kembali scope HR (Phase 7) atau Scale-out/Ekstraksi (Phase 8).
7. **Jaga Invarian Inti Repository pada Setiap Step.**
   - AST guard melarang impor `app.agents` dari `app/services/`, `app/schemas/`, `app/core/`, `app/framework/`, dan `app/main.py`.
   - Valid `company_id` / `authorized_company_ids` scoping selalu ditegakkan secara deterministik di sisi server pada ERP dan RAG.
   - Tidak boleh mengarang nilai finansial/inventori; bedakan dengan tegas antara nilai `0` ERP yang sah, data hilang/rusak, dan hasil cabang parsial.
   - Operasi tulis (`is_write=True`) wajib memerlukan konfirmasi manusia eksplisit (`ApprovalHook`).
   - **Jangan menambah global graph cache** (graph mengikat query, context, model, dan deduplikasi per request).
   - Pertahankan kesetaraan semantik antara `POST /api/v1/chat` dan `POST /api/v1/chat/stream`.

---

## 2. Keputusan Arsitektur Terkunci (Hasil `/grill-me`)

| Area | Keputusan Final Terkunci |
|---|---|
| **1. Posisi Arsitektur** | Pertahankan **1 aplikasi AI Agent ERP modular** (`app/framework/` + `app/agents/`). Pertahankan StateGraph 3-node (`prepare_context` → `agent` → `execute_tools`), native tool-calling, dan deterministic formatter domain. |
| **2. Kontrak BFF & Auth P0 (Step 1–4)** | Django BFF di staging & production **sudah selalu mengirim** `X-Internal-Service-Key`, `authorized_company_ids`, dan `user_roles`. Terapkan **fail-closed penuh** di `ScopedToolRetriever.eligible`, `KnowledgeSearch.execute`, `fastprint_attachment_pre_hook`, dan gateway `app/main.py` tanpa toggle transisi. Hanya `cli.py` lokal yang diberi context eksplisit. |
| **3. Label Cakupan Cabang (Step 5)** | **Opsi 1:** Tampilkan nama cabang aktual hingga **5 cabang** (mis. `"Head Office, Main Store, Makassar, Jakarta"`); bila `> 5` cabang terpilih (bukan semua cabang) tampilkan `"N Cabang Terpilih"`. Label `"Semua Cabang"` **hanya** bila `all_branches_requested=True` & seluruh cabang perusahaan berhasil (`"Semua Cabang Terakses (N cabang)"` bila subset berizin seluruhnya berhasil); bila ada cabang gagal/403 tampilkan `"Sebagian Cabang (X/Y berhasil)"`. |
| **4. Integritas Nilai & Baris Total (Step 6)** | **Opsi 1:** Tetap tampilkan baris data yang valid; nilai `0` ERP sah tetap tampil `0` / `Rp 0,00`; field rusak/hilang tampil `—`. Jika ada field angka rusak/hilang atau sebagian cabang gagal/403, **sembunyikan angka Total** dan tampilkan catatan eksplisit `"Total tidak dapat dihitung (sebagian data metrik/cabang tidak tersedia)"`. |
| **5. Strategi Deploy & Rollback (Step 13–14)** | **Opsi 1:** Tetap memakai **Docker Compose di VPS** tanpa secret/registry baru. Perbaiki ke: pin versi dependency (`requirements.in` + locked `requirements.txt`), checkout exact tested `${{ github.sha }}`, tag image lama `:previous`, urutan `docker compose build` **sebelum** `up -d`, verifikasi `/health` + `/health/ready`, `scripts/rollback.sh`, dan `scripts/smoke_staging.py`. |
| **6. Scope Domain (Phase 7–8)** | Fokus penuh memperkuat **FastPrint ERP (Phase 1–6 / Step 1–16)**; Finance & Inventory tetap dilayani oleh `fastprint_erp`. **Phase 7 (Step 17–19: HR Policy & Talenta Personal)** dan **Phase 8 (Step 20: P3 Scale-out & Ekstraksi Runtime)** ditandai **`Deferred`** di tracker hingga dibutuhkan. |
| **7. Strategi Branch & Commit** | Commit dokumen plan baseline di `master` (lokal), lalu kerjakan seluruh step pada branch kerja **`feat/agent-architecture-hardening`** dengan **1 commit lokal per step (`arch(step-NN): ...`)**; push hanya saat diminta user. |

---

## 3. Progress Tracker (Update Setelah Setiap Step)

Status yang valid: `Pending` | `In Progress` | `Done` | `Blocked` | `Waiting Gate` | `Deferred`

| Step | Phase | Prio | Nama Step | Status | Tanggal | Commit Tag | Verifikasi (Tests & Ruff) | Catatan |
| :---: | :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **Step 1** | 1 | P0 | Fail-Closed RBAC pada `ScopedToolRetriever.eligible` | `Done` | 2026-11-30 | `arch(step-01)` | 18 tes lulus, Ruff 0 error | Tutup bypass `roles is None` untuk protected read |
| **Step 2** | 1 | P0 | Fail-Closed Company Grants pada `KnowledgeSearch.execute` | `Done` | 2026-11-30 | `arch(step-02)` | 13 tes lulus, Ruff 0 error | Cegah baca PGVector langsung & fallback tanpa grant sah |
| **Step 3** | 1 | P0 | Fail-Closed Role & Scope pada Pre-Hook PDF Attachment | `Done` | 2026-11-30 | `arch(step-03)` | 17 tes lulus, Ruff 0 error | Tutup bypass `roles is None` & validasi scope PDF inspect |
| **Step 4** | 1 | P0 | Gateway Trust Boundary, CLI Explicit Context & Matriks Tes HTTP/SSE | `Done` | 2026-11-30 | `arch(step-04)` | 272 tes lulus, Ruff 0 error | Fail-closed penuh di `main.py` + `cli.py` eksplisit + tes HTTP/SSE |
| **Step 5** | 2 | P0 | Helper Kanonik `format_scope_label` & Propagasi Metadata Cakupan | `Done` | 2026-11-30 | `arch(step-05)` | 28 tes lulus, Ruff 0 error | Nama cabang aktual ≤5, `>5` `"N Cabang Terpilih"`, hapus `len > 3` |
| **Step 6** | 2 | P0 | Anti-Koersi Nol Top Products & Sembunyikan Total Parsial Multi-Company | `Done` | 2026-11-30 | `arch(step-06)` | 20 tes terfokus dan 281 tes suite penuh lulus, Ruff 0 error | Nol sah `0`, rusak `—`, sembunyikan Total saat tidak lengkap (**Gate 1**) |
| **Step 7** | 3 | P1 | Kontrak `PreflightHook` di `AgentSpec` & Lepas Hardcode Gateway | `Done` | 2026-11-30 | `arch(step-07)` | 53 tes terfokus dan suite penuh 282 tes lulus, Ruff 0 error | Hapus `if spec.agent_id == "fastprint_erp"` di `app/main.py` |
| **Step 8** | 3 | P1 | Konfigurasi Efektif `ENABLE_RAG` & Sinkronisasi `/health/ready` | `Done` | 2026-11-30 | `arch(step-08)` | 25 tes terfokus dan suite penuh 285 tes lulus, Ruff 0 error | Composition root + readiness sesuai tool aktual |
| **Step 9** | 4 | P1 | Validasi Referensi Tool → Connector & Pinned Tools saat Registrasi | `Done` | 2026-11-30 | `arch(step-09)` | 21 tes terfokus dan suite penuh 287 tes lulus, Ruff 0 error | Deteksi salah nama connector sebelum trafik pertama |
| **Step 10** | 4 | P1 | Test Konsistensi Katalog 37 Tool & Migrasi Kepemilikan ke Plugin | `Done` | 2026-11-30 | `arch(step-10)` | 42 tes terfokus dan suite penuh 289 tes lulus, Ruff 0 error | Safety net + pindah `CORE_TOOL_DEFINITIONS` ke `fastprint_erp/catalog.py` |
| **Step 11** | 4 | P1 | Audit & Deprecation `ConnectorRegistry` Global + Compatibility Shims | `Done` | 2026-11-30 | `arch(step-11)` | 75 tes terfokus dan suite penuh 289 tes lulus, Ruff 0 error | Migrasikan `tests/v2/` dari shim & tandai jalur deprecate |
| **Step 12** | 4 | P1 | Reference Agent HTTP (2 Identitas), Typed Context & Dokumen Onboarding | `Done` | 2026-11-30 | `arch(step-12)` | 11 tes terfokus dan suite penuh 291 tes lulus, Ruff 0 error | Perbaiki link absolut `ARCHITECTURE_MAP.md`, 2 trace, kontrak agent |
| **Step 13** | 5 | P1 | Pin Versi Dependency (`requirements.in` + Locked `requirements.txt`) | `Done` | 2026-11-30 | `arch(step-13)` | 291 tes lulus di virtualenv Python 3.11 bersih, Ruff 0 error | Build deterministik Python 3.11 di CI & Dockerfile |
| **Step 14** | 5 | P1 | Deploy Tested SHA, Build-Before-Restart, Readiness Smoke & Rollback | `Done` | 2026-11-30 | `arch(step-14)` | 4 tes smoke dan suite penuh 295 tes lulus, Ruff 0 error | Docker Compose VPS tanpa secret baru + `rollback.sh` (**Gate 2**) |
| **Step 15** | 6 | P2 | Kategorisasi Error & Structured Redacted Logging | `Done` | 2026-11-30 | `arch(step-15)` | 15 tes terfokus dan suite penuh 306 tes lulus, Ruff 0 error | Korelasi `request_id`, `agent_id`, `tool`, scope, `error_category` |
| **Step 16** | 6 | P2 | Telemetri Token/Payload, Benchmark Diperluas & Eval Lexical vs Hybrid | `Done` | 2026-11-30 | `arch(step-16)` | 9 tes terfokus, CLI eval/dry-run, dan suite penuh 313 tes lulus, Ruff 0 error | Ukur token provider, payload bytes, p50/p95 & Recall@10 (**Gate 3**) |
| **Step 17** | 7A | P2 | *(Deferred)* Isolasi Koleksi & Audiens RAG di Sisi Server | `Deferred` | - | `arch(step-17)` | - | Dibuka kembali bila pilot HR diaktifkan |
| **Step 18** | 7A | P2 | *(Deferred)* Pilot Agent `hr_policy` Read-Only & Suite Isolasi HR | `Deferred` | - | `arch(step-18)` | - | Dibuka kembali bila dokumen & owner HR siap |
| **Step 19** | 7B/C | P2 | *(Deferred)* Hardening `TalentaConnector` Personal & Opsi Subset ERP | `Deferred` | - | `arch(step-19)` | - | Dibuka kembali bila fase HR personal / subset ID diminta |
| **Step 20** | 8 | P3 | *(Deferred)* Distributed Lock/Rate-Limit & Ekstraksi Shared Runtime | `Deferred` | - | `arch(step-20)` | - | Hanya bila beban >1 worker atau ≥2 konsumen independen |

---

## 4. Peta Alur Phase & Checkpoint Gate

```mermaid
flowchart TD
    subgraph M1["Milestone 1 — P0 (Step 1–6)"]
        P1["Phase 1: Step 1–4\nFail-Closed Auth & Trust Boundary"]
        P2["Phase 2: Step 5–6\nIntegritas Angka & Label Cabang"]
    end

    G1{{"CHECKPOINT GATE 1\nFull Suite + Verifikasi Staging P0"}}

    subgraph M2["Milestone 2 — P1 (Step 7–14)"]
        P3["Phase 3: Step 7–8\nPreflightHook Generik & Konfigurasi Efektif"]
        P4["Phase 4: Step 9–12\nValidasi Registrasi, Katalog & Onboarding"]
        P5["Phase 5: Step 13–14\nDependency Lock, Deploy SHA, Smoke & Rollback"]
    end

    G2{{"CHECKPOINT GATE 2\nFull Suite + Staging SHA + Latihan Rollback"}}

    subgraph M3["Milestone 3 — P2 Aktif (Step 15–16)"]
        P6["Phase 6: Step 15–16\nObservability Terstruktur, Token & Eval Ranking"]
    end

    G3{{"CHECKPOINT GATE 3\nReview Scope Aktif Selesai & Merge ke master"}}

    subgraph DEF["Scope Deferred (Step 17–20 — Dibuka Terpisah)"]
        P7["Phase 7: Step 17–19\nIsolasi RAG HR, Pilot hr_policy & Talenta"]
        P8["Phase 8: Step 20 (P3)\nScale-Out Multi-Worker & Ekstraksi Runtime"]
    end

    P1 --> P2 --> G1
    G1 --> P3 --> P4 --> P5 --> G2
    G2 --> P6 --> G3
    G3 -.->|"Bila dibuka nanti"| P7
    G3 -.->|"Bila kapasitas/konsumen menuntut"| P8
```

---

## 5. Rincian Pekerjaan Per Step

---

### Phase 1 (P0) — Hardening Otorisasi Baca Sensitif & Trust Boundary

#### Step 1: Fail-Closed RBAC pada `ScopedToolRetriever.eligible`
- **Target Files:**
  - `[MODIFY]` [app/framework/tool_registry.py](app/framework/tool_registry.py)
  - `[MODIFY]` [tests/v2/test_framework_tools_and_rag.py](tests/v2/test_framework_tools_and_rag.py)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Perbaiki `ScopedToolRetriever.eligible(self, tool: ToolDefinition, roles: tuple[str, ...] | None) -> bool` (baris 37–44):
     - Jika `tool.is_write and self._spec.approval_hook is None`: kembalikan `False`.
     - Jika `tool.required_permission is None`: kembalikan `True`.
     - Jika `not roles` (baik `roles is None` maupun `roles == ()`): kembalikan `False` (**fail-closed penuh**).
     - Kembalikan `"admin" in roles or tool.required_permission in roles`.
  2. Tambah unit test pada `tests/v2/test_framework_tools_and_rag.py` yang memastikan `roles=None` dan `roles=()` keduanya memblokir tool ber-`required_permission`, tetap meloloskan tool publik (`required_permission=None`), dan hanya meloloskan tool sensitif bila izin cocok atau `"admin"` hadir.
- **Definition of Done:** Tidak ada bypass di `ScopedToolRetriever.eligible` saat `roles is None`; seluruh test framework & kontrak V2 lulus.
- **Verifikasi Step 1:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_framework_tools_and_rag tests.v2.test_framework_core tests.v2.test_fastprint_v2_contracts
  ruff check app/framework/tool_registry.py tests/v2/test_framework_tools_and_rag.py
  ```
- **Commit & Tracking Step 1:**
  - Update status Step 1 → `Done` di Bagian 3 & tambahkan entri di Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/framework/tool_registry.py tests/v2/test_framework_tools_and_rag.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-01): enforce fail-closed RBAC when roles are missing in ScopedToolRetriever"
    ```

---

#### Step 2: Fail-Closed Company Grants pada `KnowledgeSearch.execute`
- **Target Files:**
  - `[MODIFY]` [app/framework/rag.py](app/framework/rag.py)
  - `[MODIFY]` [tests/v2/test_framework_tools_and_rag.py](tests/v2/test_framework_tools_and_rag.py)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Perbaiki `KnowledgeSearch.execute(self, params: dict, context: dict) -> dict` (baris 34–45):
     - Wajibkan `type(company_id) is int and company_id >= 1` **dan** `authorized_company_ids` hadir sebagai iterable non-kosong yang berisi `company_id` (tolak jika `allowed is None`, kosong, bukan koleksi integer, atau `company_id not in allowed`).
     - Jika ditolak: kembalikan `{"error": "A valid authorized company is required for knowledge search."}` tanpa memanggil `self._vector.search_knowledge(...)` maupun `self._connectors.execute_on(...)`.
  2. Tambah unit test untuk `authorized_company_ids` hilang (`None`), kosong (`[]`), tidak memuat `company_id`, `company_id` invalid (`0`, `-1`, `True`), dan valid — pastikan 0 panggilan ke PGVector maupun fallback connector saat ditolak.
- **Definition of Done:** Pembacaan PGVector langsung & fallback RAG mustahil terjadi tanpa `authorized_company_ids` yang sah dan cocok.
- **Verifikasi Step 2:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_framework_tools_and_rag tests.v2.test_framework_core
  ruff check app/framework/rag.py tests/v2/test_framework_tools_and_rag.py
  ```
- **Commit & Tracking Step 2:**
  - Update status Step 2 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/framework/rag.py tests/v2/test_framework_tools_and_rag.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-02): require explicit authorized_company_ids in KnowledgeSearch"
    ```

---

#### Step 3: Fail-Closed Role & Scope pada Pre-Hook PDF Attachment
- **Target Files:**
  - `[MODIFY]` [app/agents/fastprint_erp/hooks.py](app/agents/fastprint_erp/hooks.py)
  - `[MODIFY]` [tests/v2/test_fastprint_hooks_and_formatters.py](tests/v2/test_fastprint_hooks_and_formatters.py)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Perbaiki `fastprint_attachment_pre_hook` (baris 151–203):
     - Ubah cek role menjadi **fail-closed penuh**: jika `not roles` (`None` atau `[]`) atau tidak memuat `"accounting.view_bank"` / `"admin"`, tolak inspeksi PDF (`verification_status="ERROR"`, `short_circuit_answer`) dan masukkan `"reconcile_bank_statement"` ke `excluded_tools`.
     - Validasi `company_id = session_context.get("company_id")` valid dan termasuk dalam `authorized_company_ids` (wajib hadir & cocok) sebelum memanggil `connector.execute_tool("reconcile_bank_statement", {"mode": "inspect"}, ...)`.
     - Pastikan `attachments_trusted` yang bukan `True` tidak pernah memicu dispatch connector.
  2. Tambah unit test untuk `roles=None`, `roles=[]`, role salah, `attachments_trusted=False`, dan company tanpa grant — pastikan `connector.execute_tool` 0 kali dipanggil pada seluruh kasus ditolak.
- **Definition of Done:** Jalur inspeksi PDF fail-closed untuk role bank, trust lampiran, dan scope company.
- **Verifikasi Step 3:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_fastprint_hooks_and_formatters tests.v2.test_fastprint_v2_contracts
  ruff check app/agents/fastprint_erp/hooks.py tests/v2/test_fastprint_hooks_and_formatters.py
  ```
- **Commit & Tracking Step 3:**
  - Update status Step 3 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/agents/fastprint_erp/hooks.py tests/v2/test_fastprint_hooks_and_formatters.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-03): enforce fail-closed bank permission and scope checks in PDF pre-hook"
    ```

---

#### Step 4: Gateway Trust Boundary, CLI Explicit Context & Matriks Tes HTTP/SSE
- **Target Files:**
  - `[MODIFY]` [app/main.py](app/main.py)
  - `[MODIFY]` [cli.py](cli.py)
  - `[MODIFY]` [tests/test_security_p0_hardening.py](tests/test_security_p0_hardening.py), [tests/test_api_chat.py](tests/test_api_chat.py), [tests/test_production_readiness.py](tests/test_production_readiness.py), [tests/test_cli.py](tests/test_cli.py) *(penyesuaian kontrak fail-closed penuh)*
  - `[NEW]` `tests/v2/test_p0_read_access_hardening.py`
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Di `_build_workflow_kwargs` & `_build_agent_kwargs` (`app/main.py`):
     - Selalu set `context["service_key_verified"] = service_key_verified`.
     - Jika `not service_key_verified`: normalkan `user_roles = []` dan `authorized_company_ids = []` **meskipun** field tersebut dihilangkan (`None`) di payload.
     - Pada preflight `fastprint_erp`: tolak dengan HTTP `403` apabila `authorized_company_ids` hilang (`None`), kosong (`[]`), atau tidak beririsan dengan cabang yang diminta (**fail-closed penuh**, sesuai keputusan D2 `/grill-me`).
  2. Di `cli.py`: kirim context lokal eksplisit (`authorized_company_ids=[company_id]`, `user_roles` default lokal / dapat diatur via perintah CLI) agar developer lokal tetap bisa smoke-test lewat CLI tanpa melonggarkan trust boundary HTTP.
  3. Buat `tests/v2/test_p0_read_access_hardening.py` menguji **keduanya** (`POST /api/v1/chat` dan `POST /api/v1/chat/stream`) untuk 5 skenario: role/grant hilang (`None`), kosong (`[]`), valid dengan `X-Internal-Service-Key`, salah company, dan role dicabut — verifikasi **0 panggilan** ke `VectorService.search_knowledge` dan **0 panggilan** ke `DjangoCoreClient.execute_tool` (termasuk PDF inspect & RAG fallback) untuk seluruh kasus ditolak.
- **Definition of Done:** Seluruh jalur HTTP & SSE fail-closed penuh; CLI tetap fungsional dengan context eksplisit; suite keamanan & API lulus 100%.
- **Verifikasi Step 4:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_p0_read_access_hardening tests.v2.test_fastprint_v2_contracts tests.test_security_p0_hardening tests.test_production_readiness tests.test_api_chat tests.test_cli
  ruff check app/main.py cli.py tests/v2/test_p0_read_access_hardening.py tests/test_security_p0_hardening.py tests/test_api_chat.py tests/test_production_readiness.py tests/test_cli.py
  ```
- **Commit & Tracking Step 4:**
  - Update status Step 4 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/main.py cli.py tests/v2/test_p0_read_access_hardening.py tests/test_security_p0_hardening.py tests/test_api_chat.py tests/test_production_readiness.py tests/test_cli.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-04): enforce fail-closed gateway trust boundary and add HTTP/SSE access matrix"
    ```

---

### Phase 2 (P0) — Integritas Angka & Label Cakupan Cabang

#### Step 5: Helper Kanonik `format_scope_label` & Propagasi Metadata Cakupan
- **Target Files:**
  - `[MODIFY]` [app/agents/fastprint_erp/branches.py](app/agents/fastprint_erp/branches.py)
  - `[MODIFY]` [app/agents/fastprint_erp/hooks.py](app/agents/fastprint_erp/hooks.py)
  - `[MODIFY]` [app/agents/fastprint_erp/connector.py](app/agents/fastprint_erp/connector.py)
  - `[MODIFY]` [tests/v2/test_fastprint_connector_v2.py](tests/v2/test_fastprint_connector_v2.py)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Tambah helper kanonik `format_scope_label(...) -> str` di `app/agents/fastprint_erp/branches.py` mengikuti keputusan **D3 `/grill-me`**:
     - Jika ada cabang gagal/ditolak (`missing_company_ids` non-kosong): tampilkan `"Sebagian Cabang (X/Y berhasil)"`.
     - Jika `all_branches_requested=True` dan tidak ada cabang gagal/ditolak:
       - Bila mencakup seluruh `COMPANY_NAME_MAP` → `"Semua Cabang"`.
       - Bila hanya subset cabang berizin → `"Semua Cabang Terakses (N cabang)"`.
     - Jika cabang tertentu dipilih (bukan `all_branches_requested`):
       - Bila `<= 5` cabang → tampilkan daftar nama cabang aktual (`"Head Office, Main Store, Makassar, Jakarta"`).
       - Bila `> 5` cabang → tampilkan `"N Cabang Terpilih"`.
  2. Propagasikan `all_branches_requested` dan `requested_company_ids` dari `fastprint_branch_scope_pre_hook` (`hooks.py`) ke `tool_context` dan payload multi-company di `FastPrintConnectorV2.execute_tool` (`connector.py`).
  3. Ganti logika `"Semua Cabang" if len(scoped_ids) > 3` di `connector.py` (baris 273–278) agar memanggil `format_scope_label(...)`.
- **Definition of Done:** `branches.py` dan `connector.py` tidak pernah lagi memberi label `"Semua Cabang"` hanya karena `len > 3`.
- **Verifikasi Step 5:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_fastprint_connector_v2 tests.v2.test_fastprint_hooks_and_formatters
  ruff check app/agents/fastprint_erp/branches.py app/agents/fastprint_erp/hooks.py app/agents/fastprint_erp/connector.py tests/v2/test_fastprint_connector_v2.py
  ```
- **Commit & Tracking Step 5:**
  - Update status Step 5 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/agents/fastprint_erp/branches.py app/agents/fastprint_erp/hooks.py app/agents/fastprint_erp/connector.py tests/v2/test_fastprint_connector_v2.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-05): add canonical format_scope_label and propagate all_branches metadata"
    ```

---

#### Step 6: Anti-Koersi Nol Top Products & Sembunyikan Total Parsial Multi-Company (**CHECKPOINT GATE 1**)
- **Target Files:**
  - `[MODIFY]` [app/agents/fastprint_erp/formatters.py](app/agents/fastprint_erp/formatters.py)
  - `[MODIFY]` [app/agents/fastprint_erp/hooks.py](app/agents/fastprint_erp/hooks.py)
  - `[MODIFY]` [tests/v2/test_fastprint_hooks_and_formatters.py](tests/v2/test_fastprint_hooks_and_formatters.py)
  - `[NEW]` `tests/v2/test_p0_data_integrity.py`
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Ubah `_scope_title` di `formatters.py` (baris 65–66) agar mendelegasikan ke `format_scope_label(...)` dengan metadata `all_branches_requested`, `company_errors`, dan `unauthorized_companies`.
  2. Perbaiki `_aggregate_top_products` (baris 300–350):
     - Hapus seluruh koersi `_number(...) or Decimal("0")`.
     - Cek `is None` secara eksplisit: nilai nol ERP sah (`Decimal("0")`) tetap tampil sebagai `0` / `Rp 0,00`; nilai `None`/rusak menandai komponen tidak lengkap sehingga nilai agregat metrik tersebut menjadi `None` (`—`).
  3. Perbaiki `_append_top_products_block` (baris 353–372) dan `_multi_report` (baris 214–240) mengikuti keputusan **D4 `/grill-me`**:
     - Tetap tampilkan baris cabang/produk yang valid + `"—"` pada nilai hilang/rusak.
     - Jika ada nilai metrik rusak/hilang **atau** ada `company_errors`/`unauthorized_companies`, **sembunyikan angka Total** dan tampilkan catatan eksplisit `"Total tidak dapat dihitung (sebagian data metrik/cabang tidak tersedia)"`.
  4. Buat `tests/v2/test_p0_data_integrity.py` mencakup fixture wajib: nilai hilang (`None`), nilai rusak (`"abc"`, `"NaN"`, `True`), nol valid ERP (`0`, `0.0`), 4 cabang pilihan (bukan `"Semua Cabang"`), 6 cabang pilihan (`"6 Cabang Terpilih"`), dan 1 cabang gagal/403.
- **Definition of Done:** Seluruh kriteria penerimaan P0 integritas angka & label cabang lulus; **seluruh test suite repo & lint lulus 100%**.
- **Verifikasi Step 6 (Full Gate 1):**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_p0_data_integrity tests.v2.test_fastprint_hooks_and_formatters tests.v2.test_audit_19_turns_replay
  .venv/bin/python -m unittest discover tests
  ruff check app cli.py scripts tests
  ```
- **Commit & Tracking Step 6:**
  - Update status Step 6 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/agents/fastprint_erp/formatters.py app/agents/fastprint_erp/hooks.py tests/v2/test_fastprint_hooks_and_formatters.py tests/v2/test_p0_data_integrity.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-06): remove zero coercion and omit incomplete totals with honest scope labels"
    ```
- **CHECKPOINT GATE 1:** Berhenti setelah Step 6 di-commit. Verifikasi checklist Gate 1 (Bagian 6) sebelum memulai Phase 3 (Step 7).

---

### Phase 3 (P1) — Konsistensi Preflight Scope & Konfigurasi Efektif

#### Step 7: Kontrak `PreflightHook` di `AgentSpec` & Lepas Hardcode Gateway
- **Target Files:**
  - `[MODIFY]` [app/framework/spec.py](app/framework/spec.py)
  - `[MODIFY]` [app/agents/fastprint_erp/hooks.py](app/agents/fastprint_erp/hooks.py)
  - `[MODIFY]` [app/agents/fastprint_erp/agent.py](app/agents/fastprint_erp/agent.py)
  - `[MODIFY]` [app/agents/fastprint_erp/connector.py](app/agents/fastprint_erp/connector.py) *(cleanup client di `aclose`)*
  - `[MODIFY]` [app/main.py](app/main.py)
  - `[MODIFY]` [tests/v2/test_framework_core.py](tests/v2/test_framework_core.py)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Tambah `PreflightResult(allowed=True, status_code=200, detail="", context_updates=...)`, protokol `PreflightHook`, dan field `preflight_hooks: tuple[PreflightHook, ...] = ()` pada `AgentSpec` (`app/framework/spec.py`).
  2. Pindahkan preflight scope ERP menjadi `fastprint_erp_preflight_hook` di `app/agents/fastprint_erp/hooks.py` dan pasang pada `build_fastprint_agent()`.
  3. Di `app/main.py`: hapus cabang `if spec.agent_id == "fastprint_erp":` dan import `resolve_requested_scope`; eksekusi `spec.preflight_hooks` secara agnostik pada `/api/v1/chat` dan `/api/v1/chat/stream`.
  4. Pastikan AST test 0 import FastPrint di `app/framework/` tetap hijau.
- **Definition of Done:** Setiap spec ERP yang memasang `fastprint_erp_preflight_hook` mendapat perlindungan gateway identik tanpa hardcode ID di `app/main.py`.
- **Verifikasi Step 7:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_framework_core tests.v2.test_fastprint_v2_contracts tests.test_api_chat tests.test_security_p0_hardening
  ruff check app/framework/spec.py app/agents/fastprint_erp/hooks.py app/agents/fastprint_erp/agent.py app/agents/fastprint_erp/connector.py app/main.py
  ```
- **Commit & Tracking Step 7:**
  - Update status Step 7 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/framework/spec.py app/agents/fastprint_erp/hooks.py app/agents/fastprint_erp/agent.py app/agents/fastprint_erp/connector.py app/main.py tests/v2/test_framework_core.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-07): move ERP preflight scope check from gateway to AgentSpec PreflightHook"
    ```

---

#### Step 8: Konfigurasi Efektif `ENABLE_RAG` & Sinkronisasi `/health/ready`
- **Target Files:**
  - `[MODIFY]` [app/agents/fastprint_erp/agent.py](app/agents/fastprint_erp/agent.py)
  - `[MODIFY]` [app/main.py](app/main.py)
  - `[NEW]` `tests/v2/test_p1_preflight_and_config.py`
  - `[MODIFY]` [tests/test_production_readiness.py](tests/test_production_readiness.py)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Di `build_fastprint_agent(*, enable_rag: bool | None = None)`: gunakan `bool(settings.ENABLE_RAG)` bila `enable_rag is None` (bukan hardcoded `True`).
  2. Di `/health/ready` (`app/main.py`): evaluasi registry di composition root (`app.state.agent_registry`), laporkan `rag_enabled` berdasarkan konfigurasi efektif agent terdaftar (`any(spec.enable_rag ...)`), serta daftar `agents_registered` tanpa secret/URL.
  3. Buat `tests/v2/test_p1_preflight_and_config.py` yang menguji 2 ID agent ERP berbeda (scope 403 & sticky branch) dan `ENABLE_RAG=True/False` pada kedua endpoint `/api/v1/chat`, `/api/v1/chat/stream`, dan `/health/ready`.
- **Definition of Done:** `/health/ready` selalu konsisten dengan tool RAG yang benar-benar aktif di runtime; 2 ID agent ERP berperilaku seragam.
- **Verifikasi Step 8:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_p1_preflight_and_config tests.test_production_readiness tests.v2.test_fastprint_v2_contracts
  ruff check app/agents/fastprint_erp/agent.py app/main.py tests/v2/test_p1_preflight_and_config.py tests/test_production_readiness.py
  ```
- **Commit & Tracking Step 8:**
  - Update status Step 8 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/agents/fastprint_erp/agent.py app/main.py tests/v2/test_p1_preflight_and_config.py tests/test_production_readiness.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-08): align effective ENABLE_RAG config with composition root and readiness check"
    ```

---

### Phase 4 (P1) — Validasi Registrasi, Kepemilikan Katalog Tool & Onboarding

#### Step 9: Validasi Referensi Tool → Connector & Pinned Tools saat Registrasi
- **Target Files:**
  - `[MODIFY]` [app/framework/spec.py](app/framework/spec.py)
  - `[MODIFY]` [app/framework/registry.py](app/framework/registry.py)
  - `[MODIFY]` [tests/v2/test_framework_contracts.py](tests/v2/test_framework_contracts.py)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Di `AgentSpec.__post_init__`:
     - Validasi setiap `tool.connector` yang bukan `None` ada di `self.connectors`.
     - Validasi `rag_fallback_connector` (jika `enable_rag=True` & diset) ada di `self.connectors`.
     - Validasi setiap `pinned_tools` ada pada daftar `tool.name` (atau `"search_knowledge_base"` saat `enable_rag=True`).
  2. Di `AgentRegistry.register(spec)`: bila `connector.get_supported_tools()` non-kosong, validasi setiap tool yang menunjuk ke connector tersebut memang didukung.
  3. Tambah unit test negatif & positif di `tests/v2/test_framework_contracts.py`.
- **Definition of Done:** Salah ketik nama connector/tool langsung raise `ValueError` saat registrasi startup sebelum melayani trafik.
- **Verifikasi Step 9:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_framework_contracts tests.v2.test_framework_core tests.v2.test_framework_tools_and_rag tests.v2.test_reference_agent_litmus
  ruff check app/framework/spec.py app/framework/registry.py tests/v2/test_framework_contracts.py
  ```
- **Commit & Tracking Step 9:**
  - Update status Step 9 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/framework/spec.py app/framework/registry.py tests/v2/test_framework_contracts.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-09): validate tool-to-connector and pinned tool references at registration time"
    ```

---

#### Step 10: Test Konsistensi Katalog 37 Tool & Migrasi Kepemilikan ke Plugin FastPrint
- **Target Files:**
  - `[NEW]` `tests/v2/test_fastprint_catalog_consistency.py`
  - `[NEW]` `app/agents/fastprint_erp/catalog.py`
  - `[MODIFY]` [app/agents/fastprint_erp/tools.py](app/agents/fastprint_erp/tools.py)
  - `[MODIFY]` [app/services/tool_registry_service.py](app/services/tool_registry_service.py)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Buat `tests/v2/test_fastprint_catalog_consistency.py` (safety net): verifikasi paritas 1-to-1 antara katalog FastPrint, `FASTPRINT_TOOLS`, `TOOL_DOMAIN_MAP`, `FastPrintConnectorV2.get_supported_tools()`, validitas `schema_cls` untuk `sanitize_json_schema_for_tool_calling`, dan kelulusan `AgentRegistry.register(build_fastprint_agent())`.
  2. Pindahkan definisi 37 tool FastPrint ke `app/agents/fastprint_erp/catalog.py`.
  3. Ubah `app/services/tool_registry_service.py` agar `ToolRegistryService` menerima `tool_definitions` terinjeksi (dengan re-export `CORE_TOOL_DEFINITIONS` kompatibel sementara) dan perbaiki import shim baris 1546 ke `app.agents.fastprint_erp.schemas`.
- **Definition of Done:** Kepemilikan deklarasi tool berada di plugin `app/agents/fastprint_erp/catalog.py`; seluruh test katalog & registry lulus 100%.
- **Verifikasi Step 10:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_fastprint_catalog_consistency tests.test_tool_registry tests.test_schemas_tools tests.v2.test_fastprint_v2_contracts
  ruff check app/agents/fastprint_erp/catalog.py app/agents/fastprint_erp/tools.py app/services/tool_registry_service.py tests/v2/test_fastprint_catalog_consistency.py
  ```
- **Commit & Tracking Step 10:**
  - Update status Step 10 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/agents/fastprint_erp/catalog.py app/agents/fastprint_erp/tools.py app/services/tool_registry_service.py tests/v2/test_fastprint_catalog_consistency.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-10): add catalog consistency suite and move FastPrint tool catalog to domain plugin"
    ```

---

#### Step 11: Audit & Deprecation `ConnectorRegistry` Global + Compatibility Shims
- **Target Files:**
  - `[MODIFY]` [app/connectors/registry.py](app/connectors/registry.py)
  - `[MODIFY]` `app/schemas/tools.py`
  - `[MODIFY]` `app/services/django_client.py`
  - `[MODIFY]` [tests/v2/test_fastprint_connector_v2.py](tests/v2/test_fastprint_connector_v2.py), [tests/v2/test_fastprint_v2_contracts.py](tests/v2/test_fastprint_v2_contracts.py)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Migrasikan seluruh import di `tests/v2/` yang masih memakai shim `app.services.django_client` / `app.schemas.tools` ke modul kanonik `app.agents.fastprint_erp.*`.
  2. Tambah catatan deprecation eksplisit di `app/connectors/registry.py` (jalur aktif: `AgentConnectorRegistry` per `AgentSpec`), `app/schemas/tools.py`, dan `app/services/django_client.py` tanpa memutus kompatibilitas test legacy yang belum bermigrasi.
- **Definition of Done:** Seluruh jalur runtime & `tests/v2/` memakai modul kanonik; jalur deprecate terdokumentasi jelas.
- **Verifikasi Step 11:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_fastprint_connector_v2 tests.v2.test_fastprint_v2_contracts tests.test_connectors_and_dynamic_config tests.test_django_client tests.test_schemas_tools
  ruff check app/connectors/registry.py app/schemas/tools.py app/services/django_client.py tests/v2/test_fastprint_connector_v2.py tests/v2/test_fastprint_v2_contracts.py
  ```
- **Commit & Tracking Step 11:**
  - Update status Step 11 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/connectors/registry.py app/schemas/tools.py app/services/django_client.py tests/v2/test_fastprint_connector_v2.py tests/v2/test_fastprint_v2_contracts.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-11): migrate v2 tests off shims and mark legacy ConnectorRegistry/shims deprecated"
    ```

---

#### Step 12: Reference Agent HTTP (2 Identitas), Typed Context & Dokumen Onboarding
- **Target Files:**
  - `[NEW]` `app/framework/context_types.py`
  - `[NEW]` `tests/v2/test_reference_agent_http.py`
  - `[MODIFY]` [docs/ARCHITECTURE_MAP.md](docs/ARCHITECTURE_MAP.md)
  - `[NEW]` `docs/ONBOARDING_AND_AGENT_CONTRACT.md`
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Tambah `app/framework/context_types.py` (`TypedDict` non-breaking untuk `UserContext`, `SessionContext`, `UIMetadata`).
  2. Buat `tests/v2/test_reference_agent_http.py`: contoh agent baca kedua terdaftar di `app.state.agent_registry` dengan fake connector, diuji melalui `POST /api/v1/chat` & `POST /api/v1/chat/stream` dengan 2 identitas berbeda + akses negatif (401/403/404, salah company, role tidak cukup, isolasi thread).
  3. Perbarui `docs/ARCHITECTURE_MAP.md`: ganti semua path absolut lokal dengan link relatif portabel, tambah **Trace 1 (Chat ERP Normal)** & **Trace 2 (Inspeksi PDF + Rekonsiliasi)**, dan dokumentasikan kontrak kunci dict + urutan `pre_run_hooks`.
  4. Buat `docs/ONBOARDING_AND_AGENT_CONTRACT.md`: panduan cepat checkout → test → demo agent → HTTP chat/stream → regression suite → staging deploy & rollback, plus template **Kontrak Minimum per Agent** & checklist PR review.
- **Definition of Done:** 0 path absolut lokal di `docs/ARCHITECTURE_MAP.md`; reference agent HTTP 2 identitas lulus; panduan onboarding & kontrak minimum lengkap.
- **Verifikasi Step 12:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_reference_agent_http tests.v2.test_framework_core
  ruff check app/framework/context_types.py tests/v2/test_reference_agent_http.py
  grep -n "file://" docs/ARCHITECTURE_MAP.md || echo "OK: no developer absolute paths"
  ```
- **Commit & Tracking Step 12:**
  - Update status Step 12 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/framework/context_types.py tests/v2/test_reference_agent_http.py docs/ARCHITECTURE_MAP.md docs/ONBOARDING_AND_AGENT_CONTRACT.md RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-12): add HTTP reference agent test, typed context contracts, and onboarding docs"
    ```

---

### Phase 5 (P1) — Reprodusibilitas Rilis, CI/CD, Smoke Staging & Rollback

#### Step 13: Pin Versi Dependency (`requirements.in` + Locked `requirements.txt`)
- **Target Files:**
  - `[NEW]` `requirements.in`
  - `[MODIFY]` [requirements.txt](requirements.txt)
  - `[MODIFY]` [Dockerfile](Dockerfile)
  - `[MODIFY]` [.github/workflows/deploy.yml](.github/workflows/deploy.yml)
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Simpan daftar dependensi top-level manusiawi di `requirements.in`.
  2. Pin versi eksak (`==`) yang teruji di Python 3.11 pada `requirements.txt` sehingga build Docker & CI deterministik.
  3. Pastikan `Dockerfile` dan `.github/workflows/deploy.yml` menggunakan `requirements.txt` ter-pin (serta pin versi `ruff` di CI).
- **Definition of Done:** Seluruh dependency di `requirements.txt` ter-pin eksak dan lulus full test suite.
- **Verifikasi Step 13:**
  ```bash
  .venv/bin/python -m unittest discover tests
  ruff check app cli.py scripts tests
  ```
- **Commit & Tracking Step 13:**
  - Update status Step 13 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add requirements.in requirements.txt Dockerfile .github/workflows/deploy.yml RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-13): pin tested Python dependencies for reproducible CI and container builds"
    ```

---

#### Step 14: Deploy Tested SHA, Build-Before-Restart, Readiness Smoke & Rollback (**CHECKPOINT GATE 2**)
- **Target Files:**
  - `[MODIFY]` [app/main.py](app/main.py) *(field aman `"revision"` dari `APP_GIT_SHA` pada `/health`)*
  - `[MODIFY]` [Dockerfile](Dockerfile) & [docker-compose.yml](docker-compose.yml)
  - `[MODIFY]` [.github/workflows/deploy.yml](.github/workflows/deploy.yml)
  - `[MODIFY]` [scripts/deploy.sh](scripts/deploy.sh)
  - `[NEW]` `scripts/rollback.sh`
  - `[NEW]` `scripts/smoke_staging.py`
  - `[NEW]` `tests/v2/test_smoke_staging.py`
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Tambah `ARG APP_GIT_SHA=unknown` / `ENV APP_GIT_SHA=${APP_GIT_SHA}` di `Dockerfile` & `docker-compose.yml`, serta tampilkan `"revision"` aman pada `/health` (tanpa secret).
  2. Di `.github/workflows/deploy.yml`: kirim exact `${{ github.sha }}` ke VPS (`git fetch origin && git checkout --force "${COMMIT_SHA}"`) tanpa perlu secret atau registry baru.
  3. Perbaiki `scripts/deploy.sh` (tetap Docker Compose di VPS, pertahankan cabang `systemd` sebagai fallback):
     - Catat SHA lama ke `.previous_sha` dan tag image aktif lama ke `erp-ai-orchestrator:previous`.
     - Jalankan `docker compose build` **sebelum** `docker compose up -d --remove-orphans` (tanpa `down` sebelum build!).
     - Verifikasi `/health` **dan** `/health/ready` pasca-start.
  4. Buat `scripts/rollback.sh` untuk memulihkan image `:previous` / `.previous_sha` dan memverifikasi `/health` + `/health/ready`.
  5. Buat `scripts/smoke_staging.py` + `tests/v2/test_smoke_staging.py` untuk verifikasi `/health` (SHA), `/health/ready`, negative auth 401/403, dan query baca read-only opsional via env.
- **Definition of Done:** Syntax bash valid, unit test smoke & full suite lulus 100%, lint 0 error.
- **Verifikasi Step 14 (Full Gate 2):**
  ```bash
  bash -n scripts/deploy.sh scripts/rollback.sh
  .venv/bin/python -m unittest tests.v2.test_smoke_staging
  .venv/bin/python -m unittest discover tests
  ruff check app cli.py scripts tests
  ```
- **Commit & Tracking Step 14:**
  - Update status Step 14 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/main.py Dockerfile docker-compose.yml .github/workflows/deploy.yml scripts/deploy.sh scripts/rollback.sh scripts/smoke_staging.py tests/v2/test_smoke_staging.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-14): deploy tested git SHA with build-before-restart, readiness smoke, and rollback"
    ```
- **CHECKPOINT GATE 2:** Berhenti setelah Step 14 di-commit. Praktikkan 1 siklus deploy + smoke staging + rollback di VPS staging sebelum memulai Phase 6.

---

### Phase 6 (P2) — Observability Terstruktur, Telemetri Token/Biaya & Evaluasi Ranking

#### Step 15: Kategorisasi Error & Structured Redacted Logging
- **Target Files:**
  - `[MODIFY]` [app/framework/graph/engine.py](app/framework/graph/engine.py)
  - `[MODIFY]` [app/main.py](app/main.py)
  - `[NEW]` `tests/v2/test_observability_logging.py`
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Klasifikasikan error di `execute_tools` / `dispatch` (`engine.py`) menjadi `error_category`: `permission_denied`, `validation_error`, `upstream_timeout`, `upstream_http_4xx`, `upstream_http_5xx`, `rag_unavailable`, `invalid_connector_response`, `connector_exception`.
  2. Emit structured log teredaksi mengorelasikan `request_id`, `agent_id`, `tool_name`, `effective_company_ids`, `elapsed_ms`, `payload_bytes`, `records_found`, `error_category`, `status`.
  3. Verifikasi dengan `assertLogs` bahwa token, `INTERNAL_SERVICE_KEY`, dan konten PDF/rekening tidak pernah masuk log.
- **Definition of Done:** Insiden gagal bisa ditelusuri lewat `request_id` + `error_category` tanpa menyimpan rahasia/PII.
- **Verifikasi Step 15:**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_observability_logging tests.v2.test_framework_core
  ruff check app/framework/graph/engine.py app/main.py tests/v2/test_observability_logging.py
  ```
- **Commit & Tracking Step 15:**
  - Update status Step 15 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/framework/graph/engine.py app/main.py tests/v2/test_observability_logging.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-15): add categorized tool error telemetry and redacted structured request logs"
    ```

---

#### Step 16: Telemetri Token/Payload, Benchmark Diperluas & Evaluasi Lexical vs Hybrid Ranking (**CHECKPOINT GATE 3**)
- **Target Files:**
  - `[MODIFY]` [app/framework/graph/engine.py](app/framework/graph/engine.py)
  - `[MODIFY]` [app/main.py](app/main.py)
  - `[MODIFY]` [scripts/benchmark_v2_audit.py](scripts/benchmark_v2_audit.py)
  - `[NEW]` `scripts/eval_tool_ranking.py`
  - `[NEW]` `tests/v2/test_telemetry_and_ranking_eval.py`
  - `[MODIFY]` [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md)
- **Lingkup Perubahan:**
  1. Akumulasi `usage_metadata` (`input_tokens`, `output_tokens`, `total_tokens`), `llm_elapsed_ms`, dan `payload_bytes` ToolMessage pada `engine.py` (warning log bila payload > 32 KB); ekspos header non-sensitif (`X-Orchestrator-Input-Tokens`, `X-Orchestrator-Output-Tokens`) di `app/main.py`.
  2. Perluas `scripts/benchmark_v2_audit.py` untuk melaporkan token, `llm_calls`, p50/p95, dan breakdown per jenis skenario.
  3. Buat `scripts/eval_tool_ranking.py` untuk membandingkan Recall@10, MRR, dan latensi **lexical-only** vs **hybrid PGVector+FTS RRF** pada katalog 37 tool.
- **Definition of Done:** Token, payload size, p50/p95, dan perbandingan ranking terukur; **seluruh test suite repo & lint lulus 100%**.
- **Verifikasi Step 16 (Full Gate 3):**
  ```bash
  .venv/bin/python -m unittest tests.v2.test_telemetry_and_ranking_eval tests.v2.test_audit_19_turns_replay
  .venv/bin/python scripts/benchmark_v2_audit.py --dry-run > /dev/null
  .venv/bin/python scripts/eval_tool_ranking.py --mode lexical
  .venv/bin/python -m unittest discover tests
  ruff check app cli.py scripts tests
  ```
- **Commit & Tracking Step 16:**
  - Update status Step 16 → `Done` di Bagian 3 & Bagian 7.
  - Jalankan commit lokal:
    ```bash
    git add app/framework/graph/engine.py app/main.py scripts/benchmark_v2_audit.py scripts/eval_tool_ranking.py tests/v2/test_telemetry_and_ranking_eval.py RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md
    git commit -m "arch(step-16): track provider token/payload telemetry and add lexical vs hybrid ranking eval"
    ```
- **CHECKPOINT GATE 3:** Seluruh scope aktif (**Step 1–16**) selesai. Siapkan review branch `feat/agent-architecture-hardening` untuk merge ke `master`.

---

### Scope Ditunda (`Deferred`) — Phase 7 (HR) & Phase 8 (P3 Scale-Out)

> Bagian ini dipertahankan sebagai referensi roadmap masa depan dan **TIDAK dieksekusi** selama fokus masih pada Phase 1–6 (FastPrint ERP).

- **Step 17 (`arch(step-17)` — Deferred):** Isolasi koleksi & audiens RAG di sisi server (`collection`, `audience`, `effective_from`/`effective_until`) pada `vector_service.py`, `ingest_knowledge.py`, `rag.py`, `spec.py`, dan `fastprint_erp/agent.py`.
- **Step 18 (`arch(step-18)` — Deferred):** Pilot agent `hr_policy` read-only (`app/agents/hr/`, kutipan sumber, tolak tanpa bukti/kedaluwarsa, test lintas company/koleksi) setelah pemilik HR menyetujui dokumen & matriks audiens.
- **Step 19 (`arch(step-19)` — Deferred):** Hardening `TalentaConnector` (server-side `principal -> employee_id`, cek status HTTP, field allowlist, isolasi 2 pegawai dalam 1 company) & opsi subset Finance/Inventory bila bisnis butuh ID terpisah.
- **Step 20 (`arch(step-20)` — Deferred):** Scale-out multi-worker (distributed thread lock di `checkpointer.py` & rate limiter lintas worker di `rate_limit.py`) serta ekstraksi paket runtime berversi di `pyproject.toml` hanya jika beban >1 instance atau ada ≥2 konsumen independen.

---

## 6. Checklist Checkpoint Gates (Staging & Operasional)

Perintah dan bukti yang perlu dikumpulkan tersedia di [runbook staging](docs/ONBOARDING_AND_AGENT_CONTRACT.md#runbook-eksekusi-checkpoint-gate-13-di-staging).

### Gate 1 — Setelah Step 6 (Seluruh P0 Selesai)
- [x] `unittest discover tests` lulus 100% & `ruff check app cli.py scripts tests` mengembalikan 0 error. Verifikasi lokal 2026-11-30: 281 tes lulus.
- [ ] Uji 2 akun staging melalui Django BFF (Finance vs non-Finance, cabang terbatas vs multi-cabang) pada chat & SSE: akses sah berjalan normal, akses negatif ditolak tanpa membaca PGVector/ERP.
  - BFF saat ini hanya menerima superuser. Akun non-superuser menguji penolakan di BFF. Penolakan per role di agent tercakup pada tes kontrak HTTP/SSE lokal. Implementasi P1 dilanjutkan atas arahan user sambil menunggu hasil staging.
- [ ] Cocokkan laporan P&L, Neraca, Top Products, dan Stok multi-cabang di staging dengan snapshot ERP aktual (nol valid tampil `0`, nilai hilang tampil `—` tanpa angka Total, 4 cabang pilihan menampilkan nama cabang aktual bukan `"Semua Cabang"`).

### Gate 2 — Setelah Step 14 (Seluruh P1 Selesai)
- [x] `unittest discover tests` & `ruff check` lulus 100%; AST guard 0 import FastPrint di `app/framework/` tetap hijau. Verifikasi lokal 2026-11-30: 295 tes lulus.
- [ ] Developer kedua telah mencoba `docs/ONBOARDING_AND_AGENT_CONTRACT.md` (menambah 1 tool baca + test akses negatif) dan gap dokumentasi sudah ditutup.
- [ ] Deploy staging menampilkan `revision` (SHA eksak CI), `scripts/smoke_staging.py` lulus, dan `scripts/rollback.sh` telah dipraktikkan minimal 1 kali dengan hasil `/health/ready` `200 OK`.

### Gate 3 — Setelah Step 16 (Seluruh Scope Aktif Selesai)
- [ ] Laporan benchmark staging menampilkan token aktual, ukuran payload, p50/p95, dan hasil evaluasi lexical vs hybrid ranking.
- [ ] Satu simulasi request gagal dapat ditelusuri end-to-end lewat `request_id` + `error_category` tanpa kebocoran token/PII.
- [ ] Branch `feat/agent-architecture-hardening` siap direview & di-merge ke `master`.

---

## 7. Log Progres Eksekusi

> Tambahkan **1 entri** tepat sebelum melakukan commit setiap kali 1 step selesai dikerjakan dan diverifikasi.

- **2026-11-30 — Baseline Plan:** Dokumen rencana step-by-step dikunci berdasarkan hasil `/grill-me` (scope aktif Step 1–16, Step 17–20 `Deferred`; branch kerja `feat/agent-architecture-hardening`). Menunggu konfirmasi user untuk mulai **Step 1**.
- **2026-11-30 — Step 1:** Tool baca dengan izin khusus mewajibkan role yang cocok atau admin (18 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 2:** Pencarian RAG memvalidasi company dan grants sebelum membaca PGVector atau menjalankan fallback (13 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 3:** Inspeksi PDF mewajibkan trust lampiran, role bank, dan company grant yang cocok (17 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 4:** Gateway chat dan SSE memerlukan grant company dari BFF terverifikasi; CLI mengirim konteks lokal eksplisit (272 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 5:** Label kanonik membedakan cabang terpilih, semua cabang terakses, dan hasil parsial (28 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 6:** Laporan mempertahankan nol ERP, menandai nilai tidak tersedia, dan menahan total parsial (20 tes terfokus dan 281 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 7:** Gateway menjalankan preflight dari spec aktif untuk chat dan SSE; plugin FastPrint memiliki aturan scope (53 tes terfokus dan suite penuh 282 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 8:** Status kesiapan membaca agent aktif; chat dan SSE menghormati konfigurasi RAG serta menggunakan preflight yang sama untuk dua ID ERP (25 tes terfokus dan suite penuh 285 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 9:** Validasi startup menolak referensi connector dan pinned tool yang keliru (21 tes terfokus dan suite penuh 287 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 10:** Plugin FastPrint memiliki 37 deklarasi tool; registrasi dan dispatch konsisten dengan katalog (42 tes terfokus dan suite penuh 289 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 11:** Runtime dan tes V2 mengakses modul kanonik; alias dan registry lama ditandai deprecated (75 tes terfokus dan suite penuh 289 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 12:** Ditambahkan kontrak konteks, contoh agent HTTP dua identitas, trace, dan panduan onboarding dengan tautan relatif (11 tes terfokus dan suite penuh 291 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 13:** Dependency langsung dan transitif dikunci; pip check dan resolusi wheel Linux x86_64 lulus (291 tes lulus di virtualenv Python 3.11 bersih, Ruff 0 error).
- **2026-11-30 — Step 14:** Deploy memakai SHA CI, build sebelum restart, dan menguji health/readiness; simulasi lokal gagal-build, retry, dan rollback lulus (4 tes smoke dan suite penuh 295 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 15:** Dispatch engine mengklasifikasikan 8 kategori error tool dan mencatat structured JSON log teredaksi di engine serta gateway chat/SSE berkorelasi `request_id` tanpa membocorkan token/key/PDF (15 tes terfokus dan suite penuh 306 tes lulus, Ruff 0 error).
- **2026-11-30 — Step 16:** Engine mengakumulasi token provider (`usage_metadata`), `llm_elapsed_ms`, dan `payload_bytes` ToolMessage (+ warning log >32 KB); gateway mengekspor header `X-Orchestrator-Input-Tokens`/`X-Orchestrator-Output-Tokens`; `benchmark_v2_audit.py` diperluas dengan token, `llm_calls`, p50/p95, dan breakdown skenario; `eval_tool_ranking.py` mengukur Recall@10, MRR, dan latensi lexical vs hybrid pada 37 tool (9 tes terfokus, `--dry-run`, `--mode lexical`, suite penuh 313 tes lulus, Ruff 0 error).
- **2026-12-01 — Post-Step-16 Hygiene & Re-Audit:** Menyinkronkan field telemetri `UIMetadata` di `context_types.py`, memindahkan cleanup shared Django client dari `app/main.py` ke `FastPrintConnectorV2.aclose()` (+ AST guard gateway 0 direct import `fastprint_erp`), mengekstrak helper observability ke `app/framework/graph/telemetry.py` (`a1bd938`, 316 tes lulus, Ruff 0 error), lalu memperbarui re-audit scorecard 12 dimensi di `docs/ASSESSMENT_ARSITEKTUR_AGENT.md` (rata-rata 5,50 → 7,00/10; 11/12 naik, Scalability tetap 5/10) dan sinkronisasi `docs/ARCHITECTURE_MAP.md`.

- **2026-12-01 · Fase lanjutan 1 (`d03cc9c`)**. Katalog tunggal, penghapusan tiga shim, dan AST guard lima bagian shared core. 95 tes terfokus lulus.
- **Fase lanjutan 2 (`d7d6c78`)**. JSON model maksimal 32 KB dan formatter memakai hasil utuh. Ranking 37 tool menghasilkan Recall@10 1,000 dan MRR 0,9685. 19 tes terfokus lulus.
- **Fase lanjutan 3 (`0b658cc`)**. ACL gateway menegakkan role dan grant perusahaan untuk chat dan SSE. 37 tes terfokus lulus.
- **Fase lanjutan 4 (`811f47d`)**. Runner per request mengukur TTFT provider. Token SSE dikirim live saat schema tool kosong. 44 tes terfokus lulus.
- **Fase lanjutan 5 (`d6099e9`)**. `/metrics` berformat Prometheus dan smoke staging memeriksa autentikasi serta SSE. 23 tes terfokus lulus.
- **Perbaikan review (`0a6184c`)**. Validasi opt-out ACL, cakupan daftar company, penyaringan marker, dan paritas jawaban deterministik.
- **Fase lanjutan 6**. Runbook Gate 1–3 dan re-audit 12 dimensi diperbarui. Suite lokal 327 tes, Ruff, benchmark dry-run, dan ranking leksikal lulus. Gate staging masih terbuka.
- **2026-12-01 · Perbaikan Pasca-Audit (`b2b461c`)**. Kompaksi payload diubah menjadi agnostik domain (`_PROTECTED_LIST_FIELDS` + `_PRIORITY_FIELDS`) agar list ERP (`products`, `bills`, `orders`, dll.) tidak jatuh ke `omitted`; counter Prometheus dijaga monoton non-negatif; log `chat_request` chat & SSE kini mencatat `llm_payload_bytes` dan `compacted_tools_count` (330 tes lulus, Ruff 0 error).
- **2026-12-01 · Track 1 + 1B (`d9f8857`..`ec7a350`)**. Menambahkan trigger CI `pull_request` (tanpa memicu deploy) & Docker `HEALTHCHECK` `/health/ready`, memindahkan 5 helper ERP dari `app/core/context.py` (`853 → 34` LOC) ke `app/agents/fastprint_erp/text_utils.py` sambil menghapus dead code V1, mengekstrak `app/gateway/{security,telemetry,streaming}.py` dari `app/main.py` (`823 → 405` LOC) dengan AST guard 6-layer, dan menyinkronkan dokumen audit & peta arsitektur (skor lokal `99/120 = 8,25/10`, 331 tes lulus, Ruff 0 error).

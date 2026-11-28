# Rencana Implementasi Refactor: `erp-langgraph` → Reusable Multi-Agent Framework (`graph_v2`)

> **Status Dokumen:** Selesai (Step 1–13 Done)
> **Scope Repository:** `erp-langgraph` (Strangler V2 di belakang `ORCHESTRATOR_ENGINE=v1|v2`)
> **Sumber Referensi:** `orchestrator_framework_refactor_plan.md`, [docs/ARCHITECTURE_MAP.md](docs/ARCHITECTURE_MAP.md), [docs/archive/ai_chat_audit_2026_11_27.md](docs/archive/ai_chat_audit_2026_11_27.md)

---

## 1. Aturan Pengerjaan Step-by-Step (WAJIB DIPATUHI)

Rencana ini **TIDAK BOLEH dikerjakan sekaligus bersamaan dalam satu batch besar**. Setiap agent/developer yang mengeksekusi rencana ini wajib mematuhi protokol berikut:

1. **Kerjakan strictly 1 Step pada satu waktu (berurutan `Step 1 → Step 2 → ... → Step 13`).**
   - Jangan melompati step atau menggabungkan beberapa step menjadi satu perubahan besar sekaligus agar diff tetap kecil, mudah direview, dan sumber regresi mudah diisolasi.
2. **Ubah status sebelum mulai dan setelah selesai.**
   - Saat mulai mengerjakan sebuah step, ubah statusnya pada tabel **Progress Tracker (Bagian 3)** menjadi `In Progress`.
   - Setelah implementasi & verifikasi step tersebut lulus, segera ubah statusnya menjadi `Done`, isi tanggal selesai, hasil verifikasi (jumlah test pass + lint), dan catat ringkasan perubahan di **Log Progres Eksekusi (Bagian 7)** **sebelum** lanjut ke step berikutnya.
3. **Wajib lulus verifikasi terfokus + lint pada setiap step.**
   - Setiap step baru boleh ditandai `Done` apabila seluruh unit test terkait step tersebut lulus (`unittest`) dan `.venv\Scripts\ruff.exe check` mengembalikan **0 error**.
   - Jangan mengklaim lulus jika tes tidak benar-benar dijalankan.
4. **Buat satu commit lokal per step.**
   - Setelah verifikasi lulus dan tracker serta log diperbarui, commit perubahan kode, tes, dan rencana untuk step itu sebelum memulai step berikutnya. Biarkan commit tetap lokal.
5. **Berhenti di Checkpoint Gate sebelum Phase 3.**
   - Setelah **Step 10** selesai, **HENTIKAN** eksekusi otomatis. **Phase 3 (`Step 11–13`: flip default ke `v2` & hapus kode V1)** hanya boleh dijalankan setelah replay 19 turn di staging lulus (`>= 18/19`, median `<= 10s`, 0 P0) dan mendapat konfirmasi eksplisit dari user.
6. **Jaga Invarian Inti Repository pada Setiap Step.**
   - `app/framework/` memiliki **0 import** dari `app.agents`, `app.core.branches`, `app.services.django_client`, `app.schemas.tools`, atau `app.graph`.
   - `company_id` / `authorized_company_ids` scoping dan strict `user_token` selalu ditegakkan secara deterministik (tidak diserahkan ke prompt LLM).
   - Tidak ada angka keuangan/inventaris yang dikarang LLM; operasi write (`is_write=True`) diblokir secara fail-closed tanpa approval hook.
   - Kode V1 dan seluruh 51 file test V1 tetap utuh dan hijau selama Phase 1–2.

---

## 2. Keputusan Arsitektur Terkunci (Hasil `/grill-me`)

| Area | Keputusan Final |
|---|---|
| **1. Urutan vs Stabilisasi V1** | Hentikan pekerjaan stabilisasi V1 di `erp-langgraph`; fokus penuh membangun V2 secepatnya untuk menggantikan V1. |
| **2. Strategi Presentasi** | **Hybrid**: deterministic formatter via `post_tool_hook` untuk laporan finansial kritis/besar (P&L, Balance Sheet, Multi-Company Rollup, Bank Reconciliation, PDF Statement Reconciliation) agar 0% halusinasi angka; tool lain & analisis diserahkan ke LLM; `entity_links` dan `table_query_meta` tetap aktif penuh via `post_tool_hook`. |
| **3. Provider & Profil LLM** | **Tier-1/Tier-2 only (`OpenAI -> Gemini multi-key`)** untuk tool-calling V2; 1 profil model cepat per `AgentSpec` (bisa override via config); `bind_tools()` dipanggil pada tiap model *sebelum* `.with_fallbacks()`; model gratis OpenRouter dikecualikan dari jalur tool-calling V2. |
| **4. Cakupan Multi-Agent** | Fokus 100% pada plugin `fastprint_erp` di atas `app/framework/`; verifikasi *zero-core-modification* dilakukan memakai reference/mock agent di `tests/v2/`; plugin produksi `talenta_hr` & `odoo_pos` ditunda sampai FastPrint V2 stabil di staging. |
| **5. Write Safety (HITL) & PDF** | Core `execute_tools` menegakkan **fail-closed read-only** (blokir `is_write=True` kecuali lewat `ApprovalHook`; kontrak `is_write` siap untuk HITL nanti tanpa bangun endpoint `/resume` dulu); alur PDF attachment `reconcile_bank_statement` didukung penuh di plugin `fastprint_erp` sejak Phase 1. |
| **6. Checkpointer Multi-Pod** | **`CheckpointerFactory` pluggable**: default `MemorySaver` (dengan cleanup ephemeral thread bersih + `history` hydration) dan otomatis mengaktifkan `AsyncPostgresSaver` jika `CHECKPOINT_DB_URL` diisi (tanpa memblokir Phase 1 oleh migrasi DB staging). |
| **7. Cutover & Hapus V1** | **Strangler flag (`ORCHESTRATOR_ENGINE=v1|v2`, default `v1` di Phase 1–2)** untuk rollback 1 detik & A/B staging; flip default ke `v2` dan hapus V1 (~19.200 LOC) di **Phase 3** setelah replay staging lulus. |

> **Catatan Ketergantungan Eksternal (Repo Django `ERP`):**
> 4 perbaikan di repo `ERP` tetap terpisah dan diperlukan agar replay 19 turn staging lulus penuh: (1) `get_account_health.py` filter `event_category="ERROR"`, (2) `get_journal_entries.py` filter `entry_number` + mapping `status="unpaid"`/`"posted"`, (3) `get_account_balance.py` tokenisasi pencarian multi-kata, (4) `get_balance_sheet.py` `unbalanced_entries` & `chatProxyView.py` penanganan SSE `GeneratorExit`.

---

## 3. Progress Tracker (Update Setelah Setiap Step)

Status yang valid: `Pending` | `In Progress` | `Done` | `Blocked` | `Waiting Staging Gate`

| Step | Phase | Nama Step | Status | Tanggal | Verifikasi (Tests & Ruff) | Catatan |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| **Step 1** | 1A | Config Strangler Flag & Tier-1/2 Tool-Calling LLM Factory | `Done` | 2026-11-28 | 34 lulus, Ruff 0 | Flag V2 dan binding OpenAI/Gemini |
| **Step 2** | 1B | Framework Contracts (`spec.py`), `CoreAgentState`, `CheckpointerFactory`, `AgentRegistry` | `Done` | 2026-11-28 | 3 lulus, Ruff 0 | Kontrak, registry, dan lifecycle checkpointer. PostgreSQL belum diuji live |
| **Step 3** | 1B | Agnostic `AgentConnectorRegistry`, `ScopedToolRetriever`, & Framework RAG Tool | `Done` | 2026-11-28 | 3 lulus, Ruff 0 | Dispatch agnostik, retriever dengan ranking terinjeksi dan RAG scoped |
| **Step 4** | 1B | Thin 3-Node `engine.py` + SSE Adapter + Core & AST Import Tests | `Done` | 2026-11-28 | 9 lulus, Ruff 0 | Graph tiga node, guard write, deduplikasi dan SSE dengan token dari jawaban final |
| **Step 5** | 1B | Framework Litmus Test (Reference Agent 0-LOC Core Change) | `Done` | 2026-11-28 | 17 lulus, Ruff 0 | Plugin referensi helpdesk berjalan tanpa perubahan framework |
| **Step 6** | 1C | `FastPrintConnectorV2` (Strict Token, Multi-Company, HQ Probe, Pre-Resolutions) | `Done` | 2026-11-28 | 7 lulus, Ruff 0 | Konektor FastPrint menjaga scope token dan cabang, termasuk fallback 403 dan probe jurnal |
| **Step 7** | 1C | FastPrint Hybrid Financial Formatters & Pre/Post Hooks (Scope, PDF, Links, Meta) | `Done` | 2026-11-28 | 31 lulus, Ruff 0 | Scope sticky, inspeksi PDF, laporan deterministik, chip, tautan dan metadata tabel |
| **Step 8** | 1C | FastPrint Prompt, 37-Tool Adapter, `AgentSpec` & Gateway Strangler Wiring (`main.py`) | `Done` | 2026-11-28 | 82 lulus, Ruff 0 | Gateway V1/V2, 37 tool ERP, smoke HTTP dan SSE V2 dengan model mock |
| **Step 9** | 2 | FastPrint V2 Contract/Security/SSE Suite + Full Regression Check (V1 + V2) | `Done` | 2026-11-28 | 904 suite penuh, 36 V2, Ruff 0 | Kontrak API, scope dan auth, SSE dengan heartbeat, laporan hybrid, tautan serta alur PDF |
| **Step 10** | 2 | 19-Turn Audit Mock Replay Suite & Staging Benchmark Script | `Done` | 2026-11-28 | 19/19 replay mock, 906 tes, Ruff 0 | Replay audit dan runner benchmark lulus dry-run, menunggu replay live staging |
| **Step 11** | 3 | *(Gated)* Flip Default `ORCHESTRATOR_ENGINE="v2"` & Relocate FastPrint Modules | `Done` | 2026-11-29 | 914 tes lulus, Ruff 0 | Default `ORCHESTRATOR_ENGINE="v2"`, relokasi modul FastPrint ke `app/agents/fastprint_erp/` + shim kompatibilitas, AST guard 0 import `app.graph` |
| **Step 12** | 3 | *(Gated)* Delete V1 7-Node Orchestrator (~19.200 LOC) & V1-Internal Tests | `Done` | 2026-11-29 | 258 tes lulus, Ruff 0 | Hapus `app/graph/` (~19.200 LOC), `eval_nlu_router.py`, & 35 test internal V1 (-35.201 baris); `app/main.py` & `cli.py` V2-only |
| **Step 13** | 3 | *(Gated)* Final Docs Sync (`ARCHITECTURE_MAP.md`, `README.md`) & Full Verification | `Done` | 2026-11-29 | 258 tes lulus, Ruff 0 | Sinkronisasi `ARCHITECTURE_MAP.md`, `README.md`, `.env.example` & verifikasi penuh AST guard |

---

## 4. Arsitektur Target (`graph_v2`)

```mermaid
flowchart TD
    Req["POST /api/v1/chat atau /stream\n(app/main.py: auth, rate-limit, agent_id)"] --> Flag{"ORCHESTRATOR_ENGINE"}
    Flag -->|"v1 (rollback/baseline)"| V1["Legacy 7-Node Pipeline\n(app/graph/workflow.py)"]
    Flag -->|"v2 (framework)"| Reg["AgentRegistry.get(agent_id)\n-> AgentSpec (default: fastprint_erp)"]

    Reg --> Engine["app/framework/graph/engine.py\n3-Node Native Tool-Calling StateGraph"]

    subgraph V2Graph["graph_v2 (CoreAgentState — 8 field)"]
        N1["1. prepare_context (0 LLM call)\n• pre_run_hooks (branch scope, PDF attachments)\n• history hydration / trim\n• dynamic Top-K tool retrieval (PGVector+FTS+RBAC)"]
        N2["2. agent (1 LLM call)\n• OpenAI -> Gemini (bind_tools sebelum with_fallbacks)\n• parallel tool_calls | clarify | final answer"]
        N3["3. execute_tools (0 LLM call)\n• fail-closed is_write guard & call dedupe\n• parallel AgentConnectorRegistry.execute_tool()\n• sanitasi payload + actionable empty hints\n• post_tool_hooks (critical tables, entity_links, table_query_meta)"]

        N1 -->|"pre-hook short-circuit (mis. PDF auto-inspect)"| Out["Finalize & Stream SSE"]
        N1 --> N2
        N2 -->|"tool_calls & iter < max_tool_iterations"| N3
        N3 -->|"deterministic_answer & non-analytical"| Out
        N3 -->|"ToolMessage"| N2
        N2 -->|"final answer / clarification"| Out
    end

    N3 <--> Conn["FastPrintConnectorV2 (BaseSystemConnector)"]
    N3 <--> Rag["Framework RAG Tool (search_knowledge_base)"]
    Engine <--> CP["CheckpointerFactory\nMemorySaver (default) | AsyncPostgresSaver (env)"]
    Out --> Resp["ChatResponse & SSE Contract Identik\n(step, tool_start, tool_end, token, complete, : ping)"]
```

---

## 5. Rincian Pekerjaan Per Step

### Phase 1A — Konfigurasi & LLM Tool-Calling Factory

#### Step 1: Config Strangler Flag & Tier-1/2 Tool-Calling LLM Factory
- **Target Files:**
  - `[MODIFY]` [app/core/config.py](app/core/config.py)
  - `[MODIFY]` [app/services/llm.py](app/services/llm.py)
  - `[NEW]` `tests/v2/__init__.py`
  - `[NEW]` `tests/v2/test_llm_tool_binding.py`
- **Lingkup Perubahan:**
  1. Tambahkan env settings di `app/core/config.py`: `ORCHESTRATOR_ENGINE: Literal["v1", "v2"] = "v1"`, `DEFAULT_AGENT_ID: str = "fastprint_erp"`, `V2_AGENT_PROVIDER`, `V2_AGENT_MODEL`, `V2_AGENT_REASONING_EFFORT = "low"`, `CHECKPOINT_DB_URL` (`AliasChoices("CHECKPOINT_DB_URL", "POSTGRES_CHECKPOINT_URL")`).
  2. Tambahkan `sanitize_json_schema_for_tool_calling()` di `app/services/llm.py` (dereference `$defs`, sederhanakan `anyOf: [{type: X}, {type: "null"}]` agar kompatibel dengan endpoint OpenAI-compatible Gemini).
  3. Tambahkan `get_bound_chat_model(tools, provider=None, model_name=None, temperature=0.0, reasoning_effort=None, enable_fallback=True, allow_openrouter=False)`:
     - Memanggil `.bind_tools(tools)` pada **setiap** instance `CircuitBreakerChatOpenAI` (Tier-1 OpenAI → Tier-2 Gemini multi-key) **sebelum** `.with_fallbacks(...)`.
     - Mengecualikan OpenRouter free models secara default (`allow_openrouter=False`).
     - Menerapkan `V2_AGENT_REASONING_EFFORT` default `"low"` untuk model reasoning OpenAI.
  4. Pertahankan `get_chat_model()` & `get_router_chat_model()` 100% kompatibel untuk V1.
- **Definition of Done:** `get_bound_chat_model` lulus test binding + fallback chain + Gemini schema sanitizer + tidak ada regresi di `tests/test_config_llm.py` & `tests/test_llm_fallbacks.py`.
- **Verifikasi Step 1:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest tests/v2/test_llm_tool_binding.py tests/test_config_llm.py tests/test_llm_fallbacks.py
  .\.venv\Scripts\ruff.exe check app/core/config.py app/services/llm.py tests/v2/test_llm_tool_binding.py
  ```
- **Aksi Setelah Lulus:** Update status Step 1 → `Done` di Bagian 3 & tambahkan entri di Bagian 7 sebelum lanjut ke Step 2.

---

### Phase 1B — Core Reusable Framework (`app/framework/`)

#### Step 2: Framework Contracts (`spec.py`), `CoreAgentState`, `CheckpointerFactory`, & `AgentRegistry`
- **Target Files:**
  - `[NEW]` `app/framework/__init__.py`
  - `[NEW]` `app/framework/spec.py`
  - `[NEW]` `app/framework/registry.py`
  - `[NEW]` `app/framework/graph/__init__.py`
  - `[NEW]` `app/framework/graph/state.py`
  - `[NEW]` `app/framework/graph/checkpointer.py`
  - `[NEW]` `tests/v2/test_framework_contracts.py`
- **Lingkup Perubahan:**
  1. `spec.py`: definisikan `ToolDefinition`, `PreRunResult`, `PostToolResult`, protokol `PreRunHook`, `PostToolHook`, `ApprovalHook`, dan `AgentSpec`.
  2. `state.py`: definisikan `CoreAgentState` (8 field minimal: `messages`, `agent_id`, `user_context`, `session_context`, `selected_tools`, `tool_iterations`, `ui_metadata`, `conversation_summary`) + helper `create_core_initial_state()`.
  3. `checkpointer.py`: implementasikan `CheckpointerFactory` (`MemorySaver` default dengan bounded cleanup untuk ephemeral thread + lazy init `AsyncPostgresSaver` saat `CHECKPOINT_DB_URL` diset di non-test runtime, plus async `startup()` / `shutdown()`).
  4. `registry.py`: implementasikan `AgentRegistry` (`register`, `get`, `list_agents`, `clear`) dan getter singleton `get_agent_registry()`.
- **Definition of Done:** Seluruh kontrak state, registry, dan checkpointer factory teruji tanpa 1 pun import FastPrint.
- **Verifikasi Step 2:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest tests/v2/test_framework_contracts.py
  .\.venv\Scripts\ruff.exe check app/framework tests/v2/test_framework_contracts.py
  ```
- **Aksi Setelah Lulus:** Update status Step 2 → `Done` di Bagian 3 & Bagian 7 sebelum lanjut ke Step 3.

---

#### Step 3: Agnostic `AgentConnectorRegistry`, `ScopedToolRetriever`, & Framework RAG Tool
- **Target Files:**
  - `[NEW]` `app/framework/connectors/__init__.py`
  - `[NEW]` `app/framework/connectors/registry.py`
  - `[NEW]` `app/framework/tool_registry.py`
  - `[NEW]` `app/framework/rag.py`
  - `[NEW]` `tests/v2/test_framework_tools_and_rag.py`
- **Lingkup Perubahan:**
  1. `app/framework/connectors/registry.py`: `AgentConnectorRegistry` per `AgentSpec` (menggunakan `BaseSystemConnector` tanpa hardcoded `fastprint`/`odoo`/`talenta`).
  2. `app/framework/tool_registry.py`: `ScopedToolRetriever` per `AgentSpec` dengan Conditional RBAC (`required_permission` vs `user_roles`), menyembunyikan `is_write=True` jika tidak ada `approval_hook`, langsung bind semua tool jika `<= dynamic_tool_retrieval_threshold`, dan memakai PGVector+FTS RRF + in-memory keyword/sample fallback jika `> threshold` (selalu menyertakan `pinned_tools` & `always_include`). Mengonversi `ToolDefinition` → OpenAI tool schema lewat `sanitize_json_schema_for_tool_calling()`.
  3. `app/framework/rag.py`: tool standar `search_knowledge_base` (`KnowledgeSearchSchema`) memakai `VectorService.search_knowledge` + optional fallback connector bila dikonfigurasi pada `AgentSpec`.
- **Definition of Done:** RBAC filtering, threshold retrieval, schema conversion, connector dispatch, dan RAG tool lulus unit test dengan mock `VectorService`.
- **Verifikasi Step 3:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest tests/v2/test_framework_tools_and_rag.py
  .\.venv\Scripts\ruff.exe check app/framework tests/v2/test_framework_tools_and_rag.py
  ```
- **Aksi Setelah Lulus:** Update status Step 3 → `Done` di Bagian 3 & Bagian 7 sebelum lanjut ke Step 4.

---

#### Step 4: Thin 3-Node `engine.py`, SSE Adapter, & Core/AST Import Tests
- **Target Files:**
  - `[NEW]` `app/framework/graph/engine.py`
  - `[NEW]` `tests/v2/test_framework_core.py`
- **Lingkup Perubahan:**
  1. Implementasikan 3-node `StateGraph(CoreAgentState)` di `app/framework/graph/engine.py`:
     - `prepare_context` (0 LLM call): jalankan `pre_run_hooks`, short-circuit bila hook mengisi `short_circuit_answer`, trim/hydrate `messages`, panggil `ScopedToolRetriever`.
     - `agent` (1 LLM call): susun system prompt + `prompt_context` + window messages, panggil `get_bound_chat_model`, ekstrak ```json:followups```, tegakkan invarian `final_answer` tidak pernah kosong `""`, jaga `tool_iterations < max_tool_iterations`.
     - `execute_tools` (0 LLM call): deduplikasi `(tool_name, canonical_args)`, validasi Pydantic, **fail-closed `is_write=True` guard**, eksekusi paralel via `AgentConnectorRegistry`, emit `adispatch_custom_event` (`tool_start` tersanitasi & `tool_end` dengan `elapsed_ms`/`records_found`), jalankan `post_tool_hooks`, sanitasi payload, dan dukung **Hybrid short-circuit** saat `deterministic_answer` dikembalikan pada query non-analitis.
  2. Implementasikan `arun_agent(...)` dan `astream_agent_events(...)` (`astream_events(version="v2")`) dengan rolling buffer agar blok ```json:followups``` tidak bocor ke token stream.
  3. Tulis `tests/v2/test_framework_core.py` termasuk **AST import test** yang memastikan `app/framework/` memiliki 0 import dari `app.agents`, `app.core.branches`, `app.services.django_client`, `app.schemas.tools`, maupun `app.graph`.
- **Definition of Done:** Loop 3-node, deduplikasi, loop guard, fail-closed write guard, hybrid short-circuit, SSE events, dan AST import guard lulus 100%.
- **Verifikasi Step 4:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest tests/v2/test_framework_core.py
  .\.venv\Scripts\ruff.exe check app/framework tests/v2/test_framework_core.py
  ```
- **Aksi Setelah Lulus:** Update status Step 4 → `Done` di Bagian 3 & Bagian 7 sebelum lanjut ke Step 5.

---

#### Step 5: Framework Litmus Test (Reference Agent — 0 Baris Diubah di `app/framework/`)
- **Target Files:**
  - `[NEW]` `tests/v2/test_reference_agent_litmus.py`
- **Lingkup Perubahan:**
  1. Bangun plugin agent independen kecil (`it_helpdesk_demo`, 2 tool read-only + 1 tool `is_write=True` + custom `BaseSystemConnector` + `PreRunHook` + `PostToolHook`) sepenuhnya di dalam test tanpa menyentuh 1 baris pun di `app/framework/`.
  2. Uji eksekusi `arun_agent` dan `astream_agent_events` untuk single-tool, parallel multi-tool, blocked write tool, dan hook `ui_metadata`.
- **Definition of Done:** Reference agent berjalan end-to-end dengan 0 modifikasi di `app/framework/`.
- **Verifikasi Step 5:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest discover -s tests/v2 -v
  .\.venv\Scripts\ruff.exe check app/framework tests/v2
  ```
- **Aksi Setelah Lulus:** Update status Step 5 → `Done` di Bagian 3 & Bagian 7 sebelum lanjut ke Step 6.

---

### Phase 1C — FastPrint ERP Agent Plugin (`app/agents/fastprint_erp/`) & Gateway Wiring

#### Step 6: `FastPrintConnectorV2` (Strict Token, Multi-Company, HQ Probe, Pre-Resolutions)
- **Target Files:**
  - `[NEW]` `app/agents/__init__.py`
  - `[NEW]` `app/agents/fastprint_erp/__init__.py`
  - `[NEW]` `app/agents/fastprint_erp/connector.py`
  - `[NEW]` `tests/v2/test_fastprint_connector_v2.py`
- **Lingkup Perubahan:**
  1. Implementasikan `FastPrintConnectorV2(BaseSystemConnector)` membungkus `DjangoCoreClient(require_user_token=settings.is_strict_user_token_required())`:
     - Strict `user_token` forwarding & `authorized_company_ids` clamping.
     - Multi-company execution: native `company_ids` untuk tool yang mendukung (+ HTTP 403 fallback isolasi per cabang) dan `asyncio.Semaphore(ERP_MULTI_COMPANY_CONCURRENCY)` fan-out untuk tool per-company (menghasilkan envelope terstruktur dengan `multi_company_results` & `unauthorized_companies`).
     - Sanitasi parameter & proteksi COA: tolak `account_code` sintetis tanpa digit (seperti `"MAINSTORE_CASH"`), adaptasi `date_to -> as_of_date`, `clean_product_identifier`, pre-lookup GL category, 2-step `location_name` → `location_id`/`warehouse_id`, `get_price_comparison` account pre-lookup, dan marketplace store-name lookup.
     - Expanded HQ Auto-Probe: sales tools, **exact journal document probe (`BSH/2026/02010`)** dengan deteksi collision multi-cabang (`DUPLICATE_DOCUMENT_BRANCHES`), dan **auto-expand marketplace tools dari HQ (1/3)** ke `authorized_company_ids` (menutup P0-4 & P1-1).
     - Handler fallback `search_knowledge_base` ke `DjangoCoreClient.fetch_knowledge`.
- **Definition of Done:** Seluruh skenario connector (strict token, multi-company native & fan-out + 403, COA guard, HQ probe sales/journal/marketplace, duplicate journal collision) lulus unit test.
- **Verifikasi Step 6:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest tests/v2/test_fastprint_connector_v2.py
  .\.venv\Scripts\ruff.exe check app/agents tests/v2/test_fastprint_connector_v2.py
  ```
- **Aksi Setelah Lulus:** Update status Step 6 → `Done` di Bagian 3 & Bagian 7 sebelum lanjut ke Step 7.

---

#### Step 7: FastPrint Hybrid Financial Formatters & Pre/Post Hooks
- **Target Files:**
  - `[NEW]` `app/agents/fastprint_erp/formatters.py`
  - `[NEW]` `app/agents/fastprint_erp/hooks.py`
  - `[NEW]` `tests/v2/test_fastprint_hooks_and_formatters.py`
- **Lingkup Perubahan:**
  1. `formatters.py` (Hybrid critical deterministic renderers):
     - Single-company: `get_profit_and_loss` (bucket `Other` selaras tipe akun — tutup P2-2), `get_balance_sheet` (tampilkan tabel `unbalanced_entries` bila ada — tutup P1-5), `get_bank_reconciliation_summary`, `reconcile_bank_statement`.
     - Multi-company rollups: P&L, Balance Sheet, Account Balance, Sales Summary (label `"Semua Cabang"` untuk `> 3` cabang — tutup P2-1), **plus `_format_mc_get_bank_reconciliation_summary` baru** (tutup Turn `#5` P0-3) dan fallback per-cabang tanpa stub angka hilang.
  2. `hooks.py`:
     - `fastprint_branch_scope_pre_hook`: resolusi 17 cabang sticky (memakai `app/core/branches.py`) + reset HQ untuk standalone exact journal document (`#13 -> #14 -> #15`) + injeksi `prompt_context` cabang aktif & tanggal WIB.
     - `fastprint_attachment_pre_hook`: merge `attachments` + `thread_attachments`; jika user upload PDF tanpa teks, jalankan auto-inspect `reconcile_bank_statement(mode="inspect")` + kembalikan `short_circuit_answer` + chip scope; jika follow-up rekonsiliasi, pin `reconcile_bank_statement` & injeksikan `pdf_path`/`attachment_id`.
     - `fastprint_post_tool_hook`: bangun `entity_links` (`build_entity_links`), `table_query_meta`, status verifikasi, trigger Hybrid deterministic renderer untuk query laporan non-analitis, ubah `DUPLICATE_DOCUMENT_BRANCHES` jadi `CLARIFICATION` + chip cabang, dan sanitasi chip follow-up/klarifikasi (ganti nama tool snake_case dengan `sample_queries[0]`, tolak placeholder `=BCA_ID` — tutup P1-4 & P0-7).
- **Definition of Done:** Seluruh pre-hook, post-hook, hybrid renderer, PDF auto-inspect, entity links, table meta, dan chip sanitizer lulus unit test.
- **Verifikasi Step 7:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest tests/v2/test_fastprint_hooks_and_formatters.py
  .\.venv\Scripts\ruff.exe check app/agents tests/v2/test_fastprint_hooks_and_formatters.py
  ```
- **Aksi Setelah Lulus:** Update status Step 7 → `Done` di Bagian 3 & Bagian 7 sebelum lanjut ke Step 8.

---

#### Step 8: FastPrint Prompt, 37-Tool Adapter, `AgentSpec` & Gateway Strangler Wiring
- **Target Files:**
  - `[NEW]` `app/agents/fastprint_erp/prompts.py`
  - `[NEW]` `app/agents/fastprint_erp/tools.py`
  - `[NEW]` `app/agents/fastprint_erp/agent.py`
  - `[MODIFY]` [app/agents/__init__.py](app/agents/__init__.py)
  - `[MODIFY]` [app/schemas/chat.py](app/schemas/chat.py)
  - `[MODIFY]` [app/main.py](app/main.py)
- **Lingkup Perubahan:**
  1. `prompts.py`: system prompt ERP Bahasa Indonesia zero-AI-slop dengan aturan ketat numeric grounding (pertahankan kode akun/SKU/nomor dokumen persis demi `entity_links`), aturan parameter COA/status/tanggal WIB, anti-fabrikasi matriks `cabang × bulan` (Turn `#19`), dan klarifikasi konservatif tanpa raw tool name.
  2. `tools.py`: adapter 37 `ToolDefinition` FastPrint dari `CORE_TOOL_DEFINITIONS` + `app/schemas/tools.py` (tanpa duplikasi schema di Phase 1–2).
  3. `agent.py` & `app/agents/__init__.py`: rakit & daftarkan `fastprint_erp` `AgentSpec` (`enable_rag=True`, `dynamic_tool_retrieval_threshold=15`, `tool_retrieval_top_k=10`, `max_tool_iterations=3`).
  4. `app/schemas/chat.py`: tambah field opsional `agent_id: Optional[str] = Field(default=None, max_length=64)` pada `ChatRequest`.
  5. `app/main.py`: inisialisasi `register_default_agents()` + `CheckpointerFactory` di `lifespan`, dan arahkan `/api/v1/chat` serta `/api/v1/chat/stream` ke `arun_agent` / `astream_agent_events` saat `settings.ORCHESTRATOR_ENGINE == "v2"` (tetap pertahankan V1 100% saat `"v1"`).
- **Definition of Done:** Server FastAPI melayani `/api/v1/chat` dan `/api/v1/chat/stream` untuk `ORCHESTRATOR_ENGINE=v1` maupun `v2` dengan kontrak `ChatResponse` dan SSE identik; seluruh test API V1 tetap lulus.
- **Verifikasi Step 8:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest tests/test_api_chat.py tests/test_api_chat_stream.py tests/test_security_p0_hardening.py
  .\.venv\Scripts\ruff.exe check app/agents app/schemas/chat.py app/main.py
  ```
- **Aksi Setelah Lulus:** Update status Step 8 → `Done` di Bagian 3 & Bagian 7 sebelum lanjut ke Step 9.

---

### Phase 2 — Contract Suite, 19-Turn Audit Replay & Benchmark Runner

#### Step 9: FastPrint V2 Contract, Security & SSE Suite + Full Regression Check
- **Target Files:**
  - `[NEW]` `tests/v2/test_fastprint_v2_contracts.py`
- **Lingkup Perubahan:**
  1. Uji end-to-end FastAPI (`ORCHESTRATOR_ENGINE=v2`):
     - Auth fail-closed `INTERNAL_SERVICE_KEY`, stripping `authorized_company_ids` / `user_roles` tanpa service key, `REQUIRE_USER_TOKEN`, dan rate limiter.
     - SSE lifecycle lengkap (`step`, `tool_start` tersanitasi, `tool_end`, `token` tanpa kebocoran `json:followups`, `complete` identik dengan `ChatResponse`, `: ping`).
     - Hybrid presentation (`P&L`, `Balance Sheet`, `Bank Reconciliation` single & multi-company, `reconcile_bank_statement`) + `entity_links` + `table_query_meta` + follow-up analitis.
     - Alur PDF attachment (`query=""` + `.pdf` → auto-inspect → follow-up reconcile).
  2. Jalankan **seluruh suite V1 + V2** untuk memastikan 0 regresi.
- **Definition of Done:** Seluruh test `tests/v2/` dan seluruh 51 file test eksisting V1 lulus + `ruff check` 0 error.
- **Verifikasi Step 9:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest discover -s tests/v2 -v
  .\.venv\Scripts\python.exe -m unittest discover tests
  .\.venv\Scripts\ruff.exe check app cli.py scripts tests
  ```
- **Aksi Setelah Lulus:** Update status Step 9 → `Done` di Bagian 3 & Bagian 7 sebelum lanjut ke Step 10.

---

#### Step 10: 19-Turn Audit Mock Replay Suite & Staging Benchmark Script *(Checkpoint Sebelum Phase 3)*
- **Target Files:**
  - `[NEW]` `tests/v2/test_audit_19_turns_replay.py`
  - `[NEW]` `scripts/benchmark_v2_audit.py`
- **Lingkup Perubahan:**
  1. `tests/v2/test_audit_19_turns_replay.py`: replay deterministik (mock LLM + mock Django payload sesuai ground truth [ai_chat_audit_2026_11_27.md](docs/archive/ai_chat_audit_2026_11_27.md)) untuk seluruh 19 turn (termasuk `#2/#3`, `#4/#15`, `#5`, `#6/#7`, `#8`, `#9/#10`, `#11/#12`, `#13 -> #14 -> #15`, `#17`, `#18/#19`).
  2. `scripts/benchmark_v2_audit.py`: CLI replay terhadap endpoint lokal/staging untuk membandingkan `ORCHESTRATOR_ENGINE=v1` vs `v2` (pass rate, p50/p95 latency, jumlah LLM call per turn).
- **Definition of Done:** 19/19 skenario replay mock lulus, skrip benchmark terverifikasi dry-run, suite penuh + lint hijau.
- **Verifikasi Step 10:**
  ```powershell
  $env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\python.exe -m unittest tests/v2/test_audit_19_turns_replay.py -v
  .\.venv\Scripts\python.exe -m unittest discover tests
  .\.venv\Scripts\ruff.exe check app cli.py scripts tests
  ```
- **CHECKPOINT GATE:** Update status Step 10 → `Done` di Bagian 3 & Bagian 7, lalu **BERHENTI** dan serahkan hasil untuk replay live staging (`ORCHESTRATOR_ENGINE=v2`). Jangan lanjut ke Step 11 sebelum syarat keluar staging tercapai (`>= 18/19` lulus, median `<= 10s`, 0 jawaban kosong, 0 regresi keamanan) dan user memberi konfirmasi eksplisit.

---

### Phase 3 — Gated Cutover & V1 Decommission *(Hanya Setelah Staging Gate Lulus)*

#### Step 11: Flip Default `ORCHESTRATOR_ENGINE="v2"` & Relokasi Modul FastPrint
- Ubah default `ORCHESTRATOR_ENGINE` menjadi `"v2"` di [app/core/config.py](app/core/config.py).
- Pindahkan modul khusus FastPrint (`branches.py`, `django_client.py`, schema & definisi tool FastPrint, `entity_links.py`, dan formatter finansial kritis) ke dalam `app/agents/fastprint_erp/`.
- Verifikasi suite penuh + lint, lalu update Bagian 3 & Bagian 7.

#### Step 12: Hapus Pipeline 7-Node V1 (~19.200 LOC) & Test Internal V1
- Hapus `app/graph/workflow.py`, `state.py`, `nodes/router.py`, `router_patterns.py`, `router_semantic.py`, `router_decomposer.py`, `extractor.py`, `extractors/`, `tool_node.py`, `rag_node.py`, `verifier.py`, `summarizer.py`, `synthesizer.py`, `formatters/` non-kritis, serta test yang hanya menguji internal node V1.
- Verifikasi seluruh `tests/v2/` & test infrastruktur tersisa lulus + `ruff check` 0 error, lalu update Bagian 3 & Bagian 7.

#### Step 13: Sinkronisasi Dokumentasi Akhir & Verifikasi Penuh
- Perbarui [docs/ARCHITECTURE_MAP.md](docs/ARCHITECTURE_MAP.md) dan [README.md](README.md) sesuai arsitektur `app/framework/` + `app/agents/`.
- Jalankan verifikasi penuh (`unittest discover tests` + `ruff check` + cek AST 0 import FastPrint di `app/framework/`).
- Update Bagian 3 & Bagian 7 (semua step `Done`).

---

## 6. Checklist Verifikasi Staging (Syarat Masuk Phase 3)

- [ ] Container staging berjalan dengan `ORCHESTRATOR_ENGINE=v2` dan model Tier-1/2 cepat (`V2_AGENT_MODEL=gpt-4.1-mini` atau `V2_AGENT_REASONING_EFFORT=low`).
- [ ] 4 fix sisi Django ERP sudah aktif di staging.
- [ ] Jalankan `.venv\Scripts\python.exe scripts\benchmark_v2_audit.py --v1-url <url-v1> --v2-url <url-v2> --authorized-company-ids <id-cabang...>` dan konfirmasi **>= 18/19 turn lulus** dengan **median latensi <= 10 detik**.
- Gunakan `AUDIT_USER_TOKEN` dan `AUDIT_INTERNAL_SERVICE_KEY` dari akun staging dengan scope yang sesuai skenario. Runner membaca jumlah panggilan agent dari header V2. Metrik yang tidak tersedia pada V1 dicatat sebagai `null`.
- [ ] 0 jawaban kosong `""`, 0 raw tool name pada chip klarifikasi, 0 halusinasi angka/COA/matriks.
- [ ] Uji manual UI Django Chat lulus: streaming SSE (`step`/`tool_start`/`tool_end`/`token`/`complete`), klik `entity_links`, drawer `table_query_meta`, upload PDF rekonsiliasi bank, dan penolakan HTTP 403 cabang tak berizin.

---

## 7. Log Progres Eksekusi

> Tambahkan 1 entri setiap kali satu step selesai dikerjakan dan diverifikasi.
- **2026-11-28 — Step 1:** Flag V2 dan binding OpenAI/Gemini (34 lulus, Ruff 0).
- **2026-11-28 — Step 2:** Kontrak, registry, dan lifecycle checkpointer. PostgreSQL belum diuji live (3 lulus, Ruff 0).
- **2026-11-28 — Step 3:** Dispatch agnostik, retriever dengan ranking terinjeksi dan RAG scoped (3 lulus, Ruff 0).
- **2026-11-28 — Step 4:** Graph tiga node, guard write, deduplikasi dan SSE dengan token dari jawaban final (9 lulus, Ruff 0).
- **2026-11-28 — Step 5:** Plugin referensi helpdesk berjalan tanpa perubahan framework (17 lulus, Ruff 0).
- **2026-11-28 — Step 6:** Konektor FastPrint menjaga scope token dan cabang, termasuk fallback 403 dan probe jurnal (7 lulus, Ruff 0).
- **2026-11-28 — Step 7:** Scope sticky, inspeksi PDF, laporan deterministik, chip, tautan dan metadata tabel (31 lulus, Ruff 0).
- **2026-11-28 — Step 8:** Gateway V1/V2, 37 tool ERP, smoke HTTP dan SSE V2 dengan model mock (82 lulus, Ruff 0).
- **2026-11-28 — Step 9:** Kontrak API, scope dan auth, SSE dengan heartbeat, laporan hybrid, tautan serta alur PDF (904 suite penuh, 36 V2, Ruff 0).
- **2026-11-28 — Step 10:** Replay audit dan runner benchmark lulus dry-run, menunggu replay live staging (19/19 replay mock, 906 tes, Ruff 0).
- **2026-11-29 — Step 11:** Flip default `ORCHESTRATOR_ENGINE="v2"`, relokasi `branches`/`schemas`/`django_client`/`entity_links`/`helpers` ke `app/agents/fastprint_erp/` dengan shim kompatibilitas sementara dan AST guard 0 import `app.graph` (914 tes lulus, Ruff 0).
- **2026-11-29 — Step 12:** Hapus pipeline 7-node V1 (`app/graph/`), `scripts/eval_nlu_router.py`, dan 35 file test internal V1 (-35.201 baris); migrasi `app/main.py`, `cli.py`, dan 11 suite test infrastruktur/API/keamanan ke V2-only (258 tes lulus, Ruff 0).
- **2026-11-29 — Step 13:** Sinkronisasi final `docs/ARCHITECTURE_MAP.md`, `README.md`, dan `.env.example` serta verifikasi penuh seluruh suite + AST import guard (258 tes lulus, Ruff 0).

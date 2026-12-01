# Architecture & Trace Map — `erp-langgraph`

**Peta arsitektur tunggal** untuk memahami alur kode aktual `erp-langgraph` (Multi-Agent Framework V2 + Plugin FastPrint ERP).  
**Statistik lokal (`master` / `964634a`):** `app/` **55 file Python / 13.070 LOC**, `tests/` **37 file Python / 8.061 LOC / 332 tes lulus**, **37 tool read-only** di 4 domain + RAG `search_knowledge_base`.

---

## 1. Gambaran Besar: 4 Layer Codebase (`app/`)

Arsitektur V2 memisahkan **mesin orkestrasi agnostik (`app/framework/`, 1.430 LOC)** dari **plugin bisnis FastPrint ERP (`app/agents/fastprint_erp/`, 6.919 LOC)**, dengan batas impor di enam bagian shared core (`framework`, `services`, `schemas`, `core`, `gateway`, `main.py`) yang diperiksa lewat AST.

| Layer | Lokasi | Peran | File | LOC | Porsi |
|---|---|---|---:|---:|---:|
| **Layer 1 — Core Reusable Framework** | `app/framework/` | 3-node `StateGraph`, `AgentSpec`, `CoreAgentState`, `CheckpointerFactory`, `ScopedToolRetriever`, RAG tool, typed context, error/token telemetry & compaction, SSE token buffer | 14 | 1.430 | 10,9% |
| **Layer 2 — FastPrint ERP Agent Plugin** | `app/agents/fastprint_erp/` (+ `app/agents/`) | Prompt, katalog & adapter 37 tool, `FastPrintConnectorV2` (+ cross-company document probe), hybrid financial formatters, preflight/pre/post hooks, 17 cabang + `TOOL_MENU_MAP`, `DjangoCoreClient`, `text_utils`, `entity_links`, Pydantic schemas | 15 | 6.930 | 53,0% |
| **Layer 3 — API Gateway & Shared Infra** | `app/main.py`, `app/bootstrap.py`, `app/gateway/`, `app/core/`, `app/schemas/`, `app/services/`, `app/scripts/`, `app/__init__.py` | FastAPI gateway ramping, `app/gateway/{security,telemetry,streaming}.py`, auth/ACL & rate limit, structured request logs, config, `llm.py` (Tier-1/2 tool binding), `vector_service.py`, `tool_registry_service.py`, composition root, Prometheus `/metrics` | 19 | 3.825 | 29,3% |
| **Layer 4 — Multi-System Connectors** | `app/connectors/` | Abstraksi `BaseSystemConnector`, `ConnectorRegistry` (deprecated), adapter eksternal (`fastprint`, `generic_rest`, `odoo`, `talenta`) | 7 | 885 | 6,8% |
| **Total `app/`** | | *(Turun dari 25.750 LOC V1 → 13.070 LOC; -49,2%)* | **55** | **13.070** | **100%** |

### Rincian File Utama per Layer

<details>
<summary>Klik untuk melihat rincian file inti dan fungsinya</summary>

#### Layer 1 — Core Reusable Framework (`app/framework/`, 1.430 LOC, 0 import FastPrint)
| File | LOC | Fungsi Utama |
|---|---:|---|
| [app/framework/spec.py](../app/framework/spec.py) | 130 | Kontrak `AgentSpec` (ACL deklaratif dan validasi startup connector/RAG/pinned tools), `ToolDefinition`, `PreflightResult`, `PreRunResult`, `PostToolResult`, protokol `PreflightHook`, `PreRunHook`, `PostToolHook`, `ApprovalHook` |
| [app/framework/context_types.py](../app/framework/context_types.py) | 54 | `TypedDict` non-breaking untuk `UserContext`, `SessionContext`, dan `UIMetadata` (termasuk field telemetri token, `ttft_ms`, `llm_payload_bytes`, `compacted_tools_count`, dan `error_categories`) |
| [app/framework/graph/state.py](../app/framework/graph/state.py) | 40 | `CoreAgentState` (8 field minimal) & `create_core_initial_state()` |
| [app/framework/graph/checkpointer.py](../app/framework/graph/checkpointer.py) | 73 | `CheckpointerFactory` (`MemorySaver` default dengan LRU cleanup; auto `AsyncPostgresSaver` saat `CHECKPOINT_DB_URL` diset) |
| [app/framework/graph/engine.py](../app/framework/graph/engine.py) | 495 | Runner per request dengan 3-node `StateGraph` (`prepare_context` → `agent` → `execute_tools`), call deduplication, loop guard, fail-closed `is_write` guard, akumulasi token/payload/TTFT, hybrid short-circuit, `arun_agent`, SSE `astream_agent_events` |
| [app/framework/graph/telemetry.py](../app/framework/graph/telemetry.py) | 349 | Klasifikasi 8 `error_category`, secret scrubbing, structured JSON logging teredaksi (`tool_execution`, `tool_payload_large` > 32 KB), kompaksi agnostik domain ToolMessage, dan ekstraksi `usage_metadata` provider |
| [app/framework/graph/streaming.py](../app/framework/graph/streaming.py) | 74 | Buffer SSE untuk prefix klarifikasi dan blok follow-up |
| [app/framework/tool_registry.py](../app/framework/tool_registry.py) | 107 | `ScopedToolRetriever`: fail-closed RBAC filtering, menyembunyikan `is_write=True` tanpa approval hook, threshold retrieval (PGVector+FTS RRF / ranking leksikal berbobot IDF), OpenAI tool schema conversion |
| [app/framework/rag.py](../app/framework/rag.py) | 54 | Tool standar `search_knowledge_base` fail-closed (`authorized_company_ids` wajib sah) ke `VectorService` + optional connector fallback |
| [app/framework/registry.py](../app/framework/registry.py) | 35 | `AgentRegistry` (`register` dengan validasi `get_supported_tools()`, `get`, `list_agents`) |
| [app/framework/connectors/registry.py](../app/framework/connectors/registry.py) | 16 | `AgentConnectorRegistry` agnostik per `AgentSpec` |

#### Layer 2 — FastPrint ERP Agent Plugin (`app/agents/fastprint_erp/`, 6.919 LOC, 0 import `app.graph`)
| File | LOC | Fungsi Utama |
|---|---:|---|
| [app/agents/fastprint_erp/agent.py](../app/agents/fastprint_erp/agent.py) | 34 | Perakitan `build_fastprint_agent()` → `AgentSpec` (`ENABLE_RAG` efektif, `fastprint_erp_preflight_hook`, `max_tool_iterations=3`) |
| [app/agents/fastprint_erp/catalog.py](../app/agents/fastprint_erp/catalog.py) | 650 | Pemilik kanonik deklarasi 37 tool ERP FastPrint (deskripsi, permission, keywords, sample queries, schema, domain) |
| [app/agents/fastprint_erp/prompts.py](../app/agents/fastprint_erp/prompts.py) | 48 | System prompt ERP Bahasa Indonesia (numeric grounding ketat, kode COA, anti-fabrikasi) |
| [app/agents/fastprint_erp/tools.py](../app/agents/fastprint_erp/tools.py) | 26 | Adapter 37 `ToolDefinition` dari `catalog.py` + hybrid ranker `rank_fastprint_tools` |
| [app/agents/fastprint_erp/connector.py](../app/agents/fastprint_erp/connector.py) | 555 | `FastPrintConnectorV2`: strict `user_token`, `authorized_company_ids` clamping, multi-company native/fan-out + isolasi 403, proteksi COA sintetis, 2-step location/GL lookup, HQ auto-probe, `document_probe` lintas cabang (`cross_company_found`/`restricted`), dan cleanup `aclose()` |
| [app/agents/fastprint_erp/hooks.py](../app/agents/fastprint_erp/hooks.py) | 342 | `fastprint_erp_preflight_hook`, `fastprint_branch_scope_pre_hook` (17 cabang sticky + metadata cakupan), `fastprint_attachment_pre_hook` (fail-closed trust/role/grant PDF auto-inspect), `fastprint_post_tool_hook` (hybrid formatter, pesan dokumen lintas cabang, `entity_links`, `table_query_meta`, chip sanitizer) |
| [app/agents/fastprint_erp/formatters.py](../app/agents/fastprint_erp/formatters.py) | 539 | Hybrid deterministic renderers untuk laporan finansial & stok kritis (nol sah vs `—`, penahanan Total parsial, `format_scope_label`) |
| [app/agents/fastprint_erp/helpers.py](../app/agents/fastprint_erp/helpers.py) | 488 | Resolusi tanggal relatif WIB, ekstraksi hint akun GL, pencocokan marketplace, `build_table_query_meta` |
| [app/agents/fastprint_erp/text_utils.py](../app/agents/fastprint_erp/text_utils.py) | 353 | Helper domain FastPrint: `clean_product_identifier`, `sanitize_tool_params`, `resolve_tool_record_count`, `has_anaphoric_reference`, `is_analytical_thinking_query` |
| [app/agents/fastprint_erp/branches.py](../app/agents/fastprint_erp/branches.py) | 497 | Registry 17 cabang FastPrint (`COMPANY_NAME_MAP`), `TOOL_MENU_MAP` / `get_tool_erp_menu()`, `format_scope_label`, deteksi multi-cabang & sticky branch |
| [app/agents/fastprint_erp/django_client.py](../app/agents/fastprint_erp/django_client.py) | 601 | `DjangoCoreClient` asinkron (`httpx.AsyncClient` shared per event loop), strict `require_user_token`, auto-login, retry 401 |
| [app/agents/fastprint_erp/entity_links.py](../app/agents/fastprint_erp/entity_links.py) | 1.331 | Generator tautan entitas ERP aman (`is_safe_erp_path`) lintas 4 domain + filter `cross_company_match` & `authorized_company_ids` |
| [app/agents/fastprint_erp/schemas.py](../app/agents/fastprint_erp/schemas.py) | 1.454 | Pydantic filter schema, `EXTERNAL_TOOL_DOMAIN_MAP`, `ERPResponseEnvelope` |

#### Layer 3 — API Gateway & Shared Infrastructure (`3.825` LOC)
| File | LOC | Fungsi Utama |
|---|---:|---|
| [app/main.py](../app/main.py) | 405 | Assembly FastAPI agnostik (0 import `app.agents.*`), `lifespan` (`AgentRegistry` + `CheckpointerFactory` + cleanup connector resilien), middleware, `/metrics`, `/health` (`revision`), `/health/ready`, `/api/v1/chat`, `/api/v1/chat/stream` |
| [app/gateway/security.py](../app/gateway/security.py) | 181 | Ekstraksi Bearer token, constant-time `X-Internal-Service-Key`, rate-limit enforcement, trust boundary kwargs, dan ACL default-deny per `AgentSpec` |
| [app/gateway/telemetry.py](../app/gateway/telemetry.py) | 135 | Klasifikasi HTTP status, bound label agent Prometheus, structured JSON logging `chat_request` (`llm_payload_bytes`, `compacted_tools_count`, `ttft_ms`), dan serializer `ChatResponse` |
| [app/gateway/streaming.py](../app/gateway/streaming.py) | 132 | Generator frame SSE dengan bounded queue (`maxsize=256`) dan proxy keepalive heartbeat (`: ping`) |
| [app/bootstrap.py](../app/bootstrap.py) | 12 | Registrasi plugin produksi dan injeksi katalog tool bawaan |
| [app/core/metrics.py](../app/core/metrics.py) | 115 | Counter monoton non-negatif dan histogram Prometheus per proses dengan label terbatas |
| [app/core/config.py](../app/core/config.py) | 220 | `Settings` (`pydantic-settings`), `ORCHESTRATOR_ENGINE="v2"`, `V2_AGENT_PROVIDER/MODEL/REASONING_EFFORT`, `CHECKPOINT_DB_URL` |
| [app/core/context.py](../app/core/context.py) | 34 | Utilitas timezone operasional bebas domain (`get_erp_tzinfo`, `get_current_erp_datetime`, `get_current_erp_date`) |
| [app/core/rate_limit.py](../app/core/rate_limit.py) | 116 | Sliding-window rate limiter in-process (LRU 10.000 bucket) |
| [app/schemas/chat.py](../app/schemas/chat.py) | 161 | `ChatRequest` (strict int validation, `agent_id`, `attachments`, `thread_attachments`), `ChatResponse`, `FollowupSuggestion` |
| [app/services/llm.py](../app/services/llm.py) | 910 | `get_bound_chat_model()` (Tier-1/2 `OpenAI <-> Gemini multi-key`, `.bind_tools()` sebelum `.with_fallbacks()`), `sanitize_json_schema_for_tool_calling()`, `CircuitBreakerChatOpenAI` |
| [app/services/tool_registry_service.py](../app/services/tool_registry_service.py) | 948 | Konsumsi katalog terinjeksi, hybrid search PGVector+FTS RRF, Conditional RBAC, fallback in-memory |
| [app/services/vector_service.py](../app/services/vector_service.py) | 351 | Pool `asyncpg` per loop, embedding Gemini 768-dim (`asyncio.to_thread`), pencarian cosine `ai_knowledge_chunks` |

</details>

---

## 2. Alur StateGraph 3-Node (`app/framework/graph/engine.py`)

Seluruh request dari `POST /api/v1/chat`, `POST /api/v1/chat/stream`, dan `cli.py` berjalan melalui 1 mesin 3-node di [engine.py](../app/framework/graph/engine.py):

```mermaid
flowchart TD
    Req["HTTP POST /api/v1/chat atau /stream\n(app/main.py: auth dan rate-limit)"] --> Reg["AgentRegistry.get(agent_id)\n-> AgentSpec (default: fastprint_erp)"]
    Reg --> ACL["ACL gateway"]
    ACL --> Pre["PreflightHook pada AgentSpec (HTTP)"]
    Pre --> N1["1. prepare_context (0 LLM call)\n• pre_run_hooks (branch scope, PDF auto-inspect, excluded_tools)\n• history hydration & sliding window\n• ScopedToolRetriever (RBAC + PGVector/FTS Top-K)"]

    N1 -->|"short_circuit_answer\n(mis. PDF auto-inspect)"| Out["Finalize ChatResponse / SSE complete"]
    N1 --> N2["2. agent (1 LLM call)\n• get_bound_chat_model (OpenAI <-> Gemini multi-key)\n• parallel tool_calls | clarification | final answer"]

    N2 -->|"tool_calls & iter < max_tool_iterations"| N3["3. execute_tools (0 LLM call)\n• call dedupe + Pydantic validation\n• fail-closed is_write guard (ApprovalHook)\n• parallel AgentConnectorRegistry.execute_tool()\n• kompaksi ToolMessage + post_tool_hooks dengan data utuh"]
    N2 -->|"final answer / clarification"| Out

    N3 -->|"deterministic_answer (Hybrid financial report)"| Out
    N3 -->|"ToolMessage"| N2

    N3 <--> Conn["FastPrintConnectorV2\n(DjangoCoreClient -> POST /ai/tools/...)"]
    N3 <--> Rag["Framework RAG Tool\n(search_knowledge_base -> VectorService)"]
    N1 -.-> CP["CheckpointerFactory\nMemorySaver (default) | AsyncPostgresSaver"]
```

---

### Trace 1 — Chat ERP

1. Django BFF memverifikasi sesi dan meneruskan token pengguna, izin, grant company, dan service key. Gateway memvalidasi request, menerapkan rate limit, memilih `AgentSpec`, lalu menegakkan ACL sebelum menjalankan `preflight_hooks`.
2. `prepare_context` memulihkan riwayat percakapan dari checkpointer, menyelesaikan cabang melalui `fastprint_branch_scope_pre_hook`, lalu menjalankan `fastprint_attachment_pre_hook`. Retriever menyaring dan memilih tool berdasarkan izin serta hasil hook.
3. `agent` memilih tool. `execute_tools` memvalidasi argumen Pydantic, memeriksa izin, dan meneruskan cakupan server ke connector ERP. Hook setelah tool mengisi metadata dan bisa merender laporan deterministik. Kedua transport memetakan hasil ke `ChatResponse`. Model menerima JSON maksimal 32 KB per tool. Hook menerima hasil utuh untuk merender angka. SSE mengukur TTFT provider dan menerbitkan token langsung pada giliran tanpa schema tool. Giliran dengan schema tool menahan teks hingga keputusan tool call tersedia.

### Trace 2 — Inspeksi dan rekonsiliasi PDF

1. BFF meneruskan metadata lampiran. Setelah scope diselesaikan, hook lampiran memverifikasi trust, izin bank, dan grant company, lalu memanggil `reconcile_bank_statement` dengan mode `inspect`.
2. Hasil inspeksi disajikan dengan opsi lanjutan. Pada turn berikutnya, hook mengambil lampiran dari sesi thread dan mengizinkan tool rekonsiliasi hanya untuk permintaan yang memenuhi izin. Path PDF berasal dari metadata lampiran yang dipercaya.
3. Formatter menampilkan bukti hasil ERP. Jika cakupan parsial, jawaban menandai cabang yang tidak tersedia dan menyembunyikan total gabungan.

## 3. Peta `CoreAgentState` (8 Field Minimal)

[CoreAgentState](../app/framework/graph/state.py) menggantikan 50+ field V1 dengan 8 field agnostik:

| Field | Tipe | Penulis Utama | Fungsi |
|---|---|---|---|
| `messages` | `Annotated[list[BaseMessage], add_messages]` | `prepare_context`, `agent`, `execute_tools` | Riwayat percakapan, `AIMessage(tool_calls)`, dan `ToolMessage` |
| `agent_id` | `str` | `create_core_initial_state` | Identifier plugin aktif (`fastprint_erp`) |
| `user_context` | `UserContext` | Runtime menerima konteks dari gateway atau CLI | State menyediakan slot konteks. Gateway HTTP memasok konteks per request yang ditangkap graph untuk eksekusi turn. |
| `session_context` | `SessionContext` | `pre_run_hooks`, `post_tool_hooks` | State sticky antar-turn per thread (cabang aktif, `prompt_context`, `excluded_tools`, `pinned_tools`) |
| `selected_tools` | `list[str]` | `prepare_context` | Daftar nama tool hasil `ScopedToolRetriever` untuk turn aktif |
| `tool_iterations` | `int` | `execute_tools` | Counter loop tool-calling (`< max_tool_iterations`, default 3) |
| `ui_metadata` | `UIMetadata` | `pre_run_hooks`, `post_tool_hooks`, `agent` | `final_answer`, `detected_domain`, `verification_status`, `entity_links`, `table_query_meta`, `suggested_followups`, `llm_calls` |
| `conversation_summary` | `Optional[str]` | `prepare_context` | Ringkasan konteks percakapan panjang |

---

Tipe dalam [`context_types.py`](../app/framework/context_types.py) mendokumentasikan kunci umum. Semua kunci opsional agar agent dapat membawa metadata domain. `UserContext` memuat identitas dan grant request tepercaya. `SessionContext` membawa cakupan yang diselesaikan dan konteks thread. `UIMetadata` memuat status dan data tampilan untuk serialisasi respons.

## 4. Invarian Keamanan & Batas Arsitektur

1. **Batas impor shared core.** Tes AST memeriksa **enam bagian shared core** (`app/services/`, `app/schemas/`, `app/core/`, `app/framework/`, `app/gateway/`, dan `app/main.py`) untuk memastikan jumlah impor dari `app.agents` adalah nol. Composition root `app/bootstrap.py` merangkai plugin dan injeksi katalog. Shim lama untuk schema tool, Django client, dan branch registry serta dead code V1 di `app/core/context.py` telah dihapus.
2. **Fail-Closed Auth & Company Scoping.**
   - Agent tanpa preflight atau izin unscoped eksplisit memerlukan service key dan grant untuk setiap company yang diteruskan. Role wajib diperiksa sebelum preflight.
   - Tanpa `X-Internal-Service-Key` valid, `authorized_company_ids` & `user_roles` di-strip menjadi `[]`; permintaan ke cabang di luar izin ditolak HTTP `403` sebelum menyentuh LLM (`app/main.py`).
   - `DjangoCoreClient(require_user_token=settings.is_strict_user_token_required())` menolak fallback login sistem di `staging`/`production`.
   - `thread_id` hanya diteruskan ke checkpointer bila `user_token` atau `user_id` terverifikasi hadir (mencegah bocornya memori lintas pengguna).
3. **Fail-Closed Write Protection:** `execute_tools` memblokir seluruh tool dengan `is_write=True` kecuali `ApprovalHook` terdaftar dan menyetujui secara eksplisit.
4. **Format deterministik untuk laporan kritis.** `fastprint_post_tool_hook` merender deterministik untuk P&L, Balance Sheet, Multi-Company Rollup, Bank Reconciliation (single & multi-company), dan PDF Bank Statement Reconciliation pada query non-analitis; LLM hanya dipakai untuk tool ringan & follow-up analitis.

---

## 5. Developer Cheat Sheet & Indeks Dokumen

### "Kalau Mau Debug X, Buka File Ini Saja"

| Gejala / Kebutuhan | File yang Dibuka Pertama |
|---|---|
| HTTP 401/403, 422 payload, 429 rate limit, ACL, SSE frame | [app/main.py](../app/main.py), [app/gateway/security.py](../app/gateway/security.py), [app/gateway/streaming.py](../app/gateway/streaming.py), [app/gateway/telemetry.py](../app/gateway/telemetry.py), [app/schemas/chat.py](../app/schemas/chat.py), [app/core/rate_limit.py](../app/core/rate_limit.py) |
| Loop 3-node, dedupe, write guard, SSE token buffer, error/token telemetry | [app/framework/graph/engine.py](../app/framework/graph/engine.py), [app/framework/graph/telemetry.py](../app/framework/graph/telemetry.py), [app/framework/tool_registry.py](../app/framework/tool_registry.py) |
| Scrape Prometheus atau TTFT dan token SSE | [metrics.py](../app/core/metrics.py), [streaming.py](../app/framework/graph/streaming.py), [runbook staging](ONBOARDING_AND_AGENT_CONTRACT.md#runbook-eksekusi-checkpoint-gate-13-di-staging) |
| Salah cabang (`company_id` / `company_ids`), PDF attachment | [app/agents/fastprint_erp/branches.py](../app/agents/fastprint_erp/branches.py), [app/agents/fastprint_erp/hooks.py](../app/agents/fastprint_erp/hooks.py) |
| Salah parameter / HQ probe / 2-step lookup / HTTP Django | [app/agents/fastprint_erp/connector.py](../app/agents/fastprint_erp/connector.py), [app/agents/fastprint_erp/django_client.py](../app/agents/fastprint_erp/django_client.py), [app/agents/fastprint_erp/schemas.py](../app/agents/fastprint_erp/schemas.py) |
| Format laporan finansial, `entity_links`, `table_query_meta` | [app/agents/fastprint_erp/formatters.py](../app/agents/fastprint_erp/formatters.py), [app/agents/fastprint_erp/entity_links.py](../app/agents/fastprint_erp/entity_links.py), [app/agents/fastprint_erp/helpers.py](../app/agents/fastprint_erp/helpers.py) |
| Perilaku prompt, klarifikasi, atau follow-up chip | [app/agents/fastprint_erp/prompts.py](../app/agents/fastprint_erp/prompts.py), [app/agents/fastprint_erp/hooks.py](../app/agents/fastprint_erp/hooks.py) |
| Latensi, failover `OpenAI <-> Gemini`, schema sanitizer | [app/services/llm.py](../app/services/llm.py), [app/core/config.py](../app/core/config.py) |
| RAG SOP kosong / error koneksi PGVector | [app/services/vector_service.py](../app/services/vector_service.py), [app/framework/rag.py](../app/framework/rag.py) |
| Menambah plugin agent baru (mis. Talenta HR / Odoo POS) | [app/framework/spec.py](../app/framework/spec.py), [app/agents/__init__.py](../app/agents/__init__.py), [tests/v2/test_reference_agent_http.py](../tests/v2/test_reference_agent_http.py), [ONBOARDING_AND_AGENT_CONTRACT.md](ONBOARDING_AND_AGENT_CONTRACT.md) |
| Deploy VPS, readiness check (`/health`, `/health/ready`), rollback | [scripts/deploy.sh](../scripts/deploy.sh), [scripts/deploy_common.sh](../scripts/deploy_common.sh), [scripts/rollback.sh](../scripts/rollback.sh), [tests/v2/test_smoke_staging.py](../tests/v2/test_smoke_staging.py) |

### Indeks Dokumen Repository

| Dokumen | Lokasi | Status |
|---|---|---|
| **Architecture & Trace Map** *(file ini)* | [docs/ARCHITECTURE_MAP.md](ARCHITECTURE_MAP.md) | **Aktif (Utama)** |
| **Rencana Hardening Agent** | [RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md](../RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md) | **Aktif** |
| **Onboarding Agent** | [ONBOARDING_AND_AGENT_CONTRACT.md](ONBOARDING_AND_AGENT_CONTRACT.md) | **Aktif** |
| **README & Quick Start** | [README.md](../README.md) | **Aktif** |
| **Shared AI Coding Workflow** | [docs/AI_WORKFLOW.md](AI_WORKFLOW.md) | **Aktif** |
| **Kapabilitas AI Agent** | [docs/AI_AGENT_CAPABILITIES.md](AI_AGENT_CAPABILITIES.md) | **Aktif** |
| **Kontrak Integrasi Django** | [docs/AI_TOOLS_HANDOFF.md](AI_TOOLS_HANDOFF.md), [docs/LANGGRAPH_INTEGRATION.md](LANGGRAPH_INTEGRATION.md) | **Aktif (Referensi API)** |
| **Arsip Audit & Plan V1** | `docs/archive/` (`ai_chat_audit_2026_11_27.md`, dll.) | **Arsip (Historis)** |

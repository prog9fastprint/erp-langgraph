# Architecture & Trace Map — `erp-langgraph`

**Peta arsitektur tunggal** untuk memahami alur kode aktual `erp-langgraph` (Multi-Agent Framework V2 + Plugin FastPrint ERP).  
**Snapshot diverifikasi pada:** Phase 3 Cutover (`app/`: **47 file / 11.749 LOC**, `tests/`: **27 file / 5.797 LOC / 258 test**, **37 tool read-only** di 4 domain + RAG `search_knowledge_base`).

---

## 1. Gambaran Besar: 4 Layer Codebase (`app/`)

Arsitektur V2 memisahkan **mesin orkestrasi agnostik (`app/framework/`, 703 LOC)** dari **plugin bisnis FastPrint ERP (`app/agents/fastprint_erp/`, 4.209 LOC)**, dengan **0 import FastPrint di dalam `app/framework/`** (dijaga AST test).

| Layer | Lokasi | Peran | File | LOC | Porsi |
|---|---|---|---:|---:|---:|
| **Layer 1 — Core Reusable Framework** | `app/framework/` | 3-node `StateGraph`, `AgentSpec`, `CoreAgentState`, `CheckpointerFactory`, `ScopedToolRetriever`, RAG tool | 11 | 703 | 6,0% |
| **Layer 2 — FastPrint ERP Agent Plugin** | `app/agents/fastprint_erp/` (+ `app/agents/`) | Prompt, 37-tool adapter, `FastPrintConnectorV2`, hybrid financial formatters, pre/post hooks, 17 cabang, `DjangoCoreClient`, `entity_links`, Pydantic schemas | 13 | 4.220 | 35,9% |
| **Layer 3 — API Gateway & Shared Infra** | `app/main.py`, `app/core/`, `app/schemas/`, `app/services/`, `app/scripts/` | FastAPI gateway, auth & rate limit, config, `llm.py` (Tier-1/2 tool binding), `vector_service.py`, `tool_registry_service.py`, thin compat shims | 16 | 5.944 | 50,6% |
| **Layer 4 — Multi-System Connectors** | `app/connectors/` | Abstraksi `BaseSystemConnector`, `ConnectorRegistry`, adapter eksternal (`fastprint`, `generic_rest`, `odoo`, `talenta`) | 7 | 882 | 7,5% |
| **Total `app/`** | | *(Turun dari 25.750 LOC V1 → 11.749 LOC; -54,4%)* | **47** | **11.749** | **100%** |

### Rincian File Utama per Layer

<details>
<summary>Klik untuk melihat rincian file inti dan fungsinya</summary>

#### Layer 1 — Core Reusable Framework (`app/framework/`, 703 LOC, 0 import FastPrint)
| File | LOC | Fungsi Utama |
|---|---:|---|
| [app/framework/spec.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/spec.py) | 90 | Kontrak `AgentSpec`, `ToolDefinition`, `PreRunResult` (termasuk `excluded_tools`), `PostToolResult`, protokol `PreRunHook`, `PostToolHook`, `ApprovalHook` |
| [app/framework/graph/state.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/state.py) | 38 | `CoreAgentState` (8 field minimal) & `create_core_initial_state()` |
| [app/framework/graph/checkpointer.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/checkpointer.py) | 73 | `CheckpointerFactory` (`MemorySaver` default dengan LRU cleanup; auto `AsyncPostgresSaver` saat `CHECKPOINT_DB_URL` diset) |
| [app/framework/graph/engine.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/engine.py) | 374 | 3-node `StateGraph` (`prepare_context` → `agent` → `execute_tools`), call deduplication, loop guard, fail-closed `is_write` guard, hybrid short-circuit, `arun_agent`, SSE `astream_agent_events` |
| [app/framework/tool_registry.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/tool_registry.py) | 75 | `ScopedToolRetriever`: RBAC filtering, menyembunyikan `is_write=True` tanpa approval hook, threshold retrieval (PGVector+FTS RRF / keyword fallback), OpenAI tool schema conversion |
| [app/framework/rag.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/rag.py) | 45 | Tool standar `search_knowledge_base` (`VectorService` + optional connector fallback) |
| [app/framework/registry.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/registry.py) | 29 | `AgentRegistry` (`register`, `get`, `list_agents`) |
| [app/framework/connectors/registry.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/connectors/registry.py) | 16 | `AgentConnectorRegistry` agnostik per `AgentSpec` |

#### Layer 2 — FastPrint ERP Agent Plugin (`app/agents/fastprint_erp/`, 4.209 LOC, 0 import `app.graph`)
| File | LOC | Fungsi Utama |
|---|---:|---|
| [app/agents/fastprint_erp/agent.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/agent.py) | 31 | Perakitan `build_fastprint_agent()` → `AgentSpec` (`enable_rag=True`, `max_tool_iterations=3`) |
| [app/agents/fastprint_erp/prompts.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/prompts.py) | 43 | System prompt ERP Bahasa Indonesia (numeric grounding ketat, kode COA, anti-fabrikasi) |
| [app/agents/fastprint_erp/tools.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/tools.py) | 24 | Adapter 37 `ToolDefinition` dari `CORE_TOOL_DEFINITIONS` + `schemas.py` |
| [app/agents/fastprint_erp/connector.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py) | 341 | `FastPrintConnectorV2`: strict `user_token`, `authorized_company_ids` clamping, multi-company native/fan-out + isolasi 403, proteksi COA sintetis, 2-step location/GL lookup, HQ auto-probe (sales, jurnal, marketplace) |
| [app/agents/fastprint_erp/hooks.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/hooks.py) | 249 | `fastprint_branch_scope_pre_hook` (17 cabang sticky + reset dokumen), `fastprint_attachment_pre_hook` (PDF auto-inspect & hide `reconcile_bank_statement` tanpa PDF), `fastprint_post_tool_hook` (hybrid formatter, `entity_links`, `table_query_meta`, chip sanitizer) |
| [app/agents/fastprint_erp/formatters.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/formatters.py) | 232 | Hybrid deterministic renderers untuk laporan finansial kritis (P&L, Balance Sheet, Multi-Company Rollup, Bank Reconciliation single & multi-company, PDF Reconciliation) |
| [app/agents/fastprint_erp/helpers.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/helpers.py) | 487 | Resolusi tanggal relatif WIB, ekstraksi hint akun GL, pencocokan marketplace, `build_table_query_meta` |
| [app/agents/fastprint_erp/branches.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/branches.py) | 412 | Registry 17 cabang FastPrint (`COMPANY_NAME_MAP`), deteksi multi-cabang & sticky branch |
| [app/agents/fastprint_erp/django_client.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/django_client.py) | 601 | `DjangoCoreClient` asinkron (`httpx.AsyncClient` shared per event loop), strict `require_user_token`, auto-login, retry 401 |
| [app/agents/fastprint_erp/entity_links.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/entity_links.py) | 1.305 | Generator tautan entitas ERP aman (`is_safe_erp_path`) lintas 4 domain |
| [app/agents/fastprint_erp/schemas.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/schemas.py) | 1.484 | 37 Pydantic filter schema, `TOOL_DOMAIN_MAP`, `ERPResponseEnvelope` |

#### Layer 3 — API Gateway & Shared Infrastructure
| File | LOC | Fungsi Utama |
|---|---:|---|
| [app/main.py](file:///D:/erp-fastprint/erp-langgraph/app/main.py) | 542 | FastAPI gateway, `lifespan` (`AgentRegistry` + `CheckpointerFactory`), auth & rate limit, `/health`, `/health/ready`, `/api/v1/chat`, `/api/v1/chat/stream` |
| [app/core/config.py](file:///D:/erp-fastprint/erp-langgraph/app/core/config.py) | 220 | `Settings` (`pydantic-settings`), `ORCHESTRATOR_ENGINE="v2"`, `V2_AGENT_PROVIDER/MODEL/REASONING_EFFORT`, `CHECKPOINT_DB_URL` |
| [app/core/context.py](file:///D:/erp-fastprint/erp-langgraph/app/core/context.py) | 853 | Trimming pesan, `sanitize_erp_payload`, `resolve_tool_record_count`, tanggal WIB `get_current_erp_date` |
| [app/core/rate_limit.py](file:///D:/erp-fastprint/erp-langgraph/app/core/rate_limit.py) | 116 | Sliding-window rate limiter in-process (LRU 10.000 bucket) |
| [app/schemas/chat.py](file:///D:/erp-fastprint/erp-langgraph/app/schemas/chat.py) | 161 | `ChatRequest` (termasuk `agent_id`, `attachments`, `thread_attachments`), `ChatResponse`, `FollowupSuggestion` |
| [app/services/llm.py](file:///D:/erp-fastprint/erp-langgraph/app/services/llm.py) | 910 | `get_bound_chat_model()` (Tier-1/2 `OpenAI <-> Gemini multi-key`, `.bind_tools()` sebelum `.with_fallbacks()`), `sanitize_json_schema_for_tool_calling()`, `CircuitBreakerChatOpenAI` |
| [app/services/tool_registry_service.py](file:///D:/erp-fastprint/erp-langgraph/app/services/tool_registry_service.py) | 1.559 | `CORE_TOOL_DEFINITIONS` (37 tool cards), hybrid search PGVector+FTS RRF, Conditional RBAC |
| [app/services/vector_service.py](file:///D:/erp-fastprint/erp-langgraph/app/services/vector_service.py) | 351 | Pool `asyncpg` per loop, embedding Gemini 768-dim (`asyncio.to_thread`), pencarian cosine `ai_knowledge_chunks` |

</details>

---

## 2. Alur StateGraph 3-Node (`app/framework/graph/engine.py`)

Seluruh request dari `POST /api/v1/chat`, `POST /api/v1/chat/stream`, dan `cli.py` berjalan melalui 1 mesin 3-node di [engine.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/engine.py):

```mermaid
flowchart TD
    Req["HTTP POST /api/v1/chat atau /stream\n(app/main.py: auth, rate-limit, scope 403 guard)"] --> Reg["AgentRegistry.get(agent_id)\n-> AgentSpec (default: fastprint_erp)"]
    Reg --> N1["1. prepare_context (0 LLM call)\n• pre_run_hooks (branch scope, PDF auto-inspect, excluded_tools)\n• history hydration & sliding window\n• ScopedToolRetriever (RBAC + PGVector/FTS Top-K)"]

    N1 -->|"short_circuit_answer\n(mis. PDF auto-inspect)"| Out["Finalize ChatResponse / SSE complete"]
    N1 --> N2["2. agent (1 LLM call)\n• get_bound_chat_model (OpenAI <-> Gemini multi-key)\n• parallel tool_calls | clarification | final answer"]

    N2 -->|"tool_calls & iter < max_tool_iterations"| N3["3. execute_tools (0 LLM call)\n• call dedupe + Pydantic validation\n• fail-closed is_write guard (ApprovalHook)\n• parallel AgentConnectorRegistry.execute_tool()\n• sanitize_erp_payload + post_tool_hooks"]
    N2 -->|"final answer / clarification"| Out

    N3 -->|"deterministic_answer (Hybrid financial report)"| Out
    N3 -->|"ToolMessage"| N2

    N3 <--> Conn["FastPrintConnectorV2\n(DjangoCoreClient -> POST /ai/tools/...)"]
    N3 <--> Rag["Framework RAG Tool\n(search_knowledge_base -> VectorService)"]
    N1 -.-> CP["CheckpointerFactory\nMemorySaver (default) | AsyncPostgresSaver"]
```

---

## 3. Peta `CoreAgentState` (8 Field Minimal)

[CoreAgentState](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/state.py) menggantikan 50+ field V1 dengan 8 field agnostik:

| Field | Tipe | Penulis Utama | Fungsi |
|---|---|---|---|
| `messages` | `Annotated[list[BaseMessage], add_messages]` | `prepare_context`, `agent`, `execute_tools` | Riwayat percakapan, `AIMessage(tool_calls)`, dan `ToolMessage` |
| `agent_id` | `str` | `create_core_initial_state` | Identifier plugin aktif (`fastprint_erp`) |
| `user_context` | `dict[str, Any]` | `app/main.py`, `pre_run_hooks` | Token JWT, `company_id`, `authorized_company_ids`, `user_roles`, `attachments` |
| `session_context` | `dict[str, Any]` | `pre_run_hooks`, `post_tool_hooks` | State sticky antar-turn per thread (cabang aktif, `prompt_context`, `excluded_tools`, `pinned_tools`) |
| `selected_tools` | `list[str]` | `prepare_context` | Daftar nama tool hasil `ScopedToolRetriever` untuk turn aktif |
| `tool_iterations` | `int` | `execute_tools` | Counter loop tool-calling (`< max_tool_iterations`, default 3) |
| `ui_metadata` | `dict[str, Any]` | `pre_run_hooks`, `post_tool_hooks`, `agent` | `final_answer`, `detected_domain`, `verification_status`, `entity_links`, `table_query_meta`, `suggested_followups`, `llm_calls` |
| `conversation_summary` | `Optional[str]` | `prepare_context` | Ringkasan konteks percakapan panjang |

---

## 4. Invarian Keamanan & Batas Arsitektur

1. **Zero FastPrint Coupling di Framework:** `tests/v2/test_framework_core.py` menjalankan AST check yang menjamin:
   - `app/framework/` memiliki **0 import** dari `app.agents`, `app.core.branches`, `app.services.django_client`, `app.schemas.tools`, maupun `app.graph`.
   - `app/agents/fastprint_erp/` memiliki **0 import** dari `app.graph`.
2. **Fail-Closed Auth & Company Scoping:**
   - Tanpa `X-Internal-Service-Key` valid, `authorized_company_ids` & `user_roles` di-strip menjadi `[]`; permintaan ke cabang di luar izin ditolak HTTP `403` sebelum menyentuh LLM (`app/main.py`).
   - `DjangoCoreClient(require_user_token=settings.is_strict_user_token_required())` menolak fallback login sistem di `staging`/`production`.
   - `thread_id` hanya diteruskan ke checkpointer bila `user_token` atau `user_id` terverifikasi hadir (mencegah bocornya memori lintas pengguna).
3. **Fail-Closed Write Protection:** `execute_tools` memblokir seluruh tool dengan `is_write=True` kecuali `ApprovalHook` terdaftar dan menyetujui secara eksplisit.
4. **Hybrid Presentation (0% Halusinasi Laporan Kritis):** `fastprint_post_tool_hook` merender deterministik untuk P&L, Balance Sheet, Multi-Company Rollup, Bank Reconciliation (single & multi-company), dan PDF Bank Statement Reconciliation pada query non-analitis; LLM hanya dipakai untuk tool ringan & follow-up analitis.

---

## 5. Developer Cheat Sheet & Indeks Dokumen

### "Kalau Mau Debug X, Buka File Ini Saja"

| Gejala / Kebutuhan | File yang Dibuka Pertama |
|---|---|
| HTTP 401/403, 422 payload, 429 rate limit, SSE frame | [app/main.py](file:///D:/erp-fastprint/erp-langgraph/app/main.py), [app/schemas/chat.py](file:///D:/erp-fastprint/erp-langgraph/app/schemas/chat.py), [app/core/rate_limit.py](file:///D:/erp-fastprint/erp-langgraph/app/core/rate_limit.py) |
| Loop 3-node, dedupe, write guard, SSE token buffer | [app/framework/graph/engine.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/engine.py), [app/framework/tool_registry.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/tool_registry.py) |
| Salah cabang (`company_id` / `company_ids`), PDF attachment | [app/agents/fastprint_erp/branches.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/branches.py), [app/agents/fastprint_erp/hooks.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/hooks.py) |
| Salah parameter / HQ probe / 2-step lookup / HTTP Django | [app/agents/fastprint_erp/connector.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py), [app/agents/fastprint_erp/django_client.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/django_client.py), [app/agents/fastprint_erp/schemas.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/schemas.py) |
| Format laporan finansial, `entity_links`, `table_query_meta` | [app/agents/fastprint_erp/formatters.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/formatters.py), [app/agents/fastprint_erp/entity_links.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/entity_links.py), [app/agents/fastprint_erp/helpers.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/helpers.py) |
| Perilaku prompt, klarifikasi, atau follow-up chip | [app/agents/fastprint_erp/prompts.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/prompts.py), [app/agents/fastprint_erp/hooks.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/hooks.py) |
| Latensi, failover `OpenAI <-> Gemini`, schema sanitizer | [app/services/llm.py](file:///D:/erp-fastprint/erp-langgraph/app/services/llm.py), [app/core/config.py](file:///D:/erp-fastprint/erp-langgraph/app/core/config.py) |
| RAG SOP kosong / error koneksi PGVector | [app/services/vector_service.py](file:///D:/erp-fastprint/erp-langgraph/app/services/vector_service.py), [app/framework/rag.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/rag.py) |
| Menambah plugin agent baru (mis. Talenta HR / Odoo POS) | [app/framework/spec.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/spec.py), [app/agents/__init__.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/__init__.py), [tests/v2/test_reference_agent_litmus.py](file:///D:/erp-fastprint/erp-langgraph/tests/v2/test_reference_agent_litmus.py) |

### Indeks Dokumen Repository

| Dokumen | Lokasi | Status |
|---|---|---|
| **Architecture & Trace Map** *(file ini)* | [docs/ARCHITECTURE_MAP.md](file:///D:/erp-fastprint/erp-langgraph/docs/ARCHITECTURE_MAP.md) | **Aktif (Utama)** |
| **Rencana & Log Refactor Framework V2** | [RENCANA_REFACTOR_FRAMEWORK_V2.md](file:///D:/erp-fastprint/erp-langgraph/RENCANA_REFACTOR_FRAMEWORK_V2.md) | **Selesai (Step 1–13)** |
| **README & Quick Start** | [README.md](file:///D:/erp-fastprint/erp-langgraph/README.md) | **Aktif** |
| **Shared AI Coding Workflow** | [docs/AI_WORKFLOW.md](file:///D:/erp-fastprint/erp-langgraph/docs/AI_WORKFLOW.md) | **Aktif** |
| **Kapabilitas AI Agent** | [docs/AI_AGENT_CAPABILITIES.md](file:///D:/erp-fastprint/erp-langgraph/docs/AI_AGENT_CAPABILITIES.md) | **Aktif** |
| **Kontrak Integrasi Django** | [docs/AI_TOOLS_HANDOFF.md](file:///D:/erp-fastprint/erp-langgraph/docs/AI_TOOLS_HANDOFF.md), [docs/LANGGRAPH_INTEGRATION.md](file:///D:/erp-fastprint/erp-langgraph/docs/LANGGRAPH_INTEGRATION.md) | **Aktif (Referensi API)** |
| **Arsip Audit & Plan V1** | `docs/archive/` (`ai_chat_audit_2026_11_27.md`, dll.) | **Arsip (Historis)** |

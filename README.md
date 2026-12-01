# FastPrint ERP: AI Orchestrator Service (Framework V2)

Service orchestrator berbasis FastAPI dan LangGraph untuk integrasi multi-agent AI dengan FastPrint ERP (layer `/ai/tools/`).

---

## Arsitektur Sistem

> **Peta Arsitektur Lengkap:** Baca [docs/ARCHITECTURE_MAP.md](docs/ARCHITECTURE_MAP.md) untuk rincian 4 layer (`app/framework/`, `app/agents/fastprint_erp/`, gateway, dan connectors), `CoreAgentState`, invarian keamanan, dan cheat sheet debugging.

Mesin orkestrasi dibangun di atas **Reusable Multi-Agent Framework (`app/framework/`)** menggunakan compiled `StateGraph` 3-node native tool-calling dengan plugin **FastPrint ERP (`app/agents/fastprint_erp/`)** sebagai agent default:

```mermaid
graph TD
    Client[Client / Frontend / Django BFF] -->|HTTP REST / SSE| API[FastAPI Orchestrator Service<br/>Port 8002]
    Terminal[Developer / Admin] -->|Terminal CLI| CLI[cli.py Runner]

    subgraph "erp-langgraph (app/)"
        API --> AppMain[app/main.py<br/>Auth, Rate Limit, Scope Guard]
        CLI --> Engine
        AppMain --> Registry[AgentRegistry<br/>default: fastprint_erp]
        Registry --> Engine[app/framework/graph/engine.py<br/>3-Node StateGraph]

        subgraph "3-Node Core Engine (app/framework/)"
            N1[1. prepare_context<br/>Pre-Run Hooks, Hydration, ScopedToolRetriever]
            N2[2. agent<br/>OpenAI <-> Gemini Native Tool Calling]
            N3[3. execute_tools<br/>Dedupe, Write Guard, Parallel Dispatch, Post Hooks]
            N1 --> N2
            N2 -->|tool_calls| N3
            N3 -->|ToolMessage| N2
        end

        N1 -.->|short_circuit e.g. PDF inspect| ENDNode([END])
        N3 -.->|Hybrid financial formatter| ENDNode
        N2 -->|final answer / clarification| ENDNode

        N3 --> Plugin[app/agents/fastprint_erp/<br/>Connector, Hooks, Formatters, 37 Tools]
        N3 --> RagTool[app/framework/rag.py<br/>search_knowledge_base]
        Engine <--> CP[CheckpointerFactory<br/>MemorySaver / AsyncPostgresSaver]
        N2 --> LLM[app/services/llm.py<br/>OpenAI <-> Gemini Multi-Key]
        RagTool --> VectorSvc[app/services/vector_service.py<br/>Asyncpg pgvector Pool]
    end

    Plugin -->|Async HTTP / User JWT & Service Key| ERP[FastPrint ERP Django<br/>Port 8000 /ai/tools/]
    VectorSvc -->|SQL Vector Query| PGVector[(PostgreSQL pgvector DB)]
```

### 3 Node Utama (`app/framework/graph/engine.py`)

1. **`prepare_context` (0 LLM call)**
   Menjalankan `pre_run_hooks` plugin (resolusi scope 17 cabang sticky, auto-inspeksi lampiran PDF bank statement, penyembunyian tool tidak relevan via `excluded_tools`), hidrasi/trimming `history`, dan pemilihan Top-K kandidat tool via `ScopedToolRetriever` (RBAC + PGVector/FTS RRF).
2. **`agent` (1 LLM call)**
   Memanggil `get_bound_chat_model()` (Tier-1/2 `OpenAI <-> Gemini multi-key`, `.bind_tools()` sebelum `.with_fallbacks()`) untuk memutuskan parallel tool calling, klarifikasi, atau jawaban final Markdown + ```json:followups```.
3. **`execute_tools` (0 LLM call)**
   Menjalankan deduplikasi panggilan tool, validasi Pydantic, **guard fail-closed `is_write=True`** (memblokir operasi tulis tanpa `ApprovalHook`), eksekusi paralel via `FastPrintConnectorV2` / RAG tool, sanitasi payload, dan `post_tool_hooks` (Hybrid deterministic renderer untuk laporan finansial kritis, `entity_links`, `table_query_meta`, serta sanitasi chip follow-up).

---

## Modul & Tool Native FastPrint ERP

Plugin `fastprint_erp` mencakup **37 tool operasional read-only** lintas 4 domain (`accounting` 9, `inventory` 12, `sales` 5, `marketplace` 11 — definisi kanonik di `app/agents/fastprint_erp/schemas.py` & `app/services/tool_registry_service.py`) serta 1 tool RAG framework (`search_knowledge_base`):

### 1. Accounting (9 Tools)
`fetch_vendor_invoices`, `get_account_balance`, `get_journal_entries`, `get_general_ledger`, `get_profit_and_loss`, `get_balance_sheet`, `get_vendor_bills`, `get_bank_reconciliation_summary`, `reconcile_bank_statement` (PDF statement reconciliation).

### 2. Inventory (12 Tools)
`get_stock_level`, `get_product_info`, `get_locations`, `get_stock_history`, `get_transfers`, `get_low_stock_alerts`, `get_stock_adjustments`, `get_scrap_records`, `get_warehouses`, `get_product_categories`, `get_price_comparison`, `get_stock_distribution` (termasuk 2-step resolution nama gudang/lokasi ke ID).

### 3. Sales (5 Tools)
`get_top_selling_products`, `get_sales_orders`, `get_sales_order_detail`, `get_sales_summary`, `get_contacts`.

### 4. Marketplace (11 Tools)
`get_marketplace_orders`, `get_marketplace_order_detail`, `get_marketplace_fee_summary`, `get_marketplace_accounts`, `get_marketplace_products`, `get_sync_execution_logs`, `get_account_health`, `get_marketplace_campaigns`, `get_marketplace_sales_comparison`, `get_marketplace_anomalies`, `get_marketplace_settlement_summary`.

### 5. Knowledge & Policy (Framework RAG Tool)
`search_knowledge_base` — pencarian semantik SOP internal, spesifikasi produk, dan kebijakan via PostgreSQL `pgvector` dengan fallback ke Django `/ai/tools/knowledge/search/`.

---

## API Endpoints

FastAPI berjalan secara default pada port `8002`.

### Health & Monitoring
- `GET /health` — Liveness probe yang menampilkan `status` dan `revision` (SHA commit deployment atau `"unknown"`).
- `GET /health/ready` — Readiness probe yang memverifikasi provider `V2_AGENT_PROVIDER`, URL ERP Django, status RAG, dan konfigurasi Vector DB tanpa mengekspos kredensial.

### Chat & Streaming
- `POST /api/v1/chat` — Endpoint sinkron menerima `ChatRequest` (termasuk opsional `agent_id`, `attachments`, `thread_attachments`) dan mengembalikan `ChatResponse` beserta header `X-Orchestrator-LLM-Calls`.
- `POST /api/v1/chat/stream` — Endpoint Server-Sent Events (SSE):
  - `event: step` — Progres node (`prepare_context`, `agent`, `execute_tools`).
  - `event: tool_start` — Nama tool dan filter tersanitasi.
  - `event: tool_end` — Durasi eksekusi, status, dan `records_found`.
  - `event: token` — Streaming teks jawaban final (bebas kebocoran blok `json:followups`).
  - `event: complete` — Payload final `ChatResponse` (termasuk `entity_links`, `table_query_meta`, `suggested_followups`).
  - `event: error` — Diagnostik error (dimasking di mode `production`).
  - `: ping` — Heartbeat setiap 15 detik.

---

## Struktur Direktori

```text
erp-langgraph/
├── app/
│   ├── main.py                           # FastAPI gateway, auth, rate limit, /chat & /chat/stream
│   ├── framework/                        # Core Reusable Multi-Agent Framework (0 import FastPrint)
│   │   ├── spec.py                       # AgentSpec, ToolDefinition, PreRunHook, PostToolHook, ApprovalHook
│   │   ├── registry.py                   # AgentRegistry
│   │   ├── tool_registry.py              # ScopedToolRetriever (RBAC + PGVector/FTS RRF)
│   │   ├── rag.py                        # Tool standar search_knowledge_base
│   │   ├── connectors/registry.py        # AgentConnectorRegistry agnostik
│   │   └── graph/
│   │       ├── state.py                  # CoreAgentState (8 field)
│   │       ├── checkpointer.py           # CheckpointerFactory (MemorySaver / AsyncPostgresSaver)
│   │       └── engine.py                 # 3-node StateGraph, arun_agent & astream_agent_events
│   ├── agents/
│   │   ├── __init__.py                   # register_default_agents()
│   │   └── fastprint_erp/                # Plugin FastPrint ERP
│   │       ├── agent.py                  # build_fastprint_agent() -> AgentSpec
│   │       ├── prompts.py                # System prompt ERP Bahasa Indonesia
│   │       ├── tools.py                  # Adapter 37 ToolDefinition
│   │       ├── connector.py              # FastPrintConnectorV2 (multi-company, HQ probe, COA guard)
│   │       ├── hooks.py                  # Scope 17 cabang, PDF auto-inspect, post-tool hybrid hooks
│   │       ├── formatters.py             # Hybrid deterministic financial renderers
│   │       ├── helpers.py                # Tanggal WIB, GL category pre-lookup, table_query_meta
│   │       ├── branches.py               # Registry 17 cabang FastPrint
│   │       ├── django_client.py          # Async DjangoCoreClient (shared httpx pool, strict JWT)
│   │       ├── entity_links.py           # Generator entity_links lintas 4 domain
│   │       └── schemas.py                # 37 Pydantic filter schema & ERPResponseEnvelope
│   ├── connectors/                       # BaseSystemConnector & adapter eksternal (Odoo, Talenta, REST)
│   ├── core/                             # config.py, context.py, rate_limit.py (+ compat shim branches.py)
│   ├── schemas/                          # chat.py (+ compat shim tools.py)
│   ├── services/                         # llm.py, tool_registry_service.py, vector_service.py (+ shim django_client.py)
│   └── scripts/seed_tools.py             # CLI seeding katalog tool ke PGVector
├── scripts/
│   ├── benchmark_v2_audit.py             # Replay benchmark 19 turn audit terhadap staging/lokal
│   ├── ingest_knowledge.py               # Ingest dokumen SOP ke PGVector
│   └── deploy.sh                         # Script deployment
├── tests/
│   ├── v2/                               # 9 modul test Framework V2, Litmus Agent, Plugin & 19-Turn Replay
│   └── test_*.py                         # 16 modul test API, keamanan P0, klien Django, LLM, RAG & CLI
├── cli.py                                # Runner terminal CLI interaktif (V2)
├── docs/                                 # ARCHITECTURE_MAP.md, AI_WORKFLOW.md, referensi API Django
├── RENCANA_REFACTOR_FRAMEWORK_V2.md      # Blueprint & log eksekusi refactor Step 1–13
├── .env.example                          # Template konfigurasi environment
└── requirements.txt                      # Daftar dependensi Python
```

---

## Konfigurasi Environment

Konfigurasi dibaca dari environment / `.env` melalui `pydantic-settings` ([app/core/config.py](app/core/config.py)):

| Variabel | Tipe | Default | Keterangan |
|---|---|---|---|
| `APP_NAME` | string | `erp-ai-orchestrator` | Nama pengenal service |
| `APP_ENV` | string | `development` | Mode aplikasi (`development`, `staging`, `production`, `test`) |
| `APP_HOST` / `APP_PORT` | string / int | `0.0.0.0` / `8002` | Host dan port server FastAPI |
| `APP_TIMEZONE` | string | `Asia/Jakarta` | Zona waktu acuan tanggal relatif WIB |
| `ORCHESTRATOR_ENGINE` | string | `v2` | Engine aktif (`v2`) |
| `DEFAULT_AGENT_ID` | string | `fastprint_erp` | Plugin agent default saat `agent_id` tidak dikirim |
| `V2_AGENT_PROVIDER` | string | `openai` | Provider utama tool-calling V2 (`openai` atau `gemini`, failover dua arah) |
| `V2_AGENT_MODEL` | string | `gpt-4.1-mini` | Model default agent V2 (mis. `gpt-4.1-mini` atau `gemini-2.5-flash`) |
| `V2_AGENT_REASONING_EFFORT` | string | `low` | Reasoning effort untuk model reasoning OpenAI |
| `CHECKPOINT_DB_URL` | string | `None` | URL PostgreSQL untuk `AsyncPostgresSaver` (kosong → `MemorySaver`) |
| `REQUIRE_USER_TOKEN` | boolean | `false` | Wajibkan JWT user (`true` otomatis di `staging`/`production`) |
| `REQUIRE_SERVICE_KEY` | boolean | `false` | Wajibkan header `X-Internal-Service-Key` |
| `INTERNAL_SERVICE_KEY` | string | `None` | Kunci trust internal BFF (terpisah dari `ERP_API_TOKEN`) |
| `ERP_BASE_URL` | string | `http://127.0.0.1:8000` | URL backend Django ERP (alias: `DJANGO_INTERNAL_API_URL`) |
| `DEFAULT_COMPANY_ID` | integer | `1` | Default `company_id` |
| `OPENAI_API_KEY` | string | `None` | API key OpenAI |
| `GOOGLE_AI_API_KEY` (+ `_2`, `_3`) | string | `None` | Pool API key Google Gemini untuk rotasi kuota & embedding |
| `ENABLE_RAG` | boolean | `true` | Aktifkan tool RAG `search_knowledge_base` |
| `VECTOR_DB_URL` | string | `None` | URL PostgreSQL `pgvector` (alias: `POSTGRES_VECTOR_URL`) |

---

## Automated Testing & Lint

Seluruh **258 unit & contract test (27 file)** berjalan terisolasi tanpa koneksi jaringan luar:

```powershell
$env:APP_ENV="test"; $env:FASTPRINT_TEST_ENV="true"; $env:OPENAI_API_KEY="dummy-key-for-testing"; $env:ERP_BASE_URL="http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m unittest discover tests
.\.venv\Scripts\ruff.exe check app cli.py scripts tests
```

Cakupan utama:
- **`tests/v2/` (9 modul):** Kontrak framework, 3-node engine + SSE + AST import guards (`0` import FastPrint di `app/framework/`), reference agent litmus test, tool binding & Gemini schema sanitizer, `FastPrintConnectorV2`, hooks & hybrid formatters, kontrak HTTP/SSE/keamanan V2, dan 19-turn audit replay.
- **`tests/test_*.py` (16 modul):** Endpoint `/api/v1/chat`, keamanan P0 (auth, company gating, rate limit), kesiapan produksi (lifespan, WIB timezone, `/health/ready`), `DjangoCoreClient`, skema 37 tool, `entity_links`, `ToolRegistryService`, `VectorService`, LLM failover/circuit breaker, stress test 50 request konkuren, dan CLI.

---

## Quick Start

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8002 --reload
```

Menjalankan terminal CLI interaktif:

```powershell
.\.venv\Scripts\python.exe cli.py
```

Menjalankan benchmark 19 turn terhadap staging:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_v2_audit.py --v2-url http://127.0.0.1:8002 --authorized-company-ids 1 4 6 7 8
```

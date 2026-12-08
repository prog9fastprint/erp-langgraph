# AI Agent Architecture Assessment & Decoupling Plan

**Goal:** Enable AI Tool Developers to build, test, and ship routine FastPrint ERP AI tools strictly within the `ERP` repository—without editing, understanding, or redeploying `erp-langgraph`—while keeping orchestration, security, observability, and multi-system framework governance in `erp-langgraph`.

> [!IMPORTANT]
> **Execution Status — Phase 4 Backfill & Parity Complete; Staging Validation Pending (`feat/ai-tool-decoupling`):** Phase 0 (ERP RBAC enforcement + `fetch_vendor_invoices` ghost cleanup + 46==46 parity), Phase 1 (Manifest Contract v1 `GET /ai/tools/manifest/`, domain auto-discovery, `validate_ai_tools` contract linter, and 4 pilot tools metadata backfill), Phase 2 (Draft 2020-12 JSON Schema validator, `ToolDefinition` JSON Schema + `AgentSpec.tool_provider`, `DynamicToolCatalogProvider` Hybrid Overlay with ETag polling, refresh webhook, quarantine, LKG fallback, and PGVector pruning), Phase 3 (capability-driven `FastPrintConnectorV2`, bespoke handler isolation, `_meta.record_count`/`paginated_list_key` counting, `capabilities.erp_menu`, `_meta.entity_links` validation + `authorized_company_ids` filtering, `BaseTool.build_meta()`, and dynamic `TableDataView`), and Phase 4 domain backfill (all 46 ERP tools backfilled with retrieval metadata, capabilities, and param descriptions; `validate_ai_tools --strict` = 0 errors / 0 warnings; `eval_tool_ranking.py --manifest` parity verified; `data/fallback_tool_manifest.json` + `ERP/docs/ai/CREATING_AI_TOOLS.md` added) are complete. Remaining: live staging smoke test (`TOOL_CATALOG_DISCOVERY_ENABLED=true`) before retiring legacy `schemas.py`/`catalog.py`/maps.

---

## 1. Executive Summary

Your current system already has a **strong architectural foundation**—specifically `erp-langgraph`'s clean V2 framework separation (`app/framework/`, ~1,430 LOC with zero FastPrint imports) and `ERP`'s `BaseTool` abstraction + `GET /ai/tools/` endpoint (`ToolListView`) + `DjangoCoreClient.discover_tools()`.

However, the last mile of decoupling was never wired up. As a result, **every new ERP tool is still manually duplicated across up to 11 touchpoints in `erp-langgraph`**. Live evidence from commits on `2026-12-07` confirms the cost:
- Adding `fastpos.get_mth_history` (`29f8605a` / `187f9811`) required editing **3 files in `ERP` + 7 files in `erp-langgraph`**.
- Adding `purchase.get_po_three_way_match` (`b0a7ae40` / `c9837948`) required editing **1 file in `ERP` + 3 files in `erp-langgraph`**, and immediately introduced **silent drift**: 2 test files still assert `46` tools instead of `47`, and `TOOL_MENU_MAP`, `entity_links.py`, and `tableDataView.py` were left behind.
- **Two hidden defects already exist from split ownership:**
  1. **Catalog drift:** `erp-langgraph` declares **47 tools** while `ERP/ai_tools` registers **46 tools** (`fetch_vendor_invoices` exists in `erp-langgraph/catalog.py` but is absent from `ERP/ai_tools/tools/accounting/registry.py`, causing a 404 via `FastPrintConnectorV2._execute_one`).
  2. **RBAC enforcement gap:** Tool-level permissions (`accounting.view_financial_reports`, `accounting.view_bank`, etc.) are declared ONLY in `erp-langgraph/catalog.py` and checked in `ScopedToolRetriever`, while **`ERP/ai_tools/views.py:ToolExecuteView` never enforces `required_permission`** (it only enforces JWT auth + `validate_company_access`).

**Recommended Solution:** Adopt a **Contract-First Dynamic Tool Manifest + Runtime Schema Compilation (Option A)** over your existing `GET /ai/tools/` HTTP boundary:
1. Make **`ERP/ai_tools` the Single Source of Truth (SSOT)** for tool definitions, JSON Schema parameters, retrieval metadata (`keywords`, `sample_queries`, `negative_hints`), optional compact `usage_guidance`, declarative behavioral capabilities (`multi_company_mode`, `paginated_list_key`, `erp_menu`, `supports_relative_dates`, `document_probe`), entity links, and **authoritative server-side RBAC**.
2. Introduce a **`DynamicToolCatalogProvider`** in `erp-langgraph` that pulls a versioned manifest via `X-Internal-Service-Key` (with HTTP `ETag`, TTL background sync, explicit refresh webhook, per-tool contract validation/quarantine, and last-known-good fallback), dynamically compiles parameter validators, and incrementally syncs PGVector + FTS embeddings (including pruning deleted tools).
3. Refactor `FastPrintConnectorV2`, `helpers.py`, `branches.py`, `text_utils.py`, and `entity_links.py` to be **data-driven from manifest capabilities and response `_meta`**, isolating only the ~10–15% truly bespoke workflows (PDF bank reconciliation, deterministic financial reports, 2-step legacy workarounds).

**Realistic Outcome:** **~85–90% of new ERP tools** (all standard read-only queries, reports, analytics, diagnostics) become **100% single-codebase development in `ERP`**, requiring zero changes and zero redeploys in `erp-langgraph`. LangGraph changes remain intentionally required only for genuinely new orchestration capabilities (e.g., new write/HITL `ApprovalHook` flows, stateful multi-turn attachment pipelines, or custom deterministic financial renderers).

---

## 2. Current Architecture Findings

### 2.1 How Tools Are Defined & Exposed in `ERP` (`D:/erp-fastprint/ERP`)

| Component | File | Current Role & Exact Behavior |
|---|---|---|
| Base Tool Contract | [base_tool.py](file:///D:/erp-fastprint/ERP/ai_tools/core/base_tool.py#L8-L53) | Defines `BaseTool` with `domain`, `name`, `description`, `is_write`, `params_schema` (JSON Schema dict—all 46 tools already define valid `"type": "object"` schemas), `sample_prompts` (populated on 31/46 tools), `validate_params()`, `execute()`, and `get_metadata()`. **Missing:** `required_permission`, `keywords`, `negative_hints`, `usage_guidance`, `version`, and behavioral capabilities. |
| Master Registry & HTTP API | [views.py](file:///D:/erp-fastprint/ERP/ai_tools/views.py#L28-L179), [urls.py](file:///D:/erp-fastprint/ERP/ai_tools/urls.py#L9-L12), [erp/urls.py](file:///D:/erp-fastprint/ERP/erp/urls.py#L47-L48) | `DOMAIN_REGISTRY` manually maps 6 domains (`accounting`: 8, `inventory`: 16, `sales`: 7, `purchase`: 3, `fastpos`: 1, `marketplace`: 11 = **46 tools**). `ToolListView` (`GET /ai/tools/`) ALREADY returns `get_metadata()` for all tools, but requires `request.user` JWT/session (no `X-Internal-Service-Key` support). `ToolExecuteView` (`POST /ai/tools/<domain>/<tool_name>/`) checks auth → company access → write confirmation → `validate_params` → `execute`, **but performs zero tool-level RBAC permission checks**. |
| Company & Write Validators | [validators.py](file:///D:/erp-fastprint/ERP/ai_tools/core/validators.py#L13-L77) | `validate_company_access(user, company_id)` checks superuser, `user.company_id`, or `CompanyUser`. `validate_write_confirmation(tool, body)` requires `confirm: true` if `tool.is_write` is `True`. |
| Role Derivation & BFF Proxy | [permissions.py](file:///D:/erp-fastprint/ERP/modules/aiassistant/permissions.py#L7-L167), [chatProxyView.py](file:///D:/erp-fastprint/ERP/modules/aiassistant/views/chatProxyView.py#L310-L315), [chatProxyView.py](file:///D:/erp-fastprint/ERP/modules/aiassistant/views/chatProxyView.py#L634-L635) | `resolve_ai_user_roles(request)` maps Django permissions into 9 AI roles (`_ERP_TO_AI_ROLE_MAP`) or `['admin']` for superusers. `chatProxyView` signs requests to `erp-langgraph` with `X-Internal-Service-Key` ([settings.py](file:///D:/erp-fastprint/ERP/erp/settings.py#L228)) and sends `authorized_company_ids` + `user_roles`. |
| Quick Prompts & Table Export | [prompt_catalog.py](file:///D:/erp-fastprint/ERP/ai_tools/core/prompt_catalog.py#L46-L132), [tableDataView.py](file:///D:/erp-fastprint/ERP/modules/aiassistant/views/tableDataView.py#L23-L40), [entityLinkHelpers.py](file:///D:/erp-fastprint/ERP/modules/aiassistant/views/entityLinkHelpers.py#L29-L120) | `prompt_catalog.py` already discovers `sample_prompts` dynamically from `DOMAIN_REGISTRY`. By contrast, `tableDataView.py` hardcodes `TOOL_LIST_KEY_MAP` (16 tools; missing all `purchase`, `fastpos`, and newer `inventory`/`sales` tools) and per-tool Tabulator column formatters. |

### 2.2 How Tools Are Registered, Discovered, Validated & Executed in `erp-langgraph` (`D:/erp-fastprint/erp-langgraph`)

1. **Static Definition & Startup Freeze:**
   - [schemas.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/schemas.py#L27-L1680) (1,754 LOC) re-implements every ERP tool's `params_schema` as hand-written Pydantic `BaseModel` classes.
   - [catalog.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/catalog.py#L58-L797) (802 LOC) hardcodes `CORE_TOOL_DEFINITIONS` (**47 entries**), duplicating `tool_name`, `domain`, `description`, `is_write`, and owning `schema_cls`, `keywords`, `sample_queries`, `negative_hints`, and `required_permission` (12 protected tools).
   - [tools.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/tools.py#L8-L19) converts `CORE_TOOL_DEFINITIONS` at import time into a frozen tuple `FASTPRINT_TOOLS: tuple[ToolDefinition, ...]`.
   - [agent.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/agent.py#L18-L35) constructs a frozen `AgentSpec(tools=FASTPRINT_TOOLS, ...)` validated once at startup in [registry.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/registry.py#L10-L19) against `connector.get_supported_tools()`.
   - [bootstrap.py](file:///D:/erp-fastprint/erp-langgraph/app/bootstrap.py#L10-L12) + [main.py](file:///D:/erp-fastprint/erp-langgraph/app/main.py#L83-L86) sync `CORE_TOOL_DEFINITIONS` into PostgreSQL `ai_tool_catalog` (`pgvector` HNSW + `tsvector` GIN) via [tool_registry_service.py](file:///D:/erp-fastprint/erp-langgraph/app/services/tool_registry_service.py#L219-L374). **Note:** `initialize_catalog()` only inserts/updates; it never removes deleted tools from PGVector.
   - Meanwhile, [django_client.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/django_client.py#L487-L496) ALREADY implements `discover_tools()` calling `GET /ai/tools/`, **but it is completely unused in the V2 runtime**.

2. **Per-Request Retrieval, Validation & Execution (`3-Node StateGraph`):**
   - `prepare_context` ([engine.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/engine.py#L238-L287)): Runs `pre_run_hooks` (`fastprint_branch_scope_pre_hook`, `fastprint_production_pre_hook`, `fastprint_attachment_pre_hook`), then calls [ScopedToolRetriever.select()](file:///D:/erp-fastprint/erp-langgraph/app/framework/tool_registry.py#L82-L107) which applies fail-closed RBAC + `is_write` filtering and ranks tools via PGVector+FTS RRF (`rank_fastprint_tools`) + IDF lexical ranker (`top_k=10`).
   - `agent` ([engine.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/engine.py#L320-L406)): Converts `selected_tools` via `to_tool_schema(tool)` (`tool.schema.model_json_schema()` sanitized by [sanitize_json_schema_for_tool_calling](file:///D:/erp-fastprint/erp-langgraph/app/services/llm.py#L855-L888)) and binds them to OpenAI/Gemini failover models via [get_bound_chat_model](file:///D:/erp-fastprint/erp-langgraph/app/services/llm.py#L891-L949).
   - `execute_tools` ([engine.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/engine.py#L493-L595)): Re-verifies `selected_tools` & RBAC, validates LLM arguments with `tool.schema.model_validate(call["args"])`, enforces fail-closed `is_write` (`ApprovalHook`), deduplicates calls, dispatches to [FastPrintConnectorV2.execute_tool()](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py#L146-L478) → `DjangoCoreClient.execute_tool()` (`POST /ai/tools/<domain>/<tool_name>/`), compacts responses to ≤32 KB for the LLM, and runs [fastprint_post_tool_hook](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/hooks.py#L500-L660) with the full uncompacted payload.

### 2.3 Exact Coupling Inventory (Why Both Codebases Currently Change)

Adding a single ERP tool currently touches **up to 13 locations across `erp-langgraph`**:

| # | `erp-langgraph` Location | Why It Changes Today | Essential or Accidental? |
|---|---|---|---|
| 1 | [schemas.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/schemas.py#L27-L1680) | Hand-written Pydantic class duplicating ERP `params_schema` | **Accidental** (ERP already defines JSON Schema) |
| 2 | [catalog.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/catalog.py#L58-L797) | Tool name, domain, description, `is_write`, `required_permission`, `keywords`, `sample_queries`, `negative_hints` | **Accidental** (metadata belongs on ERP `BaseTool`) |
| 3 | [connector.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py#L57-L67), [L162](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py#L162), [L196-L211](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py#L196-L211), [L364-L367](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py#L364-L367) | Hardcoded allowlist `FASTPRINT_TOOL_NAMES`, `TOOL_DOMAIN_MAP`, `NATIVE_MULTI_TOOLS`, `SALES_PROBE_TOOLS`, `_PRODUCT_TOOLS`, relative-date set, `document_probe` set | **Accidental** (declarative per-tool capabilities) |
| 4 | [helpers.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/helpers.py#L33-L76) | `_PAGINATED_TABLE_TOOLS_META` & `_NATIVE_MC_TABLE_TOOLS` | **Accidental** (declarative pagination capability) |
| 5 | [branches.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/branches.py#L463-L511) | `TOOL_MENU_MAP` (ERP navigation menu path per tool) & static `COMPANY_NAME_MAP` | **Accidental** (ERP owns its menus & companies) |
| 6 | [entity_links.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/entity_links.py#L1190-L1224) | 1,417 LOC mapping 39 tools to **hardcoded Django URL paths** | **Accidental** (ERP owns its own URL routes) |
| 7 | [text_utils.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/text_utils.py#L63-L123) | 34 hardcoded `_COLLECTION_LIST_KEYS` to guess record counts | **Accidental** (standard `_meta.record_count` / `paginated_list_key`) |
| 8 | [app/connectors/registry.py](file:///D:/erp-fastprint/erp-langgraph/app/connectors/registry.py#L46) | Legacy hardcoded domain tuple (`purchase`, `fastpos`, ...) | **Accidental** (deprecated V1 registry) |
| 9 | [test_fastprint_catalog_consistency.py](file:///D:/erp-fastprint/erp-langgraph/tests/v2/test_fastprint_catalog_consistency.py#L52), [test_telemetry_and_ranking_eval.py](file:///D:/erp-fastprint/erp-langgraph/tests/v2/test_telemetry_and_ranking_eval.py#L472) | Hardcoded exact tool count assertions (`46`) | **Accidental** (brittle count assertion) |
| 10 | [prompts.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/prompts.py#L3-L74) | Global system prompt embeds tool-specific usage nuances | **Partially Accidental** (per-tool `usage_guidance` belongs on ERP tool; global policies stay in LangGraph) |
| 11 | [formatters.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/formatters.py#L24-L50), [L877-L911](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/formatters.py#L877-L911) | Deterministic Markdown renderers for critical financial & multi-branch inventory reports | **Essential** (only for high-stakes deterministic reports; routine tools use LLM synthesis) |
| 12 | [hooks.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/hooks.py#L360-L493) | Stateful PDF attachment inspection/reconciliation & cross-turn scope | **Essential** (orchestration/stateful flow) |
| 13 | [followups.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/followups.py#L598-L608) | Custom deterministic follow-up chips (7 tools only) | **Optional/Essential** (LLM/generic chips cover routine tools) |

---

## 3. Root Cause Analysis

The cross-repo friction stems from **four structural root causes**:

1. **No Authoritative Single Source of Truth (Split Ownership):**
   ERP owns tool execution and raw `params_schema`, while `erp-langgraph` owns the LLM-facing catalog, Pydantic input schemas, retrieval metadata, RBAC rules, pagination keys, ERP menus, and Django entity URLs. Because neither side owns the complete tool contract, every new tool requires synchronized edits in both repos and creates inevitable drift (e.g., `fetch_vendor_invoices` ghost entry, broken `46` vs `47` test count, missing `TOOL_MENU_MAP` and `entity_links` for new Purchase/FastPOS tools).

2. **Compile-Time Python Coupling in the Framework Boundary:**
   `ToolDefinition.schema` requires a Python `type[BaseModel]` class ([spec.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/spec.py#L22)), and `AgentSpec.tools` is an immutable startup-time `tuple` ([spec.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/spec.py#L109)) checked against `connector.get_supported_tools()` ([registry.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/registry.py#L14-L18)). Even though LLMs only consume JSON Schema and ERP already publishes JSON Schema, the framework forces a Python Pydantic class to exist in `erp-langgraph` before a tool can be registered.

3. **Implicit Behavior Encoded as Tool-Name Allowlists Instead of Declarative Capabilities:**
   Instead of asking *"does this tool support native multi-company?"* or *"what is this tool's paginated list key?"*, `connector.py`, `helpers.py`, `branches.py`, and `entity_links.py` branch on hardcoded tool names (`if tool_name in NATIVE_MULTI_TOOLS`, `if tool_name in _PAGINATED_TABLE_TOOLS_META`, `_TOOL_LINK_EXTRACTORS[tool_name]`). Adding a tool forces developers to hunt through 5+ files to discover which hidden sets apply.

4. **Incomplete Discovery Endpoint Auth & Metadata:**
   `GET /ai/tools/` already exists in ERP, but it requires an end-user JWT/session (unusable by `erp-langgraph` at startup in staging/production where `REQUIRE_USER_TOKEN=True` forbids service login) and lacks retrieval, RBAC, versioning, and capability metadata. Consequently, `DjangoCoreClient.discover_tools()` became dead code.

### Target Separation of Responsibilities

| Responsibility | Belongs in `ERP` (Tool Developers) | Belongs in `erp-langgraph` (Agent Maintainers) |
|---|---|---|
| Business logic, ORM queries, domain calculations | **Owner** | Never |
| Tool identity, JSON Schema input contract, parameter validation | **Owner (SSOT)** | Consumes & validates LLM calls against manifest schema |
| Retrieval card (`description`, `keywords`, `sample_queries`, `negative_hints`) & optional short `usage_guidance` | **Owner (SSOT)** | Indexes into PGVector+FTS RRF; injects `usage_guidance` for selected Top-K only |
| Tool-level RBAC (`required_permission`) & company authorization | **Authoritative Enforcer** (`ToolExecuteView`) + declares in manifest | **Defense-in-Depth Filter** (`ScopedToolRetriever` hides unauthorized tools before LLM sees them; clamps `authorized_company_ids`) |
| Declarative behavior (`multi_company_mode`, `paginated_list_key`, `erp_menu`, `supports_relative_dates`, `document_probe`) | **Declares** on `BaseTool` | **Executes** generically in `FastPrintConnectorV2` & hooks |
| Internal ERP entity URLs (`entity_links`) | **Emits** relative URLs in response `_meta.entity_links` | **Validates** (`is_safe_erp_path` + `authorized_company_ids` filter) |
| 3-node StateGraph, LLM failover, SSE streaming, checkpointing, 32 KB compaction, telemetry, rate limits, `ApprovalHook` | Never | **Owner** |
| Multi-company fan-out concurrency, 403 isolation, partial-scope labeling, sticky branch scope | Never | **Owner** |
| Bespoke stateful orchestration (PDF upload flow) & critical deterministic financial formatters | Provides data/endpoints | **Owner** (isolated override tier) |

---

## 4. Proposed Architectural Approaches & Comparison

Five realistic architectural approaches were evaluated against your actual codebase and operational constraints:

### Approaches Evaluated

1. **Option A — Contract-First Dynamic Tool Manifest + Runtime Schema Compilation (HTTP Discovery over `GET /ai/tools/`)** *(Recommended)*
   - Extend ERP's existing `BaseTool` + `GET /ai/tools/` into a versioned manifest API authenticated via `X-Internal-Service-Key` + `ETag`.
   - `erp-langgraph` fetches, validates, compiles parameter validators from JSON Schema, syncs PGVector/FTS incrementally, and executes tools using manifest capabilities.
2. **Option B — Model Context Protocol (MCP) Server in ERP + MCP Client in LangGraph**
   - Expose `ERP/ai_tools` as a Streamable HTTP / SSE MCP server (`tools/list`, `tools/call`) consumed by `erp-langgraph` via the `mcp` SDK.
3. **Option C — Shared Contract Package / CI Codegen (`fastprint-ai-contracts`)**
   - Publish a versioned Python wheel or JSON schema bundle shared between `ERP` and `erp-langgraph`.
4. **Option D — Merge LangGraph into the ERP Repository (In-Process or Monorepo)**
   - Colocate or run LangGraph directly inside the Django `ERP` codebase.
5. **Option E — Static YAML/JSON Tool Registry inside `erp-langgraph`**
   - Replace `catalog.py` and `schemas.py` Python classes with declarative YAML/JSON files committed to `erp-langgraph`.

### Comparative Evaluation Matrix

| Criterion | **Option A: Versioned HTTP Manifest + Runtime Compilation** | **Option B: MCP Server/Client** | **Option C: Shared Contract Package** | **Option D: Merge into ERP** | **Option E: Static YAML in LangGraph** |
|---|---|---|---|---|---|
| **Dev Experience & Onboarding** | **Excellent** — ERP devs edit 1 repo, 1 Python class + unit test; zero LangGraph knowledge needed | **Good** for tool devs, **High** complexity for platform setup | **Poor** — 3 repos/PRs per tool (ERP → package → LangGraph bump) | **Medium** — 1 repo, but devs must navigate Django + LangGraph + dependency conflicts | **Fair** — Still requires editing & deploying 2 repos |
| **Separation of Responsibilities** | **Clean & Enforceable** via versioned HTTP contract | **Clean** at transport layer, but custom `_meta` still required for ERP semantics | **Clean** contract boundary, poor workflow separation | **Weak** — blurs orchestration & ERP runtime boundaries | **Weak** — LangGraph still owns tool definitions |
| **Implementation Complexity** | **Low–Medium** — reuses existing `BaseTool`, `ToolListView`, `discover_tools`, `X-Internal-Service-Key`, `ToolRegistryService` | **High** — new `mcp` protocol stack, async/ASGI friction with Django 5.1 Gunicorn sync workers, custom `_meta` extensions anyway | **Medium** — private PyPI/Git release pipeline & version pinning CI | **High** — Python 3.10 Django + `psycopg2` vs Python 3.11+ async FastAPI + `asyncpg` + `langgraph` | **Low**, but doesn't solve the core problem |
| **Long-Term Maintainability** | **High** — SSOT in ERP, contract linter prevents bad schemas | **Medium** — protocol overhead + custom non-standard MCP extensions to maintain | **Medium** — version lag & lockstep deploy toil | **Low** — high blast radius; breaks multi-system V2 architecture (`Odoo`, `Talenta`) | **Low** — manual schema drift persists |
| **Scalability (Tools / Agents / Domains)** | **High** — PGVector+FTS Top-K scales to 200+ tools; works for FastPrint, Odoo, Talenta via same `ToolCatalogProvider` interface | **High** if exposing ERP to external MCP clients (Claude Desktop, IDEs); no advantage for internal agent | **Medium** — CI bottleneck as tool count grows | **Poor** — ties multi-agent platform to one Django monolith | **Poor** — manual config sprawl |
| **Security, Auth & RBAC** | **Strong** — ERP enforces `required_permission` + `company_id`; LangGraph pre-filters via manifest + fail-closed `is_write`; service key secures manifest | **Tricky** — per-user JWT passthrough + multi-company fan-out + service-key trust boundary must be custom-built over MCP transport | **Strong** if ERP also enforces RBAC | **Medium** — shared process increases blast radius of prompt/SSE bugs | **Same as today** (split RBAC risk remains) |
| **Schema Validation & Versioning** | **Strong** — JSON Schema validated in ERP CI + LangGraph ingestion; `manifest_version` + `catalog_hash` + per-tool quarantine | **Medium** — MCP validates basic `inputSchema` only; no built-in retrieval/capability contract | **Strongest** compile-time validation | **Strong** (same memory), fragile under refactors | **Weak** (manual sync) |
| **Performance, Reliability & Tokens** | **Optimal** — 0 ms added per chat request (cached snapshot + ETag); selective `usage_guidance` reduces baseline system prompt tokens | **Worse** — extra MCP framing/session lifecycle overhead; no retrieval token advantage | **Optimal** runtime, slow release cycle | **Risky** — LLM/SSE concurrency competes with ERP web workers | **Optimal** runtime |
| **Compatibility with Current V2 Architecture** | **Native Fit** — preserves `app/framework/` 0-FastPrint-import invariant, 3-node graph, SSE, PGVector RRF | **Moderate** — requires replacing/wrapping `DjangoCoreClient` & `FastPrintConnectorV2` | **Moderate** — refactors `schemas.py`/`catalog.py` | **Destructive** — undoes V2 modularization | **High** compatibility, low value |
| **Migration Effort & Risk** | **Incremental / Low Risk** — hybrid fallback allows migrating 1 tool at a time | **High Effort / Medium–High Risk** — ASGI/transport rewrite in Django | **Medium Effort** — new repo/CI plumbing | **Very High Risk** — major runtime merge | **Low Effort**, fails goal |

### Challenging Potential Traps & Over-Engineering

- **Why NOT MCP right now?** MCP shines when *multiple third-party AI hosts* (Claude Desktop, Cursor, Copilot) need to connect to your tools. Here, `erp-langgraph` is your own dedicated orchestrator requiring FastPrint-specific semantics (PGVector RRF retrieval cards, `negative_hints`, Indonesian RBAC role keys, 17-branch multi-company fan-out, `table_query_meta`, and fail-closed `ApprovalHook`). Standard MCP `tools/list` lacks all of these, so you would build custom `_meta` payloads *and* pay the operational cost of running an async MCP transport on top of Django 5.1 Gunicorn sync workers. **Better path:** Build clean Option A JSON Schema contracts first; if external MCP clients are ever needed later, a ~100-line MCP wrapper over the exact same `DOMAIN_REGISTRY` is trivial.
- **Why NOT "zero LangGraph changes ever"?** Expecting *every* future capability to be purely dynamic is unrealistic. Routine query/analytics tools (~85–90%) will require zero LangGraph work. Truly new orchestration patterns (human-in-the-loop write approvals, new stateful file upload pipelines, or new regulatory deterministic report renderers) **should** go through Agent Maintainer review in `erp-langgraph`—that is a feature, not a bug.

---

## 5. Recommended Solution & Justification

**Recommendation: Option A — Versioned HTTP Tool Manifest Contract + Dynamic Runtime Catalog Provider + ERP-Authoritative RBAC.**

### 5.1 Why Option A Is Best for FastPrint ERP

1. **Directly solves all 6 stated problems** without introducing new infrastructure (no broker, no MCP daemon, no third package repo).
2. **Completes the architecture you already started:** `BaseTool.get_metadata()`, `GET /ai/tools/`, `DjangoCoreClient.discover_tools()`, `AI_INTERNAL_SERVICE_KEY`, `ToolRegistryService` incremental PGVector sync, and `sanitize_json_schema_for_tool_calling()` already exist in your repos.
3. **Closes two live production gaps simultaneously:** fixes the `ERP` (46) vs `erp-langgraph` (47) drift and closes the server-side `required_permission` bypass in `ToolExecuteView`.
4. **Protects LLM accuracy and token budgets:** keeps PGVector+FTS Top-K retrieval (`top_k=10`) intact and introduces scoped per-tool `usage_guidance` so adding 50 more tools does **not** bloat every request's system prompt.

### 5.2 How the Proposed Architecture Works

#### A. ERP Tool Manifest Contract (`GET /ai/tools/manifest/`)

Extend `BaseTool` ([base_tool.py](file:///D:/erp-fastprint/ERP/ai_tools/core/base_tool.py)) with backwards-compatible declarative attributes and expose a versioned manifest endpoint (or `?format=manifest_v1` on `GET /ai/tools/`) authenticated via **either** `X-Internal-Service-Key` (constant-time comparison against `settings.AI_INTERNAL_SERVICE_KEY`) **or** an authenticated superuser JWT:

```json
{
  "success": true,
  "data": {
    "manifest_version": "1.0",
    "catalog_hash": "sha256:9f3c...",
    "generated_at": "2026-12-07T15:00:00Z",
    "total_tools": 46,
    "companies": [
      {"id": 1, "name": "Kantor Pusat"},
      {"id": 7, "name": "Surabaya"}
    ],
    "tools": [
      {
        "name": "get_po_three_way_match",
        "domain": "purchase",
        "version": "1.0.0",
        "description": "Rekonsiliasi 3-way/4-way PO: membandingkan qty ListOrder, PO, Transfer, ReceiptChecklist, VendorBill, dan LandedCost.",
        "params_schema": {
          "type": "object",
          "properties": {
            "order_ref": {"type": "string", "description": "Nomor atau ID purchase order"},
            "supplier_name": {"type": "string", "description": "Nama supplier"},
            "date_from": {"type": "string", "format": "date", "description": "Tanggal PO awal (YYYY-MM-DD)"},
            "date_to": {"type": "string", "format": "date", "description": "Tanggal PO akhir (YYYY-MM-DD)"},
            "discrepancy_only": {"type": "boolean", "default": false, "description": "Hanya PO dengan selisih"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            "offset": {"type": "integer", "minimum": 0, "default": 0}
          },
          "required": []
        },
        "is_write": false,
        "required_permission": null,
        "retrieval": {
          "keywords": ["three way match", "3-way match", "rekonsiliasi po", "selisih po", "checklist vs po"],
          "sample_queries": [
            "apakah invoice supplier sesuai dengan PO dan penerimaan?",
            "cek selisih antara qty list order, PO, dan barang diterima"
          ],
          "negative_hints": "Untuk daftar PO biasa gunakan get_purchase_orders; untuk detail satu PO gunakan get_purchase_order_detail."
        },
        "usage_guidance": "Set discrepancy_only=true jika pengguna hanya meminta PO yang bermasalah/selisih.",
        "capabilities": {
          "multi_company_mode": "fan_out",
          "supports_relative_dates": true,
          "date_fields": ["date_from", "date_to"],
          "document_probe": false,
          "sales_hq_probe": false,
          "product_identifier_fields": [],
          "paginated_list_key": "orders",
          "erp_menu": "Purchase > Rekonsiliasi 3-Way PO",
          "emits_entity_links": true
        }
      }
    ]
  }
}
```

- **HTTP Caching:** Returns `ETag: "<catalog_hash>"`. When LangGraph polls with `If-None-Match`, ERP returns `304 Not Modified` with zero serialization overhead.
- **Auto-Discovery in ERP:** Domain registries auto-register via a lightweight `@register_tool` decorator or domain `registry.py` discovery so developers no longer edit `ai_tools/views.py` for routine tools.

#### B. Discovery, Registration, Validation & Execution Lifecycle

1. **Discovery (Zero Per-Request Latency):**
   - On `erp-langgraph` startup (`lifespan`), `DynamicToolCatalogProvider` fetches `GET /ai/tools/manifest/` using `X-Internal-Service-Key`.
   - Background refresh task polls every `TOOL_CATALOG_REFRESH_INTERVAL_SEC` (default `120s`) using `If-None-Match`.
   - Immediate push invalidation is supported via `POST /api/v1/internal/catalog/refresh` (protected by `X-Internal-Service-Key`), callable by ERP's deploy script or Django management command for instant updates.
   - **Resilience / Last-Known-Good (LKG):** If ERP is temporarily unreachable at startup or refresh, LangGraph serves the last validated snapshot persisted in PostgreSQL `ai_tool_catalog` (or bundled migration baseline), marks `/health/ready` metadata (`catalog_sync_state: "stale"`), and retries with backoff.
2. **Contract Validation & Quarantine:**
   - Every tool entry in the manifest is validated before activation:
     - `manifest_version` major compatibility check (`1.x`).
     - Valid `name` (`^[a-z][a-z0-9_]{1,63}$`), non-empty `domain`, unique `name`, reserved name guard (`search_knowledge_base`).
     - Valid JSON Schema `"type": "object"` that passes `sanitize_json_schema_for_tool_calling()` (guaranteeing OpenAI + Gemini compatibility).
     - `usage_guidance` length cap (≤400 chars) to prevent prompt bloat.
     - Valid `capabilities` enum values.
   - **Per-tool isolation:** If a developer ships a single malformed tool, **only that tool is quarantined** (logged + metric counter `catalog_quarantined_tools` + excluded from active snapshot); all other valid tools continue running unaffected.
3. **Runtime Schema Compilation & Validation (`jsonschema` Draft 2020-12):**
   - Add `jsonschema` to `erp-langgraph/requirements.in` (recompiled into `requirements.txt` via `uv pip compile --universal --python-version 3.11`).
   - `ToolDefinition` gains support for JSON-Schema-backed validation alongside existing Pydantic `BaseModel` classes (preserving 100% compatibility with all existing static agents and tests).
   - `app/framework/json_schema_validator.py` validates both manifest `params_schema` integrity (`Draft202012Validator.check_schema()`) at sync time and LLM call arguments at runtime (including `enum`, `minimum`/`maximum`, `required`, nested structures, `None` stripping, and `format: "date"` → `YYYY-MM-DD`), while feeding `sanitize_json_schema_for_tool_calling(params_schema)` directly to OpenAI/Gemini.
4. **Atomic Snapshot Swap & Per-Request Consistency:**
   - `AgentSpec` gains an optional `tool_provider` (read via `spec.resolve_tools()`).
   - At the start of each `_GraphRequestRunner` turn, `prepare_context` captures one immutable snapshot `(catalog_hash, tools_dict)`. That exact snapshot is used across `prepare_context` → `agent` → `execute_tools` so an in-flight catalog refresh never causes mid-turn mismatches.
   - When `catalog_hash` changes, `ToolRegistryService` incrementally upserts new/modified embeddings into PGVector+FTS **and deletes/deactivates removed tools** so zombie tools never pollute retrieval.
5. **Execution & Data-Driven Post-Processing:**
   - `FastPrintConnectorV2` reads `tool.domain` and `tool.capabilities` instead of hardcoded sets (`FASTPRINT_TOOL_NAMES`, `TOOL_DOMAIN_MAP`, `NATIVE_MULTI_TOOLS`, `SALES_PROBE_TOOLS`, `_PRODUCT_TOOLS`, `document_probe`, relative-date set).
   - `fastprint_post_tool_hook` derives:
     - `record_count` from `result["_meta"]["record_count"]` or `len(result[capabilities.paginated_list_key])` (fallback to `_COLLECTION_LIST_KEYS`).
     - `table_query_meta` from `capabilities.paginated_list_key` (fallback to legacy map).
     - `entity_links` from ERP-emitted `result["_meta"]["entity_links"]` validated through `is_safe_erp_path()` + `authorized_company_ids` filtering (fallback to legacy `entity_links.py` extractors during gradual migration).
     - `erp_menu` for cross-company restricted notices from `capabilities.erp_menu`.
   - `engine.py` appends `tool.usage_guidance` ONLY for the Top-K `selected_tools` bound on the current turn.

#### C. Security & Business Permission Enforcement (Defense-in-Depth)

1. **Authoritative Enforcement Moves to `ERP` (Dual Permission Vocabulary):**
   - Each `BaseTool` declares `required_permission: Optional[str] = None` (explicitly required by the ERP contract linter).
   - Supports **both** existing curated AI role aliases (`_ERP_TO_AI_ROLE_MAP`, e.g., `accounting.view_financial_reports`, `accounting.view_bank`) **and** native Django `app_label.codename` permissions (e.g., `purchase.view_purchaseorder`).
   - `ToolExecuteView.post()` enforces **both** `validate_company_access(request.user, company_id)` **and** `validate_tool_permission(tool, request)` (`perm in resolved_ai_roles or user.has_perm(perm)`). Direct API calls with an under-privileged user JWT now return HTTP `403 PERMISSION_DENIED`.
   - `resolve_ai_user_roles(request)` emits existing mapped AI roles PLUS only those native Django permissions currently referenced by registered tools in `DOMAIN_REGISTRY` that the user holds—keeping `user_roles` compact while enabling zero-boilerplate RBAC for new ERP tools.
2. **Pre-Filtering Remains in `erp-langgraph`:**
   - `ScopedToolRetriever.eligible()` consumes `tool.required_permission` from the synced manifest and hides unauthorized tools before LLM binding (preventing tool leakage and wasted tokens).
   - `execute_tools` re-verifies `selected_tools`, RBAC, `authorized_company_ids` clamping, and **fail-closed `is_write` protection** (any discovered tool with `is_write=True` is automatically blocked unless an explicit `ApprovalHook` is configured and approves the exact operation).
   - Even if a compromised manifest tried to inject unsafe URLs in `_meta.entity_links` or secrets in output, `is_safe_erp_path()`, `authorized_company_ids` filtering, and `scrub_secrets()` still enforce the gateway trust boundary.

#### D. Tool Lifecycle Handling (Add / Update / Remove / Fail)

| Event | What Happens Automatically |
|---|---|
| **Tool Added in ERP** | Passes `manage.py validate_ai_tools` in ERP CI → deploys ERP → manifest `catalog_hash` changes → LangGraph syncs within TTL (or immediately via refresh webhook) → validates contract → embeds new `search_text` into PGVector+FTS → swaps immutable snapshot → immediately discoverable & callable by agent. **Zero LangGraph edits/redeploys.** |
| **Tool Updated in ERP** (new parameter, updated description/keywords/permission) | `catalog_hash` changes → LangGraph re-compiles parameter validator, updates PGVector/FTS embedding only for the changed tool, updates RBAC rule & capabilities atomically. |
| **Tool Removed / Deprecated in ERP** | Missing from new manifest → removed from active in-memory snapshot and pruned from `ai_tool_catalog` in PGVector. In-flight requests finish safely on their captured snapshot; subsequent turns can no longer select it. |
| **Tool Fails Validation in Manifest** | Quarantined individually with structured error log + Prometheus alert (`catalog_quarantined_tools`); existing healthy tools stay live. |
| **Tool Fails at Runtime** (ERP 4xx/5xx/timeout) | Existing `engine.py` error classifier (`upstream_http_4xx`, `upstream_http_5xx`, `upstream_timeout`) + `FastPrintConnectorV2` per-branch error isolation handles it gracefully; LLM receives structured error without leaking internals. |
| **ERP Unreachable During Sync** | LangGraph retains Last-Known-Good (LKG) snapshot, logs warning, exposes `catalog_sync_state: "stale"` on `/health/ready`, and retries automatically. |

#### E. Honest Boundary: When `erp-langgraph` Changes Are Still Necessary

Programmers **genuinely work in a single codebase (`ERP`)** for all routine read-only business tools (~85–90% of tools). Changes to `erp-langgraph` are **only** required when introducing:
1. A new **write/mutating approval UX** (`is_write=True` requiring a new `ApprovalHook` / HITL interrupt flow).
2. A new **stateful multi-turn or attachment pre-processing pipeline** (comparable to uploaded PDF bank statement inspection).
3. A new **hard-coded deterministic report renderer** in `formatters.py` for regulatory zero-LLM formatting (unless ERP returns a pre-formatted structured summary block).
4. A new **connector system** (e.g., SAP, Zendesk) or **new agent persona (`AgentSpec`)**.
5. **Global orchestration or cross-tool system prompt policy changes** (e.g., new grounding rules or LLM provider integration).

---

## 6. Current vs. Proposed Architecture Diagrams

### 6.1 Current Architecture (Dual-Codebase Coupling)

```mermaid
flowchart TD
    Dev["AI Tool Developer"] -->|"1. Implement BaseTool + register in views.py"| ERPCode["ERP Repo (ai_tools/)"]
    Dev -->|"2. Duplicate Pydantic schema, catalog dict, keywords, RBAC, pagination, menu, entity URLs, test counts"| LGCode["LangGraph Repo (app/agents/fastprint_erp/)"]

    subgraph ERP["ERP Project (Django 5.1)"]
        ERPCode --> BaseTool["BaseTool (46 tools)\nparams_schema only\nNo RBAC check"]
        BaseTool --> ExecView["POST /ai/tools/domain/tool/\nCompany check only (RBAC gap)"]
        BaseTool -.->|"Unused GET /ai/tools/"| UnusedList["ToolListView (JWT only)"]
        BFF["modules/aiassistant BFF\nresolve_ai_user_roles + Service Key"]
    end

    subgraph LG["erp-langgraph Service (FastAPI + LangGraph)"]
        LGCode --> StaticCat["Static catalog.py (47 tools)\n+ schemas.py (1,754 LOC)\n+ entity_links.py (1,417 LOC)\n+ connector/helpers/branches maps"]
        StaticCat --> PGVec["PGVector + FTS (ai_tool_catalog)\nNo pruning on delete"]
        StaticCat --> Engine["3-Node StateGraph\nScopedToolRetriever -> LLM -> execute_tools"]
        Engine --> Conn["FastPrintConnectorV2\nHardcoded tool-name branches"]
    end

    BFF -->|"POST /api/v1/chat + SSE\nuser_roles + authorized_company_ids"| Engine
    Conn -->|"POST /ai/tools/domain/tool/"| ExecView
```

### 6.2 Proposed Architecture (Single-Codebase Tool Development via Versioned Manifest)

```mermaid
flowchart TD
    ToolDev["AI Tool Developer\n(Works in ERP Repo ONLY)"] -->|"1. Add BaseTool + metadata + unit test\n2. Run manage.py validate_ai_tools"| ERPCode["ERP Repo (ai_tools/)"]
    Maintainer["AI Framework Maintainer\n(Orchestration & Security ONLY)"] -.->|"Only for HITL writes, new hooks, core engine"| LGCore["LangGraph Core & Generic Plugin"]

    subgraph ERP["ERP Project (Authoritative Tool & RBAC Owner)"]
        ERPCode --> RichTool["BaseTool (SSOT)\nparams_schema + required_permission\n+ retrieval card + capabilities + entity_links"]
        RichTool --> Manifest["GET /ai/tools/manifest/\nX-Internal-Service-Key + ETag + catalog_hash"]
        RichTool --> ExecView["POST /ai/tools/domain/tool/\nAuth + Company Scope + Authoritative RBAC"]
        BFF["modules/aiassistant BFF\nuser_roles + authorized_company_ids"]
    end

    subgraph LG["erp-langgraph Service (Dynamic Consumer & Orchestrator)"]
        Provider["DynamicToolCatalogProvider\nStartup + ETag TTL + Refresh Webhook\nContract Validator + Quarantine + LKG Cache"]
        Provider -->|"Incremental upsert + prune"| PGVec["PGVector + FTS\n(ai_tool_catalog)"]
        Provider -->|"Atomic immutable snapshot\n+ compiled JSON Schema validator"| Engine["3-Node StateGraph\nRBAC pre-filter + Top-K + scoped usage_guidance\n+ fail-closed is_write ApprovalHook"]
        Engine --> GenConn["Data-Driven FastPrintConnectorV2\nReads tool.domain & tool.capabilities\n(+ isolated legacy overrides)"]
        Engine --> PostHook["Generic Post-Tool Hook\nValidates ERP _meta.entity_links\n+ capabilities pagination/menu"]
    end

    Provider -->|"Pull manifest (ETag / Service Key)"| Manifest
    ERPCode -.->|"Optional deploy webhook\nPOST /api/v1/internal/catalog/refresh"| Provider
    BFF -->|"POST /api/v1/chat + SSE"| Engine
    GenConn -->|"POST /ai/tools/domain/tool/"| ExecView
```

### 6.3 Sync & Request Sequence

```mermaid
sequenceDiagram
    participant ERP as ERP (Django ai_tools)
    participant Sync as LangGraph CatalogProvider
    participant PG as PGVector (ai_tool_catalog)
    participant Graph as StateGraph Request Runner

    Note over Sync,ERP: Out-of-Band Sync (Startup / TTL Poll / Deploy Webhook)
    Sync->>ERP: GET /ai/tools/manifest/ (X-Internal-Service-Key, If-None-Match: hash)
    alt Unchanged
        ERP-->>Sync: 304 Not Modified
    else New or Updated Tools
        ERP-->>Sync: 200 OK (manifest_v1 + new catalog_hash)
        Sync->>Sync: Validate contract & compile schema validators (quarantine invalid)
        Sync->>PG: Upsert changed embeddings + prune removed tools
        Sync->>Sync: Atomic swap active immutable snapshot
    end

    Note over Graph,ERP: Runtime Chat Turn (0 ms discovery overhead)
    Graph->>Sync: Capture immutable snapshot for request
    Graph->>Graph: Pre-filter RBAC & is_write -> Hybrid Top-K retrieval -> Bind LLM tools + scoped usage_guidance
    Graph->>ERP: POST /ai/tools/<domain>/<tool>/ (User JWT + company_id + validated args)
    ERP->>ERP: Enforce JWT + Company Access + Authoritative RBAC
    ERP-->>Graph: 200 OK (data + _meta: record_count, entity_links)
    Graph->>Graph: Validate entity_links + build table_query_meta + return answer
```

---

## 7. Developer Workflow Example (Before vs. After)

**Realistic ERP Scenario:** A programmer on the Purchase team is asked to build a new AI tool: `purchase.get_supplier_lead_time` (calculates average PO-to-receipt lead time and late delivery rate per supplier for a date range).

### Before (Current Dual-Codebase Workflow — 2 Repos, 6–10 Files)

1. **In `ERP` repository:**
   - Implement `GetSupplierLeadTimeTool(BaseTool)` in `ai_tools/tools/purchase/` (with `params_schema`, `validate_params`, `execute`).
   - Register it in `PURCHASE_TOOLS` (and `ai_tools/views.py` if new domain).
   - Write unit tests in `ai_tools/tests_purchase.py`.
   - *(If paginated table UI needed)* Edit `modules/aiassistant/views/tableDataView.py` (`TOOL_LIST_KEY_MAP` + `_format_tool_rows`).
2. **Switch context to `erp-langgraph` repository (requires LangGraph & Pydantic knowledge):**
   - Create `SupplierLeadTimeFilterSchema(BaseModel)` in [schemas.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/schemas.py) duplicating `params_schema`.
   - Import schema and add a 15-line dict in `CORE_TOOL_DEFINITIONS` in [catalog.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/catalog.py) with `keywords`, `sample_queries`, `negative_hints`, `required_permission`.
   - Add entry to `_PAGINATED_TABLE_TOOLS_META` in [helpers.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/helpers.py).
   - Add entry to `TOOL_MENU_MAP` in [branches.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/branches.py).
   - Add entry to `NATIVE_MULTI_TOOLS` or relative-date set in [connector.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py) if applicable.
   - Add supplier URL builder to [entity_links.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/entity_links.py).
   - Update hardcoded tool counts (`46` → `47` → `48`) in [test_fastprint_catalog_consistency.py](file:///D:/erp-fastprint/erp-langgraph/tests/v2/test_fastprint_catalog_consistency.py#L52) and [test_telemetry_and_ranking_eval.py](file:///D:/erp-fastprint/erp-langgraph/tests/v2/test_telemetry_and_ranking_eval.py#L472).
   - Open a second PR, pass LangGraph CI, and coordinate deploying both `ERP` and `erp-langgraph`.

### After (Proposed Single-Codebase Workflow — 1 Repo, 2 Files, Zero LangGraph Changes)

1. **Create tool in `ERP` (`ai_tools/tools/purchase/get_supplier_lead_time.py`):**
   ```python
   class GetSupplierLeadTimeTool(BaseTool):
       domain = "purchase"
       name = "get_supplier_lead_time"
       version = "1.0.0"
       description = (
           "Analisis lead time pengiriman supplier (rata-rata hari dari PO approve hingga barang diterima) "
           "dan tingkat keterlambatan pengiriman per pemasok."
       )
       is_write = False
       required_permission = None  # Explicit; or e.g. "purchase.view_reports"

       keywords = ["lead time supplier", "lama pengiriman supplier", "ketepatan waktu pemasok", "telat kirim po"]
       sample_prompts = [
           "Berapa rata-rata lead time pengiriman per supplier bulan ini?",
           "Supplier mana yang paling sering terlambat mengirim PO?",
       ]
       negative_hints = "Untuk daftar PO terbuka gunakan get_purchase_orders; untuk cek selisih qty gunakan get_po_three_way_match."
       usage_guidance = "Gunakan date_from/date_to berdasarkan tanggal order PO; isi supplier_name hanya jika user menyebut pemasok spesifik."

       # Declarative capabilities consumed automatically by erp-langgraph
       multi_company_mode = "fan_out"
       supports_relative_dates = True
       paginated_list_key = "suppliers"
       erp_menu = "Purchase > Analisis Lead Time Supplier"

       params_schema = {
           "type": "object",
           "properties": {
               "supplier_name": {"type": "string", "description": "Filter nama supplier"},
               "date_from": {"type": "string", "format": "date", "description": "Tanggal awal PO (YYYY-MM-DD)"},
               "date_to": {"type": "string", "format": "date", "description": "Tanggal akhir PO (YYYY-MM-DD)"},
               "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
               "offset": {"type": "integer", "minimum": 0, "default": 0},
           },
           "required": [],
       }

       def validate_params(self, params: dict) -> dict: ...

       def execute(self, user, company, params: dict) -> dict:
           # ORM query scoped strictly to company.id ...
           return {
               "total_count": total,
               "suppliers": rows,
               "_meta": {
                   "record_count": len(rows),
                   "entity_links": [
                       {"label": r["supplier_name"], "type": "contact", "id": r["supplier_id"],
                        "url": f"/contact/contact/{r['supplier_id']}/update/", "company_id": company.id}
                       for r in rows if r.get("supplier_id")
                   ],
               },
           }
   ```
2. **Register in `ai_tools/tools/purchase/registry.py`** (1 line, or automatic via `@register_tool`) and write unit tests in `ai_tools/tests_purchase.py`.
3. **Test locally & in CI (all inside `ERP`):**
   - `python manage.py test ai_tools.tests_purchase` (tests business logic, company isolation, RBAC, param validation, and `_meta.entity_links`).
   - `python manage.py validate_ai_tools` (verifies manifest schema, OpenAI/Gemini schema compatibility, retrieval card quality, no duplicate names, explicit `required_permission`).
   - *(Optional local E2E smoke)* Trigger `POST http://127.0.0.1:8002/api/v1/internal/catalog/refresh` (or wait for dev TTL) and ask the chat widget *"Supplier mana yang paling sering telat kirim PO bulan ini?"*.
4. **Deploy `ERP`:**
   - ERP deploy pipeline triggers `POST /api/v1/internal/catalog/refresh` (or LangGraph picks it up on next ETag poll).
   - LangGraph validates the manifest entry, computes the PGVector+FTS embedding, and makes `get_supplier_lead_time` immediately available to authorized users—with pagination, clickable supplier links, cross-company fan-out, and relative date support all working out of the box.
   - **Changes required in `erp-langgraph`: ZERO.**

---

## 8. Implementation & Migration Roadmap

An incremental 5-phase plan designed to **preserve 100% of existing working functionality**, validate via a **small Proof of Concept (PoC)** first, and avoid big-bang rewrites.

### Phase 0 — Security Prerequisite & Drift Cleanup (1–2 days) — **COMPLETED**

**Goal:** Eliminate existing security and parity defects before introducing dynamic discovery.

- **ERP Changes:**
  - [x] Extract role resolution helper into `ai_tools/core/permissions.py` (re-exported by `modules/aiassistant/permissions.py` for backwards compatibility), supporting both `_ERP_TO_AI_ROLE_MAP` aliases and tool-referenced native Django `app_label.codename` permissions.
  - [x] Add `required_permission: Optional[str] = None` to [base_tool.py](file:///D:/erp-fastprint/ERP/ai_tools/core/base_tool.py) and backfill the 11 protected tools (matching `catalog.py`).
  - [x] Enforce `validate_tool_permission(tool, request)` inside [ToolExecuteView.post()](file:///D:/erp-fastprint/ERP/ai_tools/views.py#L139-L164).
- **LangGraph Changes:**
  - [x] Remove dead `fetch_vendor_invoices` ghost tool from [catalog.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/catalog.py#L60), [branches.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/branches.py#L466), [connector.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py#L364), [entity_links.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/entity_links.py#L1180), and [followups.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/followups.py#L48); fold voucher-line-item keywords into `get_journal_entries`/`get_vendor_bills` and update [eval_tool_ranking.py](file:///D:/erp-fastprint/erp-langgraph/scripts/eval_tool_ranking.py#L30) to `get_vendor_bills` (achieving clean **46 == 46** parity).
  - [x] Fix hardcoded `46` count assertions in [test_fastprint_catalog_consistency.py](file:///D:/erp-fastprint/erp-langgraph/tests/v2/test_fastprint_catalog_consistency.py#L52) and [test_telemetry_and_ranking_eval.py](file:///D:/erp-fastprint/erp-langgraph/tests/v2/test_telemetry_and_ranking_eval.py#L472) to assert structural invariants instead of brittle literal counts.
- **Verification & Acceptance Criteria:**
  - [x] Automated test (`ToolRBACPermissionsTestCase`) proves calling `POST /ai/tools/accounting/get_profit_and_loss/` with a non-Finance user returns HTTP `403 PERMISSION_DENIED` without executing the tool.
  - [x] `erp-langgraph` full suite (`332` tests), `ruff check`, `eval_tool_ranking.py --mode lexical` (`46` tools, `Recall@10=1.0`, `MRR=1.0`), and `ERP` targeted AI test suites (`237` tests) pass. *(Note: `ai_tools.tests_marketplace.MarketplaceToolsValidationAndEdgeCaseTestCase.test_marketplace_redirect_id_fields_present_in_tool_outputs` has 1 pre-existing unrelated `KeyError: 'items'`; `modules.aiassistant.tests` requires DB creation permission not available in local `TestCase` run.)*

---

### Phase 1 — Manifest Contract v1 & Contract Linter in ERP (3–4 days) — **COMPLETED**

**Goal:** Establish the versioned manifest API and automated quality gate in `ERP` without changing `erp-langgraph` runtime behavior yet.

- **ERP Changes:**
  - [x] Extend [base_tool.py](file:///D:/erp-fastprint/ERP/ai_tools/core/base_tool.py) with optional metadata & capability attributes (`version`, `keywords`, `negative_hints`, `usage_guidance`, `multi_company_mode`, `supports_relative_dates`, `date_fields`, `document_probe`, `sales_hq_probe`, `product_identifier_fields`, `paginated_list_key`, `erp_menu`, `emits_entity_links`) and `get_manifest_entry()`.
  - [x] Add auto-discovery of domain tool registries under `ai_tools/tools/` (`ai_tools/core/discovery.py`) so adding a new domain package never requires editing `ai_tools/views.py`.
  - [x] Add `ToolManifestView` at `GET /ai/tools/manifest/` (mounted in [ai_tools/urls.py](file:///D:/erp-fastprint/ERP/ai_tools/urls.py)) supporting:
    - `X-Internal-Service-Key` constant-time auth (reusing `settings.AI_INTERNAL_SERVICE_KEY`) OR authenticated superuser JWT.
    - Active ERP `companies` list (`id`, `name`) for automatic branch registry sync.
    - Deterministic `catalog_hash` (SHA-256 of canonical JSON) + `ETag` / `If-None-Match` (`304 Not Modified`).
  - [x] Add management command `python manage.py validate_ai_tools` (`ai_tools/core/manifest_linter.py`) with **two-tier validation**: hard errors for broken contracts (name, domain, invalid or Gemini-incompatible JSON Schema, duplicates, `usage_guidance > 400` chars, invalid capabilities) and warnings for missing legacy retrieval metadata, plus `--strict`, `--domain`, and `--tool` flags for new/migrated tools in CI.
  - [x] Backfill full manifest metadata on the **4 pilot tools** (`purchase`: `get_purchase_orders`, `get_purchase_order_detail`, `get_po_three_way_match`; `fastpos`: `get_mth_history`) for the Phase 2 PoC.
- **Verification & Acceptance Criteria:**
  - [x] `GET /ai/tools/manifest/` returns `401/403` without valid key/auth, `200` with valid `X-Internal-Service-Key` or superuser, and `304` on matching `If-None-Match`.
  - [x] `python manage.py validate_ai_tools` exits `0` on all 46 tools (`0` errors, `147` legacy warnings), exits `0` with `--strict` on `--domain purchase` and `--domain fastpos`, and exits non-zero on malformed contracts/schemas.
  - [x] Existing `GET /ai/tools/` remains 100% backwards-compatible; `251` targeted ERP AI tests pass (`ai_tools.tests_manifest` + existing suites).

---

### Phase 2 — Proof of Concept (Hybrid Dynamic Discovery in `erp-langgraph`) (4–5 days) — **COMPLETED**

**Goal:** Validate dynamic discovery end-to-end on the 4 pilot tools (`purchase` + `fastpos`) **without breaking any of the 46 existing tools**, behind a feature flag (`TOOL_CATALOG_DISCOVERY_ENABLED=false` default, enabled in dev/staging).

- **LangGraph Changes (Surgical):**
  - [x] **[MODIFY] `requirements.in` & `requirements.txt`**: Added `jsonschema>=4.23.0` (`4.26.0` + `attrs`, `jsonschema-specifications`, `referencing`, `rpds-py`).
  - [x] **[NEW] `app/framework/json_schema_validator.py`**: Draft 2020-12 JSON Schema validator (`validate_schema_definition` at sync time + `validate_json_schema_args` runtime arg validation + `YYYY-MM-DD` date format check + recursive `None` stripping + defaults) producing the exact same `validation_error` + field list format expected by [engine.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/engine.py#L521-L535).
  - [x] **[MODIFY] [spec.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/spec.py)**: Extended `ToolDefinition` to hold either `schema: type[BaseModel] | None` or `json_schema: dict[str, Any] | None` (with `to_json_schema()` and `validate_args()` methods), plus `negative_hints`, `usage_guidance`, `capabilities`, `version`. Added `ToolProvider` protocol and optional `tool_provider` on `AgentSpec` (`resolve_tools()`, `resolve_tools_snapshot()`).
  - [x] **[MODIFY] [tool_registry.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/tool_registry.py), [engine.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/graph/engine.py), [registry.py](file:///D:/erp-fastprint/erp-langgraph/app/framework/registry.py), `app/framework/connectors/registry.py`**: Captured per-request immutable snapshot in `_GraphRequestRunner`, injected scoped `usage_guidance` (≤400 chars) only for Top-K `selected_tools`, validated args via `tool.validate_args()`, forwarded `_tool_domain`/`_tool_capabilities` in connector context, and allowed dynamic-tool providers in `AgentRegistry.register()`.
  - [x] **[NEW] `app/agents/fastprint_erp/catalog_provider.py`**: `DynamicToolCatalogProvider` implementing:
    - Startup pull + `120s` `ETag` background polling + `POST /api/v1/internal/catalog/refresh` (in [main.py](file:///D:/erp-fastprint/erp-langgraph/app/main.py), protected by `_verify_service_key`).
    - **Hybrid Overlay mode** behind `TOOL_CATALOG_DISCOVERY_ENABLED` (default `false` in prod until staging sign-off): loads full ERP manifest; **any brand-new ERP tool works dynamically immediately**; the 4 `purchase`/`fastpos` pilot tools run 100% from ERP manifest; the remaining 42 legacy tools inherit their existing `catalog.py` retrieval cards as fallback until Phase 4 domain backfill. Also syncs active `companies` into branch lookup (`sync_companies_from_manifest`) while preserving Indonesian abbreviation aliases (`sby`, `jkt`, `ho`, `ms`).
    - Contract validator + per-tool quarantine (`erp_orchestrator_catalog_quarantined_tools_total`) + Postgres/local LKG fallback + `/health/ready` (`catalog_sync_state`, `catalog_hash`, `catalog_tools_count`, `catalog_quarantined_count`) & `/metrics` observability.
  - [x] **[MODIFY] [tool_registry_service.py](file:///D:/erp-fastprint/erp-langgraph/app/services/tool_registry_service.py)**: Added `sync_definitions(new_defs)` supporting incremental upsert **and pruning of removed tools**, plus `load_persisted_catalog()` for Postgres LKG fallback.
- **Verification & Acceptance Criteria (PoC Gate):**
  - [x] Pilot & E2E PoC tests (`tests/v2/test_catalog_provider_and_poc.py`, `tests/v2/test_framework_dynamic_tools.py`, `tests/v2/test_json_schema_validator.py`): verified the 4 `purchase`/`fastpos` pilot tools and a brand-new dummy tool (`get_supplier_lead_time`) run 100% from ERP manifest (discovered dynamically, RBAC/is_write filtered, validated via `jsonschema`, executed via `FastPrintConnectorV2`, returning `table_query_meta`), plus `304 Not Modified`, removal pruning, malformed tool quarantine, and local/Postgres LKG fallback.
  - [x] `eval_tool_ranking.py --mode lexical --compact`: `46` tools, `Recall@10=1.0`, `MRR=1.0`, `misses=[]`.
  - [x] Full test suite (`345` tests) and `ruff check app cli.py scripts tests` pass cleanly. *(Note: live HTTP call against a running Django ERP + PostgreSQL instance was mocked in unit tests and remains to be smoke-tested in local dev/staging).*

---

### Phase 3 — Data-Driven Connector, Hooks & Entity Links (4–5 days) — **COMPLETED**

**Goal:** Eliminate all remaining per-tool hardcoded maps for routine tools in `erp-langgraph`.

- **LangGraph Changes:**
  - [x] [connector.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/connector.py): Driven domain routing (`_resolve_tool_domain` via `tool_provider` first), `multi_company_mode` (`fan_out`/`native`/`single`), `supports_relative_dates`, `document_probe`, `sales_hq_probe`, and `product_identifier_fields` from `ToolDefinition.capabilities` (with fallback to legacy sets for unmigrated tools). Isolated genuinely bespoke handlers (`get_balance_sheet`, `get_stock_level` 2-step location lookup, `get_general_ledger` 2-step GL lookup, `get_price_comparison`/marketplace auto-account, and `get_account_balance` fallback) into `_BESPOKE_PRE_HANDLERS` / `_BESPOKE_POST_HANDLERS` override maps (alongside `reconcile_bank_statement` attachment/scope handling).
  - [x] [helpers.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/helpers.py): Drives `build_table_query_meta()` from `capabilities.paginated_list_key` / `capabilities.multi_company_mode` with legacy fallbacks.
  - [x] [branches.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/branches.py): `get_tool_erp_menu()` reads `capabilities.erp_menu` first, falling back to `TOOL_MENU_MAP`.
  - [x] [entity_links.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/entity_links.py) + [hooks.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/hooks.py): Accepts ERP-emitted `result["_meta"]["entity_links"]` validated via `is_safe_erp_path()` + `authorized_company_ids` (fail-closed on `[]`, forwarded by `fastprint_post_tool_hook`) before falling back to `_TOOL_LINK_EXTRACTORS`; supports dynamic `multi_tool_results` keys.
  - [x] [text_utils.py](file:///D:/erp-fastprint/erp-langgraph/app/agents/fastprint_erp/text_utils.py): `resolve_tool_record_count()` checks `result["_meta"]["record_count"]` and `capabilities.paginated_list_key` before scanning `_COLLECTION_LIST_KEYS`.
- **ERP Changes:**
  - [x] Added `BaseTool.build_meta(record_count=..., entity_links=...)` in `ai_tools/core/base_tool.py` so ERP tool developers emit standard `_meta` blocks cleanly.
  - [x] Updated `modules/aiassistant/views/tableDataView.py` and `modules/aiassistant/views/entityLinkHelpers.py` to read `tool.paginated_list_key` dynamically from `DOMAIN_REGISTRY`, fall back to `_meta.record_count` / generic column auto-renderer, and attach `_meta.entity_links` on paginated rows without polluting exports.
- **Verification & Acceptance Criteria:**
  - [x] `tests/v2/test_phase3_data_driven.py` proves a brand-new manifest tool (`get_supplier_lead_time` with `paginated_list_key`, `erp_menu`, `multi_company_mode`, `supports_relative_dates`, `product_identifier_fields`, `document_probe`, `sales_hq_probe`, `_meta.record_count`, and `_meta.entity_links`) works end-to-end across `DynamicToolCatalogProvider`, `FastPrintConnectorV2`, `fastprint_post_tool_hook`, `build_entity_links`, and `build_table_query_meta` without touching `erp-langgraph`.
  - [x] `erp-langgraph` full suite (`353` tests), `ruff check app cli.py scripts tests`, `eval_tool_ranking.py --mode lexical --compact` (`46` tools, `Recall@10=1.0`, `MRR=1.0`), `ERP` unit suites (`247` tests across `ai_tools` + `modules.aiassistant.test_proxy_unit`), and `manage.py validate_ai_tools` (`0` errors; `--strict` pass on `purchase` + `fastpos`) all pass.

---

### Phase 4 — Incremental Backfill & Legacy Cleanup — **COMPLETED**

**Goal:** Migrate existing 46 tools domain-by-domain (`purchase`/`fastpos` → `sales` → `marketplace` → `inventory` → `accounting`) so ERP becomes the sole catalog owner and duplicated LangGraph code is retired safely.

- [x] **All 6 ERP domains backfilled (`46/46` tools):**
  - `purchase` (3) & `fastpos` (1) completed in Phase 1; `sales` (7), `marketplace` (11), `inventory` (16), and `accounting` (8) backfilled with `keywords`, `sample_prompts`, `negative_hints`, `usage_guidance` (≤400 chars), declarative `capabilities` (`multi_company_mode`, `supports_relative_dates`, `date_fields`, `document_probe`, `sales_hq_probe`, `product_identifier_fields`, `paginated_list_key`, `erp_menu`), and complete `params_schema.properties` descriptions (including `get_top_selling_products.group_by` and `get_stock_level.all_companies_phrase` / `location_name` consumed by `FastPrintConnectorV2`).
  - `python manage.py validate_ai_tools --strict` passes across all `46` tools with **`0` errors and `0` warnings** (enforced in `ai_tools/tests_manifest.py`).
- [x] **Parity evaluation & cold-start resilience verified:**
  - Generated slim offline snapshot `data/fallback_tool_manifest.json` (`46` tools) and wired `DynamicToolCatalogProvider.load_lkg_fallback()` final cold-start fallback when neither `TOOL_CATALOG_LKG_PATH` nor Postgres LKG is present.
  - Added `--manifest` flag to `scripts/eval_tool_ranking.py` and `tests/v2/test_phase4_manifest_parity.py`: `eval_tool_ranking.py --manifest data/fallback_tool_manifest.json --mode compare --compact` passes with `quarantined_count=0`, `lexical` `Recall@10=1.0`, `MRR=1.0`, and `hybrid` (in-memory fallback) `Recall@10=1.0`, `MRR=0.975`, `misses=[]`.
  - `erp-langgraph` full suite (`356` tests), `ruff check app cli.py scripts tests`, and `ERP` AI unit suites (`247` tests) all pass.
- [x] **ERP developer onboarding guide added:** Created [CREATING_AI_TOOLS.md](file:///Users/programmer/fastprint-project/ERP/docs/ai/CREATING_AI_TOOLS.md) covering the single-repo checklist.
- [x] **Staging verified & legacy cleanup completed (`TOOL_CATALOG_DISCOVERY_ENABLED=true` default):**
  - Live staging validated (`catalog_sync_state="synced"`, `catalog_tools_count=46`, `catalog_quarantined_count=0`, E2E chat + SSE).
  - Flipped `TOOL_CATALOG_DISCOVERY_ENABLED=True` default, removed `overlay_legacy` mode, and switched `tools.py`/`catalog_provider.py` to load bundled fallback definitions from `data/fallback_tool_manifest.json`.
  - Retired `app/agents/fastprint_erp/catalog.py`, `app/agents/fastprint_erp/schemas.py`, `TOOL_MENU_MAP`, `_PAGINATED_TABLE_TOOLS_META`, `_NATIVE_MC_TABLE_TOOLS`, and legacy capability sets (`SALES_PROBE_TOOLS`, `NATIVE_MULTI_TOOLS`, `_PRODUCT_TOOLS`, `_RELATIVE_DATE_TOOLS`, `_DOCUMENT_PROBE_TOOLS`) in `connector.py`. *(Kept `_TOOL_LINK_EXTRACTORS` in `entity_links.py` until existing ERP tools adopt `BaseTool.build_meta()`, and `_BESPOKE_PRE_HANDLERS`/`_BESPOKE_POST_HANDLERS` in `connector.py`.)*

---

## 9. Risks, Limitations & Acceptance Criteria

### Key Risks & Concrete Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| **Poor tool descriptions/schemas from ERP devs degrade LLM tool selection (`Recall@10`)** | High | Enforce `python manage.py validate_ai_tools` in ERP CI (required `keywords`, `sample_prompts`, `negative_hints`, param descriptions) + run `eval_tool_ranking.py` benchmark in staging CI against the live manifest. |
| **Gemini tool-calling rejects complex JSON Schema constructs** (`anyOf`, `$ref`, `additionalProperties`, unsupported formats) | High | Run `sanitize_json_schema_for_tool_calling()` logic in BOTH ERP's `validate_ai_tools` linter AND LangGraph's manifest ingestion validator; quarantine incompatible tools individually. |
| **ERP down or slow at `erp-langgraph` startup** | High | Short HTTP timeout (`5s`), non-blocking background refresh, and **Last-Known-Good (LKG) snapshot** from PostgreSQL `ai_tool_catalog` / local snapshot file so LangGraph always boots with healthy tools. |
| **Stale cache window between ERP deploy and LangGraph discovery** | Medium | Add `POST /api/v1/internal/catalog/refresh` webhook triggered automatically by ERP deploy script + `ETag` polling (default 120s) as self-healing fallback. |
| **Mid-request snapshot mutation causing `KeyError` or schema mismatch** | Medium | Capture one immutable snapshot per `_GraphRequestRunner` request at `prepare_context`; never mutate a live snapshot dict in place. |
| **Accidental exposure of `is_write=True` tool from ERP** | High | Preserve existing **fail-closed** guards in `ScopedToolRetriever.eligible()` and `engine.py:execute_tools` (write tools remain invisible and unexecutable unless `ApprovalHook` is explicitly registered) AND enforce `confirm: true` in `ERP/ai_tools/views.py`. |
| **Token bloat as tool count grows from 46 → 150+** | Medium | Keep `dynamic_tool_retrieval_threshold=15` and `tool_retrieval_top_k=10` (only Top-10 schemas ever hit LLM context), enforce `usage_guidance <= 400` chars injected ONLY for selected tools, and keep `params_schema` flat. |
| **Multi-worker Gunicorn/Uvicorn cache divergence** | Medium | If `erp-langgraph` runs multiple workers, either poll `ETag` per worker (cheap `304`) or store the active manifest + `catalog_hash` in PostgreSQL `ai_tool_catalog` so all workers converge within seconds. |

### Master Acceptance Criteria (Definition of Done)

- [ ] **Single-Repo Routine Workflow:** A developer with zero LangGraph knowledge adds a new read-only ERP tool (with filters, pagination, RBAC permission, and entity links) in `ERP` only, passes `validate_ai_tools`, and sees it working end-to-end in chat + SSE with **0 lines changed in `erp-langgraph`**.
- [ ] **Zero Regression on Security Invariants:** Non-authorized users receive HTTP `403` from **both** LangGraph pre-filter and direct `POST /ai/tools/<domain>/<tool>/` calls; company scoping and fail-closed `is_write` guards pass all negative tests.
- [ ] **Retrieval Quality Preserved:** `scripts/eval_tool_ranking.py` maintains `Recall@10 >= baseline` and `MRR >= 0.90` on manifest-sourced tools.
- [ ] **Zero Per-Request Latency Regression:** p50/p95 chat latency and baseline prompt tokens do not regress (and baseline system prompt tokens decrease as per-tool hints move to scoped `usage_guidance`).
- [ ] **Fault Isolation Verified:** Malformed tool quarantined without breaking sibling tools; ERP outage falls back cleanly to LKG catalog; removed tools are pruned from PGVector.

---

## 10. Locked Design Decisions & Final Architectural Assessment

### Locked Design Decisions (Resolved via `/grill-me`)

| # | Design Dimension | Locked Decision |
|---|---|---|
| 1 | **Architecture & Scope** | **Option A** (Versioned HTTP Manifest `GET /ai/tools/manifest/` + Dynamic Catalog) scoped to FastPrint ERP first, with clean reusable hooks in `app/framework/`. |
| 2 | **RBAC Ownership & Vocabulary** | Authoritative `required_permission` enforcement inside ERP `ToolExecuteView`; supports both existing `_ERP_TO_AI_ROLE_MAP` aliases and native Django `app_label.codename` permissions (sending only tool-referenced granted perms in `user_roles`). |
| 3 | **Write Tools (`is_write=True`)** | Strictly fail-closed & out of scope for this migration; manifest advertises `is_write=true`, LangGraph hides/blocks execution unless Framework Maintainers register an explicit `ApprovalHook`. |
| 4 | **Runtime Schema Validation** | Add `jsonschema` (Draft 2020-12) to `erp-langgraph/requirements.in` (`uv pip compile`) for manifest schema checking + runtime arg validation (plus `YYYY-MM-DD` date validation); retain Pydantic `BaseModel` support for static agents/tests. |
| 5 | **Contract Linting & Quarantine** | Two-tier validation: hard-fail in ERP CI & per-tool quarantine in LangGraph for broken contracts; warn on missing retrieval metadata for legacy tools during backfill, enforce `--strict` in CI for new/migrated tools. |
| 6 | **Sync & Cold-Start Resilience** | Startup pull + `120s` `ETag` (`304`) background polling + `POST /api/v1/internal/catalog/refresh` webhook (`X-Internal-Service-Key`), with Postgres/local LKG fallback on ERP outage. |
| 7 | **Company / Branch Sync** | Publish active ERP `companies` in `GET /ai/tools/manifest/` to auto-sync `COMPANY_NAME_MAP` and branch names, keeping Indonesian abbreviation aliases (`sby`, `jkt`, `ho`, `ms`) merged in `branches.py`. |
| 8 | **Entity Links & Table Export** | New ERP tools emit `_meta.entity_links` (validated in LangGraph via `is_safe_erp_path()` + `authorized_company_ids`); `tableDataView.py` dynamically reads `tool.paginated_list_key` + optional `table_columns` with generic auto-column fallback. |
| 9 | **Per-Tool LLM Guidance & Formatters** | Support optional per-tool `usage_guidance` (≤400 chars, injected only when selected in Top-K); keep deterministic zero-LLM short-circuit renderers strictly in LangGraph `formatters.py`. |
| 10 | **Legacy Cleanup & Phase 2 Rollout** | Remove dead `fetch_vendor_invoices` ghost tool in Phase 0 (46 == 46 parity; update `eval_tool_ranking.py:30`); roll out Phase 2 via **Hybrid Overlay + 4-tool pilot (`purchase` + `fastpos`)** behind `TOOL_CATALOG_DISCOVERY_ENABLED`, plus auto-discovery of ERP domain registries. |

> [!TIP]
> **Phase 4 Backfill & Parity Complete — Next Move:** Review/commit `feat/ai-tool-decoupling` in both `ERP` and `erp-langgraph`, then run the live local/staging smoke test with `TOOL_CATALOG_DISCOVERY_ENABLED=true` against running Django `ERP` + PostgreSQL (`GET /ai/tools/manifest/`, `POST /api/v1/internal/catalog/refresh`, `/health/ready`, and end-to-end chat + SSE). After staging sign-off and production flag enablement, perform the final cleanup pass to retire duplicated `schemas.py`/`catalog.py`/`TOOL_MENU_MAP`/`_PAGINATED_TABLE_TOOLS_META`.

### Final Architectural Assessment

Your codebase is **remarkably close** to clean decoupling already. The heavy lifting—separating `app/framework/` from `app/agents/fastprint_erp/`, building `BaseTool` with JSON Schemas, mounting `GET /ai/tools/`, establishing `X-Internal-Service-Key` trust boundaries, and building incremental PGVector+FTS tool retrieval—is **already done**.

What remains is **not a rewrite**, nor a trendy protocol migration like MCP. It is finishing the contract boundary cleanly:
1. Promote `ERP/ai_tools` to the **single source of truth** for tool schemas, retrieval metadata, declarative capabilities, entity links, and **authoritative RBAC**.
2. Wire `erp-langgraph` to **consume that manifest dynamically** with strict validation, quarantine, atomic snapshots, and LKG caching.
3. Convert `FastPrintConnectorV2` and post-tool hooks from **hardcoded tool-name lists** to **capability-driven execution**, leaving only truly bespoke orchestration in `erp-langgraph`.

This approach gives you the **highest developer-productivity gain per line of complexity**, lets new ERP programmers ship AI tools safely on Day 1 without learning LangGraph, strengthens your security posture, and preserves a clean path to multi-system agents (`Odoo`, `Talenta`) or even an optional MCP adapter in the future.

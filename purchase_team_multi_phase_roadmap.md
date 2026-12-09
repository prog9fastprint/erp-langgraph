# Purchase Team AI Agent — Full Multi-Phase Roadmap & Priority Tracker

> **Source Audit:** `purchase_team_case_audit_plan.md` (`Syita - Purchase`, `gid=791054004`, 30 Cases)  
> **Architecture Model:** Decoupled Contract-First Manifest (per [`architecture_decoupling_plan.md`](architecture_decoupling_plan.md)):
> - **`ERP/ai_tools` (Tool SSOT & Authoritative RBAC):** Owns all routine read-only business tools (`BaseTool`), JSON `params_schema`, `required_permission`, retrieval metadata (`keywords`, `sample_prompts`, `negative_hints`, `usage_guidance`), declarative `capabilities`, `_meta.record_count`, `_meta.entity_links` (`BaseTool.build_meta()`), and `GET /ai/tools/manifest/`.
> - **`erp-langgraph` (Agent Orchestrator & Dynamic Consumer):** Consumes ERP's manifest dynamically via `DynamicToolCatalogProvider` (`TOOL_CATALOG_DISCOVERY_ENABLED=true` default; legacy `catalog.py`, `schemas.py`, `TOOL_MENU_MAP`, and static capability sets retired). **Zero `erp-langgraph` edits or redeploys are needed for routine read-only tools**; `erp-langgraph` changes apply only to agent-level orchestration (deterministic `formatters.py`, custom `hooks.py`, `prompts.py`, `sources.py`, `followups.py`, or `is_write=True` `ApprovalHook`s).
> **Baseline (as of Audit):** `0 / 30` Fully Handleable | `9 / 30` Partially Handleable | `21 / 30` Cannot Handle  
> **Target:** `30 / 30` Fully Handleable with CI Proof Suite + Staging Verification

## 1. Executive Progress Dashboard

Update the checkboxes and counts below as tasks move from `Not Started` → `In Progress` → `In Review` → `Done`.

| Phase / Wave | Priority Focus | Local Done | Total Tasks | Progress | Cases Directly Upgraded / Unlocked | Repo Scope | Status |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| **Phase 1: Foundation, Bug Fixes & CI Proof** | P0–P1 (Stabilize & Prove) | 6 | 6 | 100% | Stabilizes all 9 partial (`#5, #6, #17, #18, #20, #25, #27, #28, #29`) + CI baseline for `#1–#30` | `erp-langgraph` only | Done (Staging Smoke Passed) |
| **Phase 2A: Branch Inventory Control Upgrades** | P0–P3 (Highest Immediate ROI) | 7 | 7 | 100% | Unlocks / completes 14 cases (`#3, #5, #6, #17–#30`) | `ERP/ai_tools` + `erp-langgraph` *(pre-decoupling)* | Done (Unit; Staging E2E Pending) |
| **Phase 2B: Purchase, FastPOS MTH & China RMB** | P0–P3 (Core Purchase Gaps) | 4 | 7 | 57% | Unlocks 11 cases (`#1–#4, #6–#13`) | `ERP/ai_tools` only for remaining tools *(+ 1 ERP schema change for `P2B-07`)* | In Progress (`P2B-01/02/03/05` Local Done; Staging Pending) |
| **Phase 2C: PPIC & Manufacturing** | P1–P3 (Production Visibility) | 2 | 3 | 67% | Unlocks 3 PPIC cases (`#14–#16`) + completes `#6` manufacturing demand | `ERP/ai_tools` only | In Progress (`P2C-01/02` Local Done; Staging Pending) |
| **Total Roadmap** | **All Tiers** | **19** | **23** | **83%** | **30 / 30 Cases Targeted** | **Decoupled (`ERP` Tools / `LangGraph` Agent)** | **In Progress (`19` Local Done, `4` Unstarted)** |

### Case Readiness Rollup

| Category | Total Cases | Baseline Full | Baseline Partial | Baseline Cannot | Current Full | Target Full |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PURCHASE` (`#1–#13`) | 13 | 0 | 2 | 11 | 0 | 13 |
| `PPIC` (`#14–#16`) | 3 | 0 | 0 | 3 | 0 | 3 |
| `Branch Inventory Control` (`#17–#30`) | 14 | 0 | 7 | 7 | 0 | 14 |
| **Total** | **30** | **0** | **9** | **21** | **0** | **30** |

## 2. Priority Framework (Ranked by Effect)

Every task in this roadmap is assigned a priority tier (`P0`–`P3`) based on **four concrete effect dimensions** rather than gut feel:

| Priority Tier | Definition | Effect Criteria | Typical Effort / Risk |
| :--- | :--- | :--- | :--- |
| **P0 — Critical** | Do first; immediate multiplier or silent-failure fix | Fixes broken production behavior (`verif=EMPTY`, branch pooling, missing links), unlocks **3+ cases** in one change, or establishes a foundation required by multiple downstream tools. | Small–Medium, **zero DB schema migrations** |
| **P1 — High** | Core operational & financial control value | Resolves high-frequency daily Purchase/Inventory/PPIC questions, prevents financial or qty discrepancies, or exposes fields that already exist in Django models. | Small–Medium, read-only joins on existing models |
| **P2 — Medium** | Analytical & optimization leverage | Moves the team from reactive lookups to proactive optimization (rebalancing, repeat stockout history, actual supplier lead time, budget prioritization, WIP tracking). | Medium, multi-table aggregations / historical snapshots |
| **P3 — Low** | Strategic planning or schema-blocked work | What-if simulations (promo uplift, clearance margin rules), long-term calibration (time studies), or features blocked on **ERP DB schema changes** (`ReturnTransfer` QC codes). | Medium–Large or requires ERP model/UI migration |

### Why This Phase Sequence Maximizes Effect

1. **Phase 1 First (Zero-Risk Accuracy & Regression Guardrails):** Fixes confirmed bugs (`D1–D4`) already degrading live inventory queries in `erp-langgraph` and installs a permanent 30-case CI proof suite before touching Django. *(Note: `P1-04` and `P1-05` originally edited `catalog.py` / `formatters.py`; post-decoupling, retrieval metadata from `catalog.py` was migrated into `ERP` `BaseTool` manifest attributes while deterministic `formatters.py` remains in `erp-langgraph`.)*
2. **Phase 2A Before 2B/2C (Highest Cases-Per-Week ROI):** Upgrading existing `inventory`/`sales` tools (`get_inventory_velocity_forecast`, `get_stock_level`, `get_low_stock_alerts`, `get_transfers`, `get_stock_adjustments`) upgrades **7 partial cases to Full** and unlocks **#22, #23, #26** without introducing brand-new ERP domains.
3. **Phase 2B Next (Unlocks the Largest Blank Domain — 11 Purchase Cases):** `get_purchase_orders` and `fastpos.get_mth_history` (`#1–#4`) deliver immediate daily Purchase visibility, while `#11` (supplier return root cause) is intentionally pushed to `P3` because `ReturnTransfer` needs a schema change first. Under the decoupled manifest architecture, all remaining `P2B` read-only tools ship **strictly inside `ERP/ai_tools`** with zero `erp-langgraph` edits.
4. **Phase 2C Last (Smallest Case Cluster, Focused Scope):** Covers the 3 PPIC cases (`#14–#16`) and feeds manufacturing demand into `#6` once core stock and PO data are already reliable. All `P2C` tools ship **strictly inside `ERP/ai_tools`** via auto-discovered `ai_tools/tools/ppic/` + manifest sync.

## 3. Master Trackable Roadmap by Phase

### Phase 1 — Foundation, `erp-langgraph` Bug Fixes & Automated Proof

**Goal:** Eliminate all 4 verified `erp-langgraph` bugs (`D1–D4`), improve lexical retrieval coverage, and establish a permanent 30-case CI proof suite + 9-case staging smoke test.  
**Backend / Schema Impact:** None (`erp-langgraph` only).

| Task ID | Status | Priority | Task & Target File | Effort | Cases Affected | Effect & Priority Rationale | Dependencies | Verification Gate |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **P1-01** | `[x]` | **P0 — Critical** | Fix **Bug D1** in `app/agents/fastprint_erp/text_utils.py`: stop `resolve_tool_record_count()` from short-circuiting to `0` when `fast_moving=[]` while `slow_moving` or `restock_recommendations` has records | S | `#6, #18, #29` (3) | **High immediate accuracy effect:** Stops valid velocity/dead-stock results from being marked `verif=EMPTY` and restores suppressed follow-up chips. | None | `test_fastprint_text_utils.py` + `TestClient` |
| **P1-02** | `[x]` | **P0 — Critical** | Fix **Bug D2** in `app/agents/fastprint_erp/entity_links.py`: add `fast_moving`, `slow_moving`, `restock_recommendations` to `_links_product_list()` | S | `#5, #6, #18, #29` (4) | **Direct UX effect:** Restores clickable `/inventory/product-variants/<id>/edit/` links on all velocity responses (currently `0` links). | None | `test_entity_links.py` |
| **P1-03** | `[x]` | **P0 — Critical** | Fix **Bug D3** in `app/agents/fastprint_erp/branches.py`: add single-word `"antarcabang"` to `ALL_COMPANIES_KEYWORDS` | S | `#25, #27` (2) | **Fixes silent wrong-scope bug:** Prevents inter-branch queries from silently running on 1 company (`[4]`) instead of all authorized branches (`[4, 7]`). | None | Unit test + `TestClient` scope check |
| **P1-04** | `[x]` | **P1 — High** | Enrich `keywords` & `sample_queries` in `app/agents/fastprint_erp/catalog.py` for `get_inventory_velocity_forecast` (`stok kritis`, `pengisian stok`, `penjualan turun`, `stok tinggi`, `tidak bergerak`, `promo`) and `get_transfers` (`selisih qty`, `kirim dan terima`, `antarcabang`, `belum diterima`) | S | `#17, #22, #23, #25, #27, #30` (6) | **Retrieval effect:** Keeps critical inventory and transfer tools inside Top-10 when PGVector falls back to `_lexical_rank()`. | None | `ScopedToolRetriever` Top-10 assertions |
| **P1-05** | `[x]` | **P1 — High** | Fix **Bug D4** in `app/agents/fastprint_erp/formatters.py`: add deterministic multi-branch formatters for `get_low_stock_alerts`, `get_transfers`, `get_stock_adjustments`, and `get_inventory_velocity_forecast` | M | `#6, #17, #18, #25, #27, #28, #29` (7) | **Prevents silent data loss:** Stops multi-branch payloads from being compacted to <=32 KB (`telemetry.py`) before reaching the LLM. *(Note: flagged in audit Cause D4; must not be skipped.)* | `P1-01..P1-03` | `test_fastprint_hooks_and_formatters.py` |
| **P1-06** | `[x]` | **P0 — Critical** | Add `tests/v2/test_purchase_team_cases_proof.py` covering all 30 cases (9 partial E2E `TestClient` + 21 gap assertions) and run a **9-case live staging smoke test** once `STAGING_URL` & authorized test credentials are confirmed | M | `#1–#30` (30) | **Governance & proof effect:** Makes progress auditable in CI and validates real PGVector retrieval, LLM tool selection, and real Django payloads on staging. | `P1-01..P1-05` | CI `unittest` + `ruff` + Staging log (passed; run `47492354904`, VPS smoke passed) |

**Phase 1 Progress Checklist:**
- [x] `P1-01` — Fix Bug D1 (`resolve_tool_record_count`)
- [x] `P1-02` — Fix Bug D2 (`entity_links` velocity support)
- [x] `P1-03` — Fix Bug D3 (`"antarcabang"` multi-branch keyword)
- [x] `P1-04` — Enrich `catalog.py` lexical keywords
- [x] `P1-05` — Fix Bug D4 (deterministic multi-branch formatters)
- [x] `P1-06` — Commit 30-case CI proof suite + run 9-case staging smoke test (CI/Ruff and VPS smoke passed on `64422c3`)

### Phase 2A — Branch Inventory Control Upgrades (`ERP/ai_tools` + `erp-langgraph`)

**Goal:** Upgrade existing `inventory` / `sales` endpoints to close field/logic gaps and convert the 7 partial Branch Inventory cases into Fully Handleable, plus add high-value cross-branch analytics.  
**Backend / Schema Impact:** Read-only Django `ERP/ai_tools` changes on existing models (verify `ProductStockRecap` daily snapshot availability for `P2A-06` and route SLA table/config for `P2A-03`).

| Task ID | Status | Priority | Task & Target Scope | Effort | Cases Affected | Effect & Priority Rationale | Dependencies | Verification Gate |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **P2A-01** | `[x]` | **P0 — Critical** | Upgrade `get_stock_level` & `get_low_stock_alerts` (`ERP/ai_tools/tools/inventory/`) to expose `reserved_qty`, `free_qty`, `incoming_qty`, `days_of_cover`, and `priority` | M | `#17, #18, #20` (3) | **High operational accuracy effect:** Fixes overstated stock availability by deducting allocated/reserved stock; moves `#17` & `#20` from Partial to Full. | `P1-06` | Django unit + Staging E2E (`#17, #20`) |
| **P2A-02** | `[x]` | **P0 — Critical** | Upgrade `get_inventory_velocity_forecast` with `group_by="per_branch"`, period-over-period `growth_pct` (`compare_date_from`/`to`), `stock_value` (Rp), `last_sale_date`/`last_movement_date` (including internal `StockTransfer` usage), wholesale `min_qty > 1` flag (`PricelistLineModel`), and open PO/transfer subtraction | L | `#5, #6, #17, #18, #22, #23, #29` (7) | **Single highest-leverage upgrade in the roadmap:** Fixes `NATIVE_MULTI_TOOLS` branch pooling (`#18`), adds spike/decline `%` (`#5, #22, #23`), and completes 30/60/90d dead-stock valuation (`#29`). | `P1-05`, `P2A-01` | Django unit + Staging E2E (`#5, #18, #22, #23, #29`) |
| **P2A-03** | `[x]` | **P1 — High** | Upgrade `get_transfers` to join `InterBranchTransfer` (origin OUT vs destination IN), expose `is_arrived` & `validate_at`, support `status="not_done"`, `only_discrepancies=true`, and route ETA overdue filtering | M | `#3, #25, #26, #27` (4) | **High control effect:** Eliminates blind spots in inter-branch transit, overdue arrivals (`#26`), and partial send/receive discrepancies (`#27`). | `P1-03`, `P1-05` + Route ETA standard | Django unit + Staging E2E (`#25, #26, #27`) |
| **P2A-04** | `[x]` | **P1 — High** | Upgrade `get_stock_adjustments` to return `created_by`, `desc` (already on `InventoryAdjustment`), `adjustment_value` (Rp), and frequency/outlier flags | S | `#28` (1) | **Quick-win audit effect:** Minimal effort (`created_by` & `desc` already exist in DB) with strong shrinkage/fraud-review value for unusual adjustments. | `P1-05` | Django unit + Staging E2E (`#28`) |
| **P2A-05** | `[x]` | **P2 — Medium** | Build `get_branch_rebalancing_suggestions` comparing surplus `days_of_cover` in one branch against deficit in another across catalog SKUs | M | `#19` (1) | **Cash-saving effect:** Prevents unnecessary POs by surfacing internal inter-branch transfers before buying new stock. | `P2A-01`, `P2A-02` | Django unit + Staging E2E (`#19`) |
| **P2A-06** | `[x]` | **P2 — Medium** | Build `get_stockout_recurrence` using `ProductStockRecap` / daily stock snapshots to measure stockout frequency, duration, and pre-stockout replenishment | M | `#24` (1) | **Root-cause effect:** Moves beyond current-day stockout snapshots to expose chronically under-stocked SKUs per branch. | Confirm `ProductStockRecap` history depth | Django unit + Staging E2E (`#24`) |
| **P2A-07** | `[x]` | **P3 — Low** | Build `simulate_promo_stock` combining promo uplift %, baseline velocity, free stock, incoming shipments, stock age, item condition (good vs defect/scrap), and margin-floor rules | L | `#21, #30` (2) | **Planning & clearance effect:** Valuable for promo campaigns and dead-stock liquidation, but lower urgency than daily stock/PO visibility. | `P2A-02` + margin/condition rules | Django unit + Staging E2E (`#21, #30`) |

**Phase 2A Progress Checklist:**
- [x] `P2A-01` — Upgrade `get_stock_level` & `get_low_stock_alerts` (`reserved_qty`/`free_qty`/`days_of_cover`) *(Django unit passed; Staging E2E pending)*
- [x] `P2A-02` — Upgrade `get_inventory_velocity_forecast` (per-branch, YoY/PoP growth, valuation, wholesale) *(Django unit passed; Staging E2E pending)*
- [x] `P2A-03` — Upgrade `get_transfers` (`InterBranchTransfer`, `is_arrived`, discrepancies, route ETA) *(Django unit passed; Staging E2E pending)*
- [x] `P2A-04` — Upgrade `get_stock_adjustments` (`created_by`, `desc`, Rp value, outlier flags) *(Django unit passed; Staging E2E pending)*
- [x] `P2A-05` — Build `get_branch_rebalancing_suggestions` (`#19`) *(Django unit passed; Staging E2E pending)*
- [x] `P2A-06` — Build `get_stockout_recurrence` (`#24`) *(Django unit passed; Staging E2E pending)*
- [x] `P2A-07` — Build `simulate_promo_stock` (`#21, #30`) *(Django unit passed; Staging E2E pending)*

### Phase 2B — New Purchase, FastPOS MTH & China RMB Domain (`ERP/ai_tools` SSOT + Dynamic Manifest Discovery)

**Goal:** Expose the missing Django `purchase`, `fastpos`, and `fastposchina` modules as read-only AI tools in `ERP/ai_tools` with full manifest metadata (`keywords`, `sample_prompts`, `negative_hints`, `usage_guidance`, `required_permission`, `capabilities`, `BaseTool.build_meta()`).  
**Decoupling Boundary:** Routine read-only tools ship **100% in `ERP/ai_tools`** and are discovered dynamically by `erp-langgraph` via `GET /ai/tools/manifest/` (`ETag` poll or `POST /api/v1/internal/catalog/refresh`). Changes in `erp-langgraph` are only needed if an optional agent-side enhancement is desired (e.g., deterministic `formatters.py` renderer or custom `followups.py` chips).  
**Backend / Schema Impact:** Read-only endpoints in `ERP/ai_tools/tools/purchase/` and `fastpos/`; **1 ERP schema gap** for `P2B-07` (`ReturnTransfer` structured `reason_code` / `qc_result`).

| Task ID | Status | Priority | Task & Target Scope | Effort | Cases Affected | Effect & Priority Rationale | Dependencies | Verification Gate |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **P2B-01** | `[x]` Local implementation done | **P0 — Critical** | Implement `purchase.get_purchase_orders` & `purchase.get_purchase_order_detail` (`PurchaseOrder` / `PurchaseOrderLine`) in `ERP/ai_tools/tools/purchase/` (backfilled into ERP manifest in Phase 4) | M | `#2, #6, #8, #13` (4) | **Domain foundation effect:** Unlocks open-PO tracking (`#8`), feeds incoming PO deductions into `#6` and `P2A-02`, and unblocks `P2B-03`, `P2B-05`, `P2B-06`. | `P1-06` | Django unit + manifest parity + mocked `TestClient` passed; Staging (`#8`) pending |
| **P2B-02** | `[x]` Local implementation done | **P0 — Critical** | Implement `fastpos.get_mth_history` in `ERP/ai_tools/tools/fastpos/` joining `ListOrder`, `ChinaPurchasing` (`is_arrived`, `arrival_date`, status `process`), and `ChinaExpedition` (`Process Order` & `Process Expedition` durations, delay flag) | M | `#1, #2, #3, #4` (4) | **Highest daily Purchase team effect:** Unlocks all 4 core arrival, ETA, overdue, and end-to-end lead-time questions (`#1–#4`) currently 100% unsupported. | `P1-06` | Django unit + `validate_ai_tools --strict` + `erp-langgraph` suite passed; Staging (`#1–#4`) pending |
| **P2B-03** | `[x]` Local implementation done | **P1 — High** | Implement `purchase.get_po_three_way_match` in `ERP/ai_tools/tools/purchase/` reconciling `ListOrder` ↔ `PurchaseOrderLine` ↔ `TransferLine` ↔ `ReceiptChecklist` (`qty_checklist`) ↔ `VendorBillInvoiceLine` + `LandedCost` | L | `#13` (1) | **High financial-control effect:** Automates 4-way qty & invoice verification, directly catching over-billing and short-shipment discrepancies. | `P2B-01` | Django unit + `validate_ai_tools --strict` passed; Staging E2E (`#13`) pending |
| **P2B-04** | `[ ]` | **P1 — High** | Implement `fastpos.get_china_rmb_purchases` in `ERP/ai_tools/tools/fastpos/` querying `fastposchina.ChinaCash` (`rate`, `expense`, `balance` in RMB) & multi-currency `PurchaseOrder` (`AccountingCurrency`), emitting `capabilities` + `_meta.entity_links` (**ERP-only**) | M | `#12` (1) | **High accounting/FX effect:** Automates RMB purchasing and FX rate recaps that currently have zero tool coverage. | `P2B-01` + Decoupling | ERP `validate_ai_tools --strict` + Django unit + Manifest sync & Staging E2E (`#12`) |
| **P2B-05** | `[x]` Local implementation done | **P2 — Medium** | Implement `purchase.get_supplier_lead_time` in `ERP/ai_tools/tools/purchase/supplier_lead_time.py` joining `PurchaseOrder.date_approve` to `PurchaseOrderLine.arrived_at` (median, mean, variance) — shipped **ERP-only** via manifest decoupling | M | `#9` (1) | **Planning accuracy effect:** Replaces hardcoded `lead_time_days` assumptions with actual measured supplier performance; proves single-repo ERP delivery. | `P2B-01` | Django `tests_purchase` + `tests_manifest` (`validate_ai_tools --strict`) passed; Staging E2E (`#9`) pending |
| **P2B-06** | `[ ]` | **P2 — Medium** | Implement `purchase.get_purchase_budget_priority` in `ERP/ai_tools/tools/purchase/` ranking purchases under a budget cap using item cost, `ListOrder.urgen`, open SO/PPIC demand, and stockout impact (**ERP-only**; optional `erp-langgraph` `formatters.py` only if deterministic layout is required) | M | `#6, #7` (2) | **Cash-allocation effect:** Helps Purchase leads decide what to buy first when cash is tight; needs PO + velocity data ready first. | `P2A-02`, `P2B-01` (optional `P2C-01`) | ERP `validate_ai_tools --strict` + Django unit + Manifest sync & Staging E2E (`#6, #7`) |
| **P2B-07** | `[ ]` | **P3 — Low** | Implement `purchase.get_supplier_returns` in `ERP/ai_tools/tools/purchase/` (`ReturnTransfer` + `JournalEntry(type='Refund Vendor')`) (**ERP-only**) + **ERP schema update** adding structured `reason_code` / `qc_result` FK to `ReturnTransfer` | L | `#10, #11` (2) | **Supplier quality effect (schema-gated):** `#10` (return rate) can ship earlier on existing models, but `#11` (root cause) is blocked until `ReturnTransfer` replaces free-text `note` with structured reason codes. | `P2B-01` + ERP DB migration for `#11` | Django migration + unit + `validate_ai_tools --strict` + Staging (`#10, #11`) |

**Phase 2B Progress Checklist:**
- [x] `P2B-01` — Implement `purchase.get_purchase_orders` & `get_purchase_order_detail` (`#8`) *(implemented in ERP `e6c4eb7a6`, Phase 4 manifest backfilled; staging verification pending)*
- [x] `P2B-02` — Implement `fastpos.get_mth_history` (`#1–#4`) *(implemented in ERP `29f8605a0`, Phase 4 manifest backfilled; staging verification pending)*
- [x] `P2B-03` — Implement `purchase.get_po_three_way_match` (`#13`) *(implemented in ERP `b0a7ae40e`, Phase 4 manifest backfilled; staging verification pending)*
- [ ] `P2B-04` — Implement `fastpos.get_china_rmb_purchases` (`#12`) *(ERP-only via manifest)*
- [x] `P2B-05` — Implement `purchase.get_supplier_lead_time` (`#9`) *(implemented ERP-only in `595316104`, `tests_purchase` & `tests_manifest` passed; staging verification pending)*
- [ ] `P2B-06` — Implement `purchase.get_purchase_budget_priority` (`#6, #7`) *(ERP-only via manifest; optional agent formatter only if needed)*
- [ ] `P2B-07` — Implement `purchase.get_supplier_returns` + `ReturnTransfer` schema decision (`#10, #11`) *(ERP-only via manifest + ERP DB migration)*

### Phase 2C — New PPIC & Manufacturing Domain (`ERP/ai_tools` SSOT + Dynamic Manifest Discovery)

**Goal:** Expose read-only PPIC/manufacturing visibility (`modules/manufacturing/`) in `ERP/ai_tools/tools/ppic/` (auto-discovered via `ai_tools/core/discovery.py`) and close the remaining 3 PPIC cases plus `#6`'s manufacturing demand input.  
**Decoupling Boundary:** All `P2C` tools are read-only and ship **100% in `ERP/ai_tools`**; `erp-langgraph` ingests them automatically from `GET /ai/tools/manifest/`.  
**Backend / Schema Impact:** New read-only endpoints in `ERP/ai_tools/tools/ppic/` on existing manufacturing models.

| Task ID | Status | Priority | Task & Target Scope | Effort | Cases Affected | Effect & Priority Rationale | Dependencies | Verification Gate |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **P2C-01** | `[x]` Local implementation done | **P1 — High** | Implement `ppic.get_orders_needing_production` in `ERP/ai_tools/tools/ppic/orders_needing_production.py` joining open Sales Orders, `manufacturing.Order`, `ManufacturePlanning`, and allocatable vs. reserved stock (**ERP-only** via auto-discovery + manifest) | M | `#6, #14` (2) | **Cross-team alignment effect:** Connects customer SO demand directly to production scheduling (`#14`) and supplies manufacturing demand to daily buy lists (`#6`). | `P2A-01` + Decoupling | ERP `tests_ppic`, `tests_manifest`, and local ORM check passed (`86e3488b1`); Staging E2E pending (`#6, #14`) |
| **P2C-02** | `[x]` Local implementation done | **P2 — Medium** | Implement `ppic.get_wip_orders` in `ERP/ai_tools/tools/ppic/wip_orders.py` querying `modules/manufacturing/models/orderModel.py` (`Order` status, `deadline`, `done_manufacture`) with full manifest metadata + `_meta.entity_links` (**ERP-only**) | S | `#15` (1) | **Operational visibility effect:** Low-effort read-only query giving real-time counts and deadlines of unfinished production WIP. | `P1-06` + Decoupling | ERP `validate_ai_tools --strict` + `tests_ppic`/`tests_manifest`/`test_proxy_unit` passed; Staging E2E (`#15`) pending |
| **P2C-03** | `[ ]` | **P3 — Low** | Implement `ppic.get_production_time_variance` in `ERP/ai_tools/tools/ppic/` comparing `ProductVariant.manuf_time` against `Order` (`start_progress..end_progress`), `ProductionTask`, `QcProduce`, and `Mistake` downtime (**ERP-only**) | L | `#16` (1) | **Process calibration effect:** Helps audit whether standard production times remain realistic, but joins 4+ models and has lowest day-to-day urgency. | `P2C-02` + Decoupling | ERP `validate_ai_tools --strict` + Django unit + Manifest sync & Staging E2E (`#16`) |

**Phase 2C Progress Checklist:**
- [x] `P2C-01` — Implement `ppic.get_orders_needing_production` (`#6, #14`) *(implemented ERP-only in `86e3488b1`, local checks passed, staging E2E pending)*
- [x] `P2C-02` — Implement `ppic.get_wip_orders` (`#15`) *(implemented ERP-only, local validation & unit tests passed, staging E2E pending)*
- [ ] `P2C-03` — Implement `ppic.get_production_time_variance` (`#16`) *(ERP-only via manifest)*

## 4. Complete 30-Case Traceability & Impact Matrix

Use this table to trace any question from `Syita - Purchase` (`gid=791054004`) directly to its unlocking tasks and verify when it reaches `Full` readiness.

| Case # | Category | Pertanyaan (`Syita - Purchase`) | Baseline | Priority | Target Phase | Unlocking Tasks | Expected Effect When Complete | Done |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| **#1** | PURCHASE | Apakah ada barang datang produk [ ] ? | Cannot | P0 | Phase 2B | `P2B-02` | Real-time FastPOS MTH arrival status (`is_arrived`, `arrival_date`) | `[ ]` |
| **#2** | PURCHASE | Kapan estimasi produk [ ] datang ? | Cannot | P0 | Phase 2B | `P2B-01`, `P2B-02` | Accurate MTH ETA, delay flags, and PO `receipt_date` | `[ ]` |
| **#3** | PURCHASE | Barang apa yang seharusnya datang minggu ini tetapi belum diterima? | Cannot | P0 | Phase 2A + 2B | `P2A-03`, `P2B-02` | Overdue MTH `process` items + overdue ERP transfers in one view | `[ ]` |
| **#4** | PURCHASE | Berapa lama proses produk [ ] sampai ? | Cannot | P0 | Phase 2B | `P2B-02` | End-to-end `Process Order` + `Process Expedition` duration metrics | `[ ]` |
| **#5** | PURCHASE | Produk apa yang penjualannya naik drastis dan perlu ditambah stok? | Partial | P0 | Phase 1 + 2A | `P1-02`, `P2A-02` | Period-over-period sales spike `%` + wholesale `min_qty > 1` awareness | `[ ]` |
| **#6** | PURCHASE | Produk apa yang perlu dibeli hari ini? | Partial | P0 | All Phases | `P1-01`, `P1-02`, `P1-05`, `P2A-02`, `P2B-01`, `P2B-06`, `P2C-01` | Per-branch buy list netting open POs, allocations, `ListOrder.urgen`, and PPIC demand | `[ ]` |
| **#7** | PURCHASE | Pembelian mana yang harus didahulukan jika anggaran terbatas? | Cannot | P2 | Phase 2B | `P2B-06` | Budget-ranked purchase list by cost, urgency, open orders, and stockout impact | `[ ]` |
| **#8** | PURCHASE | PO apa saja yang belum selesai diterima? | Cannot | P0 | Phase 2B | `P2B-01` | Open `PurchaseOrder` / `PurchaseOrderLine` tracking via ERP manifest tool | `[ ]` |
| **#9** | PURCHASE | Berapa lead time aktual tiap supplier? | Cannot | P2 | Phase 2B | `P2B-01`, `P2B-05` | Measured supplier lead-time median, mean, and variance | `[ ]` |
| **#10** | PURCHASE | Berapa tingkat retur masing-masing supplier? supplier mana yang returnya paling banyak | Cannot | P3 | Phase 2B | `P2B-07` | Supplier return ratio linking `ReturnTransfer` + `Refund Vendor` to POs | `[ ]` |
| **#11** | PURCHASE | Apa penyebab retur terbesar pada supplier tertentu? | Cannot | P3 | Phase 2B | `P2B-07` | Structured supplier return root-cause breakdown *(requires `ReturnTransfer` schema update)* | `[ ]` |
| **#12** | PURCHASE | Rekap pembelian kurs RMB | Cannot | P1 | Phase 2B | `P2B-04` | Automated `ChinaCash` RMB & multi-currency PO FX recap | `[ ]` |
| **#13** | PURCHASE | Apakah invoice supplier sesuai dengan PO dan penerimaan? perbedaan antara qty list order, PO dan barang diterima/checklist? | Cannot | P1 | Phase 2B | `P2B-01`, `P2B-03` | Automated 4-way match (`ListOrder` ↔ PO ↔ Transfer ↔ Checklist ↔ Invoice + LandedCost) | `[ ]` |
| **#14** | PPIC | Pesanan customer mana yang membutuhkan produksi? | Cannot | P1 | Phase 2C | `P2A-01`, `P2C-01` | Open SOs matched against free stock and `ManufacturePlanning` | `[ ]` |
| **#15** | PPIC | Berapa banyak barang dalam proses yang belum selesai? | Cannot | P2 | Phase 2C | `P2C-02` | Live manufacturing WIP counts, status, and deadlines | `[ ]` |
| **#16** | PPIC | Apakah waktu standar produksi masih realistis? | Cannot | P3 | Phase 2C | `P2C-03` | Actual vs. `manuf_time` variance including QC & `Mistake` downtime | `[ ]` |
| **#17** | Branch Inventory | Produk apa yang stoknya kritis di setiap cabang? | Partial | P0 | Phase 1 + 2A | `P1-04`, `P1-05`, `P2A-01`, `P2A-02` | Per-branch critical stock with `free_qty`, `days_of_cover`, and priority | `[ ]` |
| **#18** | Branch Inventory | Berapa qty pengisian stok yang dibutuhkan setiap cabang? | Partial | P0 | Phase 1 + 2A | `P1-01`, `P1-02`, `P1-05`, `P2A-01`, `P2A-02` | True per-branch replenishment qty (no branch pooling), netting incoming PO/transfers | `[ ]` |
| **#19** | Branch Inventory | Apakah ada cabang kelebihan stok sementara cabang lain kekurangan? | Cannot | P2 | Phase 2A | `P2A-05` | Cross-branch surplus-to-deficit transfer recommendations | `[ ]` |
| **#20** | Branch Inventory | Apakah stok cukup untuk pesanan grosir ini? | Partial | P0 | Phase 2A | `P2A-01` | Checks `free_qty` (deducting reservations) + impact on regular branch demand | `[ ]` |
| **#21** | Branch Inventory | Bagaimana stok cabang jika promo dijalankan? | Cannot | P3 | Phase 2A | `P2A-07` | Promo uplift simulation against free stock and incoming replenishment | `[ ]` |
| **#22** | Branch Inventory | Produk apa yang penjualannya naik tajam di cabang tertentu? | Cannot | P0 | Phase 1 + 2A | `P1-04`, `P2A-02` | Per-branch period-over-period growth `%` + stock impact | `[ ]` |
| **#23** | Branch Inventory | Produk apa yang penjualannya turun tetapi stoknya masih tinggi? | Cannot | P0 | Phase 1 + 2A | `P1-04`, `P2A-02` | Top-10 retrieval + sales decline `%` + `stock_value` in `slow_moving` | `[ ]` |
| **#24** | Branch Inventory | Produk apa yang sering kosong berulang di cabang yang sama? | Cannot | P2 | Phase 2A | `P2A-06` | Historical stockout recurrence frequency and duration per branch | `[ ]` |
| **#25** | Branch Inventory | Transfer antarcabang mana yang belum diterima? | Partial | P1 | Phase 1 + 2A | `P1-03`, `P1-04`, `P1-05`, `P2A-03` | All-branch scope + `InterBranchTransfer` OUT-vs-IN `is_arrived` tracking | `[ ]` |
| **#26** | Branch Inventory | Transfer mana yang melewati estimasi waktu tiba? | Cannot | P1 | Phase 2A | `P2A-03` | Overdue transfer alerts against route transit SLA/ETA standards | `[ ]` |
| **#27** | Branch Inventory | Apakah ada selisih qty kirim dan terima antarcabang? | Partial | P1 | Phase 1 + 2A | `P1-03`, `P1-04`, `P1-05`, `P2A-03` | `only_discrepancies=true` across all branches with OUT-vs-IN partial receipt matching | `[ ]` |
| **#28** | Branch Inventory | Adjustment stok apa yang tidak biasa dan perlu ditinjau? | Partial | P1 | Phase 1 + 2A | `P1-05`, `P2A-04` | Includes `created_by`, `desc`, Rp valuation, and outlier/frequency flags | `[ ]` |
| **#29** | Branch Inventory | Produk apa yang tidak bergerak selama 30, 60, atau 90 hari? | Partial | P0 | Phase 1 + 2A | `P1-01`, `P1-02`, `P1-05`, `P2A-02` | Multi-bucket 30/60/90d dead stock per branch with `last_sale_date`, internal usage, and Rp value | `[ ]` |
| **#30** | Branch Inventory | Produk apa yang layak diusulkan untuk promo pengurangan stok? | Cannot | P3 | Phase 1 + 2A | `P1-04`, `P2A-07` | Stock age + condition + margin-floor eligibility for clearance promos | `[ ]` |

## 5. Verification Gates & Key Risks

### Automated & Live Verification Commands (Run at Every Phase Exit)

**1. `ERP` Repo Gates (Run for every new/updated ERP tool — see `ERP/docs/ai/CREATING_AI_TOOLS.md`):**
```bash
# Strict manifest contract, Gemini/OpenAI schema compatibility, and retrieval card lint
python manage.py validate_ai_tools --strict

# Targeted ERP AI tool & manifest test suites
python manage.py test ai_tools.tests ai_tools.tests_manifest ai_tools.tests_purchase ai_tools.tests_ppic modules.aiassistant.test_proxy_unit

# Trigger immediate LangGraph catalog sync on local/staging after ERP deploy
curl -X POST http://127.0.0.1:8002/api/v1/internal/catalog/refresh \
  -H "X-Internal-Service-Key: $AI_INTERNAL_SERVICE_KEY"
```

**2. `erp-langgraph` Repo Gates (Run when agent/orchestration/formatter/hook code changes):**
```bash
# 1. Focused proof & regression tests
.venv/bin/python -m unittest \
  tests/v2/test_purchase_team_cases_proof.py \
  tests/v2/test_fastprint_text_utils.py \
  tests/test_entity_links.py \
  tests/v2/test_fastprint_hooks_and_formatters.py -v

# 2. Full V2 & repository test suites
.venv/bin/python -m unittest discover tests/v2 -v
.venv/bin/python -m unittest discover tests

# 3. Manifest ranking parity check & lint
.venv/bin/python scripts/eval_tool_ranking.py --manifest data/fallback_tool_manifest.json --mode compare --compact
.venv/bin/ruff check app cli.py scripts tests
```

- **Staging Smoke Test Gate:** Before marking any phase or case `Done`, confirm LangGraph `/health/ready` shows `catalog_sync_state: "synced"` and `catalog_quarantined_count: 0`, then execute the phase's target queries via `cli.py` or `POST /api/v1/chat` against staging (`STAGING_URL` + authorized test token, service key, company IDs, and roles) to validate live PGVector retrieval, real LLM parameter selection, RBAC enforcement, and non-truncated multi-branch payloads.

### Key Risks & Pre-Implementation Decisions Needed

| Risk / Blocker | Affected Tasks | Impact | Mitigation / Owner Action |
| :--- | :--- | :--- | :--- |
| **`ReturnTransfer` has no structured QC reason field** (`note` is free text) | `P2B-07` (`#11`) | Cannot reliably aggregate top return causes per supplier without schema + UI input discipline | Ship `#10` (return rate) first; align with ERP team on adding `reason_code` / `qc_result` FK before building `#11`. |
| **Route transit SLA/ETA standards may not exist as a table** | `P2A-03` (`#26`) | Cannot flag overdue inter-branch transfers without a reference transit duration per route | Confirm whether route SLA lives in Django DB or a config table before starting `P2A-03`. |
| **`ProductStockRecap` daily snapshot history depth** | `P2A-06` (`#24`) | Repeat stockout analytics fail if historical daily snapshots are incomplete or missing | Audit `ProductStockRecap` table coverage in staging before scoping `P2A-06`. |
| **PGVector vs. `_lexical_rank` divergence & manifest sync lag** | `P1-04`, `P1-06`, all `P2B`/`P2C` | Passing ERP unit tests does not guarantee identical Top-10 ranking under live PGVector or immediate availability before ETag poll | Enforce `validate_ai_tools --strict` in ERP CI, trigger `POST /api/v1/internal/catalog/refresh` after ERP deploy, and verify via `eval_tool_ranking.py` + staging smoke test. |
| **Multi-branch payload size (>32 KB compaction)** | `P1-05`, `P2A-02` | LLM silently drops branch rows if deterministic formatters are missing | Keep deterministic multi-branch formatters in `erp-langgraph/app/agents/fastprint_erp/formatters.py` for high-cardinality inventory/buy-list outputs. |
| **Missing `_meta` / `capabilities` on new ERP tools** | `P2B-04`, `P2B-06`, `P2B-07`, `P2C-02`, `P2C-03` | Without `BaseTool.build_meta()` and `paginated_list_key`, clickable links, record counts, and table exports fall back or degrade | Always emit `_meta` via `self.build_meta(record_count=..., entity_links=...)` and set `paginated_list_key` + `erp_menu` on every new `ERP` `BaseTool`. |

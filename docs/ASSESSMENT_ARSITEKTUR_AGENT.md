# Kesiapan arsitektur AI Agent FastPrint ERP

> **Re-audit 2026-12-01.** Branch `feat/agent-architecture-hardening`, kode diverifikasi hingga `ec7a350`. Pembanding sebelumnya adalah `a1bd938` (pasca Step 16) dan baseline awal adalah `18cc9bb`.

## 1. Ringkasan eksekutif

**Keputusan untuk engineering lead: pertahankan satu aplikasi ERP modular. Status sebagai aplikasi AI Agent ERP modular naik menjadi Ready untuk verifikasi staging & rilis ERP (setelah merge ke `master` dan eksekusi checklist Gate 1–3). Status sebagai framework internal lintas tim masih Not Ready** *(fondasi kini matang untuk pilot domain kedua, tetapi belum terbukti pada penggunaan independen lintas tim)*.

Perbaikan setelah Step 16 mencakup katalog tunggal, kompaksi payload model agnostik domain (`<= 32 KB` untuk seluruh list ERP), ranking leksikal berbasis IDF, ACL gateway, streaming aman dan TTFT, metrik Prometheus terproteksi, CI otomatis pada `pull_request`, Docker `HEALTHCHECK` readiness (`/health/ready`), pembersihan dead code V1 dari `app/core/context.py` (`853 → 34` LOC), serta ekstraksi `app/gateway/{security,telemetry,streaming}.py` dari `app/main.py` (`823 → 405` LOC) dengan AST guard 6-layer. Skor engineering lokal naik dari **84/120 (7,00/10)** menjadi **99/120 (8,25/10)**. Verifikasi onboarding oleh developer kedua dan pengujian operasional di staging membutuhkan bukti tersendiri di Gate 1–3.

Finance dan Inventory sudah dilayani oleh agent FastPrint dengan penegakan otorisasi baca fail-closed, integritas angka/total parsial, dan label cakupan cabang yang jujur. HR tetap menjadi uji reuse paling bermakna (sumber data, audiens, dan subjek akses berbeda), namun **Step 17–19** (`hr_policy`, isolasi koleksi/audiens RAG, dan hardening `TalentaConnector` personal) masih berstatus `Deferred` menunggu kesiapan dokumen dan persetujuan pemilik HR.

**Dasar keputusan.** Suite lokal lulus **331/331 tes**, Ruff lulus (`0` error), AST guard mencakup **enam bagian shared core** (`framework`, `services`, `schemas`, `core`, `gateway`, `main.py` — 0 import `app.agents.*`), dan [evaluasi leksikal](../scripts/eval_tool_ranking.py) pada 37 tool menghasilkan **Recall@10 = 1,000** serta **MRR = 0,9685**. Gate 1–3 masih terbuka untuk uji akun BFF, snapshot ERP, onboarding developer kedua, deploy dan rollback, benchmark live, serta penelusuran error. [Runbook staging](ONBOARDING_AND_AGENT_CONTRACT.md#runbook-eksekusi-checkpoint-gate-13-di-staging)

**Asumsi keputusan.** Kebutuhan ERP saat ini tetap dirilis oleh satu tim melalui satu layanan, dengan Django/BFF sebagai otoritas identitas, company grants, dan roles. Bila HR wajib memiliki penyimpanan, kredensial, atau jadwal rilis terpisah, evaluasi deployment terpisah untuk HR; kebutuhan itu saja belum mengharuskan seluruh graph diekstrak menjadi framework mandiri.

## 2. Arsitektur dan alur eksekusi saat ini

```mermaid
flowchart TD
    BFF[Django BFF atau klien] --> API[FastAPI chat dan stream]
    API --> AUTH[Token, service key, rate limit dan pemilihan AgentSpec]
    AUTH --> ACL[ACL role dan company di gateway]
    ACL --> PREF[PreflightHook generik pada AgentSpec]
    CLI[CLI lokal dengan konteks eksplisit] --> SPEC[AgentRegistry dan AgentSpec]
    PREF --> SPEC
    SPEC --> PRE[prepare_context dan pre-hook]
    CP[(MemorySaver atau Postgres)] <--> PRE
    PRE -->|pilih tool| MODEL[agent dan model dengan tool schema]
    PRE -->|klarifikasi atau inspeksi PDF| OUT[Jawaban final]
    MODEL -->|tool calls| EXEC[execute_tools, validasi dan telemetry]
    EXEC --> ERP[FastPrintConnectorV2 ke Django ERP]
    PRE -. inspeksi PDF terotorisasi .-> ERP
    EXEC --> KB[KnowledgeSearch fail-closed ke pgvector atau fallback ERP]
    EXEC -->|ToolMessage| MODEL
    EXEC -->|formatter deterministik| OUT
    MODEL -->|jawaban langsung| OUT
    OUT --> CLIENT[ChatResponse, header token atau event SSE]
```

| Komponen | Tanggung jawab aktual dan batasnya |
|---|---|
| Gateway dan kontrak HTTP | `ChatRequest` menerima query, pilihan agent, thread, history, lampiran, dan scope dengan validasi integer ketat. `_resolve_and_validate_auth` menegakkan service key dan token sesuai environment. `_build_workflow_kwargs` fail-closed penuh: tanpa `X-Internal-Service-Key` terverifikasi, `authorized_company_ids` dan `user_roles` selalu dinormalkan ke `[]`. `_build_agent_kwargs` menerapkan ACL deklaratif sebelum menjalankan `spec.preflight_hooks` secara agnostik untuk `/api/v1/chat` dan `/api/v1/chat/stream` tanpa hardcode `fastprint_erp`. `/health` melaporkan `revision` (`APP_GIT_SHA`), `/health/ready` melaporkan `rag_enabled` efektif dan `agents_registered`, serta response header non-sensitif memaparkan `X-Orchestrator-LLM-Calls`, `X-Orchestrator-Input-Tokens`, dan `X-Orchestrator-Output-Tokens`. [Gateway](../app/main.py) · [Skema HTTP](../app/schemas/chat.py) |
| Komposisi & validasi startup | `lifespan` menyiapkan `AgentRegistry`, `CheckpointerFactory`, dan menutup seluruh resource secara resilien lewat `connector.aclose()` tanpa import langsung dari plugin FastPrint. `AgentSpec.__post_init__` dan `AgentRegistry.register` memvalidasi referensi `tool -> connector`, `rag_fallback_connector`, `pinned_tools`, dan `get_supported_tools()` secara fail-fast sebelum trafik pertama. `build_fastprint_agent` menyelaraskan `enable_rag` dengan `settings.ENABLE_RAG`. `cli.py` mengirim konteks lokal eksplisit agar tidak melonggarkan trust boundary HTTP. [Registrasi](../app/agents/__init__.py) · [Spec FastPrint](../app/agents/fastprint_erp/agent.py) · [Kontrak](../app/framework/spec.py) · [Registry](../app/framework/registry.py) · [CLI](../cli.py) |
| Runtime & telemetri | `_execution` membentuk identitas thread dari agent, identitas/token, thread, grant, dan role. `prepare_context` menerapkan pre-hook dan memilih tool. `agent` melacak `llm_calls`, `llm_elapsed_ms`, dan akumulasi `usage_metadata` (`input_tokens`, `output_tokens`, `total_tokens`). `execute_tools` memvalidasi argumen Pydantic, menggabungkan panggilan identik, mengeksekusi panggilan berbeda secara paralel, menegakkan `ApprovalHook` untuk write, serta memanfaatkan [telemetry.py](../app/framework/graph/telemetry.py) untuk klasifikasi 8 `error_category`, structured JSON logging teredaksi (`request_id`), dan batas 32 KB untuk JSON yang dikirim ke model. Post-tool hook menerima hasil utuh. Log `tool_payload_large` mencatat ukuran awal dan ukuran model. [Engine](../app/framework/graph/engine.py) · [Telemetry](../app/framework/graph/telemetry.py) · [Context Types](../app/framework/context_types.py) · [Checkpoint](../app/framework/graph/checkpointer.py) |
| Seleksi dan RAG | `ScopedToolRetriever.eligible` fail-closed: `roles=None` atau `roles=()` selalu memblokir tool ber-`required_permission`. `KnowledgeSearch.execute` mewajibkan `company_id` int positif dan keanggotaan pada `authorized_company_ids` non-kosong sebelum membaca PGVector atau fallback connector. Namun isolasi `collection`/`audience`/`effective_from`/`effective_until` untuk multi-domain (HR) belum ditambahkan (`Deferred`, Step 17). [Seleksi](../app/framework/tool_registry.py) · [RAG](../app/framework/rag.py) · [Vector service](../app/services/vector_service.py) |
| Domain FastPrint | Kepemilikan deklarasi 37 tool kini berada di [catalog.py](../app/agents/fastprint_erp/catalog.py) dengan safety-net konsistensi 1-to-1. `fastprint_erp_preflight_hook` menegakkan scope di gateway, `fastprint_attachment_pre_hook` fail-closed untuk trust lampiran, role `accounting.view_bank`, dan company grant. `format_scope_label` membedakan cabang terpilih (≤ 5 nama aktual, > 5 `"N Cabang Terpilih"`), `"Semua Cabang"`, `"Semua Cabang Terakses"`, dan `"Sebagian Cabang"`. Formatter mempertahankan nol ERP sah, menandai field hilang/rusak dengan `—`, dan menahan angka Total saat komponen/cabang parsial. `FastPrintConnectorV2.aclose()` mengelola cleanup shared Django client. [Catalog](../app/agents/fastprint_erp/catalog.py) · [Hooks](../app/agents/fastprint_erp/hooks.py) · [Connector](../app/agents/fastprint_erp/connector.py) · [Branches](../app/agents/fastprint_erp/branches.py) · [Formatter](../app/agents/fastprint_erp/formatters.py) |
| Model dan pencarian | `get_bound_chat_model` merangkai provider dan fallback. `ToolRegistryService` menerima `tool_definitions` terinjeksi untuk pencarian tool hybrid PGVector+FTS RRF / fallback in-memory, ranking leksikal memakai IDF, nama, kata kunci, deskripsi dan contoh query, dan [eval_tool_ranking.py](../scripts/eval_tool_ranking.py) mengukur Recall@10, MRR, dan latensi lexical vs hybrid pada katalog 37 tool. [Model](../app/services/llm.py) · [Katalog service](../app/services/tool_registry_service.py) · [Eval Ranking](../scripts/eval_tool_ranking.py) |
| Penyelesaian | Hasil tool dapat dirender deterministik oleh post-hook atau dikirim kembali ke model. Setelah batas iterasi, engine meminta jawaban tanpa schema tool. `astream_agent_events` tetap mengirim progres node, `tool_start`, `tool_end` (kini dengan `error_category` bila gagal), serta token langsung bila schema tool kosong. Giliran dengan schema tool menahan teks hingga keputusan tool call tersedia. Potongan 64 karakter digunakan saat jawaban final tersedia tanpa token live. Prometheus mencatat request, tool, token, TTFT, dan kompaksi. [Buffer SSE](../app/framework/graph/streaming.py) · [Metrik](../app/core/metrics.py) · [Engine](../app/framework/graph/engine.py) |

**Status kemampuan.** Katalog plugin memuat 37 definisi tool read-only ERP di 4 domain (`accounting`, `inventory`, `sales`, `marketplace`) ditambah tool RAG `search_knowledge_base`. Jalur baca fail-closed, preflight agnostik, validasi registrasi startup, structured redacted logging (`llm_payload_bytes`, `compacted_tools_count`, `ttft_ms`), kompaksi payload agnostik domain (`<= 32 KB`), telemetri token/payload, `/metrics` Prometheus, dependency lockfile (`requirements.in` + `requirements.txt`), CI pada `pull_request`, Docker readiness `HEALTHCHECK`, deploy exact SHA, smoke check, dan rollback script sudah terimplementasi serta teruji lokal (`331/331` unit test lulus, Ruff 0 error). Spec FastPrint belum mengonfigurasi `ApprovalHook` bisnis (seluruh tool masih read-only). Contoh agent kedua (`helpdesk_http`) kini teruji melalui HTTP `/api/v1/chat` dan `/api/v1/chat/stream` dengan 2 identitas ([test_reference_agent_http.py](../tests/v2/test_reference_agent_http.py)), namun startup produksi tetap hanya mendaftarkan `fastprint_erp`. Adapter Talenta, Odoo, dan REST tetap belum dipakai di produksi. [Adapter katalog](../app/agents/fastprint_erp/tools.py) · [Reference HTTP](../tests/v2/test_reference_agent_http.py) · [Rencana enterprise](ENTERPRISE_SCALING_PLAN.md)

## 3. Scorecard kesiapan sebagai framework internal

Skor adalah penilaian engineering terhadap kemampuan **tim lain** mengadopsi fondasi ini. Skala `0` berarti belum ada mekanisme, `5` berarti mekanisme tersedia tetapi membutuhkan pengetahuan lokal atau verifikasi manual yang material, dan `10` berarti kontrak terbukti pada penggunaan independen serta dapat dioperasikan berulang. Nilai keamanan dan integritas angka merupakan syarat keputusan tersendiri.

| Dimensi | Baseline (`18cc9bb`) | Pasca Step 16 (`a1bd938`) | Saat ini (`ec7a350`) | Bukti lokal dan batas penilaian |
|---|---:|---:|---:|---|
| Kesederhanaan | 6 | 7 | **8** | Factory graph merangkai tiga node; `main.py` turun `823 → 405` LOC dan `context.py` `853 → 34` LOC. Pre/post-hook ERP & file domain >1.000 LOC (`schemas.py`, `entity_links.py`) tetap membutuhkan dokumentasi trace. |
| Maintainability | 5 | 7 | **9** | Satu katalog menghasilkan peta domain FastPrint; 3 shim + ~800 LOC dead code V1 di `context.py` dihapus; seluruh tes memakai impor kanonik. Sisa: `ConnectorRegistry` global deprecated. |
| Extensibility | 6 | 7 | **8** | ACL deklaratif (`required_roles`, default-deny scope) dan injeksi katalog tersedia bagi agent baru. Pilot domain kedua menunggu Step 18. |
| Modularitas | 6 | 7 | **9** | AST guard memastikan **0 impor `app.agents.*`** di **enam bagian shared core** (`framework`, `services`, `schemas`, `core`, `gateway`, `main.py`) dan 0 helper ERP di `app/core/context.py`. Sisa 1 poin: ekstraksi paket runtime berversi (Step 20). |
| Pemisahan tanggung jawab | 5 | 7 | **9** | Runner graph, filter token SSE, telemetri tool, registry metrik, serta `app/gateway/{security,telemetry,streaming}.py` terpisah bersih; `app/core/context.py` murni timezone. |
| Pengalaman developer | 6 | 8 | **9** | Katalog tunggal, field akses eksplisit, CI otomatis di `pull_request`, dan runbook Gate 1–3. Sisa 1 poin: template/generator otomatis untuk tim kedua. |
| Onboarding | 5 | 7 | **7** | Runbook dan contoh HTTP tersedia. Gate 2 tetap memerlukan latihan empiris oleh developer kedua. |
| Testability dan reliability | 6 | 7 | **9** | **331/331 tes lokal lulus**, CI `pull_request` aktif tanpa deploy, Docker `HEALTHCHECK` memeriksa `/health/ready`, serta `smoke_staging.py` mencakup `/metrics` & paritas SSE. Sisa 1 poin: latihan deploy/rollback VPS nyata (Gate 2). |
| Security dan governance | 4 | 7 | **8** | Default-deny gateway untuk agent tanpa preflight, validasi role, serta proteksi endpoint `/metrics`. Isolasi RAG HR (Step 17), Talenta personal (Step 19), & uji BFF non-superuser (Gate 1) masih terbuka. |
| Observability dan debugging | 6 | 8 | **9** | TTFT dari chunk provider, metrik Prometheus monoton non-negatif, log kompaksi + `llm_payload_bytes` pada chat & SSE. Sisa 1 poin: trace insiden live (Gate 3) & distributed tracing. |
| Scalability | 5 | 5 | **5** | Lock (`checkpointer.py`), rate limiter (`rate_limit.py`), dan registry metrik (`metrics.py`) masih in-process (single-worker). Step 20 tetap `Deferred`. |
| Efisiensi token dan infrastruktur | 6 | 7 | **9** | Kompaksi agnostik domain (`<= 32 KB` termasuk list ERP `products`/`bills`/`orders`; formatter tetap lossless) + evaluasi leksikal `Recall@10 = 1,000` & `MRR = 0,9685`. Sisa 1 poin: benchmark live staging (Gate 3). |
| **Total** | **66/120 (5,50)** | **84/120 (7,00)** | **99/120 (8,25)** | **8,25/10** berdasarkan bukti lokal objektif (`+33` poin dari baseline). |

Rujukan tambahan untuk baris pengujian dan operasi tersedia pada [test engine](../tests/v2/test_framework_core.py), [test keamanan P0](../tests/v2/test_p0_read_access_hardening.py), [test integritas data](../tests/v2/test_p0_data_integrity.py), [test observability](../tests/v2/test_observability_logging.py), [test telemetri & ranking](../tests/v2/test_telemetry_and_ranking_eval.py), [replay](../tests/v2/test_audit_19_turns_replay.py), [rate limiter](../app/core/rate_limit.py), [benchmark](../scripts/benchmark_v2_audit.py), [smoke staging](../scripts/smoke_staging.py), dan [workflow CI/CD](../.github/workflows/deploy.yml).

## 4. Simulasi pengembangan tiga agent

Simulasi berikut memperkirakan pekerjaan developer yang baru mengenal repo. Nama folder baru merupakan usulan. Semua pilot menggunakan tool baca, model tiruan untuk test lokal, lalu smoke test berizin di staging melalui endpoint chat biasa dan streaming. Setiap `agent_id` baru memerlukan registrasi eksplisit di `app/agents/__init__.py` dan rilis image aplikasi yang sama.

### HR — kebijakan karyawan, kemudian informasi personal

1. Pemilik HR memilih dokumen, perusahaan, audiens, tanggal berlaku dan sumber rujukan. Bedakan “apa kebijakan cuti?” dari “berapa sisa cuti saya?”. Yang pertama mencari kebijakan, yang kedua memerlukan identitas karyawan di HRIS.
2. Buat `app/agents/hr/agent.py` untuk spec, prompt dan daftar tool. Pilotkan dokumen yang boleh dibaca seluruh audiens pilot. Gunakan pola ingest yang ada, reviewer HR dan penandaan sumber. Kategori opsional dalam query vektor belum bisa menjadi kontrol akses. Sebelum dokumen terbatas masuk, tetapkan filter koleksi dan hak dokumen di sisi server untuk semua jalur retrieval, termasuk agent lama (Step 17, `Deferred`). [Ingest](../scripts/ingest_knowledge.py) · [Query vektor](../app/services/vector_service.py)
3. Untuk fase personal, buat schema dan connector HR di modul tersebut. Evaluasi `TalentaConnector.execute_tool` sebagai bahan integrasi. Ia bisa memakai API key layanan dan mengambil ID pegawai atau cabang dari parameter. Petakan principal terverifikasi ke employee ID dan company di server, batasi field respons, dan periksa status HTTP (Step 19, `Deferred`). Verifikasi kontrak autentikasi serta endpoint pada tenant staging. [Adapter Talenta](../app/connectors/talenta.py)
4. Gunakan ulang graph, registry, API, `PreflightHook`, dan checkpoint sesuai kebijakan retensi HR. Perubahan fondasi yang tersisa adalah batas koleksi/audiens retrieval (Step 17). Untuk ACL gateway, deklarasikan `required_roles` dan gunakan grant dari BFF. Node baru tidak diperlukan. Uji dua perusahaan, dua pegawai dalam satu perusahaan, dokumen kedaluwarsa, pertanyaan tanpa bukti dan sumber kutipan. Deploy pilot hanya untuk audiens yang disetujui. **Kompleksitas sedang untuk SOP umum, tinggi untuk personal.** Kesalahan paling mahal ialah menganggap satu company berarti seluruh pegawainya boleh saling membaca data.

### Finance — laporan dan analisis keuangan

1. Mulai dari permintaan seperti laba rugi per periode dan neraca per tanggal. Kedua tool beserta formatter sudah ada dan kini lolos kontrak integritas angka P0. Gunakan agent ERP saat kebutuhan hanya menambah laporan. Bila ada audiens atau daftar tool tersendiri, buat `app/agents/finance/agent.py` berisi spec yang memilih subset eksplisit `FASTPRINT_TOOLS` dan memasang `fastprint_erp_preflight_hook`.
2. Pakai kembali schema accounting, scope hook, `DjangoCoreClient`, dan formatter yang relevan. Tambah logika analisis domain hanya untuk rumus yang disepakati Finance, beserta field sumber, periode dan aturan pembulatan. `fastprint_post_tool_hook` dapat menyerahkan pertanyaan analitis ke model. Status `VALID` dari jumlah record belum membuktikan setiap angka narasi cocok dengan laporan. [Hooks](../app/agents/fastprint_erp/hooks.py) · [Formatter](../app/agents/fastprint_erp/formatters.py)
3. Untuk ID baru, pasang `fastprint_erp_preflight_hook` (tidak ada lagi hardcode `fastprint_erp` di gateway), pre-hook scope, dan connector ERP. Pastikan izin `accounting.view_financial_reports`, company dan user token diperiksa. Aktifkan hook lampiran hanya bila ruang lingkup pilot mencakup rekening koran. Graph tidak perlu berubah. Jangan mengandalkan subset tool sebagai satu-satunya kontrol akses.
4. Cocokkan hasil staging dengan laporan ERP pada tanggal dan scope yang sama (fixture P0 sudah tersedia di [test_p0_data_integrity.py](../tests/v2/test_p0_data_integrity.py)), lalu rilis subset dengan regresi FastPrint. **Kompleksitas sedang untuk laporan, tinggi untuk analisis lintas perusahaan.** Hindari menjumlahkan persentase atau menamai penjumlahan per cabang sebagai konsolidasi akuntansi tanpa aturan eliminasi.

### Inventory — stok dan operasional

1. Pilot paling kecil adalah stok fisik satu SKU per gudang. Gunakan `get_stock_level`, `get_locations`, dan `get_warehouses` dari agent aktif. Untuk produk terpisah, buat `app/agents/inventory/agent.py`, pilih subset ini dan tambahkan `get_transfers` saat pengguna memerlukan histori transfer. Tool baca transfer tidak memberikan hak melakukan transfer.
2. Gunakan ulang schema, resolusi SKU/lokasi di `FastPrintConnectorV2._execute_one`, scope hook dan `format_stock_by_company`. Tempatkan aturan satuan atau definisi stok tersedia di domain Inventory setelah disetujui pemilik data. Jangan menyalin kamus cabang ke agent baru. [Connector ERP](../app/agents/fastprint_erp/connector.py) · [Formatter stok](../app/agents/fastprint_erp/formatters.py)
3. Terapkan `fastprint_erp_preflight_hook` untuk ID baru. Periksa otorisasi gudang di sumber jika perusahaan membedakan akses per gudang. Company yang valid sendiri belum membuktikan hak seluruh gudang. Semua request menggunakan company hasil resolusi dan user token. Perubahan core sama dengan Finance, tanpa kebutuhan graph atau vector DB baru.
4. Uji SKU tak ditemukan, stok tepat nol, nama gudang ambigu, salah cabang, dan satu cabang gagal dalam hasil gabungan. Bandingkan dengan snapshot ERP pada waktu sama. Jalankan replay pertanyaan Finance sebelum rollout bersama. **Kompleksitas rendah untuk subset baca satu cabang, sedang untuk multi-cabang.** Risiko implementasi terbesar ialah mengubah lookup yang gagal menjadi stok nol atau melaporkan hasil parsial sebagai stok seluruh perusahaan.

## 5. Kompleksitas dan utang teknis

| Keputusan | Status (`ec7a350`) | Bukti dan konsekuensi |
|---|---|---|
| Pertahankan graph, kontrak kecil dan formatter domain | **Dipertahankan** | Native tool-calling, validasi argumen, dan formatter deterministik tetap menjadi inti; helper error/telemetry dipisah ke [telemetry.py](../app/framework/graph/telemetry.py) tanpa mengubah API publik. |
| Satukan kepemilikan deklarasi tool | **Selesai** | 37 deklarasi dan peta domain FastPrint berasal dari [katalog](../app/agents/fastprint_erp/catalog.py). Service registry memuat definisi terinjeksi. |
| Sederhanakan jalur registrasi | **Selesai (Step 9 & 11)** | `AgentSpec` & `AgentRegistry.register` memvalidasi referensi connector/tool saat startup; `ConnectorRegistry` global ditandai deprecated, dan panduan onboarding hanya mengajarkan jalur per-spec. [Registry global](../app/connectors/registry.py) · [Dispatch per-spec](../app/framework/connectors/registry.py) |
| Batasi kontrak implisit | **Selesai (Step 12 + Hygiene)** | `UserContext`, `SessionContext`, dan `UIMetadata` (termasuk field telemetri `ttft_ms`, `llm_payload_bytes`, `compacted_tools_count`) terdokumentasi eksplisit di [context_types.py](../app/framework/context_types.py); urutan hook & trace PDF terdokumentasi di [ARCHITECTURE_MAP.md](ARCHITECTURE_MAP.md). |
| Pensiunkan alias, dead code V1, dan pecah gateway | **Selesai** | 3 shim dihapus; ~800 LOC dead code V1 dihapus dari `app/core/context.py` (`853 → 34` LOC, 5 helper ERP dipindah ke [text_utils.py](../app/agents/fastprint_erp/text_utils.py)); `app/main.py` dipecah ke `app/gateway/{security,telemetry,streaming}.py` (`823 → 405` LOC). Registry global connector tetap deprecated. |
| Kendalikan dependency dan optimasi | **Selesai di kode, menunggu ukur staging (Step 13 & 16)** | Dependency dikunci di [requirements.in](../requirements.in) + [requirements.txt](../requirements.txt); kompaksi payload agnostik domain, TTFT, metrik Prometheus, CI `pull_request`, Docker readiness `HEALTHCHECK`, dan [eval_tool_ranking.py](../scripts/eval_tool_ranking.py) tersedia; tidak ada global graph cache. Pengukuran live staging (biaya token & hybrid vs lexical PGVector) masih terbuka di Gate 3. |

## 6. Pilihan arsitektur

| Pilihan | Manfaat bisnis | Risiko dan biaya pemeliharaan | Usaha migrasi / kapan tepat |
|---|---|---|---|
| Pertahankan apa adanya | Fitur ERP bisa terus dikirim dengan gangguan terkecil. | Rendah dalam jangka pendek; kini utang P0/P1 utama sudah tertutup. | Hampir nol. Tidak cukup bila ada tim/domain kedua tanpa pilot terstruktur. |
| **Aplikasi modular dengan runtime internal** *(posisi saat ini)* | Finance dan Inventory berbagi sumber kebenaran, HR bisa diuji lewat spec sendiri dengan `PreflightHook` & validasi registrasi yang sudah siap. Satu jalur deploy, rollback, dan regresi. | Sedang. Perubahan runtime dan release tetap berdampak ke seluruh agent. | Rendah–sedang secara bertahap. Paling tepat saat ini karena produksi masih melayani 1 konsumen (`fastprint_erp`). |
| Framework internal reusable | Tim independen dapat memilih release runtime dan memiliki deployment masing-masing. | Tinggi. Perlu API stabil, kompatibilitas, distribusi paket, ownership incident, migrasi state, dan koordinasi multi-worker. | Tinggi. Baru layak setelah Step 17–20 dibuka dan ada ≥ 2 konsumen independen dengan kebutuhan rilis terpisah. |
| Shared library kecil | Dua layanan dapat berbagi validasi scope atau kontrak tool yang telah stabil. | Sedang. Ada version skew dan biaya patch untuk konsumen. | Sedang. Ekstrak bagian yang sama saat layanan kedua benar-benar membutuhkannya. |
| Starter template | Developer mendapat contoh agent minimal dengan fake connector dan test akses (kini tersedia di [test_reference_agent_http.py](../tests/v2/test_reference_agent_http.py)). | Rendah sebagai contoh dalam repo. Salinan aplikasi penuh akan menyebarkan bug dan menghasilkan fork kebijakan akses. | Rendah. Pertahankan runtime dan kebijakan akses di satu tempat. |

## 7. Target yang direkomendasikan

```mermaid
flowchart TD
    BFF[BFF dengan identitas dan grants terverifikasi] --> API[FastAPI dan pemilihan agent]
    API --> GATE[PreflightHook per agent dan scope data]
    GATE --> R[Runtime tiga node dan telemetry teredaksi]
    R --> ERP[Modul FastPrint ERP]
    R --> HR[Modul HR pilot - Deferred]
    ERP --> FIN[Tool dan formatter Finance]
    ERP --> INV[Tool dan formatter Inventory]
    FIN --> DJ[Connector FastPrint dan Django berizin pengguna]
    INV --> DJ
    HR --> POL[Dokumen kebijakan sesuai audiens - Step 17-18]
    HR -. fase personal .-> HRIS[HRIS dengan scope karyawan - Step 19]
    R <--> CP[(Checkpoint sesuai kebijakan data)]
    R --> OBS[Structured JSON logs dan metrik token per agent]
```

Pembagian tanggung jawab ini tetap dijalankan dalam satu deployment. BFF menyediakan identitas dan grants, gateway memeriksa autentikasi/rate limit lalu menjalankan `PreflightHook` milik agent aktif, domain menyelesaikan scope bisnis, dan sumber data menegakkan hak akses setiap pembacaan. Aplikasi dapat terus memakai ID `fastprint_erp` untuk Finance dan Inventory; ID khusus bernilai jika pemilik, audiens, atau daftar tool memang berbeda.

## 8. Maintainability tim dan onboarding minimum

| Tugas developer baru | Kesiapan baseline (`18cc9bb`) | Kesiapan saat ini (`ec7a350`) | Catatan & pengetahuan tersisa |
|---|---|---|---|
| Menelusuri satu request | Cukup untuk jalur normal | **Baik** | [ARCHITECTURE_MAP.md](ARCHITECTURE_MAP.md) memuat Trace 1 (Chat ERP) & Trace 2 (Inspeksi/Rekonsiliasi PDF) dengan tautan relatif portabel; gateway dipecah bersih ke `app/gateway/`. |
| Menambah agent | Bisa di level engine, HTTP belum terbukti | **Siap diuji developer kedua** | [ONBOARDING_AND_AGENT_CONTRACT.md](ONBOARDING_AND_AGENT_CONTRACT.md) + [test_reference_agent_http.py](../tests/v2/test_reference_agent_http.py) mencakup 2 identitas via chat & SSE, namun belum divalidasi langsung oleh developer kedua (Gate 2). |
| Menambah tool dan business logic | Bisa dengan pendampingan domain | **Baik (dengan guard otomatis)** | Kepemilikan katalog di `fastprint_erp/catalog.py`, dijaga parity test 1-to-1 dan validasi startup `AgentRegistry.register`. |
| Debugging | Bisa melihat node, waktu, dan tool | **Sangat baik secara lokal** | Structured JSON log berkorelasi `request_id` + 8 `error_category` + telemetri token/payload (`llm_payload_bytes`, `compacted_tools_count`) & `/metrics` Prometheus tanpa kebocoran rahasia; tinggal verifikasi 1 trace live di staging (Gate 3). |
| Menjalankan testing | Suite unittest dan CI tersedia | **Sangat baik secara lokal** | **331 unit test**, Ruff 0 error, CI otomatis di `pull_request`, `smoke_staging.py`, extended `benchmark_v2_audit.py`, dan `eval_tool_ranking.py`; tinggal eksekusi rutin di staging. |
| Deployment | Compose down sebelum build, cek `/health` | **Baik di skrip, menunggu latihan VPS** | Lockfile `requirements.txt`, deploy exact tested SHA, build-before-restart, Docker `HEALTHCHECK` `/health/ready`, serta [rollback.sh](../scripts/rollback.sh); perlu minimal 1 latihan rollback di staging (Gate 2). |
| Memperbaiki bug tanpa regresi agent lain | Isolasi parsial | **Sangat baik** | AST guard menjaga batas impor di **enam bagian shared core** (`framework`, `services`, `schemas`, `core`, `gateway`, `main.py`); kontrak HTTP 2 identitas & 2 ID agent ERP ikut teruji di suite penuh. |

**Panduan minimum dan kontrak per agent** kini telah tersedia di [ONBOARDING_AND_AGENT_CONTRACT.md](ONBOARDING_AND_AGENT_CONTRACT.md) dan [ARCHITECTURE_MAP.md](ARCHITECTURE_MAP.md). Langkah empiris tersisa adalah meminta developer selain pembuat menjalankan tugas onboarding tersebut dan mencatat langkah yang masih perlu ditanyakan (Gate 2).

## 9. Roadmap prioritas

Estimasi kasar menghitung pekerjaan satu engineer yang mengenal repo. **S** sekitar 1–3 hari kerja, **M** 4–10 hari, **L** lebih dari 10 hari. Waktu menunggu pemilik ERP/HR, tenant staging dan persetujuan akses berada di luar estimasi.

| Prioritas dan masalah | Status (`ec7a350`) | Bukti penyelesaian / sisa | Kriteria penerimaan tersisa |
|---|---|---|---|
| **P0 · Hak akses baca sensitif** | **Selesai di kode (Step 1–4), menunggu staging Gate 1** | Fail-closed penuh di `ScopedToolRetriever.eligible`, `KnowledgeSearch.execute`, PDF pre-hook, dan gateway HTTP/SSE (`test_p0_read_access_hardening.py`). | Uji 2 akun staging lewat BFF non-superuser (Finance vs non-Finance, cabang terbatas vs multi-cabang) pada chat & SSE. |
| **P0 · Integritas angka dan label cabang** | **Selesai di kode (Step 5–6 + `9ffcb89`), menunggu staging Gate 1** | `format_scope_label`, anti-koersi nol, penahanan total parsial, serta hardening edge-case margin/saldo/per-branch (`test_p0_data_integrity.py`). | Cocokkan laporan P&L, Neraca, Top Products, dan Stok multi-cabang di staging dengan snapshot ERP aktual. |
| **P1 · Perilaku scope dan konfigurasi tersebar** | **Selesai (Step 7–8 + Hygiene `a1bd938`)** | `PreflightHook` agnostik di `AgentSpec`, `ENABLE_RAG` sinkron dengan `/health/ready`, `test_p1_preflight_and_config.py`, serta `app/main.py` 0 direct import `fastprint_erp`. | Terverifikasi lokal; ikut tercakup dalam smoke staging Gate 2. |
| **P1 · Katalog dan onboarding** | **Selesai di kode (Step 9–12), menunggu validasi dev ke-2 Gate 2** | Validasi startup `spec.py`/`registry.py`, kepemilikan katalog di `fastprint_erp/catalog.py` + parity test, penghapusan tiga shim, `context_types.py`, `test_reference_agent_http.py`, dan `ONBOARDING_AND_AGENT_CONTRACT.md`. | Developer kedua menyelesaikan latihan tambah 1 tool baca + tes akses negatif dan menutup gap dokumentasi. |
| **P1 · Rilis sulit direproduksi** | **Selesai di kode (Step 13–14 + `9ffcb89`), menunggu latihan staging Gate 2** | Lockfile `requirements.txt`, deploy exact tested SHA dengan fallback fetch, build-before-restart, `/health` (`revision`) + `/health/ready`, `smoke_staging.py`, `rollback.sh`, dan fix `pipefail`. | Deploy staging menampilkan SHA eksak CI, `smoke_staging.py` lulus, dan `rollback.sh` dipraktikkan minimal 1x hingga `/health/ready` `200 OK`. |
| **P2 · Biaya dan penyebab kegagalan belum terukur** | **Selesai di kode (Step 15–16 dan fase lanjutan), menunggu staging Gate 3** | 8 `error_category`, structured JSON log teredaksi berkorelasi `request_id` ([telemetry.py](../app/framework/graph/telemetry.py)), akumulasi token provider, payload mentah dan terkompaksi, TTFT aktual, `/metrics`, `benchmark_v2_audit.py`, dan `eval_tool_ranking.py`. | Laporan benchmark staging (token live, payload, p50/p95, lexical vs hybrid PGVector) & 1 trace request gagal end-to-end tanpa kebocoran token/PII. |
| **P2 · Belum ada konsumen independen teruji** | **`Deferred` (Step 17–19)** | Baru ada contoh HTTP mock (`helpdesk_http`); produksi masih 1 agent (`fastprint_erp`). RAG belum punya isolasi koleksi/audiens; `TalentaConnector` personal belum di-hardening. | Buka Step 17–19 bila owner HR menyetujui dokumen & matriks audiens; pilot HR diterima owner & dioperasikan developer kedua. |
| **P3 · Scale-out dan distribusi runtime** | **`Deferred` (Step 20)** | Lock thread (`checkpointer.py`) dan rate limiter (`rate_limit.py`) masih in-process; belum ada paket runtime berversi di `pyproject.toml`. | Buka hanya bila beban menuntut `> 1` worker atau terdapat `≥ 2` konsumen independen dengan kontrak stabil. |

## 10. Putusan akhir

**Ready untuk verifikasi staging & rilis sebagai aplikasi AI Agent ERP modular** *(setelah merge `feat/agent-architecture-hardening` → `master` dan penyelesaian checklist Gate 1–3)*. **Tetap Not Ready sebagai framework internal lintas tim.**

Skor engineering lokal kini **8,25/10 (`99/120`)** dengan **331 tes lulus** dan Ruff lulus (`0` error). Adopsi lintas tim masih menunggu bukti berikut.

1. **Selesaikan Gate 1–3 di staging** (merge ke `master`, uji BFF non-superuser & snapshot ERP, validasi onboarding developer kedua, latihan `deploy.sh` + `smoke_staging.py` + `rollback.sh`, serta benchmark & trace live).
2. **Buktikan konsumen independen kedua di produksi (Step 17–19):** isolasi koleksi/audiens RAG sisi server dan pilot `hr_policy` read-only dengan owner berbeda.
3. **Buka skalabilitas lintas worker & ekstraksi paket (Step 20)** hanya ketika beban melampaui 1 worker atau minimal 2 tim konsumen membutuhkan rilis runtime secara independen.

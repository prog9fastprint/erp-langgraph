# Kesiapan arsitektur AI Agent FastPrint ERP

## 1. Ringkasan eksekutif

**Keputusan untuk engineering lead: pertahankan satu aplikasi ERP modular. Status sebagai framework internal lintas tim adalah Not Ready.** Tim sudah memiliki mesin percakapan yang dapat dipakai ulang. Memisahkannya menjadi produk framework sekarang akan mengharuskan tim memelihara kontrak akses, kompatibilitas, dokumentasi, dan rilis untuk konsumen yang kebutuhannya baru sebagian diketahui.

Finance dan Inventory sudah dilayani oleh agent FastPrint. Nilai tercepat bagi pengguna kedua fungsi itu datang dari ketepatan angka, cakupan cabang, dan penanganan data parsial. HR memberi uji reuse yang lebih bermakna karena sumber data, subjek yang berhak membaca, dan jenis jawabannya berbeda. Mulai dari kebijakan karyawan yang disetujui untuk audiens pilot. Akses profil pribadi adalah tahap terpisah.

**Dasar keputusan.** Pemeriksaan statis pada commit `18cc9bb` mencakup registrasi startup, jalur API dan CLI, graph, connector, query vektor, format laporan, dependency, isi test, CI, serta skrip deploy. CodeGraph menautkan endpoint dan test referensi ke `arun_agent`. Istilah *terimplementasi* di sini berarti ada jalur eksekusi dalam kode. Suite, staging, provider, dan ERP tidak dijalankan. Latensi, biaya, kepatuhan backend, hasil CI terakhir, dan pengalaman developer aktual belum terukur dalam assessment ini.

**Asumsi keputusan.** Ketiga kebutuhan masih bisa dirilis oleh satu tim melalui satu layanan, dengan Django/BFF sebagai sumber identitas dan hak ERP. Bila HR wajib memiliki penyimpanan, kredensial, atau jadwal rilis terpisah, evaluasi deployment terpisah untuk HR. Kebutuhan itu saja belum mengharuskan seluruh graph menjadi framework.

## 2. Arsitektur dan alur eksekusi saat ini

```mermaid
flowchart TD
    BFF[Django BFF atau klien] --> API[FastAPI chat dan stream]
    API --> AUTH[Token, service key, rate limit dan pemeriksaan scope FastPrint]
    AUTH --> SPEC[AgentRegistry memilih AgentSpec]
    CLI[CLI lokal] --> SPEC
    SPEC --> PRE[prepare_context dan pre-hook]
    CP[(MemorySaver atau Postgres)] <--> PRE
    PRE -->|pilih tool| MODEL[agent dan model dengan tool schema]
    PRE -->|klarifikasi atau inspeksi| OUT[Jawaban final]
    MODEL -->|tool calls| EXEC[execute_tools dan validasi]
    EXEC --> ERP[FastPrintConnectorV2 ke Django ERP]
    PRE -. inspeksi PDF .-> ERP
    EXEC --> KB[KnowledgeSearch ke pgvector atau fallback ERP]
    EXEC -->|ToolMessage| MODEL
    EXEC -->|formatter| OUT
    MODEL -->|jawaban langsung| OUT
    OUT --> CLIENT[ChatResponse atau event SSE]
```

| Komponen | Tanggung jawab aktual dan batasnya |
|---|---|
| Gateway dan kontrak HTTP | `ChatRequest` menerima query, pilihan agent, thread, history, lampiran dan scope. `_resolve_and_validate_auth` memeriksa service key sesuai konfigurasi dan keberadaan token sesuai environment. `_build_workflow_kwargs` hanya mempercayai role dan grant yang dikirim dengan service key terverifikasi. Pemeriksaan ini sendiri tidak membuktikan identitas pemegang token. [Gateway](../app/main.py) · [Skema HTTP](../app/schemas/chat.py) |
| Komposisi | `lifespan` menyiapkan registry, checkpoint dan resource. `register_default_agents` mendaftarkan satu spec. `build_fastprint_agent` merangkai prompt, tool, connector dan hook. Pemilihnya adalah `agent_id` pada request atau default konfigurasi. CLI memanggil engine secara langsung sehingga smoke test CLI tidak menguji trust boundary HTTP. [Registrasi](../app/agents/__init__.py) · [Spec FastPrint](../app/agents/fastprint_erp/agent.py) · [CLI](../cli.py) |
| Runtime | `_execution` membentuk identitas thread dari agent, identitas/token, thread, grant dan role, membuka checkpoint, lalu mengompilasi graph untuk request. `prepare_context` menerapkan hook dan memilih tool. Model menerima schema tool terpilih dan memilih menjawab, meminta klarifikasi, atau memanggil tool. Ini satu loop native tool-calling per request. [Engine](../app/framework/graph/engine.py) · [Checkpoint](../app/framework/graph/checkpointer.py) |
| Seleksi dan dispatch | `ScopedToolRetriever.select` menyaring eligibility, mendahulukan tool yang diprioritaskan dan memakai ranking bila melewati ambang. `execute_tools` memeriksa lagi eligibility, memvalidasi argumen Pydantic, menggabungkan panggilan identik dalam satu request dan menjalankan panggilan berbeda secara paralel. Tool bertanda tulis memerlukan persetujuan eksplisit dari hook sebelum dispatch. [Seleksi](../app/framework/tool_registry.py) · [Kontrak](../app/framework/spec.py) |
| Domain FastPrint | `resolve_requested_scope` menggabungkan cabang pada pertanyaan, payload, history dan sesi. `FastPrintConnectorV2.execute_tool` memilih panggilan native multi-company atau per cabang. `_execute_one` menangani lookup bisnis seperti gudang dan akun GL. `DjangoCoreClient` membawa identitas serta company ke ERP. Post-hook membentuk tautan entitas, metadata tabel dan jawaban deterministik bila sesuai. [Hooks](../app/agents/fastprint_erp/hooks.py) · [Connector](../app/agents/fastprint_erp/connector.py) · [Client](../app/agents/fastprint_erp/django_client.py) · [Formatter](../app/agents/fastprint_erp/formatters.py) |
| Model dan pencarian | `get_bound_chat_model` merangkai provider dan fallback. Pencarian **tool** memilih operasi yang dapat dilihat model. Pencarian **dokumen** mengambil isi SOP dari tabel vektor dengan filter company dan dapat kembali ke connector ERP bila hasil kosong. Keduanya memakai infrastruktur pencarian untuk tujuan berbeda. [Model](../app/services/llm.py) · [Katalog tool](../app/services/tool_registry_service.py) · [RAG](../app/framework/rag.py) · [Vector service](../app/services/vector_service.py) |
| Penyelesaian | Hasil tool bisa langsung dirender atau dikirim kembali ke model. Setelah batas iterasi, engine meminta jawaban tanpa schema tool. `astream_agent_events` mengirim progres node dan tool saat berjalan, lalu memecah teks final menjadi potongan 64 karakter. Event `token` mengukur pengiriman jawaban final, sehingga kurang cocok untuk mengukur waktu ke token pertama dari provider. [Engine](../app/framework/graph/engine.py) |

**Status kemampuan.** Katalog kode memuat 37 definisi ERP untuk accounting, inventory, sales dan marketplace. Adapter membentuk `FASTPRINT_TOOLS`, sementara spec mengaktifkan satu tool pengetahuan. Jalur baca, fallback, checkpoint Postgres opsional dan guard write sudah terimplementasi. Spec FastPrint tidak mengonfigurasi approval hook. Guard tersebut belum menjadi alur persetujuan pengguna untuk transaksi bisnis. Demo Helpdesk menggunakan model mock dan connector lokal. Adapter Talenta, Odoo dan REST ada sebagai kode tetapi startup standar tidak mendaftarkan agent pengguna adapter tersebut. Diagram supervisor, extractor dan verifier di rencana enterprise menggambarkan desain lain. Graph aktif memiliki tiga node. [Adapter katalog](../app/agents/fastprint_erp/tools.py) · [Demo Helpdesk](../tests/v2/test_reference_agent_litmus.py) · [Rencana enterprise](ENTERPRISE_SCALING_PLAN.md)

## 3. Scorecard kesiapan sebagai framework internal

Skor adalah penilaian engineering terhadap kemampuan **tim lain** mengadopsi fondasi ini. Skala 0 berarti belum ada mekanisme, 5 berarti mekanisme tersedia tetapi membutuhkan pengetahuan lokal atau verifikasi manual yang material, dan 10 berarti kontrak terbukti pada penggunaan independen serta dapat dioperasikan berulang. Nilai keamanan dan integritas angka merupakan syarat keputusan tersendiri.

| Aspek | /10 | Bukti dan alasan | Risiko bagi tim | Rekomendasi |
|---|---:|---|---|---|
| Kesederhanaan | 6 | Tiga node mudah digambar. Perilaku juga bisa dimulai dalam pre-hook PDF dan berakhir di post-hook. | Developer yang hanya membaca graph dapat melewatkan panggilan ERP. | Dokumentasikan satu trace normal dan satu pengecualian PDF. |
| Maintainability | 5 | `CORE_TOOL_DEFINITIONS`, `TOOL_DOMAIN_MAP`, schema dan `_execute_one` sama-sama memuat pengetahuan tool. | Perubahan nama, izin atau parameter dapat menyimpang antarfile. | Uji konsistensi katalog sebelum memindahkan deklarasi. |
| Extensibility | 6 | Helpdesk memakai spec dan graph yang sama. `_build_agent_kwargs` memberi preflight khusus ID FastPrint. | Agent baru bisa berjalan sambil kehilangan perlindungan yang diasumsikan tersedia. | Pilot agent kedua melalui endpoint asli dan uji akses negatif. |
| Modularitas | 6 | Direktori plugin dan test batas import tersedia. Katalog di `app/services` mengimpor schema FastPrint. | Pemisahan folder belum cukup untuk mengekstrak paket mandiri. | Tempatkan kepemilikan katalog pada domain saat ada perubahan terkait. |
| Pemisahan tanggung jawab | 5 | `_build_graph` menangani model, validasi, scrub, metadata UI serta dispatch. Gateway membersihkan shared Django client. | Perubahan UI atau lifecycle ERP menyentuh runtime bersama. | Pertahankan API publik dan lokalisasi aturan domain yang benar-benar berubah. |
| Pengalaman developer | 6 | Spec eksplisit, schema Pydantic dan CLI tersedia. Nama connector dicocokkan lewat string saat dispatch. | Salah nama baru diketahui saat permintaan pertama. | Validasi referensi tool ke connector saat registrasi. |
| Onboarding | 5 | Peta arsitektur dan contoh Helpdesk tersedia. Contoh memanggil engine langsung dan mem-patch factory model. | Developer dapat menyelesaikan demo tanpa memahami BFF, grants dan bentuk respons HTTP. | Sediakan latihan agent baca melalui endpoint dengan dua identitas. |
| Testability dan reliability | 6 | Ada test engine, connector, replay 19 turn dan workflow CI. Replay memakai mock. | Kontrak backend, fallback provider dan migrasi DB dapat berbeda saat staging. | Tambah smoke staging read-only dan fixture payload yang disetujui pemilik domain. |
| Security dan governance | 4 | Service key, isolasi thread, guard write dan filter company ada. `eligible` memperbolehkan protected read ketika roles tidak tersedia. RAG langsung ke DB hanya memeriksa keanggotaan bila grant tersedia. | Perlindungan baca berbeda antarjalur dan antar-connector. | Wajibkan otorisasi tepercaya sebelum membaca data sensitif, termasuk RAG. |
| Observability dan debugging | 6 | Request ID, durasi HTTP, jumlah invocation model dan event durasi tool tersedia. `dispatch` mengubah exception menjadi error umum. | Sulit membedakan provider lambat, retry, kegagalan schema upstream, dan bug connector dari satu laporan pengguna. | Korelasikan request, agent, tool dan kategori error dalam log teredaksi. |
| Scalability | 5 | I/O async, paralelisme dan saver Postgres tersedia. Lock thread dan `SlidingWindowRateLimiter` hidup per proses. | Dua worker bisa memproses thread yang sama atau menerapkan kuota berbeda. | Ukur beban satu instance dahulu, uji konkurensi lintas proses sebelum scale-out. |
| Efisiensi token dan infrastruktur | 6 | FastPrint memakai threshold 15, top-k 10 ditambah pinned/always, maksimal tiga iterasi tool, deduplikasi dan formatter. `_window` membatasi jumlah pesan, sedangkan hasil tool diserialisasi ke pesan. | Beberapa payload besar tetap mahal. Ranking vektor dan fallback provider juga menambah kerja. | Ukur token aktual, ukuran hasil, round-trip ERP dan p95 per jenis pertanyaan. |

Rujukan tambahan untuk baris pengujian dan operasi tersedia pada [test engine](../tests/v2/test_framework_core.py), [replay](../tests/v2/test_audit_19_turns_replay.py), [rate limiter](../app/core/rate_limit.py), [benchmark](../scripts/benchmark_v2_audit.py), dan [workflow CI/CD](../.github/workflows/deploy.yml).

## 4. Simulasi pengembangan tiga agent

Simulasi berikut memperkirakan pekerjaan developer yang baru mengenal repo. Nama folder baru merupakan usulan. Semua pilot menggunakan tool baca, model tiruan untuk test lokal, lalu smoke test berizin di staging melalui endpoint chat biasa dan streaming. Setiap `agent_id` baru memerlukan registrasi eksplisit di `app/agents/__init__.py` dan rilis image aplikasi yang sama.

### HR — kebijakan karyawan, kemudian informasi personal

1. Pemilik HR memilih dokumen, perusahaan, audiens, tanggal berlaku dan sumber rujukan. Bedakan “apa kebijakan cuti?” dari “berapa sisa cuti saya?”. Yang pertama mencari kebijakan, yang kedua memerlukan identitas karyawan di HRIS.
2. Buat `app/agents/hr/agent.py` untuk spec, prompt dan daftar tool. Pilotkan dokumen yang boleh dibaca seluruh audiens pilot. Gunakan pola ingest yang ada, reviewer HR dan penandaan sumber. Kategori opsional dalam query vektor belum bisa menjadi kontrol akses. Sebelum dokumen terbatas masuk, tetapkan filter koleksi dan hak dokumen di sisi server untuk semua jalur retrieval, termasuk agent lama. [Ingest](../scripts/ingest_knowledge.py) · [Query vektor](../app/services/vector_service.py)
3. Untuk fase personal, buat schema dan connector HR di modul tersebut. Evaluasi `TalentaConnector.execute_tool` sebagai bahan integrasi. Ia bisa memakai API key layanan dan mengambil ID pegawai atau cabang dari parameter. Petakan principal terverifikasi ke employee ID dan company di server, batasi field respons, dan periksa status HTTP. Verifikasi kontrak autentikasi serta endpoint pada tenant staging. [Adapter Talenta](../app/connectors/talenta.py)
4. Gunakan ulang graph, registry, API dan checkpoint sesuai kebijakan retensi HR. Perubahan fondasi yang diperlukan ialah memastikan role dan grant tepercaya serta batas audiens retrieval. Node baru tidak diperlukan. Uji dua perusahaan, dua pegawai dalam satu perusahaan, dokumen kedaluwarsa, pertanyaan tanpa bukti dan sumber kutipan. Deploy pilot hanya untuk audiens yang disetujui. **Kompleksitas sedang untuk SOP umum, tinggi untuk personal.** Kesalahan paling mahal ialah menganggap satu company berarti seluruh pegawainya boleh saling membaca data.

### Finance — laporan dan analisis keuangan

1. Mulai dari permintaan seperti laba rugi per periode dan neraca per tanggal. Kedua tool beserta formatter sudah ada. Gunakan agent ERP saat kebutuhan hanya menambah laporan. Bila ada audiens atau daftar tool tersendiri, buat `app/agents/finance/agent.py` berisi spec yang memilih subset eksplisit `FASTPRINT_TOOLS` dan memakai connector FastPrint dengan nama yang cocok.
2. Pakai kembali schema accounting, scope hook, `DjangoCoreClient`, dan formatter yang relevan. Tambah logika analisis domain hanya untuk rumus yang disepakati Finance, beserta field sumber, periode dan aturan pembulatan. `fastprint_post_tool_hook` dapat menyerahkan pertanyaan analitis ke model. Status `VALID` dari jumlah record belum membuktikan setiap angka narasi cocok dengan laporan. [Hooks](../app/agents/fastprint_erp/hooks.py) · [Formatter](../app/agents/fastprint_erp/formatters.py)
3. Untuk ID baru, gunakan kebijakan scope ERP yang sama di gateway, pre-hook dan connector. Pastikan izin `accounting.view_financial_reports`, company dan user token diperiksa. Aktifkan hook lampiran hanya bila ruang lingkup pilot mencakup rekening koran. Graph tidak perlu berubah. Jangan mengandalkan subset tool sebagai satu-satunya kontrol akses.
4. Buat test fixture P&L/neraca, periode ambigu, nilai nol vs field hilang, penolakan satu cabang dan percobaan oleh pengguna non-Finance. Cocokkan hasil staging dengan laporan ERP pada tanggal dan scope yang sama, lalu rilis subset dengan regresi FastPrint. **Kompleksitas sedang untuk laporan, tinggi untuk analisis lintas perusahaan.** Hindari menjumlahkan persentase atau menamai penjumlahan per cabang sebagai konsolidasi akuntansi tanpa aturan eliminasi.

### Inventory — stok dan operasional

1. Pilot paling kecil adalah stok fisik satu SKU per gudang. Gunakan `get_stock_level`, `get_locations`, dan `get_warehouses` dari agent aktif. Untuk produk terpisah, buat `app/agents/inventory/agent.py`, pilih subset ini dan tambahkan `get_transfers` saat pengguna memerlukan histori transfer. Tool baca transfer tidak memberikan hak melakukan transfer.
2. Gunakan ulang schema, resolusi SKU/lokasi di `FastPrintConnectorV2._execute_one`, scope hook dan `format_stock_by_company`. Tempatkan aturan satuan atau definisi stok tersedia di domain Inventory setelah disetujui pemilik data. Jangan menyalin kamus cabang ke agent baru. [Connector ERP](../app/agents/fastprint_erp/connector.py) · [Formatter stok](../app/agents/fastprint_erp/formatters.py)
3. Terapkan preflight ERP yang sama untuk ID baru. Periksa otorisasi gudang di sumber jika perusahaan membedakan akses per gudang. Company yang valid sendiri belum membuktikan hak seluruh gudang. Semua request menggunakan company hasil resolusi dan user token. Perubahan core sama dengan Finance, tanpa kebutuhan graph atau vector DB baru.
4. Uji SKU tak ditemukan, stok tepat nol, nama gudang ambigu, salah cabang, dan satu cabang gagal dalam hasil gabungan. Bandingkan dengan snapshot ERP pada waktu sama. Jalankan replay pertanyaan Finance sebelum rollout bersama. **Kompleksitas rendah untuk subset baca satu cabang, sedang untuk multi-cabang.** Risiko implementasi terbesar ialah mengubah lookup yang gagal menjadi stok nol atau melaporkan hasil parsial sebagai stok seluruh perusahaan.

## 5. Kompleksitas dan utang teknis

| Keputusan | Bukti dan konsekuensi |
|---|---|
| Pertahankan graph, kontrak kecil dan formatter domain | Native tool-calling, validasi argumen dan formatter deterministik sudah melayani kebutuhan nyata. Mengganti LangGraph berarti membangun ulang streaming, state dan checkpoint tanpa manfaat bisnis terukur. |
| Satukan kepemilikan deklarasi tool secara bertahap | Schema domain dan pemetaan tool ada di plugin. Kartu permission, deskripsi dan sample query ada di service katalog sekitar 1.559 baris. Adapter mengubah kartu itu lagi menjadi `ToolDefinition`. Satu perubahan tool sebaiknya memiliki satu deklarasi bisnis yang dapat diperiksa terhadap connector. [Schema](../app/agents/fastprint_erp/schemas.py) · [Katalog](../app/services/tool_registry_service.py) |
| Sederhanakan jalur registrasi | `ConnectorRegistry` global di `app/connectors` dan `AgentConnectorRegistry` per spec punya tujuan berbeda. Chat aktif memakai yang kedua. Panduan agent baru cukup mengajarkan jalur per-spec. Inventarisasi pemakai registry global sebelum deprecate. [Registry global](../app/connectors/registry.py) · [Dispatch per-spec](../app/framework/connectors/registry.py) |
| Batasi kontrak implisit | `session_context`, `tool_context` dan `ui_metadata` berupa dict. Attachment hook mengharapkan company sudah ditetapkan hook sebelumnya. Pre-hook inspeksi PDF juga memanggil connector langsung. Dokumentasikan kunci, urutan dan otorisasi pada jalur ini. Gunakan tipe untuk field akses yang dipakai bersama bila pilot membutuhkannya. |
| Pensiunkan alias dan opsi setelah ada bukti tak dipakai | `app/schemas/tools.py` dan `app/services/django_client.py` adalah shim melalui `sys.modules`. Contoh mismatch nyata ialah `ENABLE_RAG` dilaporkan readiness, sementara spec FastPrint memasang `enable_rag=True`. Selaraskan perilaku dan status lebih dahulu, lalu hapus alias hanya setelah seluruh pemanggil bermigrasi. |
| Kendalikan dependency dan optimasi | `requirements.txt` menetapkan batas bawah library, termasuk integrasi beberapa provider, pgvector, asyncpg dan driver checkpoint. Kunci versi yang diuji untuk image. Ukur manfaat ranking hybrid terhadap ranking leksikal pada katalog aktual. Pertahankan masing-masing driver selama masih ada jalur aktif yang memerlukannya. Hindari menambah cache graph global karena graph menangkap query, context, model dan deduplikasi per request. [Dependencies](../requirements.txt) · [Engine](../app/framework/graph/engine.py) |

## 6. Pilihan arsitektur

| Pilihan | Manfaat bisnis | Risiko dan biaya pemeliharaan | Usaha migrasi / kapan tepat |
|---|---|---|---|
| Pertahankan apa adanya | Fitur ERP bisa terus dikirim dengan gangguan terkecil. | Rendah dalam jangka pendek, bertambah bila cabang khusus di gateway dan kontrak implisit disalin. | Hampir nol. Cocok selama hanya FastPrint yang aktif, dengan perbaikan P0. |
| **Aplikasi modular dengan runtime internal** | Finance dan Inventory berbagi sumber kebenaran, HR bisa diuji lewat spec sendiri. Satu jalur deploy dan regresi. | Sedang. Perubahan runtime dan release tetap berdampak ke seluruh agent. | Rendah–sedang secara bertahap. Paling sesuai dengan satu layanan dan satu konsumen produksi yang terlihat di repo. |
| Framework internal reusable | Tim independen dapat memilih release runtime dan memiliki deployment masing-masing. | Tinggi. Perlu API stabil, kompatibilitas, distribusi paket, ownership incident, migrasi state dan support beberapa versi. | Tinggi. Layak bila ada konsumen independen dengan kebutuhan rilis yang tak terpenuhi aplikasi bersama. |
| Shared library kecil | Dua layanan dapat berbagi validasi scope atau kontrak tool yang telah stabil. | Sedang. Ada version skew dan biaya patch untuk konsumen. | Sedang. Ekstrak bagian yang sama saat layanan kedua benar-benar membutuhkannya. |
| Starter template | Developer mendapat contoh agent minimal dengan fake connector dan test akses. | Rendah sebagai contoh dalam repo. Salinan aplikasi penuh akan menyebarkan bug dan menghasilkan fork kebijakan akses. | Rendah. Gunakan contoh lokal untuk onboarding, pertahankan runtime dan kebijakan akses di satu tempat. |

## 7. Target yang direkomendasikan

```mermaid
flowchart TD
    BFF[BFF dengan identitas dan grants terverifikasi] --> API[FastAPI dan pemilihan agent]
    API --> GATE[Periksa akses agent dan scope data]
    GATE --> R[Runtime tiga node yang sudah ada]
    R --> ERP[Modul FastPrint ERP]
    R --> HR[Modul HR pilot]
    ERP --> FIN[Tool dan formatter Finance]
    ERP --> INV[Tool dan formatter Inventory]
    FIN --> DJ[Connector FastPrint dan Django berizin pengguna]
    INV --> DJ
    HR --> POL[Dokumen kebijakan sesuai audiens]
    HR -. fase personal .-> HRIS[HRIS dengan scope karyawan]
    R <--> CP[(Checkpoint sesuai kebijakan data)]
    R --> OBS[Event teredaksi dan metrik per agent]
```

Ini pembagian tanggung jawab di dalam satu deployment. Gunakan fungsi dan spec yang sudah ada. BFF menyediakan identitas, gateway memeriksa hak memilih agent, domain menyelesaikan scope bisnis, dan sumber data menegakkan hak akses setiap pembacaan. Izin menentukan data yang bisa masuk model maupun checkpoint. Aplikasi dapat terus memakai ID `fastprint_erp` untuk Finance dan Inventory. ID khusus bernilai jika pemilik, audiens, atau daftar tool memang berbeda. Runtime tetap menyediakan validasi, batas iterasi, checkpoint dan guard untuk persetujuan eksplisit manusia sebelum operasi tulis.

## 8. Maintainability tim dan onboarding minimum

| Tugas developer baru | Kesiapan saat ini | Pengetahuan yang perlu dipindahkan dari maintainer |
|---|---|---|
| Menelusuri satu request | Cukup untuk jalur normal | Ikuti gateway → spec → pre-hook → model → connector → post-hook. Tandai inspeksi lampiran, respons deterministik dan error parsial sebagai cabang yang perlu dicoba. |
| Menambah agent | Bisa di level engine, self-service melalui HTTP belum terbukti | Pemilihan spec, izin pemanggil, kontrak metadata yang diserialisasi `ChatResponse` dan kapan history dipulihkan dari checkpoint. |
| Menambah tool dan business logic | Bisa dengan pendampingan domain | Bedakan schema, kartu katalog, map domain, lookup internal dan renderer. Semuanya harus mengenali nama serta semantik bisnis yang sama. |
| Debugging | Bisa melihat node, waktu dan tool | Hubungkan request ID dengan scope efektif, hasil kosong, penolakan akses, fallback model dan data upstream yang gagal. Jangan simpan token atau isi rekening untuk melacak insiden. |
| Menjalankan testing | Suite unittest dan CI tersedia | Bedakan test kontrak lokal, replay dengan mock, dan smoke staging yang berizin. Satu test engine sukses belum membuktikan dispatch ERP. |
| Deployment | Ada Docker, Compose dan jalur systemd | Workflow menunggu lint dan test, lalu VPS menarik branch dan membangun ulang. Compose diturunkan sebelum build, deploy memeriksa `/health`. Ajarkan pemulihan versi, konfigurasi checkpoint dan pemeriksaan dependency. [Deploy](../scripts/deploy.sh) |
| Memperbaiki bug tanpa regresi agent lain | Perubahan domain bisa diisolasi sebagian | Perubahan engine, model, scope, katalog dan formatter bersama membutuhkan regresi lintas agent. Tambahkan kontrak agent kedua dan test HTTP selain demo engine. |

**Panduan minimum yang disarankan.** Perbarui [peta arsitektur](ARCHITECTURE_MAP.md) dengan satu trace chat dan satu trace PDF. Tambahkan satu panduan singkat dari checkout → konfigurasi test → agent demo → request HTTP → regression suite → deploy staging dan rollback. Sertakan perintah lokal `.venv\Scripts\python.exe -m unittest tests.v2.test_reference_agent_litmus` dan `.venv\Scripts\python.exe -m unittest discover tests`, serta contoh hasil yang perlu diperiksa. Peta yang ada membantu navigasi, tetapi beberapa tautannya memakai path absolut mesin developer.

**Kontrak minimum per agent.** Catat owner, ID, audiens, tool dan mode baca/tulis, sumber identitas/company, hasil sukses/kosong/parsial/ditolak, sumber angka, data yang boleh masuk prompt/checkpoint, dan satu fixture untuk setiap kondisi material. Standar review mewajibkan bukti scope di request keluar, konfirmasi manusia untuk write, serta kesetaraan semantik chat dan stream. Ukur onboarding dengan meminta developer selain pembuat menjalankan tugas tersebut dan mencatat langkah yang terpaksa ditanyakan.

## 9. Roadmap prioritas

Estimasi kasar menghitung pekerjaan satu engineer yang mengenal repo. **S** sekitar 1–3 hari kerja, **M** 4–10 hari, **L** lebih dari 10 hari. Waktu menunggu pemilik ERP/HR, tenant staging dan persetujuan akses berada di luar estimasi. Risiko pada tabel adalah risiko pelaksanaan perubahan.

| Prioritas dan masalah | Bukti | Solusi dan manfaat | Usaha / risiko perubahan | Kriteria penerimaan |
|---|---|---|---|---|
| **P0 · Hak akses baca sensitif** | `ScopedToolRetriever.eligible` membedakan roles absen dan daftar kosong. `KnowledgeSearch.execute` menerima company positif saat grants absen dan dapat langsung membaca DB. Hook PDF punya jalur dispatch tersendiri. | Pastikan identitas dan grant berasal dari otoritas tepercaya untuk semua jalur baca sensitif. Audit akses dokumen bersama sebelum ingest HR. Mempertahankan batas data saat agent bertambah. | M / klien lama tanpa grant dapat ditolak, koordinasikan kontrak BFF. | Test HTTP dan SSE dengan role/grant hilang, kosong, valid, salah company dan role dicabut. Untuk kasus ditolak, tidak ada pembacaan data sensitif dari DB/connector. Uji inspeksi PDF dan fallback. |
| **P0 · Integritas angka dan label cabang** | `_aggregate_top_products` dan `_append_top_products_block` memakai nol untuk nilai qty/omzet yang tidak dapat diurai. `_scope_title` memberi label “Semua Cabang” bila jumlah target lebih dari tiga. | Gunakan status data tidak lengkap dan tampilkan cakupan aktual. Pertahankan nol ERP yang sah. Pengguna dapat membedakan tidak ada nilai, nol, dan total parsial. | S–M / angka dan label pada laporan lama dapat berubah. | Fixture nilai hilang, rusak, nol valid, empat cabang terpilih, dan cabang gagal. Tidak ada total lengkap tanpa komponen valid atau label seluruh cabang tanpa bukti scope. |
| **P1 · Perilaku scope dan konfigurasi tersebar** | Preflight di gateway khusus `fastprint_erp`, hook menyelesaikan ulang scope dengan konteks sesi. Flag RAG dan spec dapat berbeda. | Pakai kembali pemeriksaan ERP untuk spec yang mengakses ERP. Tentukan konfigurasi efektif di composition root, sertakan pada readiness. Mengurangi variasi antar-ID. | M / regresi cabang sticky dan fallback dokumen. | Uji dua ID agent ERP, pergantian cabang dan RAG on/off melalui dua endpoint. Status readiness sesuai tool yang benar-benar tersedia. |
| **P1 · Katalog dan onboarding** | Schema, kartu dan map tersebar. Demo Helpdesk menguji engine langsung. | Tetapkan pemilik katalog, periksa referensi saat registrasi, beri satu contoh agent baca dari HTTP hingga fake connector. Mengurangi trial-and-error. | M / duplikasi sementara selama migrasi konsumen lama. | Connector salah terdeteksi sebelum trafik. Developer kedua menambah satu tool tanpa mengubah engine dan menunjukkan test akses negatif. |
| **P1 · Rilis sulit direproduksi** | Dependency berbatas bawah. Workflow deploy menarik kepala branch. Compose melakukan down sebelum build dan memeriksa liveness. | Rilis versi dependency dan artefak yang sudah dites, catat revision, bangun sebelum menghentikan layanan, beri smoke read-only serta prosedur rollback. Memperpendek pemulihan. | M / perlu penyesuaian VPS dan secrets staging. | Staging dapat menunjukkan SHA yang diuji, smoke mendeteksi dependency wajib tak tersedia, dan rollback ke artefak sebelumnya berhasil dipraktikkan. |
| **P2 · Belum ada konsumen independen teruji** | Hanya FastPrint terdaftar. Demo Helpdesk memakai mock. | Jalankan pilot HR kebijakan dengan owner berbeda sesudah P0. Gunakan daftar pertanyaan, kutipan sumber dan matriks hak dokumen yang disetujui HR. | M untuk kebijakan umum, L untuk data personal / scope HR dapat membesar. | Pemilik HR menerima jawaban pada set evaluasi, isolasi data lulus, dan developer kedua mengoperasikan pilot serta menangani satu simulasi insiden tanpa bantuan pembuat awal. |
| **P2 · Biaya dan penyebab kegagalan belum terukur** | Header menghitung invocation model. Replay benchmark merangkum p50/p95. Hasil tool bisa besar dan exception dispatch digeneralisasi. | Ukur token dari provider bila tersedia, fallback, waktu per tool, ukuran payload dan kualitas jawaban pada corpus yang sama. Beri kategori error dan request ID teredaksi. | M / logging berlebihan dapat menyimpan data pribadi. | Tim dapat menelusuri satu request gagal, membandingkan ranking leksikal/hybrid serta melaporkan biaya dan p95 per skenario dengan kualitas yang dinilai. |
| **P3 · Scale-out dan distribusi runtime** | Saver Postgres tersedia, lock thread dan kuota bersifat lokal. Belum ada paket runtime berversi dalam `pyproject.toml`. | Saat target beban atau jadwal rilis menuntutnya, uji dua worker. Ekstrak library kecil setelah ada pemilik dan dua konsumen dengan kontrak stabil. | L / koordinasi lintas proses dan kompatibilitas checkpoint. | Uji turn bersamaan, restart dan kuota lintas worker memenuhi target yang disepakati. Untuk ekstraksi, dua konsumen dapat upgrade dan rollback secara independen dengan contract test. |

## 10. Putusan akhir

**Not Ready sebagai framework internal lintas tim. Conditionally Ready sebagai aplikasi AI Agent ERP modular.** Repo ini cukup matang untuk melanjutkan pengembangan ERP dan menguji satu domain baru secara terkendali. Sebelum memperluas akses ke Finance atau HR, tutup temuan P0 tentang izin baca, kelengkapan angka dan label cakupan. Tinjau kembali keputusan framework ketika developer kedua telah mengirim serta mengoperasikan agent dengan kebijakan data berbeda, dan ada kebutuhan nyata untuk merilis runtime secara independen.

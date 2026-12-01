# Onboarding dan Kontrak Agent

## Mulai di checkout lokal

1. Pasang dependensi Python 3.11 dari `requirements.txt` ke virtualenv repo.
2. Jalankan contoh Helpdesk dengan connector dan model tiruan. Tes mencakup dua identitas, company yang tidak diizinkan, role yang kurang, serta isolasi thread melalui chat dan SSE.

   ```bash
   .venv/bin/python -m unittest tests.v2.test_reference_agent_litmus tests.v2.test_reference_agent_http
   ```

   Di Windows, gunakan `.venv\Scripts\python.exe`. Implementasi contoh ada di [test_reference_agent_http.py](../tests/v2/test_reference_agent_http.py).

3. Tambahkan plugin dengan `AgentSpec` melalui [composition root](../app/bootstrap.py) jika agent akan tersedia di runtime. Mulai dengan satu tool baca dan catat kontraknya di PR.
4. Uji `POST /api/v1/chat` dan `POST /api/v1/chat/stream` dengan `agent_id` yang sama. Dalam staging, kirim request melalui BFF agar identitas, company grant, dan role berasal dari sesi tepercaya.
5. Sebelum rilis, jalankan suite penuh dan Ruff. Ikuti [checklist staging dan rollback](../RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md#gate-2--setelah-step-14-seluruh-p1-selesai) serta prosedur deploy yang disepakati tim.

## Kontrak Minimum per Agent

| Bagian | Keputusan yang perlu dicatat |
|---|---|
| Identitas | `agent_id` unik dan pemilik domain. |
| Akses | Sumber identitas dan grants, peran di `required_roles` (salah satu role atau `admin` dari BFF terverifikasi), serta cakupan `preflight_hooks`. Agent tanpa hook memerlukan grant terverifikasi untuk seluruh company ID yang diteruskan. Gunakan `allow_unscoped_access=True` hanya untuk agent yang memang boleh diakses tanpa company grant. Aturan role tetap berlaku. |
| Tool | Nama, Pydantic schema, connector terdaftar, izin baca, serta daftar tool yang didukung connector. Set `is_write=True` untuk perubahan data dan wajibkan `ApprovalHook` dengan konfirmasi manusia. |
| Konteks | Kunci `UserContext` dari request, `SessionContext` yang disimpan, dan `UIMetadata` yang dikirim ke BFF. |
| Respons | Sumber nilai, perilaku jika field tidak tersedia, serta formatter deterministik bila laporan memerlukannya. |
| Tes | Satu panggilan tool yang sah, satu percobaan tanpa grant atau role, dan kesetaraan hasil chat dan SSE. |

## Runbook Eksekusi Checkpoint Gate 1–3 di Staging

Gunakan SHA penuh yang lulus CI (`TESTED_SHA`) dan URL staging yang disediakan tim. Ambil kredensial dari penyimpanan rahasia staging. Simpan bukti uji di lokasi internal yang aksesnya terbatas.

### Gate 1 · Otorisasi BFF dan angka ERP

| Akun staging non-superuser | Skenario melalui chat dan SSE | Bukti yang dicatat |
|---|---|---|
| Finance dengan grant multi-cabang | Baca P&L dan Neraca untuk cabang yang diizinkan. Ulangi dengan satu cabang di luar grant. | Request yang diizinkan mengembalikan cakupan sesuai grant. Request di luar grant ditolak sebelum ekspor data. |
| Non-Finance dengan grant satu cabang | Baca Top Products dan Stok pada cabang sendiri, lalu minta laporan Finance dan perluas permintaan ke cabang di luar grant. | Bacaan sah diterima. Akses Finance dan perluasan cakupan ditolak. |

Gunakan URL chat dan SSE yang disediakan BFF (`BFF_CHAT_URL`, `BFF_SSE_URL`). Ulangi blok berikut untuk setiap kombinasi akun dan fixture. `BFF_SESSION_CONFIG` menunjuk ke file konfigurasi curl dengan autentikasi sesi BFF akun uji. `BFF_CASE_JSON` berisi input kasus dalam format kontrak BFF.

```bash
curl --silent --show-error --include --config "$BFF_SESSION_CONFIG" \
  -H 'Content-Type: application/json' --data-binary "@$BFF_CASE_JSON" "$BFF_CHAT_URL"
curl --silent --show-error --no-buffer --include --config "$BFF_SESSION_CONFIG" \
  -H 'Content-Type: application/json' --data-binary "@$BFF_CASE_JSON" "$BFF_SSE_URL"
```

Bandingkan empat laporan dengan snapshot ERP pada waktu, cakupan, filter, mata uang, dan unit yang sama. Catat nilai nol sah, field yang tampil `—`, total yang ditahan saat data parsial, dan label cakupan ketika memilih empat cabang. Catat SHA, waktu, `request_id`, dan status masing-masing transport.

### Gate 2 · Onboarding dan siklus rilis

1. Developer kedua menambahkan satu tool baca dengan schema, connector, dan tes akses negatif. Jalankan contoh dan checklist PR di halaman ini, lalu catat apakah developer dapat menyelesaikannya dan bagian panduan yang perlu diperjelas.
2. Di VPS staging, deploy SHA hasil CI, jalankan smoke dari checkout dengan skrip terbaru, dan periksa SHA serta readiness. Isi `SMOKE_SERVICE_KEY` dari secret staging. Isi `SMOKE_READ_QUERY`, `SMOKE_USER_TOKEN`, `SMOKE_COMPANY_ID`, dan `SMOKE_USER_ROLES` untuk memeriksa laporan deterministik di kedua transport. Pilih fixture dengan hasil stabil selama dua request. Smoke membandingkan status verifikasi, cakupan, dan jawaban.

   ```bash
   APP_GIT_SHA="$TESTED_SHA" bash "$APP_DIR/scripts/deploy.sh" "$APP_DIR"
   .venv/bin/python scripts/smoke_staging.py "$STAGING_URL" "$TESTED_SHA" --check-metrics
   ```

3. Jalankan latihan rollback pada jendela perubahan yang disepakati. Rekam HTTP `200` readiness dan `revision` yang cocok dengan `.previous_sha`. Deploy ulang SHA uji dan ulangi smoke bila Gate 3 akan mengukur rilis baru.

   ```bash
   bash "$APP_DIR/scripts/rollback.sh" "$APP_DIR"
   curl --fail --silent --show-error "$STAGING_URL/health"
   curl --fail --silent --show-error "$STAGING_URL/health/ready"
   ```

### Gate 3 · Benchmark, metrik, dan penelusuran error

1. Jalankan replay dengan `AUDIT_USER_TOKEN` dan `AUDIT_INTERNAL_SERVICE_KEY` dari staging. Isi `STAGING_COMPANY_ID` dan `STAGING_ROLE` sesuai grant akun benchmark. Tambahkan company ID lain hanya jika akun memiliki grant yang cocok.

   ```bash
   .venv/bin/python scripts/benchmark_v2_audit.py --v2-url "$STAGING_URL" \
     --authorized-company-ids "$STAGING_COMPANY_ID" --role "$STAGING_ROLE" --delay 1
   ```

2. Jalankan evaluasi dari environment yang dapat mengakses PGVector dan provider embedding staging. Pastikan `VECTOR_DB_URL`, `DYNAMIC_TOOL_RETRIEVAL_ENABLED=true`, dan kredensial embedding tersedia. Catat `Recall@10`, MRR, p50/p95, dan apakah pencarian hybrid berhasil memakai PGVector atau beralih ke fallback.

   ```bash
   .venv/bin/python scripts/eval_tool_ranking.py --mode compare
   printf 'header = "X-Internal-Service-Key: %s"\n' "$SMOKE_SERVICE_KEY" | \
     curl --fail --silent --show-error --config - "$STAGING_URL/metrics"
   ```

3. Simulasikan satu respons gagal menggunakan fixture tool baca staging. Simpan `X-Request-ID` dari respons sebagai `TRACE_REQUEST_ID`. Cari event `tool_execution` dan `chat_request` dengan ID yang sama dan cocokkan `error_category` dengan kegagalan fixture. Periksa bahwa artefak penelusuran bebas kredensial dan isi laporan.

   ```bash
   docker logs --since 15m erp-ai-orchestrator 2>&1 | grep -F -- "$TRACE_REQUEST_ID"
   ```

Catat token aktual dan p50/p95 per skenario dari benchmark. Ambil ukuran payload mentah dari log `chat_request` dan penghematan byte dari `/metrics`. `ttft_ms` mengukur waktu hingga chunk pertama provider pada SSE. Giliran dengan schema tool menahan teks hingga keputusan tool call tersedia. Giliran tanpa schema tool dapat menerbitkan token secara langsung.

## Checklist PR

- [ ] Tool memiliki schema valid dan connector terdaftar.
- [ ] Connector memakai company yang diselesaikan server dan menghormati company grants.
- [ ] Role yang hilang atau kosong memblokir tool yang dilindungi.
- [ ] Data yang hilang tetap dibedakan dari nol ERP, termasuk pada hasil parsial.
- [ ] Thread terisolasi per identitas, dan metadata publik tidak mengandung token atau path lampiran.
- [ ] Runtime menjaga batas impor framework. Kedua transport sudah diuji.

Lihat [Architecture & Trace Map](ARCHITECTURE_MAP.md) untuk alur chat dan PDF.

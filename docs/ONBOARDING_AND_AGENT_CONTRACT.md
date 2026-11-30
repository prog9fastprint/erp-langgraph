# Onboarding dan Kontrak Agent

## Mulai di checkout lokal

1. Pasang dependensi Python 3.11 dari `requirements.txt` ke virtualenv repo.
2. Jalankan contoh Helpdesk dengan connector dan model tiruan. Tes mencakup dua identitas, company yang tidak diizinkan, role yang kurang, serta isolasi thread melalui chat dan SSE.

   ```bash
   .venv/bin/python -m unittest tests.v2.test_reference_agent_litmus tests.v2.test_reference_agent_http
   ```

   Di Windows, gunakan `.venv\Scripts\python.exe`. Implementasi contoh ada di [test_reference_agent_http.py](../tests/v2/test_reference_agent_http.py).

3. Tambahkan plugin dengan `AgentSpec` pada composition root jika agent akan tersedia di runtime. Mulai dengan satu tool baca dan catat kontraknya di PR.
4. Uji `POST /api/v1/chat` dan `POST /api/v1/chat/stream` dengan `agent_id` yang sama. Dalam staging, kirim request melalui BFF agar identitas, company grant, dan role berasal dari sesi tepercaya.
5. Sebelum rilis, jalankan suite penuh dan Ruff. Ikuti [checklist staging dan rollback](../RENCANA_PERBAIKAN_ARSITEKTUR_AGENT.md#gate-2--setelah-step-14-seluruh-p1-selesai) serta prosedur deploy yang disepakati tim.

## Kontrak Minimum per Agent

| Bagian | Keputusan yang perlu dicatat |
|---|---|
| Identitas | `agent_id` unik dan pemilik domain. |
| Akses | Sumber identitas, company grant, role, dan kondisi `PreflightHook` mengembalikan 403. |
| Tool | Nama, Pydantic schema, connector terdaftar, izin baca, serta daftar tool yang didukung connector. Set `is_write=True` untuk perubahan data dan wajibkan `ApprovalHook` dengan konfirmasi manusia. |
| Konteks | Kunci `UserContext` dari request, `SessionContext` yang disimpan, dan `UIMetadata` yang dikirim ke BFF. |
| Respons | Sumber nilai, perilaku jika field tidak tersedia, serta formatter deterministik bila laporan memerlukannya. |
| Tes | Satu panggilan tool yang sah, satu percobaan tanpa grant atau role, dan kesetaraan hasil chat dan SSE. |

## Deploy dan rollback di staging

Workflow deploy meneruskan SHA yang lulus CI ke VPS. Compose membangun image sebelum mengganti container. Setelah deploy, jalankan smoke terhadap URL orchestrator dengan SHA yang sama dan `SMOKE_SERVICE_KEY` dari konfigurasi staging. Smoke mengharapkan `REQUIRE_SERVICE_KEY` dan aturan token pengguna aktif.

```bash
.venv/bin/python scripts/smoke_staging.py "$STAGING_URL" "$TESTED_SHA"
```

Untuk menyertakan satu query baca, tetapkan `SMOKE_READ_QUERY`, `SMOKE_USER_TOKEN`, `SMOKE_COMPANY_ID`, serta `SMOKE_USER_ROLES` sesuai scope akun staging. Smoke melaporkan status pemeriksaan tanpa mencetak hasil query.

Saat latihan rollback di VPS staging, jalankan `bash scripts/rollback.sh "$APP_DIR"` dari checkout deployment. Skrip memulihkan image sebelumnya dan memeriksa liveness serta readiness. Catat SHA dan hasilnya di tracker Gate 2.

## Checklist PR

- [ ] Tool memiliki schema valid dan connector terdaftar.
- [ ] Connector memakai company yang diselesaikan server dan menghormati company grants.
- [ ] Role yang hilang atau kosong memblokir tool yang dilindungi.
- [ ] Data yang hilang tetap dibedakan dari nol ERP, termasuk pada hasil parsial.
- [ ] Thread terisolasi per identitas, dan metadata publik tidak mengandung token atau path lampiran.
- [ ] Runtime menjaga batas impor framework. Kedua transport sudah diuji.

Lihat [Architecture & Trace Map](ARCHITECTURE_MAP.md) untuk alur chat dan PDF.

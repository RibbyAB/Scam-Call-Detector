# Audit aplikasi terhadap brief Final Project COMP6822001

Tanggal audit: 17 Desember 2026. Status: (OK) terpenuhi di kode, (TIM) harus dikerjakan/diisi tim.

| Requirement brief | Status | Bukti di repositori |
|---|---|---|
| Input audio continuous/streaming | OK | `src/realtime/live_audio.py`: sounddevice mengirim potongan 0,1 dtk ke antrean selama mikrofon aktif |
| Inference selama speech berlangsung | OK | `StreamingASR` mentranskripsi ulang buffer ucapan tiap ~1 dtk (partial), final setelah jeda 0,8 dtk |
| Partial / updated transcription | OK | Panel transkrip: teks final + teks sementara (miring) yang terus diperbarui; `tests/test_live_audio.py::test_partial_transcript_appears_while_user_is_still_speaking` |
| Tidak butuh rekaman lengkap sebelum transkripsi | OK | Tidak ada alur Stop -> proses; teks muncul saat bicara (tes di atas: partial muncul < 6 dtk audio) |
| Local ASR, tanpa external Speech API | OK | Faster-Whisper (CTranslate2, CPU int8). Audit grep: tidak ada pemanggilan API speech eksternal. `groq` hanya di `src/data/generate_synthetic.py` (opsional, pembuat teks sintetis, bukan ASR) |
| Tampilan status & latency | OK | Badge Listening / Processing, metrik Latency terakhir & rata-rata (detik), RTF, jumlah pembaruan, durasi |
| Bukti latency | OK | Log per sesi `reports/live_sessions/sesi_*.csv` + tombol unduh; `scripts/evaluate_asr.py` |
| Model tidak dimuat ulang | OK | `@st.cache_resource` per ukuran model (`load_whisper`, `load_scorer`) |
| Baseline + kondisi eksperimen | OK (skrip) / TIM (jalankan) | `scripts/evaluate_asr.py --conditions clean,noise10,fast` |
| WER = (S+D+I)/N, latency, RTF | OK (skrip) / TIM (jalankan) | `reports/asr_eval/<model>/summary.csv` dan `summary.md` |
| Error analysis Reference vs Output | OK (skrip) / TIM (jalankan) | `errors.csv`, contoh per kondisi di `summary.md` |
| Uji deteksi (normal, penipuan, ambigu, input kosong) | OK | `scripts/evaluate_detection.py`, `tests/test_detection.py` |
| User testing >= 5 target user nyata | TIM | Belum dilakukan. Wajib data asli; dilarang data fiktif (brief 21.6-21.7) |
| AI Usage Log + deklarasi | TIM | `docs/AI_USAGE_LOG.md`: kolom Student Verification masih "(isi)" |
| Acuan WER berupa ucapan asli | TIM | Isi `data/raw/manual/spoken_reference.csv` kolom `spoken_text` |

## Bug yang diperbaiki saat audit
- Angka sangat panjang (nomor HP/rekening) membuat `norm()` crash (`OverflowError`) dan menghentikan sesi mikrofon.
- Teks kosong/emoji/tanda baca tetap diberi vonis; sekarang `BELUM_CUKUP` tanpa error.
- `tests/test_streaming_engine.py` tertimpa isi file tes lain pada commit 216c058 sehingga 13 tes VAD hilang dan
  seluruh test suite gagal dijalankan; dipulihkan, isi yang menimpa disimpan sebagai `tests/test_realtime_fixes.py`.

# Panduan Testing (real-time Scam Call Detector)

Semua perintah dijalankan dari folder root project.

## 0. Persiapan (sekali)
    pip install -r requirements.txt -r requirements-realtime.txt
    python src/models/improved_baseline.py      # membuat models/scam_text_model.joblib (folder models/ tidak ikut git)
    python -m pytest tests -q                   # 12 tes logika, +/- 1 menit (DummyBackend, bukan ASR sungguhan)

Tanpa langkah kedua, aplikasi menampilkan "Deteksi penipuan NONAKTIF" dan skor di log ditulis `n/a`.

## 1. Isi acuan WER dengan ucapan yang sebenarnya terucap
WER dihitung terhadap `data/raw/manual/spoken_reference.csv`, kolom `spoken_text`. Dengarkan rekaman dan ketik
persis apa yang diucapkan (termasuk kata tambahan/ubahan dari skrip). Kolom `script_text` hanya sebagai bantuan.
Rekaman yang dipakai `--limit 12`: 001, 002, 003, 016, 017, 018, 031, 032, 033, 046, 047, 048.
Baris yang kosong memakai skrip sebagai acuan, dan program menampilkan peringatan; WER-nya jadi terlalu tinggi.
Jangan menyalin hasil ASR sebagai acuan (itu membuat WER tampak bagus secara palsu).

## 2. Eksperimen teknis (WER / latency / RTF)
Tiap konfigurasi menyimpan hasil di `reports/<tag>/` (tidak saling menimpa) beserta `run_config.json`.

    # utama: baseline + kondisi eksperimen
    python src/eval/streaming_eval.py --model small --limit 12 --conditions clean,phone,noise20,noise10,noise5,phone_noise10

    # pembanding responsivitas
    python src/eval/streaming_eval.py --model base  --limit 12 --conditions clean,phone,noise10
    python src/eval/streaming_eval.py --model small --max-utt 8 --limit 12 --conditions clean,phone,noise10

Kolom penting di `streaming_eval_summary.csv`: WER, CER, latency_mean/median/p95, pct_latency_le_2s,
first_word_s, RTF_stream (< 1 = sanggup real-time), ref_spoken_files (berapa rekaman memakai acuan ucapan asli).

## 3. Uji live dan user testing
    python app/realtime_app.py --list-devices
    python app/realtime_app.py --model small --user U1       # log: reports/session_log_U1_*.csv

Di jendela aplikasi: pilih mikrofon dari dropdown, klik "Tes mikrofon (3 dtk)" dan bicara; bar "Level suara" harus
bergerak. Jika muncul "belum ada suara terdengar", ganti mikrofon (di Windows biasanya yang berlabel MME / Microphone
Array) atau naikkan volume input Windows. Pilihan ini terkunci selama merekam.
Label latency/RTF berubah merah bila latency > 3 dtk atau RTF > 1 (model tertinggal dari suara).
Satu responden = satu kode (U1..U5+). Hasil kuesioner/wawancara harus dari orang sungguhan.

## Yang berubah pada versi ini
- `streaming_asr.py`: lantai noise kini = energi terendah dalam 5 dtk terakhir. Sebelumnya hanya boleh naik 0,2% per
  0,1 dtk, sehingga mikrofon/ruangan yang lebih keras dari batas awal dianggap "ucapan terus-menerus" dan ucapan baru
  ditutup paksa di 15 dtk (latency membengkak). `rel_threshold` 3.0 -> 2.5 (3.0 membuang ucapan pada SNR ~5 dB).
  `DummyBackend(rtf=...)` meniru model yang makin lambat untuk buffer panjang.
- `streaming_eval.py`: hasil per konfigurasi di `reports/<tag>/`, acuan WER dari `spoken_reference.csv` + peringatan,
  metrik latency median dan persentase <= 2 dtk, `run_config.json`.
- `realtime_app.py`: dropdown pilihan mikrofon, tombol tes mikrofon, bar level suara; status deteksi nonaktif terlihat jelas, `--user`, log memuat user/model/beam/interval/max_utt,
  peringatan model tertinggal.
- `tests/`: tes regresi segmentasi untuk berbagai gain mikrofon dan noise (sebelumnya tidak ada).

## Batas yang masih ada (tulis jujur di laporan)
- Perbaikan VAD diuji dengan sinyal SINTETIS mirip ucapan, bukan rekaman asli. Konfirmasi lewat eksperimen di atas.
- VAD berbasis energi: ucapan datar tanpa jeda > 5 dtk bisa dianggap noise; SNR < 5 dB tidak andal.
  Kalau ini muncul di rekaman asli, langkah berikutnya adalah VAD Silero (sudah tersedia di faster-whisper).
- Hasil lama di `reports/base`, `reports/small_*` dibuat dengan mesin VAD versi lama; jalankan ulang untuk laporan.
- Transkrip CS bank ASLI yang mengingatkan "jangan beri OTP" dinilai WASPADA (skor ~0,54): kasus sulit untuk model teks.
- Tampilan GUI (Tkinter) belum bisa saya jalankan di lingkungan ini; logikanya (pilihan device, level, log) diuji dengan tkinter dan sounddevice tiruan. Tata letak jendela perlu kamu lihat sendiri.

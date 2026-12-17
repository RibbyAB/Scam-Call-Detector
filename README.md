# Scam Call Detector

Deteksi telepon penipuan berbahasa Indonesia: audio -> Whisper -> model teks -> skor penipuan, jenis, dan tanda bahaya.

## Alur
1. Data nyata: skrip manual di `data/raw/manual/manual_calls.csv`, rekaman di `data/raw/audio/`,
   transkrip Whisper lewat `python src/data/audio_to_dataset.py`
2. Data sintetis (hanya untuk training):
   - `python src/data/build_extra_data.py` -> 49 skrip normal + 40 skrip penipuan (5 modus baru), ditulis tangan, tanpa API key
   - `python src/data/generate_synthetic.py` -> opsional, via Groq (butuh `GROQ_API_KEY`)
3. Gabung: `python src/data/merge_dataset.py` -> `data/processed/dataset_final.csv`
   (kolom `split`: `real` untuk evaluasi, `train_only` untuk sintetis; `group_id` mencegah kebocoran)
4. EDA & preprocessing: `notebooks/01`, `02`
5. Baseline TF-IDF: `notebooks/03`, `python src/models/improved_baseline.py`, latih model final: `python src/models/train_baseline.py`
6. IndoBERT: `python src/models/train_indobert.py --mode cv` lalu `--mode final` (notebook `04`)
7. Evaluasi tanpa kebocoran: `python src/models/evaluate.py` (notebook `05`)
8. Prediksi dari terminal: `python -m src.inference.predict "teks panggilan"` (tambahkan `--bert` untuk IndoBERT)
9. Demo: `streamlit run app/streamlit_app.py` (unggah audio, tempel teks, atau pakai mikrofon real-time)
10. Evaluasi ASR (WER, latency, RTF; baseline + noise + bicara cepat): `python scripts/evaluate_asr.py`
    (rekaman sendiri: `--manifest file.csv` berkolom `audio,reference`; hasil di `reports/asr_eval/<model>/`)
11. Uji skenario deteksi penipuan: `python scripts/evaluate_detection.py`; tes otomatis: `python -m pytest tests -q`
12. Diagnosis model yang benar-benar dimuat (path, versi, id2label, logits & softmax IndoBERT vs TF-IDF untuk 3 contoh):
    `python scripts/diagnose_models.py` (atau `python scripts/diagnose_models.py "kalimat lain"`)
13. Sebelum vs sesudah perbaikan + kalibrasi ambang: `python src/eval/detector_before_after.py`

## Lapisan aturan di atas model (src/models/risk_guard.py)
- Permintaan menyebutkan/mengirim OTP, PIN, kata sandi, CVV, atau "kode yang masuk" (tanpa negasi) -> minimal BAHAYA,
  apa pun skor model. Tidak berlaku untuk "tidak akan meminta OTP", "masukkan kode di aplikasi", kalimat cerita
  ("ada yang mengaku dari bank minta kode OTP"), atau "digit terakhir nomor telepon".
- Satu sinyal lemah (mengaku pihak resmi) tanpa permintaan data/tautan/aplikasi/transfer -> maksimal WASPADA.
- Modus "petugas bank" tidak dipakai bila teks tidak menyebut perbankan tetapi jelas menyebut domain lain (logistik, HRD).

## Setup
    python -m venv .venv
    .venv\Scripts\activate        (Windows)
    pip install -r requirements-dev.txt     (lokal: termasuk IndoBERT/torch, evaluasi, notebook, tes)
    pip install -r requirements.txt         (runtime saja; dipakai Streamlit Cloud)

Semua script dijalankan dari folder root project. Whisper butuh `ffmpeg`.

## Mikrofon real-time
Buka **Local URL** di browser, pilih tab **Mikrofon real-time**, pilih mikrofon dari daftar, lalu klik **Mulai**.
Audio dibaca langsung dari mikrofon komputer (sounddevice), dipotong per 0,1 detik, dan ditranskripsi secara streaming
oleh Faster-Whisper **lokal** (CPU, int8). Teks sementara (miring) diperbarui sekitar tiap 1 detik selama bicara, lalu
dikunci setelah jeda 0,8 detik. Panel metrik menampilkan status (Listening/Processing), latency, RTF, dan jumlah
pembaruan. Setiap sesi menyimpan log latency ke `reports/live_sessions/`.
Model Whisper diunduh sekali dari Hugging Face pada pemakaian pertama, lalu dimuat sekali per ukuran (`st.cache_resource`).
Pengaturan STT (lihat `src/realtime/asr_config.py`): CPU saja, model bawaan `small`, `compute_type=int8`, `beam_size=1`,
`vad_filter=True` (Silero VAD bawaan faster-whisper). Laptop lambat: `SCAM_ASR_MODEL=base`. GPU opsional: `ASR_DEVICE=cuda`.
Potongan hening tidak memicu inferensi; bila CPU tertinggal lebih dari 4 dtk, audio lama dilewati (ditandai "…") agar
transkrip selalu mengikuti suara terbaru. Bahasa dikunci `id`, initial_prompt
bertema telepon/perbankan, audio mikrofon dibuka di sample rate asli lalu di-resample ke 16 kHz (soxr) dan dinormalisasi
tanpa clipping. Streaming memakai sliding window + LocalAgreement: buffer dipotong di akhir kata yang sudah disepakati
dua hipotesis (overlap 0,5 dtk), sehingga kata panjang tidak terbelah.
Pemuatan model dicatat di terminal dengan awalan `[ASR jam]` (download, inisialisasi CTranslate2, warm-up, total, device
dan compute_type), lihat `src/realtime/model_loader.py`. Bila GPU diminta (`ASR_DEVICE=cuda`) tetapi gagal, aplikasi
otomatis memakai CPU int8.
Anti-halusinasi: `condition_on_previous_text=False`, `repetition_penalty=1.1`, `no_repeat_ngram_size=3`,
`compression_ratio_threshold=2.2`, `no_speech_threshold=0.6`, ditambah filter pengulangan
(`src/realtime/text_cleanup.py`) sebelum teks tampil, menjadi konteks, atau dinilai.
Log live bertimestamp di terminal: `[SESI]`, `[MIC]`, `[ASR]`, `[SCORE]`, `[BERT]`, `[WATCH]` (watchdog: Whisper macet,
mikrofon diam, penilai lambat). `LIVE_TRACE=0` mematikan, `LIVE_TRACE=2` menambah ringkasan audio tiap 2 dtk.
Thread CPU: Whisper memakai semua core kecuali satu (`ASR_CPU_THREADS`), IndoBERT 1-2 thread (`BERT_CPU_THREADS`), GPU
dipakai IndoBERT bila ada.
Mode Mendalam: IndoBERT berjalan di **proses terpisah** berprioritas rendah (`src/realtime/bert_worker.py`), dimulai
sekali lewat `st.cache_resource` saat mode dipilih; proses Streamlit tidak pernah mengimpor torch. Level suara, metrik
live, dan transkrip memakai jalur kode yang sama persis dengan mode Cepat; skor Mendalam dihitung di latar belakang
(tiap kalimat final atau maks. tiap 2,5 dtk) dan muncul begitu model siap.
Live di CPU: kualitas bawaan selalu `small`; `medium`/`large-v3-turbo` diberi peringatan karena tertinggal 4-8 dtk.
Bila CPU tertinggal > 4 dtk, audio lama dilewati mulai dari jeda antar-kata (bukan di tengah kata), dan hanya kata yang
sudah utuh yang dikunci.
Tidak ada layanan speech recognition eksternal yang dipanggil.
Jalankan `python src/models/train_baseline.py` untuk menyiapkan skor dan tanda bahaya.

## Deploy ke Streamlit Community Cloud
- Server cloud tidak punya mikrofon/PortAudio. Aplikasi mendeteksinya otomatis (tanpa pesan error) dan tab Mikrofon
  memakai **mikrofon browser lewat WebRTC** (`streamlit-webrtc`, `src/realtime/browser_audio.py`): transkrip tetap
  live, dengan mesin yang sama (Faster-Whisper + LocalAgreement + deteksi penipuan). Di bawahnya ada perekam cepat
  `st.audio_input` bila WebRTC tidak tersambung (mis. jaringan kantor memblokir UDP; tambahkan server TURN bila perlu).
- Hemat memori (RAM ~1 GB) otomatis di cloud (`src/realtime/runtime_env.py`; paksa dengan `SCAM_CLOUD=1/0`):
  Whisper hanya `tiny`/`base` int8 (bawaan live `tiny`, file `base`), maks. 2 model di RAM (yang lama dilepas),
  Mode Mendalam (IndoBERT/torch) dikunci ke Mode Cepat, rekaman maks. 10 menit, `gc.collect()` setelah tiap
  rekaman/sesi. `requirements.txt` hanya berisi paket runtime (tanpa torch/transformers).
- Semua audio untuk Whisper didekode sendiri menjadi NumPy 16 kHz (`src/inference/audio_io.py`: scipy/soundfile/
  ffmpeg/PyAV). faster-whisper tidak pernah menerima path/bytes, sehingga error PyAV
  `open() got an unexpected keyword argument 'metadata_errors'` tidak bisa terjadi.
- Di komputer lokal dengan mikrofon fisik, mode sounddevice tetap dipakai seperti biasa.

## Protokol evaluasi (penting untuk laporan)
- Unit evaluasi = 60 skrip nyata. Skrip manual dan transkrip Whisper-nya satu `group_id`, tidak pernah terpisah antara train dan test.
- Data sintetis tidak pernah masuk test.
- Cross-validation berbasis grup, 5 fold x 5 ulangan, seed 42.
- Hasil terbaru ada di `reports/eval_results.csv` dan `notebooks/05_evaluation.ipynb`.

## Keterbatasan yang diketahui
- Data nyata kecil: 60 skrip (15 normal), dan hanya 3 modus penipuan (cs_bank, undian, pinjol_palsu).
- Data sintetis tambahan ditulis dengan gaya yang dekat dengan skrip normal Anda, sehingga perbaikan FPR bisa terlalu optimis.
- Rekaman dari pembicara yang sedikit; ketahanan terhadap aksen/kebisingan lain belum diuji.
- IndoBERT: skrip sudah diuji alurnya dengan model BERT kecil, tetapi belum dilatih dengan bobot IndoBERT asli.

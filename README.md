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

## Setup
    python -m venv .venv
    .venv\Scripts\activate        (Windows)
    pip install -r requirements.txt

Semua script dijalankan dari folder root project. Whisper butuh `ffmpeg`.

Untuk mikrofon real-time, buka **Local URL** di browser dan pilih tab **Mikrofon real-time**.
Klik **Mulai**, izinkan mikrofon, lalu bicara ketika status **Mendengarkan** muncul.
Model Faster-Whisper `base` diunduh pada pemakaian pertama dan memproses suara secara lokal.
Jalankan `python src/models/train_baseline.py` untuk menyiapkan skor dan tanda bahaya.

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

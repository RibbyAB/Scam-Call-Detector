"""
Latih model baseline final (TF-IDF kata+karakter + Logistic Regression) dan simpan ke models/scam_text_model.joblib.

Dipakai oleh app/streamlit_app.py dan src/inference/predict.py.
Training memakai: 60 skrip nyata + data sintetis (kalau sudah di-merge).
Untuk ANGKA EVALUASI yang adil gunakan: python src/models/evaluate.py

Jalankan dari folder root project:
    python src/data/merge_dataset.py        # sekali, atau setiap data berubah
    python src/models/train_baseline.py
    python src/models/train_baseline.py --real-only    # tanpa data sintetis
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.improved_baseline import load_data, load_extra, train_and_save  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-only", action="store_true", help="jangan pakai data sintetis")
    args = ap.parse_args()

    data, _ = load_data()
    extra = None if args.real_only else load_extra()
    if extra is None and not args.real_only:
        print("Data sintetis tidak ditemukan (jalankan merge_dataset.py); training hanya dengan data nyata.")
    train_and_save(data, extra)

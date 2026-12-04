"""Teks -> prediksi scam/normal memakai model baseline v2 (TF-IDF kata+karakter + Logistic Regression).

Dipakai oleh app/streamlit_app.py, bisa juga dari terminal (jalankan dari folder root project):
    python -m src.inference.predict "Selamat siang Pak, kami dari bank, sebutkan kode OTP Anda"
    python -m src.inference.predict --bert "..."     # pakai IndoBERT (setelah train_indobert.py --mode final)
"""
import os
import sys

import joblib

from src.models.improved_baseline import MODEL_OUT, norm

THRESHOLD = 0.5       # skor >= ini dianggap penipuan
FLAG_THRESHOLD = 0.4  # probabilitas minimum agar tanda bahaya ditampilkan

BERT_DIR = "models/indobert"   # dibuat oleh: python src/models/train_indobert.py --mode final

_bundle = None
_bert = None


def _load():
    global _bundle
    if _bundle is None:
        if not os.path.exists(MODEL_OUT):
            raise FileNotFoundError(
                f"Model '{MODEL_OUT}' tidak ditemukan. Latih dulu: python src/models/improved_baseline.py"
            )
        _bundle = joblib.load(MODEL_OUT)
    return _bundle


def predict_text(text: str, threshold: float = THRESHOLD, flag_threshold: float = FLAG_THRESHOLD) -> dict:
    """Kembalikan dict: scam_score (0-1), verdict, jenis, probabilitas per kelas, tanda_bahaya (+probabilitas)."""
    if not str(text).strip():
        raise ValueError("Teks kosong.")
    bundle = _load()
    t = norm(text)

    probs = bundle["type_model"].predict_proba([t])[0]
    p = dict(zip(bundle["type_model"].classes_, (float(x) for x in probs)))
    scam_score = 1.0 - p.get("normal", 0.0)
    scam_types = {k: v for k, v in p.items() if k != "normal"}
    is_scam = scam_score >= threshold

    flag_p = bundle["flag_model"].predict_proba([t])[0]
    flags = sorted(
        ((n, float(v)) for n, v in zip(bundle["flag_names"], flag_p) if v >= flag_threshold),
        key=lambda x: -x[1],
    )
    return {
        "scam_score": round(scam_score, 3),
        "verdict": "PENIPUAN" if is_scam else "NORMAL",
        "jenis": max(scam_types, key=scam_types.get) if is_scam else None,
        "probabilitas": {k: round(v, 3) for k, v in sorted(p.items(), key=lambda x: -x[1])},
        "tanda_bahaya": [{"nama": n, "prob": round(v, 3)} for n, v in flags],
    }


def bert_available() -> bool:
    return os.path.isdir(BERT_DIR) and os.path.exists(os.path.join(BERT_DIR, "config.json"))


def predict_bert(text: str, threshold: float = THRESHOLD) -> dict:
    """Prediksi biner dengan IndoBERT hasil fine-tune. Hanya skor + vonis (tanpa jenis / tanda bahaya)."""
    global _bert
    if not str(text).strip():
        raise ValueError("Teks kosong.")
    if not bert_available():
        raise FileNotFoundError(f"Model '{BERT_DIR}' belum ada. Latih dulu: python src/models/train_indobert.py --mode final")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from src.data.preprocess import clean_for_bert

    if _bert is None:
        _bert = (AutoTokenizer.from_pretrained(BERT_DIR), AutoModelForSequenceClassification.from_pretrained(BERT_DIR).eval())
    tok, model = _bert
    enc = tok(clean_for_bert(text), truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        score = float(torch.softmax(model(**enc).logits, dim=-1)[0, 1])
    return {
        "scam_score": round(score, 3),
        "verdict": "PENIPUAN" if score >= threshold else "NORMAL",
        "jenis": None,
        "probabilitas": {"normal": round(1 - score, 3), "scam": round(score, 3)},
        "tanda_bahaya": [],
    }


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--bert"]
    if not args:
        sys.exit('Pemakaian: python -m src.inference.predict [--bert] "teks panggilan"')
    import json

    fn = predict_bert if "--bert" in sys.argv else predict_text
    print(json.dumps(fn(" ".join(args)), indent=2, ensure_ascii=False))

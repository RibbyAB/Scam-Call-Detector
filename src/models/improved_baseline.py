"""
Baseline v2 - Scam Call Detector
Output sistem: skor penipuan + jenis penipuan + daftar tanda bahaya (red flags).

Jalankan dari folder root project:
    python src/models/improved_baseline.py                      # evaluasi + simpan model
    python src/models/improved_baseline.py --predict "teks..."  # coba prediksi satu teks

Data:
    data/raw/manual/manual_calls.csv   (wajib; kolom: text, label, modus, id, red_flags)
    data/interim/audio_calls.csv       (opsional; hasil Whisper, dipakai untuk uji robustness ASR)
"""
import argparse
import os
import re
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold, RepeatedStratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import MultiLabelBinarizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.models.negation import mark_negation  # noqa: E402

warnings.filterwarnings("ignore")

MANUAL = "data/raw/manual/manual_calls.csv"
ASR = "data/interim/audio_calls.csv"
MERGED = "data/processed/dataset_final.csv"   # hasil src/data/merge_dataset.py (opsional)
MODEL_OUT = "models/scam_text_model.joblib"
MIN_FLAG_SUPPORT = 5
SEED = 42
# Naikkan setiap kali fitur/data latih berubah. Aplikasi menolak diam-diam memakai model versi lama:
# model tanpa versi ini (dilatih sebelum 17 Des 2026) masih menilai "tidak akan meminta OTP" sebagai penipuan.
MODEL_VERSION = "4-negasi-dan-otp-seimbang"

try:
    from num2words import num2words
except ImportError:  # angka tidak diubah jadi kata kalau num2words tidak ada
    num2words = None


def _number_to_words(match):
    digits = match.group()
    if len(digits) > 9:
        # nomor HP / rekening / kartu: diucapkan per digit. Juga mencegah OverflowError num2words untuk angka
        # sangat panjang (Whisper kadang menulis deretan angka tanpa spasi), yang sebelumnya membuat sesi
        # mikrofon berhenti dengan error.
        return " ".join(num2words(int(d), lang="id") for d in digits)
    try:
        return num2words(int(digits), lang="id")
    except (OverflowError, NotImplementedError, ValueError):
        return digits


def norm(text):
    """Normalisasi teks: lowercase, angka -> kata, hapus tanda hubung dan tanda baca. Aman untuk None/kosong."""
    if text is None or (isinstance(text, float) and text != text):  # None atau NaN
        return ""
    t = str(text).lower()
    if num2words:
        t = re.sub(r"\d+", _number_to_words, t)
    t = t.replace("-", "")
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def make_features(kind):
    # n-gram kata 1-3 + penandaan negasi: "tidak akan meminta kode otp" -> "tidak neg_akan neg_meminta neg_kode ..."
    # sehingga berbeda dari "minta kode otp" (lihat src/models/negation.py)
    word = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, preprocessor=mark_negation)
    # n-gram karakter: tahan terhadap salah eja ala ASR ("rekarmen" vs "requirement")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    return {"word": word, "char": char, "word+char": make_union(word, char)}[kind]


def make_clf():
    return LogisticRegression(max_iter=3000, C=10, class_weight="balanced")


def load_data():
    df = pd.read_csv(MANUAL, dtype=str, keep_default_na=False)
    df["id"] = df["id"].str.zfill(3)
    df["text_n"] = df["text"].map(norm)
    has_asr = False
    if os.path.exists(ASR):
        asr = pd.read_csv(ASR, dtype=str, keep_default_na=False)
        asr["id"] = asr["file"].str.extract(r"(\d+)\.\w+$")[0].str.zfill(3)
        df = df.merge(asr[["id", "text"]].rename(columns={"text": "asr_raw"}), on="id", how="left")
        has_asr = df["asr_raw"].notna().all()
        if has_asr:
            df["asr_n"] = df["asr_raw"].map(norm)
    return df, has_asr


def load_extra():
    """Data sintetis (split == train_only) dari dataset_final.csv. Hanya untuk TRAINING, tidak pernah untuk evaluasi."""
    if not os.path.exists(MERGED):
        return None
    d = pd.read_csv(MERGED, dtype=str, keep_default_na=False)
    d = d[d["split"] == "train_only"].copy()
    if d.empty:
        return None
    d["flags_annotated"] = d["flags_annotated"].str.lower() == "true"
    d["text_n"] = d["text"].map(norm)
    return d


def score(pipe, X, y):
    p = pipe.predict(X)
    scam_t, scam_p = y != "normal", p != "normal"
    return (
        accuracy_score(y, p),                                   # 4 kelas
        accuracy_score(scam_t, scam_p),                         # biner
        (scam_p & ~scam_t).sum() / max((~scam_t).sum(), 1),     # false positive rate
        (~scam_p & scam_t).sum() / max(scam_t.sum(), 1),        # false negative rate
    )


def compare_features(df, has_asr):
    y = df["modus"].values
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    sources = [("teks asli", "text_n")] + ([("transkrip Whisper", "asr_n")] if has_asr else [])
    header = f"{'fitur':10s} {'diuji pada':18s} {'acc4':>12s} {'acc biner':>12s} {'FPR':>8s} {'FNR':>8s}"
    print(header)
    print("-" * len(header))
    for kind in ["word", "char", "word+char"]:
        res = {name: [] for name, _ in sources}
        for tr, te in cv.split(df, y):
            pipe = make_pipeline(make_features(kind), make_clf())
            pipe.fit(df["text_n"].iloc[tr], y[tr])  # selalu dilatih pada teks asli
            for name, col in sources:
                res[name].append(score(pipe, df[col].iloc[te], y[te]))
        for name, _ in sources:
            a = np.array(res[name])
            m, s = a.mean(0), a.std(0)
            print(f"{kind:10s} {name:18s} {m[0]:.3f}±{s[0]:.2f}  {m[1]:.3f}±{s[1]:.2f}  {m[2]:.3f}  {m[3]:.3f}")
    print("\n(acc dari 5x repeated 5-fold CV; FPR = panggilan normal yang dituduh penipuan,"
          " FNR = penipuan yang lolos)")


def flags_matrix(df, classes=None):
    """Matriks multi-label red flags. Kalau `classes` diberikan, pakai daftar itu (urutan tetap)."""
    lists = df["red_flags"].map(lambda s: [f for f in s.split(";") if f])
    mlb = MultiLabelBinarizer(classes=list(classes)) if classes is not None else MultiLabelBinarizer()
    Y = mlb.fit_transform(lists)
    if classes is not None:
        return Y, mlb.classes_
    keep = Y.sum(0) >= MIN_FLAG_SUPPORT
    return Y[:, keep], mlb.classes_[keep]


def eval_flags(df):
    Y, names = flags_matrix(df)
    X = df["text_n"].values
    pred = np.zeros_like(Y)
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        m = make_pipeline(make_features("word+char"), OneVsRestClassifier(make_clf()))
        m.fit(X[tr], Y[tr])
        pred[te] = m.predict(X[te])
    print(f"\nRed flags (multi-label, {len(names)} tanda bahaya dengan >= {MIN_FLAG_SUPPORT} contoh)")
    print(f"micro F1 = {f1_score(Y, pred, average='micro'):.3f}   macro F1 = {f1_score(Y, pred, average='macro'):.3f}")
    for j, n in enumerate(names):
        print(f"  {n:22s} F1={f1_score(Y[:, j], pred[:, j]):.2f}  (n={Y[:, j].sum()})")


def train_and_save(df, extra=None):
    """Latih model final. `extra` = data sintetis tambahan (opsional) yang ikut dipakai untuk training."""
    type_X, type_y = df["text_n"], df["modus"]
    flag_df = df
    if extra is not None:
        type_X = pd.concat([type_X, extra["text_n"]], ignore_index=True)
        type_y = pd.concat([type_y, extra["modus"]], ignore_index=True)
        flag_df = pd.concat([df[["text_n", "red_flags"]], extra.loc[extra["flags_annotated"], ["text_n", "red_flags"]]],
                            ignore_index=True)
        print(f"\nTraining final: {len(df)} data nyata + {len(extra)} data sintetis "
              f"({int(extra['flags_annotated'].sum())} dengan anotasi red flags)")
    type_model = make_pipeline(make_features("word+char"), make_clf()).fit(type_X, type_y)
    Y, names = flags_matrix(flag_df)
    flag_model = make_pipeline(make_features("word+char"), OneVsRestClassifier(make_clf())).fit(flag_df["text_n"], Y)
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump({"type_model": type_model, "flag_model": flag_model, "flag_names": list(names),
                 "version": MODEL_VERSION, "n_train": int(len(type_X))}, MODEL_OUT)
    print(f"Model disimpan ke {MODEL_OUT}  (kelas: {', '.join(type_model.classes_)})")


def predict(text, flag_threshold=0.4):
    bundle = joblib.load(MODEL_OUT)
    t = norm(text)
    probs = bundle["type_model"].predict_proba([t])[0]
    classes = list(bundle["type_model"].classes_)
    p = dict(zip(classes, probs))
    scam_score = 1 - p.get("normal", 0.0)
    scam_types = {k: v for k, v in p.items() if k != "normal"}
    flag_p = bundle["flag_model"].predict_proba([t])[0]
    flags = [n for n, v in sorted(zip(bundle["flag_names"], flag_p), key=lambda x: -x[1]) if v >= flag_threshold]
    return {
        "scam_score": round(float(scam_score), 3),
        "verdict": "PENIPUAN" if scam_score >= 0.5 else "normal",
        "jenis": max(scam_types, key=scam_types.get) if scam_score >= 0.5 else None,
        "tanda_bahaya": flags,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", help="teks panggilan yang ingin dicek")
    args = ap.parse_args()

    if args.predict:
        print(predict(args.predict))
    else:
        data, has_asr = load_data()
        print(f"{len(data)} skrip dimuat; transkrip Whisper: {'ada' if has_asr else 'tidak ada'}\n")
        compare_features(data, has_asr)
        eval_flags(data)
        extra = load_extra()
        if extra is None:
            print("\n(catatan: data sintetis tidak dipakai; jalankan src/data/build_extra_data.py lalu src/data/merge_dataset.py)")
        train_and_save(data, extra)
        print("\nEvaluasi yang adil real-only vs real+sintetis: python src/models/evaluate.py")

"""
Evaluasi model deteksi penipuan (TF-IDF + Logistic Regression) secara lebih rinci.

1. Metrik klasifikasi out-of-fold (cross-validation berbasis grup 5 fold x 5 ulangan, sama dengan
   src/models/evaluate.py): accuracy, precision, recall, F1 per kelas, confusion matrix, dan sapuan ambang.
2. Cek overfitting: akurasi data latih vs akurasi cross-validation.
3. Cek ketergantungan kata kunci:
   a. kata yang paling kuat mendorong skor penipuan / normal (koefisien model),
   b. uji "kata kunci dihapus": kata seperti otp, bank, transfer dihapus dari transkrip uji,
   c. set uji tambahan (data/eval/probe_sentences.csv): penipuan berbahasa halus tanpa kata kunci dan
      percakapan normal yang memuat kata sensitif. Set ini ditulis untuk pengujian dan TIDAK dipakai melatih.

Jalankan dari folder root project:
    python src/eval/detector_report.py
Output di reports/evaluasi/.
"""
from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
warnings.filterwarnings("ignore")

from src.models.evaluate import cross_validate, load  # noqa: E402
from src.models.improved_baseline import SEED, make_clf, make_features, norm  # noqa: E402

OUT = Path("reports/evaluasi")
PROBE = Path("data/eval/probe_sentences.csv")
THRESHOLD = 0.5
KEYWORDS = ["otp", "pin", "bank", "transfer", "rekening", "hadiah", "undian", "pinjol", "pinjaman", "kode",
            "atm", "voucher", "verifikasi", "blokir", "kartu", "tagihan", "denda", "rupiah", "juta"]


def binary_table(df: pd.DataFrame, threshold=THRESHOLD) -> dict:
    y = (df["true_modus"] != "normal").values
    p = df["scam_score"].values >= threshold
    (pn, ps), (rn, rs), (fn_, fs), _ = precision_recall_fscore_support(y, p, labels=[False, True], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[False, True]).ravel()
    return dict(accuracy=(tp + tn) / len(y), precision_penipuan=ps, recall_penipuan=rs, f1_penipuan=fs,
                precision_normal=pn, recall_normal=rn, f1_normal=fn_, AUC=roc_auc_score(y, df["scam_score"]),
                TP=tp, FN=fn, FP=fp, TN=tn)


def fit_final(manual, synth):
    X = pd.concat([manual["text_n"], synth["text_n"]], ignore_index=True)
    y = pd.concat([manual["modus"], synth["modus"]], ignore_index=True)
    return make_pipeline(make_features("word+char"), make_clf()).fit(X, y), X, y


def scam_score(model, texts):
    i = list(model.classes_).index("normal")
    return 1 - model.predict_proba([norm(t) for t in texts])[:, i]


def mask_keywords(text: str) -> str:
    return " ".join(w for w in norm(text).split() if w not in KEYWORDS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    # ------------------------------------------------ 1. metrik out-of-fold
    print("Cross-validation berbasis grup (5 fold x 5 ulangan)...")
    _, oof = cross_validate(verbose=False)
    rows = []
    for (cfg, src), g in oof.groupby(["config", "sumber_uji"]):
        per_rep = pd.DataFrame([binary_table(r) for _, r in g.groupby("repeat")])
        mean = per_rep.mean()
        rows.append(dict(config=cfg, sumber_uji=src, **mean.round(4).to_dict()))
    metr = pd.DataFrame(rows)
    metr.to_csv(OUT / "deteksi_metrik.csv", index=False)
    print(metr.to_string(index=False))
    print("(confusion matrix = rata-rata per ulangan; tiap ulangan menguji 60 skrip: 45 penipuan, 15 normal)")

    # confusion matrix 4 kelas untuk konfigurasi yang dipakai aplikasi
    main_oof = oof[oof["config"] == "real + sintetis"]
    cms = []
    for src, g in main_oof.groupby("sumber_uji"):
        labels = ["cs_bank", "undian", "pinjol_palsu", "normal"]
        pred = g["pred_modus"].where(g["pred_modus"].isin(labels), "modus lain")
        cm = pd.crosstab(g["true_modus"], pred).reindex(index=labels).fillna(0) / g["repeat"].nunique()
        cm.insert(0, "sumber_uji", src)
        cms.append(cm)
    pd.concat(cms).to_csv(OUT / "deteksi_confusion_jenis.csv")
    print("\nConfusion matrix jenis (real + sintetis):\n", pd.concat(cms).round(1))

    # sapuan ambang: recall penipuan vs salah tuduh pada transkrip Whisper
    sweep = []
    g = main_oof[main_oof["sumber_uji"] == "transkrip Whisper"]
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        m = pd.DataFrame([binary_table(r, t) for _, r in g.groupby("repeat")]).mean()
        sweep.append(dict(ambang=t, recall_penipuan=m["recall_penipuan"], FPR=m["FP"] / 15,
                          precision_penipuan=m["precision_penipuan"], accuracy=m["accuracy"]))
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT / "deteksi_ambang.csv", index=False)
    print("\nSapuan ambang (transkrip Whisper):\n", sweep.round(3).to_string(index=False))

    # ------------------------------------------------ 2. overfitting: latih vs CV
    manual, asr, synth = load()
    model, X, y = fit_final(manual, synth)
    train_scam = (y != "normal").values
    train_pred = scam_score(model, X) >= THRESHOLD  # X sudah dinormalisasi; norm() idempoten
    cv_acc = metr.set_index(["config", "sumber_uji"]).loc[("real + sintetis", "teks asli"), "accuracy"]
    over = pd.DataFrame([dict(akurasi_data_latih=(train_pred == train_scam).mean(),
                              akurasi_jenis_data_latih=(model.predict(X) == y).mean(),
                              akurasi_cv_teks_asli=cv_acc)])
    over.to_csv(OUT / "deteksi_overfitting.csv", index=False)
    print("\nOverfitting:\n", over.round(3).to_string(index=False))

    # ------------------------------------------------ 3a. kata pendorong skor (fitur kata saja)
    union = model.steps[0][1]
    word_vec = dict(union.transformer_list)["tfidfvectorizer-1"]
    n_word = len(word_vec.vocabulary_)
    i_norm = list(model.classes_).index("normal")
    coef = model.steps[1][1].coef_
    # skor penipuan naik bila logit "normal" turun relatif terhadap kelas lain
    push = -(coef[i_norm, :n_word] - np.delete(coef[:, :n_word], i_norm, axis=0).mean(0))
    vocab = np.array(sorted(word_vec.vocabulary_, key=word_vec.vocabulary_.get))
    order = np.argsort(push)
    kw = pd.DataFrame({"kata_pendorong_penipuan": vocab[order[::-1][:15]],
                       "bobot_penipuan": push[order[::-1][:15]].round(3),
                       "kata_pendorong_normal": vocab[order[:15]],
                       "bobot_normal": (-push[order[:15]]).round(3)})
    kw.to_csv(OUT / "deteksi_kata_kunci.csv", index=False)
    print("\nKata dengan bobot terbesar:\n", kw.to_string(index=False))

    # ------------------------------------------------ 3b. hapus kata kunci dari data uji (dalam CV, tanpa bocor)
    gids = manual.index.values
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    res = {"utuh": [], "kata kunci dihapus": []}
    for tr, te in cv.split(gids, manual["modus"].values):
        tr_m, te_m = manual.iloc[tr], manual.iloc[te]
        m_cv, _, _ = fit_final(tr_m, synth)
        te_asr = asr.loc[te_m.index]
        scam = te_asr[te_asr["label"] == 1]
        res["utuh"].append(scam_score(m_cv, scam["text"]))
        res["kata kunci dihapus"].append(scam_score(m_cv, scam["text"].map(mask_keywords)))
    mask_rows = []
    for k, v in res.items():
        s = np.concatenate(v)
        mask_rows.append(dict(versi_transkrip_penipuan=k, recall_penipuan=(s >= THRESHOLD).mean(),
                              skor_rata2=s.mean()))
    mask = pd.DataFrame(mask_rows)
    mask.to_csv(OUT / "deteksi_tanpa_kata_kunci.csv", index=False)
    print("\nUji kata kunci dihapus (transkrip Whisper penipuan, out-of-fold):\n", mask.round(3).to_string(index=False))

    # ------------------------------------------------ 3c. set uji tambahan
    if PROBE.exists():
        pr = pd.read_csv(PROBE)
        pr["skor"] = scam_score(model, pr["text"]).round(3)
        pr["prediksi"] = np.where(pr["skor"] >= THRESHOLD, "penipuan", "normal")
        pr["level"] = pr["skor"].map(lambda s: "AMAN" if s < 0.4 else ("WASPADA" if s < 0.7 else "BAHAYA"))
        pr["benar"] = (pr["prediksi"] == np.where(pr["label"] == 1, "penipuan", "normal"))
        pr.to_csv(OUT / "deteksi_probe_hasil.csv", index=False)
        summ = pr.groupby("kelompok").agg(jumlah=("benar", "size"), benar=("benar", "sum"),
                                          skor_rata2=("skor", "mean")).reset_index()
        summ.to_csv(OUT / "deteksi_probe_ringkas.csv", index=False)
        print("\nSet uji tambahan:\n", summ.round(3).to_string(index=False))
        print(pr[["kelompok", "skor", "level", "benar", "text"]].to_string(index=False, max_colwidth=90))


if __name__ == "__main__":
    main()

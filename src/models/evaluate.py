"""
Evaluasi baseline TANPA kebocoran data: apakah data sintetis benar-benar membantu?

Protokol:
  - Unit evaluasi = 60 skrip nyata Anda (group_id manual_001 ... manual_060). Skrip manual dan transkrip
    Whisper-nya satu grup, jadi tidak pernah terpisah antara train dan test.
  - Stratified group k-fold (5 fold x 5 ulangan, seed tetap), stratifikasi per modus.
  - Dua konfigurasi training:
        "real saja"        : hanya skrip manual dari grup training
        "real + sintetis"  : skrip manual grup training + SEMUA data sintetis (train_only)
  - Test selalu pada grup yang ditahan, dalam dua bentuk: teks asli dan transkrip Whisper.
  - Data sintetis TIDAK PERNAH masuk test.

Metrik:
  acc_biner / F1_scam / AUC : scam vs normal (skor = 1 - P(normal), ambang 0.5)
  FPR : panggilan normal yang dituduh penipuan;  FNR : penipuan yang lolos
  acc_jenis : ketepatan jenis di antara 4 kelas nyata (cs_bank, undian, pinjol_palsu, normal)
  flag_microF1 : F1 mikro untuk tanda bahaya (hanya tanda dengan >= MIN_FLAG_SUPPORT contoh nyata)

Jalankan dari folder root project:
    python src/models/evaluate.py
Output: tabel di terminal + reports/eval_results.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.improved_baseline import (MIN_FLAG_SUPPORT, SEED, flags_matrix,  # noqa: E402
                                          make_clf, make_features, norm)

warnings.filterwarnings("ignore")
MERGED = "data/processed/dataset_final.csv"
OUT_CSV = "reports/eval_results.csv"
THRESHOLD = 0.5
CONFIGS = ["real saja", "real + sintetis"]
SOURCES = ["teks asli", "transkrip Whisper"]


def load():
    if not os.path.exists(MERGED):
        sys.exit(f"{MERGED} belum ada. Jalankan: python src/data/merge_dataset.py")
    df = pd.read_csv(MERGED, dtype=str, keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["flags_annotated"] = df["flags_annotated"].str.lower() == "true"
    df["text_n"] = df["text"].map(norm)
    manual = df[df["sumber"] == "manual"].set_index("group_id")
    asr = df[df["sumber"] == "rekaman_asr"].set_index("group_id")
    synth = df[df["split"] == "train_only"]
    return manual, asr, synth


def binary_metrics(y_true_scam, score):
    pred = score >= THRESHOLD
    neg, pos = (~y_true_scam).sum(), y_true_scam.sum()
    return {
        "acc_biner": accuracy_score(y_true_scam, pred),
        "F1_scam": f1_score(y_true_scam, pred),
        "AUC": roc_auc_score(y_true_scam, score) if 0 < pos < len(y_true_scam) else np.nan,
        "FPR": (pred & ~y_true_scam).sum() / max(neg, 1),
        "FNR": (~pred & y_true_scam).sum() / max(pos, 1),
    }


def cross_validate(n_splits=5, n_repeats=5, verbose=True):
    """Kembalikan (hasil per fold, prediksi out-of-fold) sebagai DataFrame."""
    manual, asr, synth = load()
    gids = manual.index.values
    modus = manual["modus"].values
    _, flag_names = flags_matrix(manual.reset_index())  # tanda bahaya yang cukup contoh di data NYATA
    has_asr = set(gids) <= set(asr.index)

    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    rows, oof = [], []
    for fold, (tr, te) in enumerate(cv.split(gids, modus)):
        rep = fold // n_splits
        tr_m, te_m = manual.iloc[tr], manual.iloc[te]
        test_sets = {"teks asli": te_m}
        if has_asr:
            test_sets["transkrip Whisper"] = asr.loc[te_m.index]

        for cfg in CONFIGS:
            X, y = tr_m["text_n"], tr_m["modus"]
            fl = tr_m[["text_n", "red_flags"]]
            if cfg == "real + sintetis":
                X = pd.concat([X, synth["text_n"]], ignore_index=True)
                y = pd.concat([y, synth["modus"]], ignore_index=True)
                fl = pd.concat([fl, synth.loc[synth["flags_annotated"], ["text_n", "red_flags"]]], ignore_index=True)

            type_model = make_pipeline(make_features("word+char"), make_clf()).fit(X, y)
            Yf, _ = flags_matrix(fl, classes=flag_names)
            flag_model = make_pipeline(make_features("word+char"), OneVsRestClassifier(make_clf())).fit(fl["text_n"], Yf)
            classes = list(type_model.classes_)
            i_normal = classes.index("normal")

            for src, te_df in test_sets.items():
                P = type_model.predict_proba(te_df["text_n"])
                score = 1 - P[:, i_normal]
                true_scam = (te_df["label"] == 1).values
                m = binary_metrics(true_scam, score)

                # jenis: argmax di antara kelas, bandingkan dengan modus asli (4 kelas nyata)
                pred_type = np.array(classes)[P.argmax(1)]
                m["acc_jenis"] = accuracy_score(te_df["modus"], pred_type)

                Yt, _ = flags_matrix(te_df, classes=flag_names)
                Yp = flag_model.predict(te_df["text_n"])
                m["flag_microF1"] = f1_score(Yt, Yp, average="micro", zero_division=0)

                rows.append({"fold": fold, "repeat": rep, "config": cfg, "sumber_uji": src, **m})
                oof.append(pd.DataFrame({
                    "repeat": rep, "config": cfg, "sumber_uji": src, "group_id": te_df.index,
                    "true_modus": te_df["modus"].values, "pred_modus": pred_type, "scam_score": score,
                }))
        if verbose and (fold + 1) % n_splits == 0:
            print(f"  ulangan {rep + 1}/{n_repeats} selesai")
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    metrics = ["acc_biner", "F1_scam", "AUC", "FPR", "FNR", "acc_jenis", "flag_microF1"]
    # rata-rata per ulangan dulu, lalu mean/std antar ulangan (fold kecil terlalu berisik untuk std per fold)
    per_rep = res.groupby(["config", "sumber_uji", "repeat"])[metrics].mean().reset_index()
    g = per_rep.groupby(["config", "sumber_uji"])[metrics]
    mean, std = g.mean(), g.std()
    out = mean.copy()
    for c in metrics:
        out[c] = [f"{m:.3f}±{s:.3f}" for m, s in zip(mean[c], std[c])]
    return out.reset_index(), mean.reset_index()


if __name__ == "__main__":
    print("Cross-validation berbasis grup (5 fold x 5 ulangan) pada 60 skrip nyata...")
    res, oof = cross_validate()
    table, means = summarize(res)
    pd.set_option("display.width", 200)
    print("\n" + table.to_string(index=False))
    print("\nCatatan: n = 60 skrip (15 normal), jadi satu kesalahan normal = 6,7% FPR dan angka berisik."
          "\n'±' = std antar-ulangan, BUKAN interval kepercayaan. Data sintetis hanya dipakai untuk training.")
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    means.to_csv(OUT_CSV, index=False)
    print(f"Disimpan: {OUT_CSV}")

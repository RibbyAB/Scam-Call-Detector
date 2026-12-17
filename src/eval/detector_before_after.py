"""
Perbandingan detektor penipuan SEBELUM vs SESUDAH perbaikan false positive (negasi / kalimat perbankan aman).

SEBELUM : TF-IDF kata n-gram (1,2) tanpa penandaan negasi, data latih tanpa hard negative, ambang lama
          (AMAN < 0,4 <= WASPADA < 0,7 <= BAHAYA; vonis penipuan >= 0,5), tanda bahaya tanpa pengaman negasi.
SESUDAH : TF-IDF kata n-gram (1,3) + penandaan negasi (src/models/negation.py), + 56 data hard negative/positive
          (train_only), ambang terkalibrasi (src/models/thresholds.py), tanda bahaya disaring negasi,
          pengaman sinyal lemah (src/models/risk_guard.py; dipakai pada contoh kasus dan set uji tambahan.
          Pada cross-validation pengaman ini tidak mengubah satu skor pun, lihat catatan di risk_guard.py).

Protokol sama dengan src/models/evaluate.py: cross-validation berbasis grup 5 fold x 5 ulangan pada 60 skrip
nyata (teks asli + transkrip Whisper); data sintetis/hard negative HANYA untuk training.

    python src/eval/detector_before_after.py
Output: reports/evaluasi/perbandingan_sebelum_sesudah.csv dan .md
"""
from __future__ import annotations

import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
warnings.filterwarnings("ignore")

import src.models.evaluate as ev  # noqa: E402
from src.models import thresholds as TH  # noqa: E402
from src.models.improved_baseline import flags_matrix, make_clf, make_features, norm  # noqa: E402
from src.models.negation import filter_flags  # noqa: E402
from src.models.risk_guard import assess  # noqa: E402

OUT = Path("reports/evaluasi")
CASE = ("Selamat sore, saya dari bagian verifikasi keamanan bank. Kami melihat ada percobaan masuk ke aplikasi "
        "mobile banking Anda dari perangkat baru 10 menit lalu. Kami tidak akan meminta kode OTP atau PIN Anda, "
        "mohon konfirmasi saja apakah benar Anda baru saja mencoba login?")
HARD_SOURCES = {"hard_negative", "hard_positive"}
_ORIG_LOAD = ev.load


def old_features(kind):
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    return {"word": word, "char": char, "word+char": make_union(word, char)}[kind]


def old_level(s):
    return "AMAN" if s < 0.4 else ("WASPADA" if s < 0.7 else "BAHAYA")


VERSIONS = {
    "SEBELUM": dict(features=old_features, hard=False, level=old_level, decision=0.5, flag_filter=False),
    "SESUDAH": dict(features=make_features, hard=True, level=TH.level, decision=TH.WASPADA_MIN, flag_filter=True),
}


def load_for(version):
    manual, asr, synth = _ORIG_LOAD()
    if not VERSIONS[version]["hard"]:
        synth = synth[~synth["sumber"].isin(HARD_SOURCES)]
    return manual, asr, synth


def run_cv(version):
    cfg = VERSIONS[version]
    orig_feat, orig_load = ev.make_features, ev.load
    ev.make_features, ev.load = cfg["features"], (lambda: load_for(version))
    try:
        _, oof = ev.cross_validate(verbose=False)
    finally:
        ev.make_features, ev.load = orig_feat, orig_load
    return oof[oof["config"] == "real + sintetis"].copy()


def fit_full(version):
    cfg = VERSIONS[version]
    manual, _, synth = load_for(version)
    X = pd.concat([manual["text_n"], synth["text_n"]], ignore_index=True)
    y = pd.concat([manual["modus"], synth["modus"]], ignore_index=True)
    type_model = make_pipeline(cfg["features"]("word+char"), make_clf()).fit(X, y)
    fl = pd.concat([manual[["text_n", "red_flags"]], synth.loc[synth["flags_annotated"], ["text_n", "red_flags"]]],
                   ignore_index=True)
    Y, names = flags_matrix(fl)
    flag_model = make_pipeline(cfg["features"]("word+char"), OneVsRestClassifier(make_clf())).fit(fl["text_n"], Y)
    return type_model, flag_model, list(names)


def predict(models, version, text):
    type_model, flag_model, names = models
    t = norm(text)
    p = dict(zip(type_model.classes_, type_model.predict_proba([t])[0]))
    score = 1 - p["normal"]
    fp = dict(zip(names, flag_model.predict_proba([t])[0]))
    if VERSIONS[version]["flag_filter"]:
        keep = set(filter_flags(t, list(fp)))
        fp = {n: v for n, v in fp.items() if n in keep}
        g = assess(score, t, fp)  # aturan OTP/PIN + sinyal lemah (src/models/risk_guard.py)
        score = g.score
        fp.update({f: 1.0 for f in g.extra_flags})
    flags = [n for n, v in sorted(fp.items(), key=lambda x: -x[1]) if v >= 0.4]
    return score, VERSIONS[version]["level"](score), flags


def level_table(oof, version):
    cfg = VERSIONS[version]
    rows = []
    for src, g in oof.groupby("sumber_uji"):
        y = (g["true_modus"] != "normal").values
        s = g["scam_score"].values
        lv = np.array([cfg["level"](v) for v in s])
        warn = s >= cfg["decision"]
        tp, fp = (warn & y).sum(), (warn & ~y).sum()
        rows.append({
            "versi": version, "sumber_uji": src,
            "recall_penipuan": tp / y.sum(),
            "precision_penipuan": tp / max(tp + fp, 1),
            "normal_salah_dicurigai": fp / (~y).sum(),
            "normal_jadi_BAHAYA": ((lv == "BAHAYA") & ~y).sum() / (~y).sum(),
            "penipuan_jadi_AMAN": ((lv == "AMAN") & y).sum() / y.sum(),
            "penipuan_jadi_BAHAYA": ((lv == "BAHAYA") & y).sum() / y.sum(),
        })
    return rows


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.1%}" if isinstance(v, float) and abs(v) <= 1 and c not in ("skor",)
                                           else (f"{v:.3f}" if isinstance(v, float) else str(v))
                                           for v, c in zip(r, cols)) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    metrics, cases, probes, oofs = [], [], [], {}
    probe = pd.read_csv("data/eval/probe_sentences.csv") if Path("data/eval/probe_sentences.csv").exists() else None
    for v in VERSIONS:
        print(f"[{v}] cross-validation 5x5...")
        oofs[v] = run_cv(v)
        metrics += level_table(oofs[v], v)
        models = fit_full(v)
        score, lvl, flags = predict(models, v, CASE)
        cases.append({"versi": v, "skor": round(score, 3), "tingkat": lvl, "tanda_bahaya": ", ".join(flags) or "-"})
        if probe is not None:
            for r in probe.itertuples():
                s, lv, fl = predict(models, v, r.text)
                probes.append({"versi": v, "kelompok": r.kelompok, "label": r.label, "skor": s, "tingkat": lv,
                               "minta_otp_pin": int(any(f in ("minta_otp", "minta_pin") for f in fl))})

    # derivasi ambang SESUDAH (harus sama dengan src/models/thresholds.py)
    o = oofs["SESUDAH"]
    min_scam = o.loc[o["true_modus"] != "normal", "scam_score"].min()
    max_norm = o.loc[o["true_modus"] == "normal", "scam_score"].max()
    derived = (math.floor((min_scam - 0.02) * 100) / 100, math.ceil((max_norm + 0.01) * 100) / 100)

    mt = pd.DataFrame(metrics)
    ct = pd.DataFrame(cases)
    pt = pd.DataFrame(probes)
    ps = (pt.assign(benar=lambda d: np.where(d["label"] == 1, d["tingkat"] != "AMAN", d["tingkat"] == "AMAN"),
                    bahaya=lambda d: d["tingkat"] == "BAHAYA")
          .groupby(["versi", "kelompok"]).agg(jumlah=("benar", "size"), benar=("benar", "sum"),
                                               jadi_BAHAYA=("bahaya", "sum"), label_minta_otp=("minta_otp_pin", "sum"),
                                               skor_rata2=("skor", "mean")).reset_index()) if len(pt) else pt
    mt.to_csv(OUT / "perbandingan_sebelum_sesudah.csv", index=False)
    md = ["# Detektor penipuan: sebelum vs sesudah", "",
          f"Ambang SESUDAH diturunkan dari data: skor penipuan terendah {min_scam:.3f}, skor normal tertinggi "
          f"{max_norm:.3f} -> WASPADA >= {derived[0]:.2f}, BAHAYA >= {derived[1]:.2f} "
          f"(dipakai: {TH.WASPADA_MIN:.2f} / {TH.BAHAYA_MIN:.2f}).", "",
          "## Contoh kasus", "", CASE, "", md_table(ct), "",
          "## Cross-validation (60 skrip nyata, rata-rata 5 ulangan)", "",
          "Peringatan = tingkat WASPADA atau BAHAYA (SEBELUM: vonis penipuan pada skor >= 0,5).", "",
          md_table(mt), ""]
    if len(ps):
        md += ["## Set uji tambahan (30 kalimat, tidak dipakai melatih)", "",
               "Benar = penipuan diberi peringatan (WASPADA/BAHAYA) atau normal dinilai AMAN.", "", md_table(ps), ""]
    (OUT / "perbandingan_sebelum_sesudah.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""
Evaluasi ASR (Whisper lokal) dari hasil transkripsi yang sudah tersimpan.

Sumber data (semuanya keluaran Whisper sungguhan, bukan simulasi):
  data/interim/audio_calls.csv            transkrip 60 rekaman (openai-whisper small, file utuh)
  data/raw/manual/manual_calls.csv        skrip acuan (dipakai bila spoken_reference.csv kosong)
  data/raw/manual/spoken_reference.csv    acuan ucapan sebenarnya (kolom spoken_text) bila sudah diisi
  reports/<tag>/streaming_eval_files.csv  12 rekaman x 5 konfigurasi streaming (latency & RTF terukur)

Kondisi:
  baseline        rekaman dengan tempo bicara normal (kata/detik <= persentil 67)
  tempo cepat     sepertiga rekaman dengan tempo bicara tertinggi (kondisi eksperimen observasional)
  bising / telepon jalankan:  python src/eval/streaming_eval.py --model base --limit 12 --conditions clean,noise10,phone
                  lalu jalankan ulang skrip ini; hasilnya otomatis ikut dibaca dari reports/<tag>/.

Jalankan dari folder root project:
    python src/eval/asr_report.py
Output di reports/evaluasi/: asr_kondisi.csv, asr_streaming.csv, asr_error_analysis.csv, asr_pola_error.csv,
asr_contoh.csv
"""
from __future__ import annotations

import os
import re
import sys
from collections import Counter
from pathlib import Path

import jiwer
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.models.improved_baseline import norm  # noqa: E402

OUT = Path("reports/evaluasi")
NUMBER_WORDS = set("nol satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas belas puluh ratus "
                   "seratus ribu seribu juta miliar triliun".split())
PARTICLES = set("ya yah ya nya sih kok deh dong kan lho loh nah tuh pak bu kak mas mbak dik dek eh oh ah halo".split())
# kata pinjaman / istilah asing yang lazim dalam skrip penipuan
LOANWORDS = set("otp pin atm voucher giveaway customer service admin link aplikasi apk transfer verifikasi "
                "ekspedisi rekening e-wallet ewallet promo cashback online kode qris paylater virtual account "
                "update upgrade data password email whatsapp wa sms m-banking mbanking internet banking bank "
                "kurir paket resi kredit debit investasi trading crypto deposit".split())


def load_reference() -> pd.DataFrame:
    m = pd.read_csv("data/raw/manual/manual_calls.csv", dtype=str, keep_default_na=False)
    m["id"] = m["id"].str.zfill(3)
    m["ref_raw"] = m["text"]
    m["ref_source"] = "skrip"
    sp = Path("data/raw/manual/spoken_reference.csv")
    if sp.exists():
        s = pd.read_csv(sp, dtype=str, keep_default_na=False)
        s["id"] = s["id"].str.zfill(3)
        spoken = dict(zip(s["id"], s["spoken_text"].str.strip()))
        has = m["id"].map(lambda i: bool(spoken.get(i)))
        m.loc[has, "ref_raw"] = m.loc[has, "id"].map(spoken)
        m.loc[has, "ref_source"] = "ucapan asli"
    return m


def proper_nouns(text: str) -> set[str]:
    """Kata berhuruf kapital yang bukan awal kalimat = nama orang/instansi/merek (heuristik)."""
    out = set()
    for sent in re.split(r"[.!?]\s+", text):
        words = re.findall(r"[A-Za-z][\w-]*", sent)
        for w in words[1:]:
            if w[0].isupper() and w.upper() != w:  # lewati singkatan seluruh kapital (OTP, ATM)
                out.add(norm(w))
    return out


def category(ref_word: str, names: set[str]) -> str:
    if ref_word in NUMBER_WORDS:
        return "Angka / nominal"
    if ref_word in names:
        return "Nama orang / instansi / merek"
    if ref_word in LOANWORDS:
        return "Istilah serapan / asing"
    if ref_word in PARTICLES or len(ref_word) <= 2:
        return "Partikel / sapaan pendek"
    return "Kata umum"


def align(ref: str, hyp: str):
    """Pasangan (ref, hyp, jenis) per kata. Pemisahan/penggabungan kata (dibukakan -> di bukakan) dicatat
    sebagai 'Penulisan terpisah/gabung', karena maknanya sama dan bukan kesalahan pengenalan suara."""
    o = jiwer.process_words(ref, hyp)
    r, h = o.references[0], o.hypotheses[0]
    rows = []
    for ch in o.alignments[0]:
        rs, hs = r[ch.ref_start_idx:ch.ref_end_idx], h[ch.hyp_start_idx:ch.hyp_end_idx]
        if ch.type == "equal":
            rows += [(w, w, "Correct") for w in rs]
        elif ch.type == "substitute":
            rows += [(a, b, "Substitution") for a, b in zip(rs, hs)]
        elif ch.type == "delete":
            rows += [(w, "", "Deletion") for w in rs]
        elif ch.type == "insert":
            rows += [("", w, "Insertion") for w in hs]
    # gabungkan pola pemisahan kata: S(ref=x, hyp=a) + I(hyp=b) dengan a+b == x, atau kebalikannya
    merged, i = [], 0
    while i < len(rows):
        a = rows[i]
        b = rows[i + 1] if i + 1 < len(rows) else None
        if b and a[2] == "Substitution" and b[2] == "Insertion" and a[1] + b[1] == a[0]:
            merged.append((a[0], f"{a[1]} {b[1]}", "Penulisan terpisah/gabung")); i += 2; continue
        if b and a[2] == "Insertion" and b[2] == "Substitution" and a[1] + b[1] == b[0]:
            merged.append((b[0], f"{a[1]} {b[1]}", "Penulisan terpisah/gabung")); i += 2; continue
        if b and a[2] == "Substitution" and b[2] == "Deletion" and a[0] + b[0] == a[1]:
            merged.append((f"{a[0]} {b[0]}", a[1], "Penulisan terpisah/gabung")); i += 2; continue
        merged.append(a); i += 1
    return merged, o


def sdi(refs, hyps):
    o = jiwer.process_words(list(refs), list(hyps))
    n = o.hits + o.substitutions + o.deletions
    return dict(N=n, C=o.hits, S=o.substitutions, D=o.deletions, I=o.insertions,
                WER=(o.substitutions + o.deletions + o.insertions) / n,
                CER=jiwer.cer(list(refs), list(hyps)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = load_reference()
    asr = pd.read_csv("data/interim/audio_calls.csv", dtype=str, keep_default_na=False)
    asr["id"] = asr["file"].str.extract(r"(\d+)\.\w+$")[0].str.zfill(3)
    d = ref.merge(asr[["id", "text", "durasi_detik"]].rename(columns={"text": "hyp_raw"}), on="id")
    d["ref"] = d["ref_raw"].map(norm)
    d["hyp"] = d["hyp_raw"].map(norm)
    d["durasi"] = d["durasi_detik"].astype(float)
    # tempo = kata yang benar-benar terucap (perkiraan dari transkrip) per detik rekaman; skrip tidak dipakai
    # karena perekam sering menambah kata sehingga rekamannya tampak "lambat".
    d["kata_per_detik"] = d["hyp"].str.split().str.len() / d["durasi"]
    cut = d["kata_per_detik"].quantile(2 / 3)
    d["kondisi"] = d["kata_per_detik"].map(lambda v: "Tempo cepat" if v > cut else "Baseline (tempo normal)")
    d["wer"] = [sdi([r], [h])["WER"] for r, h in zip(d["ref"], d["hyp"])]

    # ---------------- 1. WER per kondisi (S, D, I, N)
    rows = []
    for name, g in [("Semua rekaman", d)] + list(d.groupby("kondisi")):
        r = sdi(g["ref"], g["hyp"])
        rows.append(dict(kondisi=name, rekaman=len(g), kata_per_detik=round(g["kata_per_detik"].mean(), 2), **r))
    kond = pd.DataFrame(rows)
    kond.to_csv(OUT / "asr_kondisi.csv", index=False)
    print(f"Batas tempo cepat: > {cut:.2f} kata/detik\n")
    print(kond.round(3).to_string(index=False))

    # ---------------- 2. Latency & RTF streaming (terukur pada 12 rekaman, semua konfigurasi yang ada)
    srows = []
    for f in sorted(Path("reports").glob("*/streaming_eval_summary.csv")):
        s = pd.read_csv(f)
        cfg_f = f.parent / "streaming_eval_files.csv"
        cfg = pd.read_csv(cfg_f).iloc[0] if cfg_f.exists() else {}
        for _, x in s.iterrows():
            srows.append(dict(konfigurasi=f.parent.name, model=cfg.get("model", ""), beam=cfg.get("beam_size", ""),
                              kondisi=x["condition"], rekaman=x["files"], WER=x["WER"], CER=x["CER"],
                              latency_mean_s=x["latency_mean_s"], latency_p95_s=x["latency_p95_s"],
                              kata_pertama_s=x["first_word_s"], RTF=x["RTF_stream"], deteksi_benar=x["detect_acc"]))
    stream = pd.DataFrame(srows)
    stream.to_csv(OUT / "asr_streaming.csv", index=False)
    print("\n", stream.round(3).to_string(index=False))

    # ---------------- 3. Error analysis per kata
    err_rows, examples = [], []
    for _, x in d.iterrows():
        names = proper_nouns(x["ref_raw"])
        pairs, _ = align(x["ref"], x["hyp"])
        for rw, hw, kind in pairs:
            cat = category(rw.split()[0], names) if rw else "Sisipan (tidak ada di acuan)"
            err_rows.append(dict(id=x["id"], kondisi=x["kondisi"], reference=rw, system_output=hw, jenis=kind,
                                 kategori=cat))
        examples.append(dict(id=x["id"], modus=x["modus"], kondisi=x["kondisi"], wer=x["wer"],
                             reference=x["ref"], system_output=x["hyp"]))
    ea = pd.DataFrame(err_rows)
    ea.to_csv(OUT / "asr_error_analysis.csv", index=False)
    pd.DataFrame(examples).sort_values("wer", ascending=False).to_csv(OUT / "asr_contoh.csv", index=False)

    print("\nJenis kejadian:", Counter(ea["jenis"]))
    words = ea[ea["reference"] != ""]
    pola = (words.groupby("kategori")
            .agg(kata_acuan=("jenis", "size"),
                 salah=("jenis", lambda s: int(s.isin(["Substitution", "Deletion"]).sum())))
            .assign(tingkat_salah=lambda t: t["salah"] / t["kata_acuan"])
            .sort_values("tingkat_salah", ascending=False))
    pola.to_csv(OUT / "asr_pola_error.csv")
    print("\n", pola.round(3))
    subs = ea[ea["jenis"] == "Substitution"]
    print("\nSubstitusi paling sering:")
    print(subs.groupby(["reference", "system_output"]).size().sort_values(ascending=False).head(15))


if __name__ == "__main__":
    main()

"""
Evaluasi teknis ASR (terpisah dari UI): WER, latency, dan RTF Faster-Whisper LOKAL pada beberapa kondisi audio.

Yang diukur memakai mesin streaming dan pengaturan yang SAMA dengan aplikasi (StreamingASR + LIVE_PRESET,
model dimuat lewat fungsi yang sama dengan app). Audio diputar seolah-olah real-time: potongan 0,1 detik datang
berurutan, model memproses sambil audio terus masuk, sehingga latency yang tercatat setara dengan di aplikasi.

Kondisi (bisa dipilih lewat --conditions):
    clean          baseline, suara asli
    noise10        + noise latar (pink noise) SNR 10 dB      noise20 / noise5 juga tersedia
    fast / slow    tempo bicara 1,25x / 0,8x (nada tidak berubah)
    phone          kualitas telepon (300-3400 Hz, 8 kHz)

Sumber data:
  1. Default: rekaman proyek. Audio di data/raw/audio/, acuan dari data/raw/manual/spoken_reference.csv
     (kolom spoken_text = yang BENAR-BENAR diucapkan; bila kosong, dipakai skrip dan diberi peringatan).
  2. --manifest file.csv dengan kolom: audio,reference  (opsional kolom id). Path audio relatif terhadap file CSV.
     Cocok untuk rekaman baru, misalnya suara penguji user testing.

Contoh (dari folder root project):
    python scripts/evaluate_asr.py                                   # model bawaan app, 12 rekaman, clean+noise10+fast
    python scripts/evaluate_asr.py --model small --limit 0           # semua rekaman
    python scripts/evaluate_asr.py --manifest data/eval/rekaman_baru.csv --conditions clean,noise10

Output di reports/asr_eval/<model>/:
    summary.csv          satu baris per kondisi: N, S, D, I, WER, CER, latency, RTF
    per_file.csv         hasil tiap rekaman x kondisi (reference, system output, WER, latency)
    errors.csv           setiap kata: reference vs system output + jenis (Correct/Substitution/Deletion/Insertion)
    summary.md           tabel siap tempel ke laporan + contoh error
"""
from __future__ import annotations

import argparse
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.asr_report import align, category, proper_nouns  # noqa: E402
from src.eval.audio_conditions import CONDITIONS  # noqa: E402
from src.eval.streaming_eval import find_audio, load_audio, pad_tail, simulate_stream  # noqa: E402
from src.models.improved_baseline import norm  # noqa: E402
from src.realtime.asr_config import default_model  # noqa: E402
from src.realtime.streaming_asr import LIVE_PRESET  # noqa: E402

COND_LABEL = {"clean": "Baseline (bersih)", "noise20": "Noise SNR 20 dB", "noise10": "Noise SNR 10 dB",
              "noise5": "Noise SNR 5 dB", "fast": "Bicara cepat 1,25x", "slow": "Bicara lambat 0,8x",
              "phone": "Kualitas telepon", "phone_noise10": "Telepon + noise 10 dB"}


def load_items(args) -> pd.DataFrame:
    if args.manifest:
        m = Path(args.manifest)
        df = pd.read_csv(m, dtype=str, keep_default_na=False)
        if not {"audio", "reference"} <= set(df.columns):
            sys.exit("Manifest harus punya kolom 'audio' dan 'reference'.")
        df["id"] = df["id"] if "id" in df else [f"m{i + 1:03d}" for i in range(len(df))]
        df["path"] = [str((m.parent / a) if not Path(a).is_absolute() else Path(a)) for a in df["audio"]]
        df["ref_raw"], df["ref_source"] = df["reference"], "manifest"
        return df[["id", "path", "ref_raw", "ref_source"]]

    manual = pd.read_csv(ROOT / "data/raw/manual/manual_calls.csv", dtype=str, keep_default_na=False)
    manual["id"] = manual["id"].str.zfill(3)
    sp_path = ROOT / "data/raw/manual/spoken_reference.csv"
    spoken = {}
    if sp_path.exists():
        sp = pd.read_csv(sp_path, dtype=str, keep_default_na=False)
        spoken = dict(zip(sp["id"].str.zfill(3), sp["spoken_text"].str.strip()))
    if args.limit:
        per = math.ceil(args.limit / manual["modus"].nunique())
        manual = manual.groupby("modus", sort=False).head(per).head(args.limit)
    rows = []
    for r in manual.itertuples():
        p = find_audio(Path(args.audio_dir), r.audio_file)
        if p is None:
            continue
        sp_text = spoken.get(r.id, "")
        rows.append(dict(id=r.id, path=str(p), ref_raw=sp_text or r.text, ref_source="ucapan asli" if sp_text else "skrip"))
    if not rows:
        sys.exit(f"Tidak ada audio di {args.audio_dir}. Salin rekaman ke folder itu, atau pakai --manifest.")
    df = pd.DataFrame(rows)
    n_script = int((df["ref_source"] == "skrip").sum())
    if n_script:
        print(f"!! {n_script}/{len(df)} rekaman memakai SKRIP sebagai acuan (spoken_text kosong). Kata yang ditambah "
              f"pembicara akan terhitung insertion, jadi WER terlihat lebih tinggi dari kesalahan ASR sebenarnya.\n")
    return df


def load_model(args):
    if args.backend == "dummy":  # hanya untuk menguji alur skrip tanpa model; BUKAN hasil yang sah
        from src.realtime.streaming_asr import DummyBackend
        print("!! BACKEND DUMMY: angka WER tidak bermakna, hanya untuk uji alur skrip.\n")
        return DummyBackend(rtf=0.05)
    from src.inference.transcribe import get_faster_model
    from src.realtime.live_audio import SharedWhisperBackend

    from src.realtime.asr_config import device_and_compute
    print(f"Memuat Faster-Whisper '{args.model}' (lokal, {'/'.join(device_and_compute())}, bahasa id)...")
    backend = SharedWhisperBackend(get_faster_model(args.model), beam_size=args.beam)  # sama dengan aplikasi
    backend.transcribe_words(np.zeros(16000, dtype=np.float32))  # warm-up, agar file pertama tidak lebih lambat
    return backend


def sdi(refs, hyps):
    import jiwer

    o = jiwer.process_words(list(refs), [h if h else "-" for h in hyps])
    n = o.hits + o.substitutions + o.deletions
    return dict(N=n, C=o.hits, S=o.substitutions, D=o.deletions, I=o.insertions,
                WER=(o.substitutions + o.deletions + o.insertions) / n if n else float("nan"),
                CER=jiwer.cer(list(refs), [h if h else "-" for h in hyps]))


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=default_model(),
                    help="tiny/base/small/medium/large-v3-turbo (default sama dengan aplikasi: small di CPU, "
                         "large-v3-turbo bila ada GPU CUDA)")
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--conditions", default="clean,noise10,fast")
    ap.add_argument("--limit", type=int, default=12, help="jumlah rekaman proyek (0 = semua)")
    ap.add_argument("--manifest", default=None, help="CSV kolom audio,reference untuk rekaman sendiri")
    ap.add_argument("--audio-dir", default=str(ROOT / "data/raw/audio"))
    ap.add_argument("--out", default=str(ROOT / "reports/asr_eval"))
    ap.add_argument("--examples", type=int, default=15, help="jumlah contoh error per kondisi di summary.md")
    ap.add_argument("--backend", default="faster", choices=["faster", "dummy"], help=argparse.SUPPRESS)
    args = ap.parse_args()

    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in conds if c not in CONDITIONS]
    if unknown:
        sys.exit(f"Kondisi tidak dikenal: {unknown}. Pilihan: {', '.join(CONDITIONS)}")
    items = load_items(args)
    backend = load_model(args)
    out = Path(args.out) / (args.model if args.backend == "faster" else "dummy")
    out.mkdir(parents=True, exist_ok=True)

    per_file, errors, lat_pool = [], [], {c: [] for c in conds}
    for it in items.itertuples():
        base = pad_tail(load_audio(it.path))
        ref = norm(it.ref_raw)
        names = proper_nouns(it.ref_raw)
        for cond in conds:
            rng = np.random.default_rng(zlib.crc32(f"{it.id}-{cond}".encode()))
            x = CONDITIONS[cond](base.copy(), rng).astype(np.float32)
            res = simulate_stream(x, backend, LIVE_PRESET)
            hyp = norm(res["transcript"])
            lats = [u["latency"] for u in res["updates"]]
            lat_pool[cond] += lats
            m = sdi([ref], [hyp])
            per_file.append(dict(
                id=it.id, kondisi=cond, acuan=it.ref_source, reference=ref, system_output=hyp,
                N=m["N"], S=m["S"], D=m["D"], I=m["I"], WER=round(m["WER"], 4),
                latency_mean_s=round(float(np.mean(lats)), 3) if lats else float("nan"),
                latency_p95_s=round(float(np.percentile(lats, 95)), 3) if lats else float("nan"),
                kata_pertama_s=round(res["first_word_latency"], 3),
                RTF=round(res["proc_total"] / res["stream_sec"], 3) if res["stream_sec"] else float("nan"),
                pembaruan=res["n_updates"], durasi_audio_s=round(res["stream_sec"], 2)))
            pairs, _ = align(ref, hyp) if hyp else ([(w, "", "Deletion") for w in ref.split()], None)
            for rw, hw, kind in pairs:
                errors.append(dict(id=it.id, kondisi=cond, reference=rw, system_output=hw, jenis=kind,
                                   kategori=category(rw.split()[0], names) if rw else "Sisipan"))
            print(f"{it.id} {cond:8s} WER={m['WER']:.2f}  latency={per_file[-1]['latency_mean_s']}s  "
                  f"RTF={per_file[-1]['RTF']}")

    pf = pd.DataFrame(per_file)
    er = pd.DataFrame(errors)
    summ = []
    for cond in conds:
        g = pf[pf["kondisi"] == cond]
        m = sdi(g["reference"], g["system_output"])
        pool = lat_pool[cond]
        summ.append(dict(
            kondisi=COND_LABEL.get(cond, cond), rekaman=len(g), N=m["N"], S=m["S"], D=m["D"], I=m["I"],
            WER=round(m["WER"], 4), CER=round(m["CER"], 4),
            latency_mean_s=round(float(np.mean(pool)), 3) if pool else float("nan"),
            latency_median_s=round(float(np.median(pool)), 3) if pool else float("nan"),
            latency_p95_s=round(float(np.percentile(pool, 95)), 3) if pool else float("nan"),
            kata_pertama_s=round(float(g["kata_pertama_s"].mean()), 3),
            RTF=round(float((g["RTF"] * g["durasi_audio_s"]).sum() / g["durasi_audio_s"].sum()), 3)))
    sm = pd.DataFrame(summ)
    pf.to_csv(out / "per_file.csv", index=False)
    er.to_csv(out / "errors.csv", index=False)
    sm.to_csv(out / "summary.csv", index=False)

    # ---- ringkasan markdown untuk laporan
    md = [f"# Evaluasi ASR - Faster-Whisper {args.model} (lokal, beam {args.beam})", "",
          "WER = (S + D + I) / N. Latency = waktu teks tampil - waktu potongan audio terakhir yang diproses. "
          "RTF = waktu proses / durasi audio (< 1 = real-time).", "", md_table(sm), ""]
    wrong = er[er["jenis"] != "Correct"]
    pola = (er[er["reference"] != ""].groupby("kategori")["jenis"]
            .agg(kata="size", salah=lambda s: int(s.isin(["Substitution", "Deletion"]).sum())))
    pola["tingkat_salah"] = (pola["salah"] / pola["kata"]).round(3)
    md += ["## Pola error per kategori kata (semua kondisi)", "", md_table(pola.reset_index()), ""]
    for cond in conds:
        ex = wrong[wrong["kondisi"] == cond].head(args.examples)
        ok = er[(er["kondisi"] == cond) & (er["jenis"] == "Correct")].head(3)
        tbl = pd.concat([ok, ex])[["id", "reference", "system_output", "jenis"]]
        md += [f"## Contoh Reference vs System Output: {COND_LABEL.get(cond, cond)}", "", md_table(tbl), ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")

    pd.set_option("display.width", 220)
    print("\n" + sm.to_string(index=False))
    print("\nJenis kejadian per kondisi:\n", pd.crosstab(er["kondisi"], er["jenis"]))
    print(f"\nHasil tersimpan di {out}/ (summary.csv, per_file.csv, errors.csv, summary.md)")


if __name__ == "__main__":
    main()

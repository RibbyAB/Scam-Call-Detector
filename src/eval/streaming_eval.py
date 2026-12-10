"""
Eksperimen teknis untuk laporan: WER/CER, latency, RTF pada beberapa kondisi audio,
memakai mesin streaming yang SAMA dengan aplikasi live.

Rekaman diputar "seolah real-time": audio datang per 0,1 dtk, model memproses secara berurutan,
dan jam simulasi maju sebesar waktu proses sebenarnya. Kalau model lebih lambat dari audio
(RTF > 1), antrean menumpuk dan latency naik, sama seperti di aplikasi live.

Contoh (dari folder root project):
    python src/eval/streaming_eval.py --model small --limit 12 --conditions clean,phone,noise10
    python src/eval/streaming_eval.py --model small --limit 0 --conditions clean,phone,noise20,noise10,noise5,phone_noise10

--limit N : ambil N rekaman seimbang antar kelas (0 = semua 60). Mulai dari 12 dulu; tiap rekaman x kondisi
            memerlukan beberapa kali inference.
Referensi : kolom `spoken_text` di manual_calls.csv jika terisi (ucapan yang benar-benar terucap),
            kalau kosong memakai kolom `text` (skrip).
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.audio_conditions import CONDITIONS  # noqa: E402
from src.models.improved_baseline import norm  # noqa: E402
from src.realtime.streaming_asr import SR, StreamingASR, load_backend  # noqa: E402


# --------------------------------------------------------------------------- audio io
def load_audio(path) -> np.ndarray:
    try:
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-threads", "0", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
            capture_output=True, check=True,
        ).stdout
        return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0
    except (FileNotFoundError, subprocess.CalledProcessError):
        import soundfile as sf
        from scipy.signal import resample_poly

        x, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if sr != SR:
            g = math.gcd(int(sr), SR)
            x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
        return x


def pad_tail(x, sec=1.2):
    return np.concatenate([x, np.zeros(int(sec * SR), np.float32)])


# --------------------------------------------------------------------------- simulation
def simulate_stream(audio, backend, engine_kw=None, chunk_sec=0.1):
    """Putar `audio` sebagai aliran real-time. Mengembalikan dict hasil + daftar update."""
    eng = StreamingASR(backend, **(engine_kw or {}))
    n = int(chunk_sec * SR)
    chunks = [audio[i:i + n] for i in range(0, len(audio), n) if len(audio[i:i + n]) > 0]
    ends = np.cumsum([len(c) / SR for c in chunks])
    updates, t, i = [], 0.0, 0

    def rec(u, emit):
        updates.append({
            "emit": emit, "audio_end": u.audio_end, "latency": emit - u.audio_end, "proc": u.proc_time,
            "audio_dur": u.audio_dur, "is_final": u.is_final, "utt_start": u.utt_start,
            "has_text": bool(u.partial or u.committed),
        })

    while i < len(chunks):
        if t < ends[i]:
            t = ends[i]  # menunggu chunk berikutnya datang
        while i < len(chunks) and ends[i] <= t + 1e-9:
            eng.accept(chunks[i], float(ends[i]))
            i += 1
        u = eng.step()
        if u:
            t += u.proc_time
            rec(u, t)
    u = eng.flush()
    if u:
        t += u.proc_time
        rec(u, t)

    first = next((x for x in updates if x["has_text"]), None)
    return {
        "transcript": eng.transcript,
        "updates": updates,
        "n_updates": len(updates),
        "proc_total": sum(x["proc"] for x in updates),
        "stream_sec": float(ends[-1]) if len(ends) else 0.0,
        "first_word_latency": (first["emit"] - first["utt_start"]) if first else float("nan"),
    }


# --------------------------------------------------------------------------- experiment
def find_audio(audio_dir: Path, rel: str):
    p = audio_dir / rel
    if p.exists():
        return p
    stem = Path(rel).stem
    hits = sorted(audio_dir.rglob(f"{stem}.*"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "faster", "openai", "dummy"])
    ap.add_argument("--model", default="small")
    ap.add_argument("--language", default="id")
    ap.add_argument("--beam-size", type=int, default=1)
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--conditions", default="clean,phone,noise10")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--endpoint", type=float, default=0.8)
    ap.add_argument("--max-utt", type=float, default=15.0)
    ap.add_argument("--manual", default=str(ROOT / "data/raw/manual/manual_calls.csv"))
    ap.add_argument("--audio-dir", default=str(ROOT / "data/raw/audio"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    args = ap.parse_args()

    import jiwer

    df = pd.read_csv(args.manual, dtype=str, keep_default_na=False)
    df["id"] = df["id"].str.zfill(3)
    if args.limit:
        df = df.groupby("modus", sort=False).head(math.ceil(args.limit / df["modus"].nunique()))
    if "spoken_text" in df:
        ref_col = df["spoken_text"].where(df["spoken_text"].str.strip() != "", df["text"])
    else:
        ref_col = df["text"]
    df = df.assign(ref=ref_col.map(norm))

    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conds:
        if c not in CONDITIONS:
            sys.exit(f"Kondisi '{c}' tidak dikenal. Pilihan: {', '.join(CONDITIONS)}")

    backend = load_backend(args.backend, args.model, args.language,
                           beam_size=args.beam_size, compute_type=args.compute_type)
    engine_kw = dict(update_interval=args.interval, endpoint_silence=args.endpoint, max_utt=args.max_utt)

    try:
        from src.realtime.scam_scorer import ScamScorer
        scorer = ScamScorer()
    except FileNotFoundError:
        scorer = None
        print("(model deteksi penipuan belum ada; metrik deteksi dilewati)")

    audio_dir = Path(args.audio_dir)
    rows, lat_pool = [], {c: [] for c in conds}
    for r in df.itertuples():
        path = find_audio(audio_dir, r.audio_file)
        if path is None:
            print(f"[lewati] audio tidak ditemukan: {r.audio_file}")
            continue
        base = pad_tail(load_audio(path))
        for cond in conds:
            rng = np.random.default_rng(zlib.crc32(f"{r.id}-{cond}".encode()))
            x = CONDITIONS[cond](base.copy(), rng).astype(np.float32)
            res = simulate_stream(x, backend, engine_kw)
            hyp = norm(res["transcript"])
            lat = [u["latency"] for u in res["updates"]]
            lat_pool[cond].extend(lat)
            row = {
                "id": r.id, "modus": r.modus, "condition": cond, "backend": getattr(backend, "name", "?"),
                "model": args.model, "beam_size": args.beam_size, "compute_type": args.compute_type, "ref": r.ref, "hyp": hyp,
                "wer": jiwer.wer(r.ref, hyp) if hyp else 1.0,
                "cer": jiwer.cer(r.ref, hyp) if hyp else 1.0,
                "n_updates": res["n_updates"],
                "lat_mean": float(np.mean(lat)) if lat else float("nan"),
                "lat_p95": float(np.percentile(lat, 95)) if lat else float("nan"),
                "first_word_latency": res["first_word_latency"],
                "proc_total": res["proc_total"], "stream_sec": res["stream_sec"],
            }
            if scorer:
                s = scorer.score(hyp)
                row["scam_score"] = s["score"]
                row["scam_pred"] = int(s["score"] >= 0.5)
                row["scam_true"] = int(r.modus != "normal")
            rows.append(row)
            print(f"{r.id} {cond:14s} WER={row['wer']:.2f} lat={row['lat_mean']:.2f}s upd={row['n_updates']}")

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        sys.exit("Tidak ada rekaman yang diproses. Cek --audio-dir dan kolom audio_file.")

    summ = []
    for cond, g in res_df.groupby("condition", sort=False):
        pool = lat_pool[cond]
        s = {
            "condition": cond, "files": len(g),
            "WER": jiwer.wer(list(g["ref"]), [h if h else "-" for h in g["hyp"]]),
            "CER": jiwer.cer(list(g["ref"]), [h if h else "-" for h in g["hyp"]]),
            "latency_mean_s": float(np.mean(pool)) if pool else float("nan"),
            "latency_p95_s": float(np.percentile(pool, 95)) if pool else float("nan"),
            "first_word_s": float(g["first_word_latency"].mean()),
            "RTF_stream": float(g["proc_total"].sum() / g["stream_sec"].sum()),
        }
        if "scam_pred" in g:
            tr, pr = g["scam_true"], g["scam_pred"]
            s["detect_acc"] = float((tr == pr).mean())
            s["FPR"] = float(((pr == 1) & (tr == 0)).sum() / max((tr == 0).sum(), 1))
        summ.append(s)
    summ_df = pd.DataFrame(summ)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out / "streaming_eval_files.csv", index=False)
    summ_df.to_csv(out / "streaming_eval_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== RINGKASAN (per kondisi) ===")
    print(summ_df.round(3).to_string(index=False))
    print(f"\nTersimpan di {out}/streaming_eval_files.csv dan streaming_eval_summary.csv")
    print("RTF_stream < 1 berarti model sanggup real-time pada laptop ini.")


if __name__ == "__main__":
    main()

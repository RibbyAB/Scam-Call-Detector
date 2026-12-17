"""
Fine-tune IndoBERT untuk klasifikasi biner scam (1) vs normal (0).

Dua mode:
  cv     : cross-validation 5 fold berbasis grup pada 60 skrip nyata (fold ditahan = skrip manual + transkrip
           Whisper-nya). Training = skrip manual grup training + data sintetis. Angka ini yang dibandingkan
           dengan baseline di src/models/evaluate.py.
  final  : latih pada semua skrip manual + data sintetis, simpan ke models/indobert/ (dipakai app/predict).

Jalankan dari folder root project (disarankan di GPU, mis. Google Colab; di CPU juga bisa tapi lambat):
    pip install torch transformers
    python src/data/merge_dataset.py
    python src/models/train_indobert.py --mode cv
    python src/models/train_indobert.py --mode final

Opsi berguna:
    --model indobenchmark/indobert-base-p1   (default; bisa juga path lokal atau indolem/indobert-base-uncased)
    --epochs 4 --lr 2e-5 --batch-size 8 --max-len 128 --real-only (tanpa data sintetis)

CATATAN JUJUR: dengan ~225 contoh latih, hasil IndoBERT bisa berisik dan belum tentu mengalahkan TF-IDF.
Bandingkan di fold yang sama dan laporkan apa adanya.

Perbaikan 18 Des 2026 (IndoBERT lama memberi 7% pada penipuan yang terang-terangan meminta OTP):
  - label disimpan eksplisit di config (id2label {0: normal, 1: penipuan}); inferensi membaca indeks dari sini;
  - data diseimbangkan (contoh permintaan OTP langsung, lihat src/data/build_hard_negatives.py);
  - mode final memakai 15% data latih sebagai validasi: tiap epoch dicetak loss, F1, confusion matrix, dan sebaran
    probabilitas; bobot epoch terbaik (F1 validasi) yang disimpan, berhenti lebih awal bila tidak membaik;
  - UJI KEWAJARAN sebelum disimpan: set uji tambahan (data/eval/probe_sentences.csv, tidak pernah dilatih) + contoh
    diagnosis. Hasil ditulis ke models/indobert/train_info.json ("lulus_uji"). Model yang gagal tidak menimpa model
    lama kecuali dengan --force; aplikasi menampilkan peringatan bila model belum/tidak lulus uji.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from src.data.preprocess import clean_for_bert  # noqa: E402

MERGED = "data/processed/dataset_final.csv"
PROBE = "data/eval/probe_sentences.csv"
ID2LABEL = {0: "normal", 1: "penipuan"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}
# contoh diagnosis (juga dipakai scripts/diagnose_models.py). TIDAK ada di data latih.
DIAGNOSTIC = [
    ("penipuan minta OTP + hadiah", 1,
     "Halo, selamat siang. Kami dari perbankan ABC, kami ingin meminta kode OTP dan dikirimkan kepada kami karena itu "
     "diperlukan untuk proses lebih lanjut dalam hadiah yang akan Bapak terima."),
    ("normal, negasi OTP", 0,
     "Selamat sore, saya dari bagian verifikasi keamanan bank. Kami melihat ada percobaan masuk ke aplikasi mobile "
     "banking Anda dari perangkat baru 10 menit lalu. Kami tidak akan meminta kode OTP atau PIN Anda, mohon konfirmasi "
     "saja apakah benar Anda baru saja mencoba login?"),
    ("ambigu, HRD", None,
     "Selamat siang, saya dari HRD PT Maju Jaya. Lamaran Anda lolos seleksi berkas. Mohon konfirmasi kehadiran untuk "
     "wawancara hari Kamis jam sepuluh di kantor kami."),
]
# syarat lulus uji kewajaran (sengaja longgar: menangkap model rusak/terbalik/kolaps, bukan menuntut sempurna)
MIN_PROBE_AUC = 0.75
MIN_SCORE_SPREAD = 0.15   # selisih rata-rata skor penipuan vs normal; model kolaps memberi ~0
OUT_DIR = "models/indobert"
CV_CSV = "reports/indobert_cv.csv"
SEED = 42
THRESHOLD = 0.5


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_frames():
    if not os.path.exists(MERGED):
        sys.exit(f"{MERGED} belum ada. Jalankan: python src/data/merge_dataset.py")
    df = pd.read_csv(MERGED, dtype=str, keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["text_c"] = df["text"].map(clean_for_bert)
    manual = df[df["sumber"] == "manual"].set_index("group_id")
    asr = df[df["sumber"] == "rekaman_asr"].set_index("group_id")
    synth = df[df["split"] == "train_only"]
    return manual, asr, synth


def train_model(texts, labels, args, device, val=None):
    """Fine-tune dan kembalikan (tokenizer, model). `val` = (teks, label) untuk memilih epoch terbaik (opsional)."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID).to(device)

    enc = tok(list(texts), truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
    ds = list(zip(enc["input_ids"], enc["attention_mask"], torch.tensor(list(labels))))
    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, generator=g)

    # bobot kelas agar seimbang
    counts = np.bincount(np.asarray(labels), minlength=2).astype(float)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    best_f1, best_state, bad = -1.0, None, 0
    for ep in range(args.epochs):
        model.train()
        run = 0.0
        for ids, mask, y in loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            loss = loss_fn(model(input_ids=ids, attention_mask=mask).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            run += loss.item() * len(y)
        msg = f"    epoch {ep + 1}/{args.epochs}  loss={run / len(ds):.4f}"
        if val is not None:
            vs = scam_scores(tok, model, val[0], args, device)
            m = metrics(val[1], vs)
            msg += (f"  | val F1={m['F1_scam']:.3f} AUC={m['AUC']:.3f} CM={confusion(val[1], vs)} "
                    f"skor penipuan={np.mean(vs[np.asarray(val[1]) == 1]):.2f} normal={np.mean(vs[np.asarray(val[1]) == 0]):.2f}")
            if m["F1_scam"] > best_f1 + 1e-4:
                best_f1, bad = m["F1_scam"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
        print(msg)
        if val is not None and bad >= args.patience:
            print(f"    berhenti lebih awal: F1 validasi tidak membaik {args.patience} epoch")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"    memakai bobot epoch terbaik (F1 validasi {best_f1:.3f})")
    model.eval()
    return tok, model


def confusion(y, score):
    """[[TN, FP], [FN, TP]] pada ambang THRESHOLD."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(score) >= THRESHOLD
    return [[int((~y & ~p).sum()), int((~y & p).sum())], [int((y & ~p).sum()), int((y & p).sum())]]


def scam_scores(tok, model, texts, args, device):
    """Probabilitas kelas scam (1) untuk tiap teks."""
    import torch

    model.eval()
    out = []
    texts = list(texts)
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def metrics(y, score):
    y = np.asarray(y).astype(bool)
    pred = score >= THRESHOLD
    neg, pos = (~y).sum(), y.sum()
    return {
        "acc_biner": accuracy_score(y, pred), "F1_scam": f1_score(y, pred),
        "AUC": roc_auc_score(y, score) if 0 < pos < len(y) else np.nan,
        "FPR": (pred & ~y).sum() / max(neg, 1), "FNR": (~pred & y).sum() / max(pos, 1),
    }


def device_name():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def run_cv(args):
    manual, asr, synth = load_frames()
    device = device_name()
    print(f"Device: {device}  | model: {args.model}  | sintetis: {'tidak' if args.real_only else len(synth)}")
    gids, modus = manual.index.values, manual["modus"].values
    rows = []
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(gids, modus)):
        print(f"[fold {fold + 1}/5]")
        set_seed(args.seed + fold)
        tr_m, te_m = manual.iloc[tr], manual.iloc[te]
        X, y = list(tr_m["text_c"]), list(tr_m["label"])
        if not args.real_only:
            X += list(synth["text_c"])
            y += list(synth["label"])
        tok, model = train_model(X, y, args, device)
        tests = {"teks asli": te_m}
        if set(te_m.index) <= set(asr.index):
            tests["transkrip Whisper"] = asr.loc[te_m.index]
        for src, d in tests.items():
            sc = scam_scores(tok, model, d["text_c"], args, device)
            y = np.asarray(d["label"])
            rows.append({"fold": fold, "sumber_uji": src, **metrics(y, sc), "CM": confusion(y, sc),
                         "skor_penipuan_mean": float(sc[y == 1].mean()), "skor_normal_mean": float(sc[y == 0].mean())})
            print(f"    {src}: CM [[TN,FP],[FN,TP]]={rows[-1]['CM']}  rata-rata skor penipuan="
                  f"{rows[-1]['skor_penipuan_mean']:.2f} normal={rows[-1]['skor_normal_mean']:.2f}")
        del model
    res = pd.DataFrame(rows)
    summ = res.groupby("sumber_uji")[["acc_biner", "F1_scam", "AUC", "FPR", "FNR"]].agg(["mean", "std"]).round(3)
    print("\nIndoBERT 5-fold CV (mean, std antar-fold):\n", summ.to_string())
    os.makedirs(os.path.dirname(CV_CSV), exist_ok=True)
    res.to_csv(CV_CSV, index=False)
    print("Disimpan:", CV_CSV)


def sanity_check(tok, model, args, device):
    """Uji kewajaran pada data yang TIDAK pernah dilatih. Mengembalikan dict hasil + 'lulus_uji'."""
    out = {"diagnosis": []}
    for name, lab, text in DIAGNOSTIC:
        sc = float(scam_scores(tok, model, [clean_for_bert(text)], args, device)[0])
        out["diagnosis"].append({"contoh": name, "label": lab, "skor_penipuan": round(sc, 3)})
        print(f"    [diagnosis] {name:28s} P(penipuan)={sc:.3f}")
    ok = True
    if os.path.exists(PROBE):
        pr = pd.read_csv(PROBE)
        sc = scam_scores(tok, model, pr["text"].map(clean_for_bert), args, device)
        y = pr["label"].astype(int).values
        m = metrics(y, sc)
        spread = float(sc[y == 1].mean() - sc[y == 0].mean())
        out["probe"] = {"n": int(len(y)), "AUC": round(float(m["AUC"]), 3), "F1": round(float(m["F1_scam"]), 3),
                        "CM": confusion(y, sc), "selisih_rata2": round(spread, 3)}
        print(f"    [probe] AUC={m['AUC']:.3f} F1={m['F1_scam']:.3f} CM={confusion(y, sc)} selisih rata-rata={spread:.2f}")
        ok = m["AUC"] >= MIN_PROBE_AUC and spread >= MIN_SCORE_SPREAD
    # contoh penipuan yang terang-terangan harus di atas contoh normal
    d = {x["contoh"]: x["skor_penipuan"] for x in out["diagnosis"]}
    ok = ok and d[DIAGNOSTIC[0][0]] > d[DIAGNOSTIC[1][0]]
    out["lulus_uji"] = bool(ok)
    return out


def run_final(args):
    manual, _, synth = load_frames()
    device = device_name()
    X, y = list(manual["text_c"]), list(manual["label"])
    if not args.real_only:
        X += list(synth["text_c"])
        y += list(synth["label"])
    # 15% validasi (stratified) untuk memilih epoch terbaik; skrip nyata dan sintetis sama-sama bisa terpilih
    from sklearn.model_selection import train_test_split

    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=args.seed)
    print(f"Training final pada {len(Xtr)} contoh, validasi {len(Xva)} ({device}); label: {ID2LABEL}")
    set_seed(args.seed)
    tok, model = train_model(Xtr, ytr, args, device, val=(Xva, yva))
    print("Uji kewajaran (data yang tidak dilatih):")
    sanity = sanity_check(tok, model, args, device)
    out_dir = OUT_DIR
    if not sanity["lulus_uji"]:
        print("\n!!! MODEL TIDAK LULUS UJI KEWAJARAN (probabilitas kolaps/terbalik atau AUC probe rendah).")
        if not args.force:
            out_dir = OUT_DIR + "_gagal"
            print(f"!!! Model lama di {OUT_DIR} TIDAK ditimpa. Model ini disimpan ke {out_dir} untuk diperiksa. "
                  "Coba --epochs 10 --lr 3e-5, atau pakai --force bila tetap ingin memakainya.")
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "train_info.json"), "w", encoding="utf-8") as f:
        json.dump({"base_model": args.model, "n_train": len(Xtr), "n_val": len(Xva), "epochs_max": args.epochs,
                   "lr": args.lr, "batch_size": args.batch_size, "max_len": args.max_len, "real_only": args.real_only,
                   "seed": args.seed, "id2label": ID2LABEL, "uji": sanity, "lulus_uji": sanity["lulus_uji"]},
                  f, indent=2, ensure_ascii=False)
    print("Model disimpan ke", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "final"], required=True)
    ap.add_argument("--model", default="indobenchmark/indobert-base-p1")
    ap.add_argument("--epochs", type=int, default=8, help="maksimum; berhenti lebih awal bila validasi tidak membaik")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--force", action="store_true", help="simpan ke models/indobert walau gagal uji kewajaran")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--real-only", action="store_true", help="tanpa data sintetis")
    a = ap.parse_args()
    run_cv(a) if a.mode == "cv" else run_final(a)

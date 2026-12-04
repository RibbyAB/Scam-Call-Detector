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

CATATAN JUJUR: dengan ~150 contoh latih, hasil IndoBERT bisa berisik dan belum tentu mengalahkan TF-IDF.
Bandingkan di fold yang sama dan laporkan apa adanya.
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


def train_model(texts, labels, args, device):
    """Fine-tune dan kembalikan (tokenizer, model)."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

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

    model.train()
    for ep in range(args.epochs):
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
        print(f"    epoch {ep + 1}/{args.epochs}  loss={run / len(ds):.4f}")
    return tok, model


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
            rows.append({"fold": fold, "sumber_uji": src, **metrics(d["label"], scam_scores(tok, model, d["text_c"], args, device))})
        del model
    res = pd.DataFrame(rows)
    summ = res.groupby("sumber_uji")[["acc_biner", "F1_scam", "AUC", "FPR", "FNR"]].agg(["mean", "std"]).round(3)
    print("\nIndoBERT 5-fold CV (mean, std antar-fold):\n", summ.to_string())
    os.makedirs(os.path.dirname(CV_CSV), exist_ok=True)
    res.to_csv(CV_CSV, index=False)
    print("Disimpan:", CV_CSV)


def run_final(args):
    manual, _, synth = load_frames()
    device = device_name()
    X, y = list(manual["text_c"]), list(manual["label"])
    if not args.real_only:
        X += list(synth["text_c"])
        y += list(synth["label"])
    print(f"Training final pada {len(X)} contoh ({device}) ...")
    set_seed(args.seed)
    tok, model = train_model(X, y, args, device)
    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    with open(os.path.join(OUT_DIR, "train_info.json"), "w", encoding="utf-8") as f:
        json.dump({"base_model": args.model, "n_train": len(X), "epochs": args.epochs, "lr": args.lr,
                   "batch_size": args.batch_size, "max_len": args.max_len, "real_only": args.real_only,
                   "seed": args.seed}, f, indent=2)
    print("Model disimpan ke", OUT_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "final"], required=True)
    ap.add_argument("--model", default="indobenchmark/indobert-base-p1")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--real-only", action="store_true", help="tanpa data sintetis")
    a = ap.parse_args()
    run_cv(a) if a.mode == "cv" else run_final(a)

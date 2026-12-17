"""
Diagnosis cepat model deteksi penipuan: model mana yang benar-benar dimuat dan berapa probabilitas mentahnya.

    python scripts/diagnose_models.py
    python scripts/diagnose_models.py "kalimat lain yang ingin dicek"

Untuk tiap contoh (default: 3 contoh di src/models/train_indobert.py:DIAGNOSTIC) dicetak:
  TF-IDF   : P(normal), P(penipuan) = 1 - P(normal), modus teratas, skor setelah aturan, tingkat
  IndoBERT : logits kedua kelas, softmax kedua kelas (dengan nama label dari config), indeks yang dipakai sebagai
             "penipuan", skor setelah aturan, tingkat
Ditambah info checkpoint: path, waktu ubah, versi model TF-IDF, id2label, train_info.json, status uji kewajaran.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import src.inference.predict as P  # noqa: E402
from src.models.improved_baseline import MODEL_VERSION  # noqa: E402
from src.models.train_indobert import DIAGNOSTIC  # noqa: E402


def stamp(path):
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
    except OSError:
        return "-"


def tfidf_info():
    print("== TF-IDF (mode Cepat) ==")
    print(f"  file      : {os.path.abspath(P.MODEL_OUT)} (diubah {stamp(P.MODEL_OUT)})")
    if not os.path.exists(P.MODEL_OUT):
        print("  TIDAK ADA. Latih: python src/models/improved_baseline.py")
        return False
    b = P._load()
    print(f"  versi     : {b.get('version', 'lama (tanpa versi)')}  | versi kode: {MODEL_VERSION}  | status: {P.model_status()}")
    return True


def bert_info():
    print("== IndoBERT (mode Mendalam) ==")
    print(f"  folder    : {os.path.abspath(P.BERT_DIR)} (config diubah {stamp(os.path.join(P.BERT_DIR, 'config.json'))})")
    st = P.bert_status()
    print(f"  status    : {st}")
    if st == "missing":
        print("  TIDAK ADA. Latih: python src/models/train_indobert.py --mode final")
        return False
    try:
        cfg = json.load(open(os.path.join(P.BERT_DIR, "config.json"), encoding="utf-8"))
        print(f"  id2label  : {cfg.get('id2label')}  | base: {cfg.get('_name_or_path', '?')}")
        if cfg.get("id2label") in (None, {"0": "LABEL_0", "1": "LABEL_1"}):
            print("  catatan   : nama label tidak disimpan (checkpoint dari skrip lama); indeks 1 dianggap penipuan")
    except (OSError, ValueError) as e:
        print("  config.json tidak terbaca:", e)
    info = P.bert_info()
    if info:
        print(f"  train_info: n_train={info.get('n_train')} epochs={info.get('epochs', info.get('epochs_max'))} "
              f"lr={info.get('lr')} lulus_uji={info.get('lulus_uji', 'tidak dicatat')}")
        if "uji" in info:
            print(f"  uji probe : {info['uji'].get('probe')}")
    else:
        print("  train_info.json tidak ada: model belum pernah melewati uji kewajaran")
    if st == "gagal_uji":
        print("  !!! model ini GAGAL uji kewajaran saat dilatih; jangan dipercaya")
    return True


def bert_raw(text):
    import torch

    from src.data.preprocess import clean_for_bert

    tok, model, device = P.load_bert()
    enc = tok(clean_for_bert(text), truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = model(**enc).logits[0]
    probs = torch.softmax(logits, dim=-1)
    names = model.config.id2label
    return ([round(float(x), 3) for x in logits], {names.get(i, i): round(float(probs[i]), 3) for i in range(len(probs))},
            P.scam_index(model.config))


def main():
    texts = [(f"input {i + 1}", None, t) for i, t in enumerate(sys.argv[1:])] or DIAGNOSTIC
    has_tfidf = tfidf_info()
    print()
    has_bert = bert_info()
    for name, label, text in texts:
        exp = {1: "penipuan", 0: "normal", None: "ambigu"}[label]
        print(f"\n--- {name} (seharusnya: {exp})\n    {text[:150]}{'…' if len(text) > 150 else ''}")
        if has_tfidf:
            r = P.predict_text(text)
            probs = r["probabilitas"]
            print(f"  TF-IDF   P(normal)={probs.get('normal')}  P(penipuan)={r['skor_model']}  modus={r['jenis']}"
                  f"  -> skor akhir {r['scam_score']} {r['level']}  tanda={[f['nama'] for f in r['tanda_bahaya']]}")
            if r.get("catatan"):
                print(f"           aturan: {r['catatan']}")
        if has_bert:
            try:
                logits, probs, idx = bert_raw(text)
                r = P.predict_bert(text)
                print(f"  IndoBERT logits={logits}  softmax={probs}  indeks penipuan={idx}"
                      f"  -> skor akhir {r['scam_score']} {r['level']}")
                if r.get("catatan"):
                    print(f"           aturan: {r['catatan']}")
            except ImportError as e:
                print(f"  IndoBERT tidak bisa dijalankan: {e} (pip install torch transformers)")
                has_bert = False


if __name__ == "__main__":
    main()

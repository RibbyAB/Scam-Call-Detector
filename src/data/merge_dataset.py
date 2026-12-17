"""
Gabungkan semua sumber data jadi satu CSV: data/processed/dataset_final.csv

Kolom output:
    text, label, modus, modus_asli, sumber, group_id, red_flags, flags_annotated, split

Aturan penting (supaya evaluasi tidak bocor):
  - split = "real"       : skrip manual Anda + transkrip Whisper dari rekaman Anda.
                           Skrip manual dan transkrip Whisper-nya SATU group_id (manual_001, ...),
                           jadi harus selalu masuk fold yang sama. Dipakai untuk evaluasi.
  - split = "train_only" : data sintetis (Groq dan/atau extra_calls.csv). Hanya untuk training.
  - modus untuk label 0 selalu "normal"; nama aslinya disimpan di modus_asli.
  - flags_annotated = False untuk data yang tidak punya anotasi red_flags (hasil Groq),
    supaya model tanda bahaya tidak belajar bahwa "tanpa tanda = aman".

Jalankan dari folder root project:
    python src/data/merge_dataset.py
"""
import os

import pandas as pd

MANUAL = "data/raw/manual/manual_calls.csv"
AUDIO = "data/interim/audio_calls.csv"
SYNTHETIC = [  # (path, flags_annotated)
    ("data/interim/extra_calls.csv", True),      # python src/data/build_extra_data.py
    ("data/interim/synthetic_calls.csv", False),  # python src/data/generate_synthetic.py (butuh GROQ_API_KEY)
    ("data/interim/hard_negatives.csv", True),   # python src/data/build_hard_negatives.py (negasi/konteks aman)
]
OUTPUT = "data/processed/dataset_final.csv"
COLS = ["text", "label", "modus", "modus_asli", "sumber", "group_id", "red_flags", "flags_annotated", "split"]


def load_real() -> pd.DataFrame:
    manual = pd.read_csv(MANUAL, dtype=str, keep_default_na=False)
    manual["id"] = manual["id"].str.zfill(3)
    out = pd.DataFrame({
        "text": manual["text"], "label": manual["label"].astype(int), "modus": manual["modus"],
        "modus_asli": manual["modus"], "sumber": "manual", "group_id": "manual_" + manual["id"],
        "red_flags": manual["red_flags"], "flags_annotated": True, "split": "real",
    })
    if os.path.exists(AUDIO):
        audio = pd.read_csv(AUDIO, dtype=str, keep_default_na=False)
        audio["id"] = audio["file"].str.extract(r"(\d+)\.\w+$")[0].str.zfill(3)
        audio = audio.merge(manual[["id", "red_flags"]], on="id", how="left")
        asr = pd.DataFrame({
            "text": audio["text"], "label": audio["label"].astype(int), "modus": audio["modus"],
            "modus_asli": audio["modus"], "sumber": "rekaman_asr", "group_id": "manual_" + audio["id"],
            "red_flags": audio["red_flags"].fillna(""), "flags_annotated": audio["red_flags"].notna(),
            "split": "real",
        })
        out = pd.concat([out, asr], ignore_index=True)
    else:
        print("SKIP", AUDIO, "(belum ada)")
    # modus transkrip harus sama dengan modus skrip asalnya (nama file bisa beda penulisan)
    manual_modus = dict(zip("manual_" + manual["id"], manual["modus"]))
    out["modus"] = out["group_id"].map(manual_modus).fillna(out["modus"])
    out["modus_asli"] = out["modus"]
    return out


def load_synthetic() -> pd.DataFrame:
    parts = []
    for path, annotated in SYNTHETIC:
        if not os.path.exists(path):
            print("SKIP", path, "(belum ada)")
            continue
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
        d["label"] = d["label"].astype(int)
        d["modus_asli"] = d["modus_asli"] if "modus_asli" in d else d["modus"]
        d["modus"] = d["modus"].where(d["label"] == 1, "normal")
        for c, default in [("red_flags", ""), ("group_id", None)]:
            if c not in d:
                d[c] = default if default is not None else [f"{os.path.basename(path)}_{i}" for i in range(len(d))]
        d["flags_annotated"] = annotated
        d["split"] = "train_only"
        parts.append(d[COLS])
        print("OK  ", path, len(d))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)


def main():
    real, synth = load_real(), load_synthetic()
    df = pd.concat([real[COLS], synth[COLS]], ignore_index=True)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip() != ""]
    # duplikat teks: yang "real" menang atas sintetis (urutan concat sudah real dulu)
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    print(f"\n{len(df)} baris -> {OUTPUT}")
    print(df.groupby(["split", "sumber", "label"]).size().to_string())
    print("\nModus (label 1) per split:")
    print(df[df["label"] == 1].groupby(["split", "modus"]).size().to_string())


if __name__ == "__main__":
    main()

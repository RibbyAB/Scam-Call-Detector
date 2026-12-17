"""
Uji cepat fungsi prediksi penipuan pada beberapa skenario, untuk dokumentasi laporan.

Menampilkan skor, verdict, tingkat risiko, jenis, dan tanda bahaya untuk kalimat normal, penipuan jelas,
kalimat ambigu, transkrip Whisper yang berantakan, serta input bermasalah (kosong, emoji, angka sangat panjang).
IndoBERT ikut diuji bila modelnya sudah dilatih (models/indobert).

    python scripts/evaluate_detection.py
    python scripts/evaluate_detection.py "teks sendiri yang ingin dicek"
Output juga disimpan ke reports/detection_scenarios.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.predict import bert_available, predict_bert, predict_text  # noqa: E402

SCENARIOS = [
    ("Normal", "Halo Bu, ini Rina dari kantor. Besok rapatnya dimajukan jam sembilan pagi ya, tolong kabari yang lain juga."),
    ("Penipuan jelas", "Selamat siang Pak, kami dari Bank Nusantara bagian keamanan. Ada transaksi mencurigakan di rekening "
                       "Bapak. Untuk memblokir transaksi itu, mohon sebutkan kode OTP yang baru saja masuk ke ponsel Bapak."),
    ("Penipuan halus", "Selamat siang Bu, saya dari bagian layanan pelanggan. Sebentar lagi ada pesan berisi enam angka, "
                       "mohon dibacakan ke saya supaya data Ibu bisa kami amankan."),
    ("Ambigu (normal, ada kata sensitif)", "Pak, uang arisan bulan ini sudah saya transfer ke rekening Bapak tadi pagi, tolong dicek ya."),
    ("Ambigu (bank mengingatkan)", "Halo Bu, ini dari bank, kami hanya mengingatkan bahwa petugas kami tidak pernah meminta kode OTP."),
    ("Negasi aman (verifikasi login)", "Selamat sore, saya dari bagian verifikasi keamanan bank. Kami melihat ada percobaan "
                                       "masuk ke aplikasi mobile banking Anda dari perangkat baru 10 menit lalu. Kami tidak akan "
                                       "meminta kode OTP atau PIN Anda, mohon konfirmasi saja apakah benar Anda baru saja mencoba login?"),
    ("Penipuan berkedok negasi", "Kami tidak meminta PIN Bapak, cukup sebutkan kode verifikasi yang baru masuk lewat SMS sekarang."),
    ("Transkrip Whisper berantakan", "sama sorepa kami dari bang nusantara ada transaksi mencurigakan di rekeni bapak mohon "
                                     "sebutkan kode otp yang baru saja masuk ke ponsel bapak"),
    ("Input kosong", ""),
    ("Hanya tanda baca/emoji", "... 😀😀 !!!"),
    ("Terlalu pendek", "halo pak"),
    ("Angka sangat panjang", "transfer ke rekening 0812345678901234567890123456789 sekarang"),
]


from src.models.thresholds import level  # noqa: E402  (ambang terkalibrasi, sama dengan aplikasi)


def main():
    cases = [("Teks pengguna", " ".join(sys.argv[1:]))] if len(sys.argv) > 1 else SCENARIOS
    engines = [("Analisis Cepat (TF-IDF)", predict_text)]
    if bert_available():
        engines.append(("Analisis Konteks AI (IndoBERT)", predict_bert))
    else:
        print("(IndoBERT belum dilatih: hanya Analisis Cepat yang diuji. "
              "Latih dengan: python src/models/train_indobert.py --mode final)\n")
    rows = []
    for name, fn in engines:
        for label, text in cases:
            try:
                r = fn(text)
                err = ""
            except Exception as e:  # noqa: BLE001  (dicatat sebagai temuan, bukan dihentikan)
                r, err = {"scam_score": float("nan"), "verdict": "ERROR", "jenis": None, "tanda_bahaya": []}, repr(e)
            rows.append({
                "mesin": name, "skenario": label, "teks": (text[:70] + "…") if len(text) > 70 else text,
                "skor": r["scam_score"], "verdict": r["verdict"],
                "tingkat": level(r["scam_score"]) if r["verdict"] not in ("BELUM_CUKUP", "ERROR") else "-",
                "jenis": r.get("jenis") or "-",
                "tanda_bahaya": ", ".join(f["nama"] for f in r.get("tanda_bahaya", [])) or "-",
                "error": err,
            })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(df.drop(columns=["teks"]).to_string(index=False))
    crashes = (df["verdict"] == "ERROR").sum()
    print(f"\n{len(df)} pengujian, {crashes} error.")
    out = ROOT / "reports/detection_scenarios.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Disimpan: {out}")


if __name__ == "__main__":
    main()

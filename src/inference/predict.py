"""Teks -> prediksi scam/normal memakai model baseline v2 (TF-IDF kata+karakter + Logistic Regression).

Dipakai oleh app/streamlit_app.py, bisa juga dari terminal (jalankan dari folder root project):
    python -m src.inference.predict "Selamat siang Pak, kami dari bank, sebutkan kode OTP Anda"
    python -m src.inference.predict --bert "..."     # pakai IndoBERT (setelah train_indobert.py --mode final)
"""
import functools
import os
import sys
import threading

import joblib

from src.models.improved_baseline import MODEL_OUT, MODEL_VERSION, norm
from src.models.negation import filter_flags
from src.models.risk_guard import assess, refine_modus
from src.models.thresholds import WASPADA_MIN, level

THRESHOLD = WASPADA_MIN  # skor >= ini mulai diberi peringatan (WASPADA); BAHAYA mulai thresholds.BAHAYA_MIN
MIN_WORDS = 3         # teks dengan kata bermakna lebih sedikit dari ini belum dinilai (mis. "...", emoji, "halo")
FLAG_THRESHOLD = 0.4  # probabilitas minimum agar tanda bahaya ditampilkan

BERT_DIR = "models/indobert"   # dibuat oleh: python src/models/train_indobert.py --mode final

_bundle = None
_bundle_mtime = None
_bert = None
_bert_lock = threading.Lock()   # tab teks dan thread mikrofon bisa memuat model bersamaan
_scam_idx = 1

RETRAIN_CMD = ("python src/data/build_hard_negatives.py && python src/data/merge_dataset.py && "
               "python src/models/improved_baseline.py")


def model_mtime() -> float | None:
    return os.path.getmtime(MODEL_OUT) if os.path.exists(MODEL_OUT) else None


def model_status() -> str:
    """'ok', 'missing', atau 'outdated' (model dilatih dengan kode/data lama, harus dilatih ulang)."""
    if not os.path.exists(MODEL_OUT):
        return "missing"
    return "ok" if _load().get("version") == MODEL_VERSION else "outdated"


def _load():
    """Muat model TF-IDF; dimuat ulang otomatis bila file model berubah (mis. setelah dilatih ulang)."""
    global _bundle, _bundle_mtime
    mtime = model_mtime()
    if mtime is None:
        raise FileNotFoundError(
            f"Model '{MODEL_OUT}' tidak ditemukan. Latih dulu: python src/models/improved_baseline.py"
        )
    if _bundle is None or mtime != _bundle_mtime:
        _bundle, _bundle_mtime = joblib.load(MODEL_OUT), mtime
    return _bundle


def flag_probs(t: str) -> dict:
    """Probabilitas tiap tanda bahaya untuk teks ternormalisasi `t` (model TF-IDF)."""
    b = _load()
    return dict(zip(b["flag_names"], (float(v) for v in b["flag_model"].predict_proba([t])[0])))


def _too_short(t: str) -> bool:
    return len([w for w in t.split() if any(ch.isalpha() for ch in w)]) < MIN_WORDS


def insufficient_result(text) -> dict:
    """Hasil netral untuk teks kosong/terlalu pendek: tidak dinilai, bukan error."""
    return {
        "scam_score": 0.0,
        "verdict": "BELUM_CUKUP",
        "level": "-",
        "jenis": None,
        "probabilitas": {},
        "tanda_bahaya": [],
        "pesan": "Teks kosong atau terlalu pendek untuk dinilai." if not norm(text) else
                 f"Teks terlalu pendek untuk dinilai (minimal {MIN_WORDS} kata).",
    }


def predict_text(text: str, threshold: float = THRESHOLD, flag_threshold: float = FLAG_THRESHOLD) -> dict:
    """Kembalikan dict: scam_score (0-1), verdict (NORMAL/WASPADA/PENIPUAN), level (AMAN/WASPADA/BAHAYA), jenis,
    probabilitas per kelas, tanda_bahaya (+probabilitas). `threshold` = batas mulai WASPADA.

    Teks kosong, None, hanya tanda baca/emoji, atau kurang dari MIN_WORDS kata tidak menimbulkan error:
    hasilnya verdict "BELUM_CUKUP" dengan skor 0.
    """
    t = norm(text)
    if _too_short(t):
        return insufficient_result(text)
    bundle = _load()

    probs = bundle["type_model"].predict_proba([t])[0]
    p = dict(zip(bundle["type_model"].classes_, (float(x) for x in probs)))
    model_score = 1.0 - p.get("normal", 0.0)
    scam_types = {k: v for k, v in p.items() if k != "normal"}

    fp = flag_probs(t)
    # pengaman 1: "Meminta kode OTP / PIN" tidak ditampilkan bila kalimat hanya menegaskan TIDAK akan meminta
    fp = {n: v for n, v in fp.items() if n in set(filter_flags(t, list(fp)))}
    # pengaman 2: minta OTP/PIN -> minimal BAHAYA; satu sinyal lemah tanpa permintaan apa pun -> maks. WASPADA
    g = assess(model_score, t, fp)
    scam_score, catatan = g.score, g.note
    for f in g.extra_flags:  # tanda dari aturan eksplisit ditampilkan walau model tanda bahaya melewatkannya
        fp[f] = max(fp.get(f, 0.0), 1.0)
    lvl = level(scam_score, threshold)
    flags = [{"nama": n, "prob": round(v, 3)} for n, v in sorted(fp.items(), key=lambda x: -x[1]) if v >= flag_threshold]
    return {
        "mode": "cepat",
        "model_version": bundle.get("version", "lama (tanpa versi)"),
        "skor_model": round(model_score, 3),
        "catatan": catatan,
        "scam_score": round(scam_score, 3),
        "verdict": _verdict(lvl),
        "level": lvl,
        "jenis": refine_modus(t, scam_types) if lvl != "AMAN" else None,
        "probabilitas": {k: round(v, 3) for k, v in sorted(p.items(), key=lambda x: -x[1])},
        "tanda_bahaya": flags if lvl != "AMAN" else [],
    }


def _verdict(lvl: str) -> str:
    return {"BAHAYA": "PENIPUAN", "WASPADA": "WASPADA", "AMAN": "NORMAL"}[lvl]


def bert_available() -> bool:
    return os.path.isdir(BERT_DIR) and os.path.exists(os.path.join(BERT_DIR, "config.json"))


def bert_info() -> dict:
    """Isi models/indobert/train_info.json (kosong bila tidak ada)."""
    import json

    try:
        with open(os.path.join(BERT_DIR, "train_info.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def bert_status() -> str:
    """'missing', 'ok' (lulus uji kewajaran), 'belum_diuji' (dilatih dengan skrip lama, tanpa uji),
    atau 'gagal_uji'."""
    if not bert_available():
        return "missing"
    info = bert_info()
    if "lulus_uji" not in info:
        return "belum_diuji"
    return "ok" if info["lulus_uji"] else "gagal_uji"


def scam_index(config) -> int:
    """Indeks kelas penipuan dari config model (id2label). Checkpoint lama tanpa nama label: indeks 1
    (train_indobert.py selalu memakai label 1 = penipuan)."""
    for name in ("penipuan", "scam", "fraud"):
        for label, idx in (getattr(config, "label2id", None) or {}).items():
            if str(label).lower() == name:
                return int(idx)
    return 1


def bert_cpu_threads() -> int:
    """Thread PyTorch untuk IndoBERT di CPU. Default kecil (1-2) agar tidak merebut core dari Whisper (CTranslate2)
    dan server Streamlit; tanpa batas ini PyTorch memakai SEMUA core dan level suara/transkrip ikut tersendat.
    Ubah lewat variabel lingkungan BERT_CPU_THREADS."""
    try:
        n = int(os.environ.get("BERT_CPU_THREADS", "0") or 0)
    except ValueError:
        n = 0
    return n if n > 0 else max(1, min(2, (os.cpu_count() or 4) // 4))


def load_bert():
    """(tokenizer, model, device), dimuat sekali. GPU (cuda) dipakai bila tersedia, selain itu CPU dengan thread
    terbatas. Tokenizer memotong dari KIRI: untuk transkrip panjang yang dinilai adalah 128 token terakhir
    (bagian percakapan terbaru), bukan awal percakapan saja."""
    global _bert, _scam_idx
    with _bert_lock:  # tab teks dan thread mikrofon bisa meminta model bersamaan
        if _bert is not None:
            return _bert
        if not bert_available():
            raise FileNotFoundError(
                f"Model '{BERT_DIR}' belum ada. Latih dulu: python src/models/train_indobert.py --mode final")
        import time

        from src.realtime.trace import trace

        t0 = time.perf_counter()
        trace("BERT", f"memuat IndoBERT dari {BERT_DIR} (status: {bert_status()})")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(bert_cpu_threads())
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:  # hanya bisa diatur sebelum PyTorch memulai pekerjaan paralel
                pass
        tok = AutoTokenizer.from_pretrained(BERT_DIR)
        tok.truncation_side = "left"
        model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).eval().to(device)
        _scam_idx = scam_index(model.config)
        # pemanasan: panggilan pertama PyTorch lambat; dilakukan di sini, bukan saat percakapan berlangsung
        with torch.inference_mode():
            model(**tok("halo selamat siang", return_tensors="pt").to(device))
        trace("BERT", f"siap dalam {time.perf_counter() - t0:.1f} s | device={device} | "
                      f"thread CPU={torch.get_num_threads() if device == 'cpu' else '-'} | label penipuan=indeks {_scam_idx} "
                      f"({model.config.id2label.get(_scam_idx)})")
        _bert = (tok, model, device)
        return _bert


@functools.lru_cache(maxsize=256)
def bert_score(text: str) -> float:
    """Probabilitas penipuan IndoBERT (tanpa pengaman). torch.inference_mode = tanpa gradien, lebih hemat."""
    import torch

    from src.data.preprocess import clean_for_bert

    tok, model, device = load_bert()
    enc = tok(clean_for_bert(str(text)), truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.inference_mode():
        return float(torch.softmax(model(**enc).logits, dim=-1)[0, _scam_idx])


def predict_bert(text: str, threshold: float = THRESHOLD, raw_score=None) -> dict:
    """Prediksi biner dengan IndoBERT hasil fine-tune. Hanya skor + vonis (tanpa jenis / tanda bahaya).
    `raw_score(text) -> float`: sumber skor IndoBERT. Aplikasi Streamlit memberi klien proses terpisah
    (src/realtime/bert_worker.py) agar torch tidak dimuat di proses aplikasi; default = in-process (CLI/skrip)."""
    if _too_short(norm(text)):
        return insufficient_result(text)
    model_score = (raw_score or bert_score)(text)
    # pengaman sinyal lemah yang sama dengan mode Cepat. Tanda bahaya dari model TF-IDF hanya dipakai di dalam
    # (tidak ditampilkan); bila model TF-IDF belum ada, skor IndoBERT dipakai apa adanya.
    t = norm(text)
    try:
        fp = flag_probs(t)
        fp = {n: v for n, v in fp.items() if n in set(filter_flags(t, list(fp)))}
    except FileNotFoundError:
        fp = {}
    g = assess(model_score, t, fp)
    score, catatan = g.score, g.note
    lvl = level(score, threshold)
    return {
        "mode": "mendalam",
        "skor_model": round(model_score, 3),
        "catatan": catatan,
        "scam_score": round(score, 3),
        "verdict": _verdict(lvl),
        "level": lvl,
        "jenis": None,
        "probabilitas": {"normal": round(1 - score, 3), "scam": round(score, 3)},
        "tanda_bahaya": [],
    }


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--bert"]
    if not args:
        sys.exit('Pemakaian: python -m src.inference.predict [--bert] "teks panggilan"')
    import json

    fn = predict_bert if "--bert" in sys.argv else predict_text
    print(json.dumps(fn(" ".join(args)), indent=2, ensure_ascii=False))

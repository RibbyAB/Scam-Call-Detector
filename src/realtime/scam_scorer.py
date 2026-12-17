"""
Penilai penipuan untuk teks yang masuk secara live (mikrofon).

Dua mode, sama dengan pilihan "Jenis Analisis Penipuan" di sidebar:
  ScamScorer (Cepat)     : model TF-IDF (models/scam_text_model.joblib). Skor + kemungkinan modus + tanda bahaya.
  BertScorer (Mendalam)  : IndoBERT hasil fine-tune (models/indobert). HANYA skor / tingkat risiko.
Keduanya memakai pengaman negasi dan pengaman sinyal lemah yang sama (src/models/risk_guard.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.improved_baseline import MODEL_VERSION, norm  # noqa: E402  (normalisasi sama dengan training)
from src.models.negation import filter_flags  # noqa: E402
from src.models.risk_guard import assess, refine_modus  # noqa: E402
from src.models.thresholds import WASPADA_MIN  # noqa: E402
from src.models.thresholds import level as risk_level  # noqa: E402

MODEL_PATH = ROOT / "models" / "scam_text_model.joblib"
MIN_WORDS = 6  # teks terlalu pendek -> belum dinilai


def _not_ready() -> dict:
    return {"score": 0.0, "model_score": 0.0, "level": "-", "type": None, "flags": [], "note": None, "ready": False}


class ScamScorer:
    mode = "cepat"

    def __init__(self, model_path=None, flag_threshold=0.4):
        path = Path(model_path) if model_path else MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(f"{path} tidak ada. Jalankan: python src/models/improved_baseline.py")
        b = joblib.load(path)
        self.type_model, self.flag_model, self.flag_names = b["type_model"], b["flag_model"], b["flag_names"]
        self.version = b.get("version")
        self.outdated = self.version != MODEL_VERSION
        self.flag_threshold = flag_threshold

    @staticmethod
    def level(score: float) -> str:
        return risk_level(score)

    def flag_probs(self, t: str) -> dict:
        fp = dict(zip(self.flag_names, (float(v) for v in self.flag_model.predict_proba([t])[0])))
        keep = set(filter_flags(t, list(fp)))  # "tidak akan meminta OTP" -> bukan tanda minta OTP
        return {n: v for n, v in fp.items() if n in keep}

    def score(self, text: str) -> dict:
        t = norm(text)
        if len(t.split()) < MIN_WORDS:
            return _not_ready()
        probs = dict(zip(self.type_model.classes_, self.type_model.predict_proba([t])[0]))
        model_score = float(1.0 - probs.get("normal", 0.0))
        scam_types = {k: v for k, v in probs.items() if k != "normal"}
        fp = self.flag_probs(t)
        g = assess(model_score, t, fp)
        for f in g.extra_flags:
            fp[f] = max(fp.get(f, 0.0), 1.0)
        s = g.score
        return {
            "score": round(s, 3),
            "model_score": round(model_score, 3),
            "level": self.level(s),
            "type": refine_modus(t, scam_types) if s >= WASPADA_MIN else None,
            "flags": [n for n, v in sorted(fp.items(), key=lambda x: -x[1]) if v >= self.flag_threshold],
            "note": g.note,
            "ready": True,
        }


class BertScorer:
    """Mode Mendalam untuk mikrofon: skor IndoBERT, tanpa modus/tanda bahaya.

    IndoBERT berjalan di PROSES TERPISAH (src/realtime/bert_worker.py), bukan di proses Streamlit: torch tidak pernah
    diimpor di proses aplikasi, sehingga Level suara/transkrip memakai jalur yang 100% sama dengan mode Cepat dan
    tidak bisa tertahan GIL/OpenMP/CPU milik IndoBERT. score() dipanggil dari thread penilai (AsyncScorer), bukan dari
    UI; selama model belum selesai dimuat, hasilnya "belum siap" (tidak menunggu).

    `guard` (opsional) = ScamScorer yang dipakai DI DALAM untuk aturan OTP/sinyal lemah; tanda bahayanya tidak
    dikembalikan, jadi tampilan mode Mendalam memang hanya tingkat risiko.
    """
    mode = "mendalam"
    TIMEOUT = 30.0

    def __init__(self, guard: ScamScorer | None = None, client=None):
        from src.inference import predict as P

        if client is None:
            if not P.bert_available():
                raise FileNotFoundError(f"{P.BERT_DIR} belum ada. Latih: python src/models/train_indobert.py --mode final")
            from src.realtime.bert_worker import BertProcess

            client = BertProcess().start()
        self.client = client
        self.guard = guard
        self.outdated = bool(guard and guard.outdated)

    def raw_score(self, text: str) -> float:
        return self.client.score(text, timeout=self.TIMEOUT)[0]

    def score(self, text: str) -> dict:
        from src.realtime.bert_worker import NotReady

        t = norm(text)
        if len(t.split()) < MIN_WORDS:
            return _not_ready()
        try:
            model_score = self.raw_score(text)
        except NotReady as exc:
            return {**_not_ready(), "note": f"Model Mendalam masih disiapkan ({exc}); skor muncul setelah siap.",
                    "loading": True}
        g = assess(model_score, t, self.guard.flag_probs(t) if self.guard else {})
        return {"score": round(g.score, 3), "model_score": round(model_score, 3), "level": risk_level(g.score),
                "type": None, "flags": [], "note": g.note, "ready": True}


def make_scorer(mode: str, client=None):
    """Penilai untuk mikrofon sesuai pilihan "Jenis Analisis Penipuan": 'cepat' atau 'mendalam'.
    `client` = BertProcess yang sudah berjalan (dari st.cache_resource). None bila model Cepat belum dilatih."""
    try:
        fast = ScamScorer()
    except FileNotFoundError:
        fast = None
    if mode == "mendalam":
        return BertScorer(guard=fast, client=client)
    return fast

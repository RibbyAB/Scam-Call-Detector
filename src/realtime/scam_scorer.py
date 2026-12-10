"""
Penilai penipuan untuk teks yang masuk secara live.

Memakai model yang disimpan `src/models/improved_baseline.py`
(models/scam_text_model.joblib). Jalankan improved_baseline.py dulu agar modelnya ada.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.improved_baseline import norm  # noqa: E402  (normalisasi yang sama dengan saat training)

MODEL_PATH = ROOT / "models" / "scam_text_model.joblib"
MIN_WORDS = 6  # teks terlalu pendek -> belum dinilai


class ScamScorer:
    def __init__(self, model_path=None, flag_threshold=0.4):
        path = Path(model_path) if model_path else MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(f"{path} tidak ada. Jalankan: python src/models/improved_baseline.py")
        b = joblib.load(path)
        self.type_model, self.flag_model, self.flag_names = b["type_model"], b["flag_model"], b["flag_names"]
        self.flag_threshold = flag_threshold

    @staticmethod
    def level(score: float) -> str:
        return "AMAN" if score < 0.4 else ("WASPADA" if score < 0.7 else "BAHAYA")

    def score(self, text: str) -> dict:
        t = norm(text)
        if len(t.split()) < MIN_WORDS:
            return {"score": 0.0, "level": "-", "type": None, "flags": [], "ready": False}
        probs = dict(zip(self.type_model.classes_, self.type_model.predict_proba([t])[0]))
        s = float(1.0 - probs.get("normal", 0.0))
        scam_types = {k: v for k, v in probs.items() if k != "normal"}
        fp = self.flag_model.predict_proba([t])[0]
        flags = [n for n, v in sorted(zip(self.flag_names, fp), key=lambda x: -x[1]) if v >= self.flag_threshold]
        return {
            "score": round(s, 3),
            "level": self.level(s),
            "type": max(scam_types, key=scam_types.get) if s >= 0.5 else None,
            "flags": flags,
            "ready": True,
        }

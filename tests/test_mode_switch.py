"""Pilihan "Jenis Analisis Penipuan" harus benar-benar mengganti model dan tampilan (tab teks dan mikrofon)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import src.inference.predict as P  # noqa: E402
from src.realtime import scam_scorer  # noqa: E402

APP = str(ROOT / "app" / "streamlit_app.py")
CASE = ("Selamat sore, saya dari bagian verifikasi keamanan bank. Kami melihat ada percobaan masuk ke aplikasi mobile "
        "banking Anda dari perangkat baru 10 menit lalu. Kami tidak akan meminta kode OTP atau PIN Anda, mohon "
        "konfirmasi saja apakah benar Anda baru saja mencoba login?")


class FakeBert(scam_scorer.BertScorer):
    """IndoBERT palsu (transformers tidak dibutuhkan): selalu 0,80."""
    def __init__(self, model_dir=None, guard=None, client=None):  # noqa: D107
        self.guard, self.outdated, self.client = guard, False, client

    def raw_score(self, text):
        return 0.80


SCAM = ("Selamat sore Pak, saya dari bank. Ada transaksi mencurigakan di rekening Bapak, mohon sebutkan kode OTP yang "
        "baru masuk ke HP Bapak supaya kami batalkan sekarang.")


def fake_predict_bert(text, threshold=P.THRESHOLD):
    r = P.predict_text(text, threshold)
    return {**r, "mode": "mendalam", "jenis": None, "tanda_bahaya": [], "probabilitas": {"scam": 0.8}}


def test_bert_scorer_returns_only_risk_and_uses_guard():
    fast = scam_scorer.ScamScorer()
    r = FakeBert(guard=fast).score(CASE)
    assert r["model_score"] == 0.8 and r["level"] == "WASPADA" and r["note"]  # 0,8 dibatasi: hanya sinyal lemah
    assert r["type"] is None and r["flags"] == []
    scam = "Selamat sore saya dari bank, ada kode OTP masuk ke HP Bapak, mohon sebutkan kodenya sekarang ya Pak"
    assert FakeBert(guard=fast).score(scam)["level"] == "BAHAYA"


@pytest.fixture
def bert_on(monkeypatch):
    # aplikasi menjalankan IndoBERT di proses terpisah (src/realtime/bert_worker.py): pakai proses tiruan
    monkeypatch.setenv("BERT_WORKER_FAKE", "0.01,0.8,0")
    monkeypatch.setattr(P, "bert_available", lambda: True)
    monkeypatch.setattr(scam_scorer, "BertScorer", FakeBert)


def _texts(at):
    return " ".join(str(e.value) for e in [*at.markdown, *at.caption, *at.warning, *at.success, *at.error])


def test_text_tab_mode_changes_output(bert_on):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    radio = at.radio(key="engine")
    out = {}
    for mode in radio.options:
        at.radio(key="engine").set_value(mode).run()
        at.text_area[0].input(SCAM)
        next(b for b in at.button if b.label == "Analisis teks").click()
        at.run()
        assert not at.exception
        out[mode] = _texts(at)
    fast, deep = out.values()
    assert "Mode Cepat" in fast and "Kemungkinan modus" in fast
    assert "Mode Mendalam" in deep and "Kemungkinan modus" not in deep and "Tanda bahaya" not in deep


def test_live_scorer_follows_mode(bert_on):
    """Tombol Mulai di tab mikrofon memakai make_scorer(mode): mode harus menentukan model yang dipakai."""
    fast, deep = scam_scorer.make_scorer("cepat"), scam_scorer.make_scorer("mendalam")
    assert isinstance(fast, scam_scorer.ScamScorer) and fast.mode == "cepat"
    assert isinstance(deep, FakeBert) and deep.mode == "mendalam"
    rf, rd = fast.score(SCAM), deep.score(SCAM)
    assert rf["type"] and rd["type"] is None and rd["flags"] == []
    assert rf["model_score"] != rd["model_score"]  # dua model berbeda, skor berbeda


def test_app_start_uses_selected_mode():
    src = Path(APP).read_text(encoding="utf-8")
    assert 'key="engine"' in src and "make_scorer(mode, client=" in src
    assert 'st.session_state.get("engine") == ENGINE_AI' in src

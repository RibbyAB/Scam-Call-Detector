"""
Mode Mendalam: IndoBERT di proses terpisah, jalur live identik dengan mode Cepat; backlog dipotong di jeda.

Bukti utama (test_deep_mode_live_path_matches_fast_mode): penilai yang MENAHAN GIL ~1 dtk di dalam proses Streamlit
membuat UI membeku > 1 dtk (masalah yang dilaporkan), sedangkan penilai yang sama beratnya di proses terpisah tidak
mengubah jeda UI, jumlah pembaruan, maupun latency dibanding mode Cepat.
"""
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.realtime.live_audio as live  # noqa: E402
from src.realtime.async_scorer import AsyncScorer  # noqa: E402
from src.realtime.bert_worker import BertProcess, NotReady  # noqa: E402
from src.realtime.live_audio import CHUNK_SAMPLES, LiveSession, quiet_cut  # noqa: E402
from src.realtime.scam_scorer import BertScorer  # noqa: E402
from src.realtime.streaming_asr import SR, DummyBackend, StreamingASR, Word  # noqa: E402
from tests.test_streaming_engine import phrases  # noqa: E402

SCAM = ("Selamat sore Pak, saya dari bank. Ada transaksi mencurigakan, mohon sebutkan kode OTP yang baru masuk ke HP "
        "Bapak sekarang.")


@pytest.fixture
def worker():
    procs = []

    def make(spec, cpu=False):
        env = {"BERT_WORKER_FAKE": spec}
        if cpu:
            env["BERT_WORKER_FAKE_CPU"] = "1"
        p = BertProcess(env).start()
        procs.append(p)
        return p
    yield make
    for p in procs:
        p.close()


def test_worker_process_lifecycle(worker):
    p = worker("0.1,0.8,1.0")   # 1 dtk "memuat"
    with pytest.raises(NotReady):
        p.score("halo")         # belum siap: TIDAK menunggu
    assert p.wait_ready(10) and p.status == "siap"
    assert p.score("halo")[0] == 0.8
    p.close()
    time.sleep(0.3)
    assert not p.alive
    with pytest.raises(NotReady):
        p.score("halo")


def test_scorer_reports_loading_without_blocking_and_is_not_cached(worker):
    p = worker("0.05,0.9,1.5")
    sc = BertScorer(client=p)
    t0 = time.perf_counter()
    r = sc.score(SCAM)
    assert time.perf_counter() - t0 < 0.2 and not r["ready"] and r["loading"]
    a = AsyncScorer(sc, min_interval=0)
    a.submit(SCAM, final=True)
    time.sleep(0.2)
    assert a.latest and a.latest.get("loading")
    p.wait_ready(10)
    a.submit(SCAM, final=True)          # teks SAMA: tidak boleh diambil dari cache "masih dimuat"
    time.sleep(0.5)
    a.close()
    assert a.latest["ready"] and a.latest["level"] == "BAHAYA"


def test_streamlit_process_never_runs_torch_for_deep_mode(worker, monkeypatch):
    import src.inference.predict as P

    def boom(*a, **k):
        raise AssertionError("IndoBERT tidak boleh dimuat/dijalankan di proses Streamlit")

    monkeypatch.setattr(P, "load_bert", boom)
    monkeypatch.setattr(P, "bert_score", boom)
    p = worker("0.01,0.3,0")
    p.wait_ready(10)
    assert BertScorer(client=p).score(SCAM)["ready"]


DATA = [random.random() for _ in range(2_000_000)]


class GilHeavy:
    """Penilai di DALAM proses yang menahan GIL (fungsi C panjang), seperti bagian inferensi yang tidak melepas GIL."""
    mode = "mendalam"

    def score(self, text):
        sorted(DATA)
        sorted(DATA)
        return {"score": 0.5, "model_score": 0.5, "level": "WASPADA", "type": None, "flags": [], "note": None,
                "ready": True}


def _live(scorer, seconds=8.0):
    s = LiveSession(DummyBackend(delay=0.05, rtf=0.1), scorer)
    gaps, stop = [], threading.Event()

    def ui():  # meniru fragment Level suara/Transkrip: baca snapshot tiap 0,25 dtk
        last = time.perf_counter()
        while not stop.is_set():
            s.snapshot()
            now = time.perf_counter()
            gaps.append(now - last)
            last = now
            time.sleep(0.25)
    th = threading.Thread(target=ui, daemon=True)
    th.start()
    audio = phrases(seconds)
    for i in range(0, len(audio), CHUNK_SAMPLES):
        s.push(audio[i:i + CHUNK_SAMPLES])
        time.sleep(0.1)
    updates = s.snapshot().updates
    stop.set()
    s.end()
    while not s.snapshot().finished:
        time.sleep(0.05)
    lat = [r["latency_s"] for r in s.log_rows()]
    return max(gaps), updates, max(lat)


def test_deep_mode_live_path_matches_fast_mode(worker, tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    gap_fast, upd_fast, lat_fast = _live(None)
    gap_thread, _, lat_thread = _live(GilHeavy())                     # cara lama (dalam proses)
    p = worker("1.5,0.5,0", cpu=True)                                  # IndoBERT tiruan yang memakan CPU 1,5 dtk
    p.wait_ready(10)
    gap_proc, upd_proc, lat_proc = _live(BertScorer(client=p))
    assert gap_thread > 0.8, "kontrol: penilai penahan GIL di dalam proses memang membekukan UI"
    assert gap_proc < 0.5, f"UI live membeku {gap_proc:.2f} dtk di mode Mendalam"
    assert upd_proc >= upd_fast - 1 and lat_proc <= lat_fast + 0.3


# ------------------------------------------------------------------ B. backlog dipotong di jeda, bukan di tengah kata
def _speechlike(seconds, word=0.5, gap=0.2, seed=0):
    rng, out, t = np.random.default_rng(seed), [], 0.0
    while t < seconds:
        amp = 0.2 if (t % (word + gap)) < word else 0.002
        out.append(((amp * rng.standard_normal(CHUNK_SAMPLES)).astype(np.float32), t))
        t += CHUNK_SAMPLES / SR
    return out


def test_quiet_cut_lands_in_pause_and_keeps_enough_audio():
    pending = _speechlike(6.0)
    i = quiet_cut(pending)
    kept = sum(len(c) for c, _ in pending[i:]) / SR
    assert kept >= live.KEEP_BACKLOG_SEC - 1e-6 and kept <= live.KEEP_BACKLOG_SEC + live.CUT_SEARCH_SEC + 0.1
    assert pending[i][1] % 0.7 >= 0.5 - 1e-6, "titik potong harus di jeda antar-kata"
    assert quiet_cut(pending[:10]) == 0  # antrean pendek: tidak ada yang dibuang


def test_abandon_commits_only_whole_words():
    eng = StreamingASR(DummyBackend(), agreement=True, edge_guard=0.3)
    eng._prev_words = [Word(0.0, 0.4, "mohon"), Word(0.5, 0.9, "sebutkan"), Word(1.0, 1.95, "transf")]
    eng._prev_dur = 2.0
    eng.partial = "mohon sebutkan transf"
    assert eng.abandon() == 1
    assert eng.committed[-1] == "mohon sebutkan"


def test_live_defaults_to_small_on_cpu_and_warns_for_heavy_models(monkeypatch):
    """Komputer LOKAL dengan mikrofon (di server cloud bawaannya tiny/small, lihat test_cloud_fallback.py)."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(live, "microphone_support", lambda refresh=False: (True, None, [(1, "Mic uji")], 1))
    at = st_testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    live_box = next(b for b in at.selectbox if b.label == "Kualitas Teks (Live Mikrofon)")
    assert live_box.value == "small"
    assert not any("tanpa GPU" in w.value for w in at.warning)
    live_box.set_value("large-v3-turbo").run()
    assert any("tanpa GPU" in w.value and "Cepat & Seimbang" in w.value for w in at.warning)

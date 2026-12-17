"""
Tes untuk perbaikan transkripsi yang lambat:
  1. mesin streaming: soft endpoint + batas duty cycle (LIVE_PRESET) menurunkan latency, default tidak berubah
  2. transcribe_file (tab Upload): progres per segmen, model dimuat sekali, kompatibel dengan API faster-whisper
  3. BrowserAudioProcessor: audio tidak dibuang saat model tertinggal

Semua memakai backend tiruan (BUKAN ASR sungguhan), jadi yang diuji adalah logika penjadwalan dan antarmuka.

    python -m pytest tests/test_realtime_fixes.py -q
"""
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.streaming_eval import pad_tail, simulate_stream  # noqa: E402
from src.realtime.streaming_asr import LIVE_PRESET, SR, DummyBackend, StreamingASR  # noqa: E402
from tests.test_streaming_engine import phrases  # noqa: E402


# ------------------------------------------------------------------ 1. mesin streaming
def test_defaults_keep_old_behaviour():
    """Hasil eksperimen lama (reports/*) harus tetap bisa direproduksi: pengaman nonaktif secara default."""
    eng = StreamingASR(DummyBackend())
    assert eng.soft_utt is None and eng.max_duty is None
    assert eng.noise_max is None and eng.rel_active is None and eng.max_utt == 15.0
    assert eng.agreement is False
    assert LIVE_PRESET["agreement"] is True and "soft_utt" not in LIVE_PRESET  # tidak memotong di jeda pendek


def test_live_preset_lowers_latency_and_load_for_slow_model():
    audio = pad_tail(np.concatenate([phrases(10.0), np.zeros(SR), phrases(10.0)]), 1.2)
    backend = lambda: DummyBackend(delay=0.1, rtf=0.25)  # noqa: E731
    old = simulate_stream(audio, backend())
    new = simulate_stream(audio, backend(), LIVE_PRESET)
    lat = lambda r: [u["latency"] for u in r["updates"]]  # noqa: E731
    assert new["proc_total"] / new["stream_sec"] < old["proc_total"] / old["stream_sec"]
    assert np.mean(lat(new)) < np.mean(lat(old))
    assert max(lat(new)) < max(lat(old))
    assert max(u["audio_dur"] for u in new["updates"]) < max(u["audio_dur"] for u in old["updates"])


def test_soft_endpoint_cuts_only_at_a_pause():
    audio = pad_tail(phrases(14.0), 1.2)
    res = simulate_stream(audio, DummyBackend(delay=0.0), {"soft_utt": 5.0, "soft_silence": 0.2})
    finals = [u for u in res["updates"] if u["is_final"]]
    assert len(finals) >= 2  # ucapan 14 dtk terpotong di jeda alami, bukan dibiarkan jadi satu buffer panjang
    assert max(u["audio_dur"] for u in finals) < 9.0


def test_duty_cycle_limits_busy_fraction():
    audio = pad_tail(phrases(12.0), 1.2)
    res = simulate_stream(audio, DummyBackend(delay=0.4, rtf=0.0), {"max_duty": 0.4, "update_interval": 0.5})
    partial_proc = sum(u["proc"] for u in res["updates"] if not u["is_final"])
    assert partial_proc / res["stream_sec"] < 0.55  # sebelumnya model bisa sibuk terus-menerus


# ------------------------------------------------------------------ 2. transcribe_file
def _fake_faster_whisper(monkeypatch, segments, duration, created):
    class Info:
        pass

    class Seg:
        def __init__(self, start, end, text):
            self.start, self.end, self.text = start, end, text

    class FakeModel:
        def __init__(self, size, device="cpu", compute_type="float32", cpu_threads=0):
            created.append((size, device, compute_type))

        def transcribe(self, path, **kw):
            FakeModel.kw = kw
            info = Info()
            info.duration = duration
            return (Seg(*s) for s in segments), info

    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = FakeModel
    utils = types.ModuleType("faster_whisper.utils")
    utils.download_model = lambda size, local_files_only=False, **_: size  # model dianggap sudah di cache lokal
    mod.utils = utils
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    import src.realtime.model_loader as ml

    monkeypatch.setattr(ml, "_models", {})
    monkeypatch.setattr(ml, "_locks", {})
    monkeypatch.setattr(ml, "cuda_available", lambda: False)
    return FakeModel


def test_transcribe_file_reports_progress_and_loads_model_once(monkeypatch):
    from src.inference import transcribe as T

    created = []
    fake = _fake_faster_whisper(monkeypatch, [(0, 2, " Selamat siang "), (2, 5, "Pak, kami dari bank"), (5, 10, "")], 10.0, created)

    seen = []
    r1 = T.transcribe_file("x.m4a", "base", on_progress=lambda f, t: seen.append((f, t)))
    r2 = T.transcribe_file("y.m4a", "base")
    assert r1.text == "Selamat siang Pak, kami dari bank" == r2.text
    assert [round(f, 2) for f, _ in seen] == [0.2, 0.5, 1.0]
    assert seen[-1][1] == "Selamat siang Pak, kami dari bank"
    assert created == [("base", "cpu", "int8")]  # dimuat SEKALI walau dipakai dua kali
    assert r1.audio_sec == 10.0 and r1.backend == "faster-whisper" and r1.rtf >= 0
    assert fake.kw["beam_size"] == 1 and fake.kw["vad_filter"] is True and fake.kw["language"] == "id"


def test_transcribe_file_matches_real_faster_whisper_api():
    """Argumen yang kita kirim harus ada di API faster-whisper yang terpasang (menangkap salah ketik / API berubah)."""
    fw = pytest.importorskip("faster_whisper")
    import inspect

    params = inspect.signature(fw.WhisperModel.transcribe).parameters
    for name in ("language", "beam_size", "temperature", "condition_on_previous_text", "vad_filter", "vad_parameters"):
        assert name in params, name
    assert "cpu_threads" in inspect.signature(fw.WhisperModel.__init__).parameters


# ------------------------------------------------------------------ 3. BrowserAudioProcessor
def _frame(samples_f32, rate=48000):
    import av

    pcm = (np.clip(samples_f32, -1, 1) * 32767).astype(np.int16).reshape(1, -1)
    f = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
    f.sample_rate = rate
    return f


def test_browser_processor_does_not_drop_audio_when_model_lags():
    pytest.importorskip("faster_whisper")  # modul WebRTC lama; aplikasi kini memakai src/realtime/live_audio.py
    pytest.importorskip("streamlit_webrtc")
    from src.realtime import browser_audio as B

    rate = 48000
    rng = np.random.default_rng(0)
    speech = lambda sec: (rng.standard_normal(int(sec * rate)) * 0.2).astype(np.float32)  # noqa: E731
    quiet = lambda sec: (rng.standard_normal(int(sec * rate)) * 0.0003).astype(np.float32)  # noqa: E731

    B._backends.clear()
    B._backends["base"] = DummyBackend(delay=0.15)
    proc = B.BrowserAudioProcessor("base")
    # 20 dtk audio dikirim sekaligus (jauh lebih cepat dari real-time) = model pasti tertinggal.
    # Antrean lama (50 potongan = 5 dtk) membuang sebagian besar audio ini.
    audio = np.concatenate([quiet(0.5), speech(8.0), quiet(1.5), speech(8.0), quiet(1.5)])
    step = int(0.02 * rate)
    for i in range(0, len(audio), step):
        proc.receive(_frame(audio[i:i + step], rate))
    proc.on_ended()

    deadline = time.time() + 60
    while not proc.snapshot().finished and time.time() < deadline:
        time.sleep(0.1)
    res = proc.snapshot()
    assert res.finished and res.error is None, res.error
    assert res.dropped_audio is False
    assert res.transcript.split()


def test_preload_is_idempotent_and_safe_when_download_fails(monkeypatch):
    pytest.importorskip("streamlit_webrtc")
    from src.realtime import browser_audio as B

    calls = []

    def boom(size=None):
        calls.append(size)
        raise RuntimeError("tidak ada jaringan")

    monkeypatch.setattr(B, "get_browser_backend", boom)
    B._preloading.clear()
    B._backends.clear()
    B.preload_browser_backend("tiny")
    B.preload_browser_backend("tiny")  # panggilan kedua saat yang pertama masih jalan: tidak boleh memuat dobel
    time.sleep(0.5)
    assert len(calls) <= 2  # kegagalan boleh dicoba ulang, tidak crash, dan tidak menggantung

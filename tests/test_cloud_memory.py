"""
Hemat memori di Streamlit Community Cloud (~1 GB RAM).

  - deteksi cloud: SCAM_CLOUD, /mount/src, atau headless (tanpa mikrofon fisik & tanpa GPU);
  - di cloud: Whisper hanya tiny/base, maks. 2 model di RAM (LRU dilepas + gc), Mode Mendalam dikunci dan proses
    IndoBERT/torch tidak pernah dijalankan, rekaman dibatasi 10 menit, gc.collect() setelah memproses audio;
  - di lokal: semua pilihan tetap ada.
"""
import gc
import io
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.realtime import live_audio, model_loader  # noqa: E402
from src.realtime.runtime_env import CLOUD_MODELS, cloud_mode  # noqa: E402

APP = str(ROOT / "app" / "streamlit_app.py")


def test_cloud_detection(monkeypatch):
    monkeypatch.delenv("SCAM_CLOUD", raising=False)
    assert cloud_mode(local_mic_available=False, gpu_available=False)[0] is True      # headless server
    assert cloud_mode(local_mic_available=True, gpu_available=False)[0] is False      # laptop dengan mikrofon
    assert cloud_mode(local_mic_available=False, gpu_available=True)[0] is False      # server GPU
    monkeypatch.setenv("SCAM_CLOUD", "1")
    assert cloud_mode(True, True)[0] is True
    monkeypatch.setenv("SCAM_CLOUD", "0")
    assert cloud_mode(False, False)[0] is False


def test_model_loader_keeps_at_most_n_models(monkeypatch):
    created = []

    class FakeModel:
        def __init__(self, path, **kw):
            created.append(path)

        def transcribe(self, audio, **kw):
            return iter([]), None

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = FakeModel
    fu = types.ModuleType("faster_whisper.utils")
    fu.download_model = lambda size, local_files_only=False: f"/m/{size}"
    fw.utils = fu
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fu)
    monkeypatch.setattr(model_loader, "_models", {})
    collected = []
    monkeypatch.setattr(gc, "collect", lambda *a: collected.append(1) or 0)

    model_loader.set_max_models(2)
    model_loader.get_model("tiny")
    model_loader.get_model("base")
    model_loader.get_model("tiny")          # tiny baru dipakai -> base jadi yang paling lama
    model_loader.get_model("small")         # melebihi batas: base dilepas
    assert list(model_loader._models) == ["tiny", "small"]
    assert collected, "gc.collect() harus dipanggil setelah model dilepas"
    model_loader.set_max_models(None)


def test_transcribe_file_rejects_too_long_audio():
    from src.inference import transcribe as T

    with pytest.raises(ValueError, match="terlalu panjang"):
        T.transcribe_file(np.zeros(16000 * 11, np.float32), "tiny", max_seconds=10)


def _wav(seconds=1.0):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(seconds * 16000))
    return buf.getvalue()


@pytest.fixture
def cloud_app(monkeypatch):
    """Aplikasi di 'cloud': tanpa PortAudio, Whisper & proses IndoBERT ditiru (tidak boleh dipanggil)."""
    monkeypatch.setenv("SCAM_CLOUD", "1")
    monkeypatch.setattr(live_audio, "microphone_support", lambda refresh=False: (False, "server", [], None))
    monkeypatch.setattr(live_audio, "build_backend", lambda size: object())
    monkeypatch.setattr(model_loader, "is_loaded", lambda size: True)
    import src.inference.predict as P
    from src.realtime import bert_worker

    monkeypatch.setattr(P, "bert_available", lambda: True)   # walau model IndoBERT ADA di repo, tetap dikunci

    class NoBert:
        def __init__(self, *a, **k):
            raise AssertionError("proses IndoBERT/torch tidak boleh dijalankan di cloud")

    monkeypatch.setattr(bert_worker, "BertProcess", NoBert)
    sw = pytest.importorskip("streamlit_webrtc")
    monkeypatch.setattr(sw, "webrtc_streamer", lambda **kw: types.SimpleNamespace(
        state=types.SimpleNamespace(playing=False, signalling=False), audio_receiver=None))
    import streamlit as st
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def test_cloud_limits_models_and_locks_deep_mode(cloud_app):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    file_box = next(b for b in at.selectbox if b.label == "Kualitas Teks (File Rekaman)")
    live_box = at.selectbox(key="live_model")
    assert len(file_box.options) == len(live_box.options) == len(CLOUD_MODELS) == 2
    assert live_box.value == "tiny" and file_box.value == "base"
    assert not any("Paling Akurat" in o or "Lebih Akurat" in o for o in live_box.options)
    radio = at.radio(key="engine")
    assert radio.disabled and radio.value.startswith("Cepat")
    assert any("Mode Mendalam (IndoBERT) tersedia saat aplikasi dijalankan di komputer sendiri" in c.value
               for c in at.sidebar.caption)
    # BertProcess tiruan melempar AssertionError bila dibuat: halaman tanpa exception = IndoBERT/torch tidak dimuat


def test_cloud_runs_gc_after_audio(cloud_app, monkeypatch):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    from src.inference import transcribe as T

    seen = {}

    def fake_transcribe_file(src, size=None, language="id", on_progress=None, max_seconds=None):
        seen.update(size=size, max_seconds=max_seconds, kind=type(src).__name__)
        return T.FileTranscript("halo ini dari bank mohon sebutkan kode otp", 1.0, 0.1, "faster-whisper")

    monkeypatch.setattr(T, "transcribe_file", fake_transcribe_file)
    calls = []
    real_collect = gc.collect
    monkeypatch.setattr(gc, "collect", lambda *a: calls.append(1) or real_collect())
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    at.audio_input(key="browser_recording").set_value(("r.wav", _wav(), "audio/wav")).run()
    assert not at.exception
    assert seen == {"size": "tiny", "max_seconds": 600, "kind": "bytes"}
    assert calls, "gc.collect() harus dipanggil setelah memproses rekaman"


def test_local_keeps_all_options(monkeypatch):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("SCAM_CLOUD", "0")
    monkeypatch.setattr(live_audio, "microphone_support", lambda refresh=False: (True, None, [(1, "Mic")], 1))
    monkeypatch.setattr(live_audio, "list_input_devices", lambda refresh=False: ([(1, "Mic")], 1))
    monkeypatch.setattr(live_audio, "build_backend", lambda size: object())
    monkeypatch.setattr(model_loader, "is_loaded", lambda size: True)
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.selectbox(key="live_model").options) == 5 and at.selectbox(key="live_model").value == "small"

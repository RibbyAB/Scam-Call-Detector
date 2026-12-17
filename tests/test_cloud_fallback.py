"""
Deploy di Streamlit Community Cloud: tidak ada PortAudio / mikrofon fisik di server.

Yang dibuktikan:
  - microphone_support() tidak pernah melempar error (ImportError, OSError "PortAudio library not found", dll.);
  - tanpa PortAudio, tab Mikrofon menampilkan mikrofon browser live (WebRTC) + perekam cadangan (st.audio_input),
    TANPA pesan error merah; model live bawaan ringan (tiny/small);
  - rekaman browser langsung diteruskan ke transkripsi + deteksi penipuan;
  - tab Upload audio dan Tempel teks tetap berjalan;
  - bila mikrofon lokal tersedia, tab Mikrofon tetap memakai mode live seperti sebelumnya.
"""
import io
import sys
import time
import types
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.realtime import live_audio  # noqa: E402

APP = str(ROOT / "app" / "streamlit_app.py")
SCAM = ("Selamat siang Pak, saya dari bank. Ada transaksi mencurigakan di rekening Bapak, mohon sebutkan kode OTP "
        "yang baru masuk supaya kami batalkan sekarang.")


@pytest.fixture
def no_portaudio(tmp_path, monkeypatch):
    """Meniru Streamlit Cloud: `import sounddevice` gagal dengan OSError seperti aslinya (dan mode cloud aktif)."""
    monkeypatch.setenv("SCAM_CLOUD", "1")
    (tmp_path / "sounddevice.py").write_text('raise OSError("PortAudio library not found")\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    yield
    sys.modules.pop("sounddevice", None)


@pytest.fixture
def fake_whisper(monkeypatch):
    """Transkripsi tiruan (model Whisper tidak bisa diunduh saat tes)."""
    from src.inference import transcribe as T

    calls = []

    def transcribe_file(path, size=None, language="id", on_progress=None, max_seconds=None):
        calls.append((type(path).__name__, size))
        if on_progress:
            on_progress(1.0, SCAM)
        return T.FileTranscript(SCAM, 4.0, 0.5, "faster-whisper")

    monkeypatch.setattr(T, "transcribe_file", transcribe_file)
    # model Whisper live tiruan (halaman memuat model live saat tab Mikrofon dibuka)
    monkeypatch.setattr(live_audio, "build_backend", lambda size: object())
    from src.realtime import model_loader
    monkeypatch.setattr(model_loader, "is_loaded", lambda size: True)
    return calls


def wav_bytes(seconds=1.0, sr=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(seconds * sr))
    return buf.getvalue()


def _all_text(at):
    return " ".join(str(e.value) for e in [*at.error, *at.warning, *at.info, *at.success, *at.markdown, *at.caption])


def _mic_errors(at):
    """Pesan merah selain hasil deteksi (BAHAYA memang ditampilkan dengan st.error)."""
    return [e.value for e in at.error if not e.value.startswith("BAHAYA")]


# ------------------------------------------------------------------ fungsi deteksi
def test_microphone_support_never_raises_without_portaudio(no_portaudio):
    ok, reason, devices, default = live_audio.microphone_support()
    assert ok is False and "PortAudio" in reason and devices == [] and default is None
    assert "library not found" not in reason


def test_microphone_support_without_sounddevice(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)   # ImportError
    ok, reason, _, _ = live_audio.microphone_support()
    assert ok is False and reason


def test_microphone_support_server_without_input_devices(monkeypatch):
    monkeypatch.setattr(live_audio, "list_input_devices", lambda refresh=False: ([], None))
    monkeypatch.setitem(sys.modules, "sounddevice", type(sys)("sounddevice"))
    ok, reason, _, _ = live_audio.microphone_support()
    assert ok is False and "tidak ada mikrofon" in reason


# ------------------------------------------------------------------ aplikasi
class FakeCtx:
    """Pengganti WebRtcStreamerContext (komponen WebRTC asli butuh runtime server Streamlit sungguhan)."""

    def __init__(self, playing=False, receiver=None):
        self.state = types.SimpleNamespace(playing=playing, signalling=False)
        self.audio_receiver = receiver


@pytest.fixture
def fake_webrtc(monkeypatch):
    sw = pytest.importorskip("streamlit_webrtc")
    holder = {"ctx": FakeCtx(), "kwargs": None}

    def webrtc_streamer(**kwargs):
        holder["kwargs"] = kwargs
        return holder["ctx"]

    monkeypatch.setattr(sw, "webrtc_streamer", webrtc_streamer)
    return holder


def test_cloud_shows_browser_recorder_without_red_error(no_portaudio, fake_whisper, fake_webrtc):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    kw = fake_webrtc["kwargs"]
    assert kw and kw["media_stream_constraints"] == {"audio": True, "video": False}
    assert kw["audio_receiver_size"] == 1024 and kw["mode"].name == "SENDONLY"
    assert kw["rtc_configuration"] == {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    assert not at.exception
    assert not at.error, f"tidak boleh ada pesan merah: {[e.value for e in at.error]}"
    assert "library not found" not in _all_text(at) and "Mikrofon tidak bisa dibaca" not in _all_text(at)
    rec = at.audio_input(key="browser_recording")
    assert rec.label == "Rekam suara langsung dari browser"
    assert any("mikrofon browser Anda (WebRTC)" in c.value for c in at.caption), "mode live WebRTC harus tampil"
    assert not [b for b in at.button if b.key == "mic_start"], "tombol live tidak boleh muncul di cloud"

    live = at.selectbox(key="live_model")
    assert live.value in ("tiny", "small"), f"model live bawaan di cloud harus ringan, bukan {live.value}"

    # rekaman browser -> transkripsi -> deteksi, tanpa tombol tambahan
    rec.set_value(("rekaman.wav", wav_bytes(), "audio/wav")).run()
    assert not at.exception and not _mic_errors(at)
    assert fake_whisper and fake_whisper[0][0] == "bytes", "rekaman dikirim sebagai bytes, bukan path"
    assert any(SCAM[:30] in t.value for t in at.text_area)
    assert "BAHAYA" in _all_text(at)

    # rerun biasa tidak mentranskripsi ulang rekaman yang sama
    at.run()
    assert len(fake_whisper) == 1


def test_upload_and_text_tabs_still_work_on_cloud(no_portaudio, fake_whisper, fake_webrtc):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    at.text_area(key=[t.key for t in at.text_area if t.label == "Teks percakapan"][0]).input(SCAM)
    next(b for b in at.button if b.label == "Analisis teks").click()
    at.run()
    assert not at.exception and not _mic_errors(at)
    assert "BAHAYA" in _all_text(at)
    assert any(f.label == "Rekaman telepon" for f in at.get("file_uploader"))


def test_local_microphone_keeps_live_mode(monkeypatch):
    """Mikrofon lokal tersedia: perilaku lama (pilih mikrofon + tombol Mulai), tanpa perekam browser."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(live_audio, "microphone_support", lambda refresh=False: (True, None, [(1, "Mic uji [MME]")], 1))
    monkeypatch.setattr(live_audio, "list_input_devices", lambda refresh=False: ([(1, "Mic uji [MME]")], 1))
    # model Whisper tiruan agar halaman tidak mengunduh model saat tes
    monkeypatch.setattr(live_audio, "build_backend", lambda size: object())
    from src.realtime import model_loader
    monkeypatch.setattr(model_loader, "is_loaded", lambda size: True)

    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert [b for b in at.button if b.key == "mic_start"], "mode live harus tetap ada saat mikrofon lokal tersedia"
    assert not [w for w in at.get("audio_input")]


def test_cloud_webrtc_playing_starts_live_session(no_portaudio, fake_whisper, fake_webrtc, monkeypatch, tmp_path):
    """Koneksi WebRTC 'playing' -> BrowserMicrophone membuat LiveSession (mesin yang sama dengan mode lokal)."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    from src.realtime import browser_audio
    from src.realtime.streaming_asr import DummyBackend
    from tests.test_browser_audio import FakeReceiver

    monkeypatch.setattr(live_audio, "LOG_DIR", tmp_path)
    monkeypatch.setattr(live_audio, "build_backend", lambda size: DummyBackend(delay=0.01))
    import streamlit as st
    st.cache_resource.clear()  # jangan pakai model tiruan tanpa transcribe() dari tes sebelumnya
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    rx = FakeReceiver()
    fake_webrtc["ctx"] = FakeCtx(playing=True, receiver=rx)
    at.run()
    assert not at.exception and not _mic_errors(at)
    mic = at.session_state["browser_microphone"]
    assert isinstance(mic, browser_audio.BrowserMicrophone) and mic.active and at.session_state["mic_on"]
    # suara browser masuk -> transkrip live
    from src.realtime.live_audio import _Resampler
    from tests.test_browser_audio import make_frame
    from tests.test_streaming_engine import phrases
    audio48 = _Resampler(16000, 48000)(phrases(4.0))
    for i in range(0, len(audio48), 960):
        rx.q.put(make_frame(audio48[i:i + 960]))
        if i % (960 * 10) == 0:
            time.sleep(0.1)
    t0 = time.time()
    while not mic.recording.snapshot().transcript and time.time() - t0 < 5:
        time.sleep(0.1)
    assert mic.recording.snapshot().transcript
    # Berhenti di komponen WebRTC -> sesi diakhiri
    fake_webrtc["ctx"] = FakeCtx(playing=False)
    at.run()
    assert not mic.active and not at.session_state["mic_on"]


def test_webrtc_component_failure_falls_back_to_recorder(no_portaudio, fake_whisper, monkeypatch):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    sw = pytest.importorskip("streamlit_webrtc")

    def broken(**kwargs):
        raise RuntimeError("komponen tidak bisa dimuat")

    monkeypatch.setattr(sw, "webrtc_streamer", broken)
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and not _mic_errors(at)
    assert at.audio_input(key="browser_recording").label == "Rekam suara langsung dari browser"

"""
Deploy di Streamlit Community Cloud: tidak ada PortAudio / mikrofon fisik di server.

Yang dibuktikan:
  - microphone_support() tidak pernah melempar error (ImportError, OSError "PortAudio library not found", dll.);
  - tanpa PortAudio, tab Mikrofon menampilkan perekam browser (st.audio_input), TANPA pesan error merah;
  - rekaman browser langsung diteruskan ke transkripsi + deteksi penipuan;
  - tab Upload audio dan Tempel teks tetap berjalan;
  - bila mikrofon lokal tersedia, tab Mikrofon tetap memakai mode live seperti sebelumnya.
"""
import io
import sys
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
    """Meniru Streamlit Cloud: `import sounddevice` gagal dengan OSError seperti aslinya."""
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

    def transcribe_file(path, size=None, language="id", on_progress=None):
        calls.append((Path(path).suffix, size))
        if on_progress:
            on_progress(1.0, SCAM)
        return T.FileTranscript(SCAM, 4.0, 0.5, "faster-whisper")

    monkeypatch.setattr(T, "transcribe_file", transcribe_file)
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
def test_cloud_shows_browser_recorder_without_red_error(no_portaudio, fake_whisper):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert not at.error, f"tidak boleh ada pesan merah: {[e.value for e in at.error]}"
    assert "library not found" not in _all_text(at) and "Mikrofon tidak bisa dibaca" not in _all_text(at)
    rec = at.audio_input(key="browser_recording")
    assert rec.label == "Rekam suara langsung dari browser"
    assert any("hanya tersedia bila aplikasi dijalankan di komputer sendiri" in i.value for i in at.info)
    assert not [b for b in at.button if b.key == "mic_start"], "tombol live tidak boleh muncul di cloud"

    # rekaman browser -> transkripsi -> deteksi, tanpa tombol tambahan
    rec.set_value(("rekaman.wav", wav_bytes(), "audio/wav")).run()
    assert not at.exception and not _mic_errors(at)
    assert fake_whisper and fake_whisper[0][0] == ".wav"
    assert any(SCAM[:30] in t.value for t in at.text_area)
    assert "BAHAYA" in _all_text(at)

    # rerun biasa tidak mentranskripsi ulang rekaman yang sama
    at.run()
    assert len(fake_whisper) == 1


def test_upload_and_text_tabs_still_work_on_cloud(no_portaudio, fake_whisper):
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

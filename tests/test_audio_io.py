"""
Audio untuk Whisper selalu didekode sendiri menjadi NumPy (src/inference/audio_io.py).

Latar: faster-whisper 1.2.1 membuka path/BytesIO dengan av.open(..., metadata_errors="ignore"), yang DITOLAK PyAV
versi baru ("open() got an unexpected keyword argument 'metadata_errors'"). Tes di sini membuktikan:
  - load_audio_numpy membaca WAV (16/24-bit, float, stereo, 48 kHz), FLAC, OGG, MP3, M4A, WebM -> float32 mono 16 kHz;
  - tetap bisa membaca format terkompresi tanpa ffmpeg dan tanpa soundfile (PyAV, tanpa metadata_errors);
  - transcribe_file TIDAK PERNAH mengirim path/bytes ke model.transcribe, hanya np.ndarray.
"""
import io
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.inference.audio_io as A  # noqa: E402


def _tone(sr, seconds=1.0, stereo=False):
    t = np.arange(int(sr * seconds)) / sr
    x = 0.5 * np.sin(2 * np.pi * 440 * t)
    return np.stack([x, 0.5 * x], 1) if stereo else x


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    from scipy.io import wavfile

    d = tmp_path_factory.mktemp("aud")
    out = {}
    wavfile.write(d / "s16_48k_stereo.wav", 48000, (_tone(48000, stereo=True) * 32767).astype(np.int16)); out["wav16"] = d / "s16_48k_stereo.wav"
    wavfile.write(d / "f32_44k.wav", 44100, _tone(44100).astype(np.float32)); out["wavf32"] = d / "f32_44k.wav"
    try:
        import soundfile as sf

        sf.write(d / "pcm24.wav", _tone(16000), 16000, subtype="PCM_24"); out["wav24"] = d / "pcm24.wav"
        sf.write(d / "x.flac", _tone(48000), 48000); out["flac"] = d / "x.flac"
        sf.write(d / "x.ogg", _tone(48000), 48000); out["ogg"] = d / "x.ogg"
    except ImportError:
        pass
    if shutil.which("ffmpeg"):
        for ext, codec in [("mp3", "libmp3lame"), ("m4a", "aac"), ("webm", "libopus")]:
            p = d / f"x.{ext}"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out["wav16"]), "-c:a", codec, str(p)], check=True)
            out[ext] = p
    return out


def _ok(x):
    assert x.dtype == np.float32 and x.ndim == 1
    assert abs(x.size - 16000) <= 200, x.size          # 1 detik pada 16 kHz
    assert 0.2 < np.abs(x).max() <= 1.0


def test_reads_all_formats_from_path_bytes_and_bytesio(files):
    for name, p in files.items():
        _ok(A.load_audio_numpy(p))
        _ok(A.load_audio_numpy(p.read_bytes()))
        _ok(A.load_audio_numpy(io.BytesIO(p.read_bytes())))


def test_compressed_formats_without_ffmpeg_and_soundfile(files, monkeypatch):
    """Server minimal: hanya scipy + PyAV. PyAV dibuka TANPA metadata_errors, jadi aman di versi av mana pun."""
    monkeypatch.setattr(A.shutil, "which", lambda name: None)
    monkeypatch.setattr(A, "_soundfile", lambda data: None)
    for name in ("mp3", "m4a", "webm", "flac", "ogg", "wav16"):
        if name in files:
            _ok(A.load_audio_numpy(files[name]))


def test_pyav_reader_never_passes_metadata_errors(files, monkeypatch):
    av = pytest.importorskip("av")
    real_open = av.open

    def strict_open(*a, **k):
        if "metadata_errors" in k:
            raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
        return real_open(*a, **k)

    monkeypatch.setattr(av, "open", strict_open)
    monkeypatch.setattr(A.shutil, "which", lambda name: None)
    monkeypatch.setattr(A, "_soundfile", lambda data: None)
    _ok(A.load_audio_numpy(files.get("m4a", files["wav16"])))


def test_empty_and_garbage_input_raise_clear_error():
    with pytest.raises(A.AudioDecodeError):
        A.load_audio_numpy(b"")
    with pytest.raises(A.AudioDecodeError):
        A.load_audio_numpy(b"bukan audio sama sekali" * 10)


def test_transcribe_file_sends_only_numpy_to_whisper(files, monkeypatch):
    from src.inference import transcribe as T

    seen = []

    class FakeModel:
        def transcribe(self, audio, **kw):
            seen.append(type(audio))
            assert isinstance(audio, np.ndarray), "faster-whisper tidak boleh menerima path/bytes (av.open)"
            seg = types.SimpleNamespace(text=" halo ini dari bank", end=1.0)
            return iter([seg]), types.SimpleNamespace(duration=len(audio) / 16000)

    monkeypatch.setattr(T, "get_faster_model", lambda size: FakeModel())
    for src in (str(files["wav16"]), files["wav16"].read_bytes(), io.BytesIO(files["wav16"].read_bytes())):
        r = T.transcribe_file(src, "tiny")
        assert r.text == "halo ini dari bank" and abs(r.audio_sec - 1.0) < 0.05
    assert seen and all(t is np.ndarray for t in seen)

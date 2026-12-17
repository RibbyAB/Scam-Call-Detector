"""
Baca audio menjadi array NumPy float32 mono 16 kHz, TANPA lewat decoder faster-whisper.

Kenapa: faster-whisper (hingga 1.2.1) membuka path/BytesIO dengan `av.open(..., metadata_errors="ignore")`.
PyAV versi baru menghapus argumen itu, sehingga setiap `model.transcribe("rekaman.wav")` gagal dengan
"open() got an unexpected keyword argument 'metadata_errors'" (terjadi di Streamlit Cloud, dan bisa direproduksi
dengan faster-whisper 1.2.1 + av 19). Bila yang dikirim ke `model.transcribe` adalah array NumPy, faster-whisper
melewati decoder-nya sendiri dan tidak pernah memanggil av.open(), apa pun versi PyAV-nya.

Urutan pembacaan (berhenti di cara pertama yang berhasil):
  1. WAV  -> scipy.io.wavfile (PCM 8/16/24/32-bit dan float)
  2. soundfile (libsndfile: wav, flac, ogg/opus, mp3 pada libsndfile >= 1.1)
  3. ffmpeg (bila ada di PATH): m4a/aac, webm, dan format lain
  4. PyAV, dibuka TANPA argumen metadata_errors (m4a, webm, ...)
Lalu stereo -> mono (rata-rata kanal) dan resample ke 16 kHz dengan soxr (cadangan: scipy resample_poly).
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

TARGET_SR = 16000


class AudioDecodeError(RuntimeError):
    """Audio tidak bisa dibaca oleh satu pun pembaca yang tersedia."""


def _read_bytes(source) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if isinstance(source, (str, os.PathLike)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):          # BytesIO, UploadedFile Streamlit
        return bytes(source.getvalue())
    if hasattr(source, "read"):              # file-like lain
        pos = source.tell() if hasattr(source, "tell") else None
        data = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        return bytes(data)
    raise TypeError(f"sumber audio tidak dikenal: {type(source).__name__}")


def _to_float_mono(x: np.ndarray) -> np.ndarray:
    """PCM int/float, 1D atau (sampel, kanal) -> float32 mono di rentang [-1, 1]."""
    x = np.asarray(x)
    if x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    elif x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x.reshape(-1), dtype=np.float32)


def resample(x: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if sr == target_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    try:
        import soxr

        return soxr.resample(x, sr, target_sr, quality="HQ").astype(np.float32, copy=False)
    except ImportError:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr), int(target_sr))
        return resample_poly(x, target_sr // g, sr // g).astype(np.float32)


def _wav_scipy(data: bytes):
    if not (data[:4] in (b"RIFF", b"RIFX") and data[8:12] == b"WAVE"):
        return None
    from scipy.io import wavfile

    sr, x = wavfile.read(io.BytesIO(data))
    return _to_float_mono(x), int(sr)


def _soundfile(data: bytes):
    try:
        import soundfile as sf
    except (ImportError, OSError):  # OSError: libsndfile tidak ada
        return None
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return _to_float_mono(x), int(sr)


def _ffmpeg(data: bytes, target_sr: int):
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    out = subprocess.run([exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le",
                          "-ac", "1", "-ar", str(target_sr), "pipe:1"], input=data, capture_output=True, check=True,
                         timeout=300)
    return np.frombuffer(out.stdout, dtype=np.float32).copy(), target_sr


def _pyav(data: bytes, target_sr: int):
    try:
        import av
    except ImportError:
        return None
    resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
    parts = []
    with av.open(io.BytesIO(data), mode="r") as container:  # SENGAJA tanpa metadata_errors
        for frame in container.decode(audio=0):
            for f in resampler.resample(frame):
                parts.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            parts.append(f.to_ndarray().reshape(-1))
    if not parts:
        return np.zeros(0, np.float32), target_sr
    return np.concatenate(parts).astype(np.float32), target_sr


def load_audio_numpy(source, target_sr: int = TARGET_SR) -> np.ndarray:
    """Audio (path, bytes, BytesIO, atau UploadedFile Streamlit) -> np.float32 mono `target_sr` Hz, rentang [-1, 1].

    Hasilnya aman dikirim langsung ke `WhisperModel.transcribe(audio_array, ...)`."""
    data = _read_bytes(source)
    if not data:
        raise AudioDecodeError("file audio kosong")
    errors = []
    for name, reader in (("scipy.wavfile", lambda: _wav_scipy(data)), ("soundfile", lambda: _soundfile(data)),
                         ("ffmpeg", lambda: _ffmpeg(data, target_sr)), ("PyAV", lambda: _pyav(data, target_sr))):
        try:
            got = reader()
        except Exception as exc:  # noqa: BLE001  (format tidak didukung pembaca ini: coba pembaca berikutnya)
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        if got is None:
            continue
        x, sr = got
        x = resample(x, sr, target_sr)
        return np.clip(np.nan_to_num(x), -1.0, 1.0).astype(np.float32, copy=False)
    raise AudioDecodeError("format audio tidak bisa dibaca. " + (" | ".join(errors) or
                           "pasang soundfile atau ffmpeg untuk mp3/m4a/webm"))

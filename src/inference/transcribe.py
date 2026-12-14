"""Audio file -> teks, dijalankan lokal. Dipakai tab "Upload audio" di Streamlit.

Kenapa faster-whisper (bukan `openai-whisper` seperti sebelumnya):
  * CTranslate2 + int8 di CPU jauh lebih cepat dan hemat memori daripada `openai-whisper` (fp32 di CPU).
  * VAD membuang bagian diam sebelum dekode, jadi audio dengan banyak jeda lebih cepat selesai.
  * Dekoder audio memakai PyAV (ikut terpasang), jadi ffmpeg tidak wajib ada di PATH.
  * Hasil bisa dibaca segmen demi segmen, sehingga antarmuka bisa menampilkan progres, bukan spinner tanpa akhir.
`openai-whisper` hanya dipakai sebagai cadangan kalau faster-whisper tidak terpasang.

Opsional: variabel lingkungan ASR_CPU_THREADS (jumlah thread CPU; 0 = bawaan CTranslate2).
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

_lock = threading.Lock()
_faster_models: dict = {}
_openai_models: dict = {}


@dataclass
class FileTranscript:
    text: str
    audio_sec: float     # durasi audio asli
    elapsed_sec: float   # waktu dinding untuk transkripsi (di luar waktu memuat model)
    backend: str

    @property
    def rtf(self) -> float:
        """Real-time factor: < 1 berarti lebih cepat daripada durasi audio."""
        return self.elapsed_sec / self.audio_sec if self.audio_sec else 0.0


def _cpu_threads() -> int:
    try:
        return max(0, int(os.environ.get("ASR_CPU_THREADS", "0") or 0))
    except ValueError:
        return 0


def get_faster_model(size: str):
    """Muat model sekali per ukuran (aman dipanggil dari beberapa thread)."""
    with _lock:
        model = _faster_models.get(size)
        if model is None:
            from faster_whisper import WhisperModel

            model = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=_cpu_threads())
            _faster_models[size] = model
        return model


def _transcribe_faster(path: str, size: str, language: str, on_progress) -> FileTranscript:
    model = get_faster_model(size)
    t0 = time.perf_counter()
    segments, info = model.transcribe(
        str(path),
        language=language,
        beam_size=1,                         # greedy: beberapa kali lebih cepat daripada beam 5
        temperature=0.0,                     # tanpa fallback suhu (fallback bisa mengulang dekode berkali-kali)
        condition_on_previous_text=False,
        vad_filter=True,                     # lewati bagian diam
        vad_parameters={"min_silence_duration_ms": 500},
    )
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    parts = []
    for seg in segments:  # generator: dekode terjadi saat diiterasi
        text = seg.text.strip()
        if text:
            parts.append(text)
        if on_progress and duration:
            on_progress(min(max(float(seg.end) / duration, 0.0), 1.0), " ".join(parts))
    return FileTranscript(" ".join(" ".join(parts).split()), duration, time.perf_counter() - t0, "faster-whisper")


def _transcribe_openai(path: str, size: str, language: str) -> FileTranscript:
    import whisper

    with _lock:
        model = _openai_models.get(size)
        if model is None:
            model = _openai_models[size] = whisper.load_model(size)
    t0 = time.perf_counter()
    result = model.transcribe(str(path), language=language, fp16=False, condition_on_previous_text=False)
    segs = result.get("segments") or []
    duration = float(segs[-1]["end"]) if segs else 0.0
    return FileTranscript(" ".join(result["text"].split()), duration, time.perf_counter() - t0, "openai-whisper")


def transcribe_file(
    path: str,
    size: str = "base",
    language: str = "id",
    on_progress: Optional[Callable[[float, str], None]] = None,
) -> FileTranscript:
    """Transkripsi satu file audio. `on_progress(fraksi 0..1, teks_sejauh_ini)` dipanggil tiap segmen selesai."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return _transcribe_openai(path, size, language)
    return _transcribe_faster(path, size, language, on_progress)


def transcribe(path: str, size: str = "base") -> str:
    """Kompatibel dengan versi lama: kembalikan teksnya saja."""
    return transcribe_file(path, size).text

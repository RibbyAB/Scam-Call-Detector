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

from src.realtime.asr_config import ANTI_REPEAT, DOMAIN_PROMPT, default_model  # noqa: E402
from src.realtime.text_cleanup import clean_repetitions  # noqa: E402

_lock = threading.Lock()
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
    from src.realtime.model_loader import _cpu_threads as shared

    return shared()


def get_faster_model(size: str):
    """Model Faster-Whisper per ukuran, dimuat sekali per proses (lihat src/realtime/model_loader.py: kunci per
    ukuran, log waktu download/inisialisasi, fallback CUDA -> CPU). Dipakai bersama oleh mikrofon live dan upload."""
    from src.realtime.model_loader import get_model

    return get_model(size)


def _transcribe_faster(path: str, size: str, language: str, on_progress) -> FileTranscript:
    model = get_faster_model(size)
    t0 = time.perf_counter()
    segments, info = model.transcribe(
        str(path),
        language=language,                   # dikunci ke "id", tanpa deteksi bahasa otomatis
        task="transcribe",
        initial_prompt=DOMAIN_PROMPT,        # konteks telepon/perbankan: cashback, promo, OTP, rekening, ...
        beam_size=1,                         # greedy: beberapa kali lebih cepat daripada beam 5
        condition_on_previous_text=False,    # jangan bawa token potongan sebelumnya (sumber pengulangan)
        **ANTI_REPEAT,                       # repetition_penalty, no_repeat_ngram_size, compression ratio, ...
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
    return FileTranscript(clean_repetitions(" ".join(" ".join(parts).split())), duration, time.perf_counter() - t0, "faster-whisper")


def _transcribe_openai(path: str, size: str, language: str) -> FileTranscript:
    import whisper

    with _lock:
        model = _openai_models.get(size)
        if model is None:
            model = _openai_models[size] = whisper.load_model(size)
    t0 = time.perf_counter()
    result = model.transcribe(str(path), language=language, fp16=False, condition_on_previous_text=False,
                              initial_prompt=DOMAIN_PROMPT)
    segs = result.get("segments") or []
    duration = float(segs[-1]["end"]) if segs else 0.0
    return FileTranscript(" ".join(result["text"].split()), duration, time.perf_counter() - t0, "openai-whisper")


def transcribe_file(
    path: str,
    size: str | None = None,
    language: str = "id",
    on_progress: Optional[Callable[[float, str], None]] = None,
) -> FileTranscript:
    """Transkripsi satu file audio. `on_progress(fraksi 0..1, teks_sejauh_ini)` dipanggil tiap segmen selesai."""
    size = size or default_model()
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return _transcribe_openai(path, size, language)
    return _transcribe_faster(path, size, language, on_progress)


def transcribe(path: str, size: str | None = None) -> str:
    """Kompatibel dengan versi lama: kembalikan teksnya saja."""
    return transcribe_file(path, size).text

"""Mikrofon komputer untuk aplikasi Streamlit, tanpa WebRTC.

Audio dibaca langsung oleh proses Python lewat `sounddevice` (sama seperti prototipe app/realtime_app.py),
lalu diteruskan ke mesin streaming yang sama dengan mode browser. Cara ini tidak bergantung pada koneksi
WebRTC/STUN, sehingga tetap jalan walau browser gagal tersambung. Syaratnya, browser dan aplikasi berjalan
di komputer yang sama (buka lewat http://localhost:8501).
"""
from __future__ import annotations

import logging

import numpy as np

from src.realtime.browser_audio import CHUNK_SAMPLES, MODEL_SIZE, BrowserAudioProcessor
from src.realtime.streaming_asr import SR

logger = logging.getLogger(__name__)


def list_input_devices():
    """Daftar mikrofon: ([(indeks, label)], indeks_default atau None)."""
    import sounddevice as sd

    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, f"{d['name']} [{apis[d['hostapi']]['name']}]"))
    try:
        default = int(sd.default.device[0])
        default = default if default >= 0 else None
    except Exception:  # noqa: BLE001
        default = None
    return out, default


class LocalMicrophone:
    """Satu objek per sesi Streamlit. `recording` punya antarmuka yang sama dengan mode browser."""

    def __init__(self):
        self.recording: BrowserAudioProcessor | None = None
        self._stream = None

    @property
    def active(self) -> bool:
        return self._stream is not None

    def start(self, model_size=None, device=None):
        import sounddevice as sd

        self.stop()
        recording = BrowserAudioProcessor(model_size or MODEL_SIZE)

        def callback(indata, frames, t, status):  # thread audio: cukup teruskan, jangan memproses di sini
            if status:
                logger.debug("sounddevice: %s", status)
            recording.push(indata[:, 0].copy())

        stream = sd.InputStream(samplerate=SR, channels=1, dtype=np.float32, blocksize=CHUNK_SAMPLES,
                                device=device, callback=callback)
        stream.start()  # error (mikrofon dipakai aplikasi lain, device salah) naik ke pemanggil
        self.recording, self._stream = recording, stream

    def stop(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                logger.exception("Gagal menutup mikrofon")
        if self.recording is not None:
            self.recording.on_ended()

"""Adapt browser audio frames to the local streaming recognizer."""

import logging
import os
from dataclasses import dataclass, replace
from math import exp, log10
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import perf_counter

import av
import numpy as np
from streamlit_webrtc import AudioSinkTrack

from src.realtime.scam_scorer import ScamScorer
from src.realtime.streaming_asr import LIVE_PRESET, SR, StreamingASR, load_backend

MODEL_SIZE = os.environ.get("SCAM_ASR_MODEL", "base")
MODEL_CHOICES = ("tiny", "base", "small")
CHUNK_SAMPLES = SR // 10
MAX_QUEUE_CHUNKS = 600  # 60 dtk audio; AUDIO TIDAK dibuang saat model tertinggal, hanya menunggu giliran
METER_FLOOR_DB = -55.0
METER_CEILING_DB = -8.0
METER_ATTACK_SECONDS = 0.08
METER_RELEASE_SECONDS = 0.32
logger = logging.getLogger(__name__)


_backend_lock = Lock()
_backends: dict = {}
_preloading: set = set()


def get_browser_backend(model_size=None):
    """Muat model sekali per ukuran, lalu hangatkan (inference pertama CTranslate2 jauh lebih lambat dari berikutnya).

    Dipanggil dari thread latar saat halaman dibuka (preload_browser_backend), sehingga ketika pengguna menekan
    Mulai modelnya sudah siap dan tidak ada jeda berdetik-detik pada ucapan pertama.
    """
    from faster_whisper.utils import download_model
    from huggingface_hub.errors import LocalEntryNotFoundError

    model_size = model_size or MODEL_SIZE
    with _backend_lock:  # beberapa thread memanggil bersamaan -> hanya satu yang memuat
        backend = _backends.get(model_size)
        if backend is None:
            try:
                model = download_model(model_size, local_files_only=True)
            except LocalEntryNotFoundError:
                model = download_model(model_size)
            backend = load_backend("faster", model)
            backend.transcribe(np.zeros(SR, dtype=np.float32))  # warm-up
            _backends.clear()  # simpan satu model saja agar memori tidak menumpuk saat ganti ukuran
            _backends[model_size] = backend
        return backend


def preload_browser_backend(model_size=None):
    """Mulai memuat model di thread latar (sekali per ukuran). Kegagalan dicatat, dan muncul lagi saat dipakai."""
    model_size = model_size or MODEL_SIZE
    with _backend_lock:
        if model_size in _preloading or model_size in _backends:
            return
        _preloading.add(model_size)

    def run():
        try:
            get_browser_backend(model_size)
        except Exception:  # noqa: BLE001
            logger.exception("Preload model %s gagal", model_size)
            with _backend_lock:
                _preloading.discard(model_size)  # boleh dicoba lagi

    Thread(target=run, daemon=True, name=f"preload-{model_size}").start()


@dataclass(frozen=True)
class LiveResult:
    ready: bool = False
    finished: bool = False
    scoring_available: bool = True
    dropped_audio: bool = False
    level: float = 0.0
    transcript: str = ""
    score: dict | None = None
    latency: float = 0.0
    rtf: float = 0.0
    error: str | None = None


class _ArrayFrame:
    """Pembungkus array numpy agar bisa diproses _buffer() seperti frame PyAV."""

    def __init__(self, samples):
        self._samples = np.asarray(samples, dtype=np.float32).reshape(-1)

    def to_ndarray(self):
        return self._samples


class BrowserAudioProcessor:
    """One processor per WebRTC connection, including its final transcript."""

    def __init__(self, model_size=None):
        self.model_size = model_size or MODEL_SIZE
        self._resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        self._parts = []
        self._samples = 0
        self._chunks = Queue(maxsize=MAX_QUEUE_CHUNKS)
        self._lock = Lock()
        self._ended = Event()
        self._worker = None
        self._result = LiveResult()

    def snapshot(self):
        with self._lock:
            return self._result

    def receive(self, frame):
        with self._lock:
            if not self._ended.is_set():
                if self._worker is None:
                    self._worker = Thread(target=self._process, daemon=True)
                    self._worker.start()
                self._buffer(self._resampler.resample(frame))

    def push(self, samples):
        """Masukkan audio float32 mono 16 kHz secara langsung (dipakai mikrofon komputer, tanpa WebRTC)."""
        with self._lock:
            if not self._ended.is_set():
                if self._worker is None:
                    self._worker = Thread(target=self._process, daemon=True)
                    self._worker.start()
                self._buffer([_ArrayFrame(samples)])

    def on_ended(self):
        with self._lock:
            if self._ended.is_set():
                return
            try:
                if self._worker is None:
                    self._result = replace(self._result, finished=True)
                else:
                    try:
                        tail = self._resampler.resample(None)
                    except Exception:  # noqa: BLE001  (resampler belum pernah dipakai: mode mikrofon komputer)
                        tail = []
                    self._buffer(tail, final=True)
            finally:
                self._ended.set()

    def _buffer(self, frames, *, final=False):
        for frame in frames:
            samples = frame.to_ndarray().reshape(-1)
            self._parts.append(samples)
            self._samples += samples.size
        if self._samples == 0 or (self._samples < CHUNK_SAMPLES and not final):
            return

        chunk = np.concatenate(self._parts)
        self._parts.clear()
        self._samples = 0
        audio_end = perf_counter()
        # The input meter follows arriving audio even while Whisper is busy.
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        db = 20 * log10(max(rms, 1e-8))
        target = min(1.0, max(0.0, (db - METER_FLOOR_DB) / (METER_CEILING_DB - METER_FLOOR_DB)))
        level = self._result.level
        response = METER_ATTACK_SECONDS if target > level else METER_RELEASE_SECONDS
        weight = 1.0 - exp(-chunk.size / (SR * response))
        self._result = replace(self._result, level=level + weight * (target - level))
        try:
            self._chunks.put_nowait((chunk, audio_end))
        except Full:
            self._result = replace(self._result, dropped_audio=True)

    def _publish(self, **changes):
        with self._lock:
            self._result = replace(self._result, **changes)

    def _process(self):
        try:
            engine = StreamingASR(get_browser_backend(self.model_size), **LIVE_PRESET)
            try:
                scorer = ScamScorer()
            except FileNotFoundError:
                scorer = None
            self._publish(ready=True, scoring_available=scorer is not None)

            while not self._ended.is_set() or not self._chunks.empty():
                try:
                    chunk, audio_end = self._chunks.get(timeout=0.2)
                except Empty:
                    continue
                engine.accept(chunk, audio_end)
                # Ambil dulu semua potongan yang sudah menunggu, baru putuskan transkripsi. Kalau tidak, model
                # memproses buffer yang sudah basi sementara audio terbaru masih antre (latency makin besar).
                while True:
                    try:
                        chunk, audio_end = self._chunks.get_nowait()
                    except Empty:
                        break
                    engine.accept(chunk, audio_end)
                self._publish_update(engine.step(), engine, scorer)
            self._publish_update(engine.flush(), engine, scorer)
        except Exception as exc:
            logger.exception("Browser audio processing failed")
            self._publish(error=str(exc))
        finally:
            with self._lock:
                self._ended.set()
                self._parts.clear()
                # Release any pending frames if processing failed.
                while not self._chunks.empty():
                    self._chunks.get_nowait()
                self._result = replace(self._result, finished=True, level=0.0)

    def _publish_update(self, update, engine, scorer):
        if update is not None:
            transcript = engine.transcript
            self._publish(
                transcript=transcript,
                score=scorer.score(transcript) if scorer else None,
                latency=perf_counter() - update.audio_end,
                rtf=update.rtf,
            )


class BrowserMicrophone(AudioSinkTrack):
    """Give each connection its own processor and keep the latest result after Stop."""

    def __init__(self):
        super().__init__(self._receive)
        self.recording = None
        self.model_size = MODEL_SIZE  # diatur dari UI sebelum Mulai; dipakai saat koneksi berikutnya

    def addTrack(self, track):
        super().addTrack(track)
        self.recording = BrowserAudioProcessor(self.model_size)

    def stop(self):
        super().stop()
        if self.recording is not None:
            self.recording.on_ended()

    def _receive(self, frame):
        self.recording.receive(frame)

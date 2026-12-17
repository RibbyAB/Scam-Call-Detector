"""Mikrofon komputer -> transkripsi lokal -> skor penipuan, untuk aplikasi Streamlit.

Audio dibaca langsung oleh proses Python lewat `sounddevice` (tanpa WebRTC), dipotong per 0,1 dtk, lalu diproses
oleh mesin streaming yang sama dengan skrip eksperimen (`StreamingASR`). Model Whisper dan model deteksi TIDAK
dimuat di sini: keduanya diberikan pemanggil (aplikasi memuatnya sekali lewat `st.cache_resource`), sehingga
menekan Mulai, Berhenti, atau mengganti mikrofon tidak pernah memuat ulang model.
"""
from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from math import exp, log10
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import perf_counter

import numpy as np

from src.realtime.asr_config import BEAM_SIZE, DOMAIN_PROMPT, LANGUAGE
from src.realtime.async_scorer import AsyncScorer
from src.realtime.text_cleanup import clean_repetitions
from src.realtime.trace import trace
from src.realtime.streaming_asr import LIVE_PRESET, SR, FasterWhisperBackend, StreamingASR

CHUNK_SAMPLES = SR // 10
MAX_QUEUE_CHUNKS = 600  # 60 dtk audio (batas fisik antrean)
# Kejar suara terbaru: bila audio yang menunggu diproses lebih dari MAX_BACKLOG_SEC, ucapan yang sedang berjalan
# dikunci, audio antrean yang lebih lama dibuang, dan hanya KEEP_BACKLOG_SEC terakhir yang diproses. Transkrip jadi
# melompat sedikit (ditandai "…"), tetapi tidak tertinggal makin jauh dari suara.
MAX_BACKLOG_SEC = 4.0
KEEP_BACKLOG_SEC = 1.5
# Titik potong audio yang dilewati digeser ke jeda (potongan 0,1 dtk paling hening) dalam rentang ini sebelum batas
# KEEP_BACKLOG_SEC, supaya audio yang diproses berikutnya tidak dimulai di tengah kata.
CUT_SEARCH_SEC = 1.0


def quiet_cut(pending: list, keep_sec: float = KEEP_BACKLOG_SEC, search_sec: float = CUT_SEARCH_SEC) -> int:
    """Indeks potongan pertama yang DISIMPAN saat antrean menumpuk.

    Minimal `keep_sec` audio terbaru disimpan. Titik potong dicari mundur sampai `search_sec` lebih jauh, di potongan
    dengan energi (RMS) paling rendah = jeda antar-kata, sehingga potongan berikutnya dimulai di awal kata.
    `pending` = [(samples, waktu)], urut dari yang terlama."""
    if not pending:
        return 0
    lens = [len(c) / SR for c, _ in pending]
    total, acc, base = sum(lens), 0.0, 0
    for i in range(len(pending) - 1, -1, -1):  # potongan terlama yang masih masuk keep_sec terbaru
        acc += lens[i]
        if acc >= keep_sec:
            base = i
            break
    if total <= keep_sec:
        return 0
    lo, acc = base, 0.0
    while lo > 0 and acc < search_sec:
        lo -= 1
        acc += lens[lo]
    rms = [float(np.sqrt(np.mean(c * c))) if len(c) else 0.0 for c, _ in pending]
    return min(range(lo, base + 1), key=lambda i: (rms[i], -i))  # paling hening; seri -> yang lebih baru
METER_FLOOR_DB = -55.0
METER_CEILING_DB = -8.0
METER_ATTACK_SECONDS = 0.08
METER_RELEASE_SECONDS = 0.32
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- model
class SharedWhisperBackend(FasterWhisperBackend):
    """Backend streaming yang memakai objek WhisperModel yang sudah dimuat (tidak memuat model sendiri)."""

    def __init__(self, model, language=LANGUAGE, beam_size=BEAM_SIZE, prompt=DOMAIN_PROMPT, vad_filter=True):  # noqa: D107
        self.model = model          # sengaja tidak memanggil super(): model sudah dimuat dan di-cache
        self.language = language
        self.beam_size = beam_size
        self.prompt = prompt
        self.vad_filter = vad_filter


def build_backend(model_size: str) -> SharedWhisperBackend:
    """Backend streaming di atas model yang dimuat sekali per ukuran (dipakai bersama dengan tab Upload)."""
    from src.inference.transcribe import get_faster_model

    return SharedWhisperBackend(get_faster_model(model_size))  # loader sudah melakukan warm-up singkat


# --------------------------------------------------------------------------- device
def microphone_support(refresh: bool = False) -> tuple[bool, str | None, list, int | None]:
    """Cek, TANPA pernah melempar error, apakah mikrofon fisik bisa dipakai lewat sounddevice/PortAudio.

    Mengembalikan (tersedia, alasan_bila_tidak, daftar_mikrofon, indeks_default).
    Di server cloud (mis. Streamlit Community Cloud) `import sounddevice` gagal dengan OSError
    "PortAudio library not found", atau PortAudio ada tetapi tidak ada perangkat input sama sekali.
    """
    try:
        import importlib

        importlib.import_module("sounddevice")  # OSError bila library PortAudio tidak ada di sistem
    except ImportError:
        return False, "paket sounddevice tidak terpasang", [], None
    except OSError:  # "PortAudio library not found": umum di server cloud
        return False, "server ini tidak memiliki PortAudio (akses audio sistem) untuk membaca mikrofon", [], None
    except Exception as exc:  # noqa: BLE001  (sounddevice yang rusak tidak boleh menjatuhkan aplikasi)
        return False, f"sounddevice gagal dimuat ({type(exc).__name__}: {exc})", [], None
    try:
        devices, default = list_input_devices(refresh=refresh)
    except Exception as exc:  # noqa: BLE001  (PortAudio gagal membaca perangkat)
        return False, f"daftar mikrofon tidak bisa dibaca ({exc})", [], None
    if not devices:
        return False, "tidak ada mikrofon yang terdeteksi di komputer ini", [], None
    return True, None, devices, default


def list_input_devices(refresh: bool = False):
    """Daftar mikrofon: ([(indeks, label)], indeks_default atau None).

    `refresh=True` memaksa PortAudio membaca ulang perangkat (mis. headset baru dicolok).
    """
    import sounddevice as sd

    if refresh:
        sd._terminate()
        sd._initialize()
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


# --------------------------------------------------------------------------- session
@dataclass(frozen=True)
class LiveResult:
    ready: bool = False
    finished: bool = False
    scoring_available: bool = True
    dropped_audio: bool = False
    level: float = 0.0
    transcript: str = ""          # teks tetap + teks sementara
    committed: str = ""           # teks yang sudah dikunci (ucapan selesai)
    partial: str = ""             # teks sementara ucapan yang sedang berjalan (terus diperbarui)
    speaking: bool = False        # VAD: ada ucapan yang sedang berlangsung
    processing: bool = False      # Whisper sedang menjalankan inference
    score: dict | None = None      # skor penipuan TERAKHIR (dihitung di thread sendiri, bisa sedikit tertinggal)
    scoring: bool = False          # penilai penipuan (mis. IndoBERT) sedang menghitung
    latency: float = 0.0          # latency update terakhir (detik)
    latency_avg: float = 0.0      # rata-rata latency seluruh update sesi ini
    rtf: float = 0.0              # RTF update terakhir
    rtf_avg: float = 0.0          # total waktu proses / total audio yang ditranskripsi
    updates: int = 0              # jumlah pembaruan transkrip (partial + final)
    elapsed: float = 0.0          # lama sesi (detik)
    log_path: str | None = None   # CSV log sesi (diisi saat sesi selesai)
    clipping: bool = False        # input mikrofon pernah mentok (>= 0,99): volume mic terlalu tinggi
    input_rate: int = SR          # sample rate asli perangkat sebelum di-resample ke 16 kHz
    skipped_sec: float = 0.0      # audio yang dilewati agar transkrip mengejar suara terbaru (CPU tertinggal)
    stall_sec: float = 0.0        # Whisper sedang memproses satu langkah selama ini (watchdog); 0 = normal
    no_audio_sec: float = 0.0     # mikrofon tidak mengirim audio selama ini (watchdog); 0 = normal
    error: str | None = None


LOG_DIR = Path("reports/live_sessions")


class _TimedBackend:
    """Pembungkus backend: menandai kapan Whisper sedang memproses (status Processing di UI + watchdog + log)."""

    def __init__(self, backend, on_busy):
        self._backend, self._on_busy = backend, on_busy
        self.busy_since: float | None = None
        if hasattr(backend, "transcribe_words"):  # mode agreement hanya aktif bila backend punya timestamp kata
            self.transcribe_words = self._timed(backend.transcribe_words)

    def _timed(self, fn):
        def wrapper(audio, *args, **kwargs):
            self.busy_since = perf_counter()
            self._on_busy(True)
            trace("ASR", f"whisper mulai | audio {len(audio) / SR:.1f} s")
            try:
                return fn(audio, *args, **kwargs)
            finally:
                took = perf_counter() - self.busy_since
                self.busy_since = None
                self._on_busy(False)
                trace("ASR", f"whisper selesai {took:.2f} s")
        return wrapper

    def transcribe(self, audio, *args, **kwargs):
        return self._timed(self._backend.transcribe)(audio, *args, **kwargs)


class LiveSession:
    """Satu sesi rekam: antrean audio + thread pemroses. Hasil terbaru dibaca lewat snapshot()."""

    def __init__(self, backend, scorer=None, model_name: str = "", device_name: str = ""):
        self._backend = _TimedBackend(backend, lambda busy: self._publish(processing=busy))
        self._scorer = scorer
        # penilaian penipuan di thread sendiri: transkripsi TIDAK PERNAH menunggu model deteksi
        self._scoring = AsyncScorer(scorer, on_result=self._on_score) if scorer is not None else None
        self._meta = {"model": model_name, "device": device_name}
        self._t0 = perf_counter()
        self._log: list[dict] = []
        self._proc_total = 0.0
        self._audio_total = 0.0
        self._chunks: Queue = Queue(maxsize=MAX_QUEUE_CHUNKS)
        self._lock = Lock()
        self._ended = Event()
        self._result = LiveResult(ready=True, scoring_available=scorer is not None)
        self._last_audio = perf_counter()
        self._pushed = 0
        self._worker = Thread(target=self._process, daemon=True, name="live-asr")
        self._worker.start()
        self._watchdog = Thread(target=self._watch, daemon=True, name="live-watchdog")
        self._watchdog.start()
        trace("SESI", f"mulai | model={model_name} | penilai={getattr(scorer, 'mode', 'tidak ada')} | mic={device_name}")

    def snapshot(self) -> LiveResult:
        with self._lock:
            return self._result

    def push(self, samples):
        """Dipanggil dari thread audio sounddevice: cukup antrekan, jangan memproses di sini."""
        if self._ended.is_set():
            return
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1)
        audio_end = perf_counter()
        self._last_audio = audio_end
        self._pushed += 1
        if self._pushed % 20 == 0:  # ~tiap 2 dtk
            trace("MIC", f"{self._pushed} potongan audio diterima | antrean {self._chunks.qsize()}", level=2)
        if chunk.size and float(np.max(np.abs(chunk))) >= 0.99 and not self._result.clipping:
            self._publish(clipping=True)
        # meter level mengikuti audio yang masuk walau Whisper sedang sibuk
        rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        db = 20 * log10(max(rms, 1e-8))
        target = min(1.0, max(0.0, (db - METER_FLOOR_DB) / (METER_CEILING_DB - METER_FLOOR_DB)))
        with self._lock:
            level = self._result.level
            response = METER_ATTACK_SECONDS if target > level else METER_RELEASE_SECONDS
            weight = 1.0 - exp(-chunk.size / (SR * response))
            self._result = replace(self._result, level=level + weight * (target - level))
        try:
            self._chunks.put_nowait((chunk, audio_end))
        except Full:
            self._publish(dropped_audio=True)

    def end(self):
        """Tutup sesi; sisa audio di antrean tetap ditranskripsi. Aman dipanggil berkali-kali."""
        self._ended.set()

    def _on_score(self, score: dict):
        self._publish(score=score, scoring=False)

    STALL_WARN = 8.0       # detik satu langkah Whisper dianggap macet (dilaporkan ke UI dan terminal)
    NO_AUDIO_WARN = 3.0    # detik tanpa audio dari mikrofon
    SCORE_SLOW = 6.0       # detik satu penilaian (IndoBERT) dianggap lambat

    def _watch(self):
        """Watchdog: tidak menghentikan apa pun, hanya melaporkan tahap yang macet (UI + terminal)."""
        last_report = 0.0
        while not self._result.finished:
            time.sleep(1.0)
            now = perf_counter()
            busy = self._backend.busy_since
            stall = now - busy if busy is not None else 0.0
            no_audio = now - self._last_audio if not self._ended.is_set() else 0.0
            stall_val = round(stall) if stall >= self.STALL_WARN else 0.0
            no_audio_val = round(no_audio) if no_audio >= self.NO_AUDIO_WARN else 0.0
            if (stall_val, no_audio_val) != (self._result.stall_sec, self._result.no_audio_sec):
                self._publish(stall_sec=stall_val, no_audio_sec=no_audio_val)
            if now - last_report >= 4.0:
                msgs = []
                if stall >= self.STALL_WARN:
                    msgs.append(f"whisper belum selesai {stall:.0f} s (CPU terlalu lambat untuk model ini?)")
                if no_audio >= self.NO_AUDIO_WARN:
                    msgs.append(f"tidak ada audio dari mikrofon {no_audio:.0f} s")
                sc = self._scoring
                if sc is not None and sc.busy_since is not None and now - sc.busy_since >= self.SCORE_SLOW:
                    msgs.append(f"penilai {sc.mode} belum selesai {now - sc.busy_since:.0f} s "
                                "(transkrip tetap berjalan)")
                for m in msgs:
                    trace("WATCH", m)
                if msgs:
                    last_report = now

    def _publish(self, **changes):
        with self._lock:
            self._result = replace(self._result, **changes)

    def _process(self):
        try:
            engine = StreamingASR(self._backend, **LIVE_PRESET)
            skipped = 0.0
            while not self._ended.is_set() or not self._chunks.empty():
                try:
                    first = self._chunks.get(timeout=0.2)
                except Empty:
                    continue
                # ambil semua potongan yang sudah menunggu sekaligus (digabung jadi satu langkah inferensi),
                # supaya model tidak memproses buffer yang basi sementara audio terbaru masih antre
                pending = [first]
                while True:
                    try:
                        pending.append(self._chunks.get_nowait())
                    except Empty:
                        break
                backlog = sum(len(c) for c, _ in pending) / SR
                if backlog > MAX_BACKLOG_SEC and not self._ended.is_set():
                    # simpan audio TERBARU, mulai dari jeda antar-kata (bukan titik waktu tetap yang bisa di tengah kata)
                    cut = quiet_cut(pending)
                    drop = sum(len(c) for c, _ in pending[:cut]) / SR
                    keep = pending[cut:]
                    # kunci hanya kata yang sudah utuh (tanpa inferensi tambahan), lalu tandai lompatan di transkrip
                    cut_words = engine.abandon()
                    if cut_words:
                        trace("ASR", f"{cut_words} kata di ujung buffer (mungkin terpotong) tidak dikunci")
                    if engine.committed and engine.committed[-1] != "…":
                        engine.committed.append("…")
                    skipped += drop
                    pending = keep
                    logger.info("CPU tertinggal %.1f s: %.1f s audio lama dilewati", backlog, drop)
                    trace("ASR", f"tertinggal {backlog:.1f} s: {drop:.1f} s audio lama dilewati")
                    self._publish(skipped_sec=skipped, dropped_audio=True, transcript=engine.transcript,
                                  committed=" ".join(engine.committed), partial="")
                for chunk, audio_end in pending:
                    engine.accept(chunk, audio_end)
                self._publish_update(engine.step(), engine)
                self._publish(speaking=engine._active, elapsed=perf_counter() - self._t0)
            trace("ASR", "sesi diakhiri: menyelesaikan sisa audio")
            self._publish_update(engine.flush(), engine)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Pemrosesan mikrofon gagal")
            trace("ASR", f"GAGAL: {type(exc).__name__}: {exc}")
            self._publish(error=str(exc))
        finally:
            if self._scoring is not None:
                self._publish(scoring=True)
                trace("SCORE", "menghitung skor akhir (maks. 15 s)")
                self._scoring.close(timeout=15.0)  # skor akhir untuk seluruh transkrip
                self._publish(scoring=False)
            log_path = self._save_log()
            trace("SESI", f"selesai | {len(self._log)} pembaruan | log {log_path}")
            self._publish(finished=True, level=0.0, speaking=False, processing=False, log_path=log_path)

    def _publish_update(self, update, engine):
        if update is None:
            return
        latency = perf_counter() - update.audio_end
        self._proc_total += update.proc_time
        self._audio_total += update.audio_dur
        # pengaman kedua: backend sudah membuang pengulangan, ini menjaga teks yang tampil & dinilai tetap bersih
        transcript = clean_repetitions(engine.transcript)
        if self._scoring is not None:
            # non-blocking: hanya menitipkan teks terbaru. IndoBERT dijalankan di thread "live-scam-score" saat ada
            # kalimat final baru atau paling cepat tiap 2,5 dtk; transkrip dipublikasikan tanpa menunggu skor.
            self._scoring.submit(transcript, final=update.is_final)
        score = self._scoring.latest if self._scoring is not None else None
        self._log.append({
            "waktu_s": round(perf_counter() - self._t0, 3),
            "jenis": "final" if update.is_final else "partial",
            "latency_s": round(latency, 3),
            "proc_s": round(update.proc_time, 3),
            "audio_s": round(update.audio_dur, 3),
            "rtf": round(update.rtf, 3),
            "mode_analisis": getattr(self._scorer, "mode", ""),
            "skor_penipuan": score["score"] if score and score.get("ready") else "",
            "skor_model": score.get("model_score", "") if score and score.get("ready") else "",
            "teks_update": update.partial if not update.is_final else (engine.committed[-1] if engine.committed else ""),
        })
        lats = [r["latency_s"] for r in self._log]
        self._publish(
            transcript=transcript,
            committed=clean_repetitions(" ".join(engine.committed)),
            partial=clean_repetitions(engine.partial),
            scoring=bool(self._scoring and self._scoring.busy),
            latency=latency,
            latency_avg=sum(lats) / len(lats),
            rtf=update.rtf,
            rtf_avg=self._proc_total / self._audio_total if self._audio_total else 0.0,
            updates=len(self._log),
            elapsed=perf_counter() - self._t0,
        )

    def log_rows(self) -> list[dict]:
        with self._lock:
            return list(self._log)

    def _save_log(self) -> str | None:
        """Simpan log setiap pembaruan transkrip ke CSV (bukti latency untuk laporan)."""
        if not self._log:
            return None
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = LOG_DIR / f"sesi_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["model", "device", *self._log[0].keys()])
                w.writeheader()
                for row in self._log:
                    w.writerow({**self._meta, **row})
            return str(path)
        except OSError:
            logger.exception("Log sesi gagal disimpan")
            return None


def _native_rate(sd, device) -> int:
    """16 kHz bila perangkat mendukungnya secara langsung, selain itu sample rate bawaan perangkat."""
    try:
        sd.check_input_settings(device=device, samplerate=SR, channels=1, dtype="float32")
        return SR
    except Exception:  # noqa: BLE001
        try:
            return int(sd.query_devices(device, "input")["default_samplerate"])
        except Exception:  # noqa: BLE001
            return 48000


class _Resampler:
    """Resampler streaming ke 16 kHz. soxr menjaga state filter antar-potongan (tanpa klik di sambungan)."""

    def __init__(self, rate_in: int, rate_out: int = SR):
        self.rate_in, self.rate_out = rate_in, rate_out
        self._stream = None
        if rate_in != rate_out:
            try:
                import soxr

                self._stream = soxr.ResampleStream(rate_in, rate_out, 1, dtype="float32", quality="HQ")
            except ImportError:
                from math import gcd

                g = gcd(rate_in, rate_out)
                self._up, self._down = rate_out // g, rate_in // g

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.rate_in == self.rate_out:
            return x
        if self._stream is not None:
            return self._stream.resample_chunk(x).astype(np.float32, copy=False)
        from scipy.signal import resample_poly

        return resample_poly(x, self._up, self._down).astype(np.float32)


class LocalMicrophone:
    """Mikrofon komputer. Satu objek per sesi Streamlit; `recording` = sesi rekam terakhir (boleh None)."""

    def __init__(self):
        self.recording: LiveSession | None = None
        self._stream = None

    @property
    def active(self) -> bool:
        return self._stream is not None

    def start(self, backend, scorer=None, device=None, model_name: str = "", device_name: str = ""):
        """Buka mikrofon di sample rate aslinya lalu resample ke 16 kHz mono float32 sebelum masuk mesin ASR.

        Banyak mikrofon (webcam, headset USB) hanya mendukung 44,1/48 kHz. Meminta 16 kHz langsung membuat
        sebagian driver Windows (MME) melakukan resampling kasar atau menolak membuka perangkat. Di sini
        resampling dilakukan sendiri dengan filter anti-aliasing (soxr bila ada, selain itu scipy).
        """
        import sounddevice as sd

        self.stop()
        session = LiveSession(backend, scorer, model_name=model_name, device_name=device_name)
        rate = _native_rate(sd, device)
        resampler = _Resampler(rate, SR)
        session._publish(input_rate=rate)

        def callback(indata, frames, t, status):
            if status:
                logger.debug("sounddevice: %s", status)
            mono = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
            session.push(resampler(mono.astype(np.float32, copy=True)))

        try:
            stream = sd.InputStream(samplerate=rate, channels=1, dtype=np.float32, blocksize=rate // 10,
                                    device=device, callback=callback)
            stream.start()
        except Exception:
            session.end()
            raise  # mikrofon dipakai aplikasi lain / device tidak valid: tampilkan ke pengguna
        self.recording, self._stream = session, stream

    def stop(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                logger.exception("Gagal menutup mikrofon")
        if self.recording is not None:
            self.recording.end()

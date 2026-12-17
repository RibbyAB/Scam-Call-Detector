"""
Mikrofon BROWSER pengunjung lewat WebRTC (streamlit-webrtc), untuk server tanpa mikrofon fisik (Streamlit Cloud).

Browser mengirim audio (SENDONLY, audio saja) ke server aplikasi. Frame `av.AudioFrame` (biasanya 48 kHz,
s16, mono/stereo) diubah menjadi float32 mono 16 kHz (soxr streaming), dipotong per 0,1 detik, lalu dimasukkan ke
`LiveSession` yang SAMA dengan mikrofon lokal: Silero VAD + Faster-Whisper + LocalAgreement (sliding window),
penilai penipuan di thread sendiri (TF-IDF, atau IndoBERT di proses terpisah), watchdog, dan log sesi.
Antarmuka live (level suara, metrik, transkrip, panel deteksi) juga sama persis dengan mode lokal.

Di komputer lokal dengan mikrofon fisik, aplikasi tetap memakai sounddevice (src/realtime/live_audio.py).
"""
from __future__ import annotations

import logging
import queue
import os
from threading import Event, Thread
from time import perf_counter

import numpy as np

from src.realtime.live_audio import CHUNK_SAMPLES, SR, LiveSession, _Resampler
from src.realtime.trace import trace

logger = logging.getLogger(__name__)

def get_rtc_configuration() -> dict:
    """Bangun konfigurasi ICE server (STUN + TURN opsional dari Streamlit Secrets/env)."""
    ice_servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    username = os.getenv("TURN_USERNAME")
    credential = os.getenv("TURN_CREDENTIAL")
    turn_urls = os.getenv("TURN_URLS")

    if not (username and credential):
        try:
            import streamlit as st
            username = username or st.secrets.get("TURN_USERNAME")
            credential = credential or st.secrets.get("TURN_CREDENTIAL")
            turn_urls = turn_urls or st.secrets.get("TURN_URLS")
        except Exception:
            pass

    if username and credential:
        urls = (
            [u.strip() for u in turn_urls.split(",") if u.strip()]
            if isinstance(turn_urls, str)
            else [
                "turn:a.relay.metered.ca:80",
                "turn:a.relay.metered.ca:443",
                "turn:a.relay.metered.ca:443?transport=tcp",
            ]
        )
        ice_servers.append({
            "urls": urls,
            "username": username,
            "credential": credential,
        })
    return {"iceServers": ice_servers}


RTC_CONFIGURATION = get_rtc_configuration()
MEDIA_STREAM_CONSTRAINTS = {"audio": True, "video": False}
AUDIO_RECEIVER_SIZE = 1024
IDLE_TIMEOUT_SEC = 20.0   # tidak ada frame selama ini (tab ditutup / koneksi putus) -> sesi diakhiri
TRANSLATIONS = {
    "start": "Mulai", "stop": "Berhenti", "select_device": "Pilih mikrofon",
    "media_api_not_available": "Browser ini tidak mendukung akses mikrofon.",
    "device_ask_permission": "Izinkan akses mikrofon di browser Anda.",
    "device_not_available": "Mikrofon tidak tersedia.", "device_access_denied": "Akses mikrofon ditolak.",
    "mute_microphone": "Bisukan", "unmute_microphone": "Nyalakan suara", "select_microphone": "Pilih mikrofon",
}


def frame_to_mono_float(frame) -> tuple[np.ndarray, int]:
    """`av.AudioFrame` (s16/s32/flt, packed atau planar, mono/stereo) -> (float32 mono [-1, 1], sample rate)."""
    x = frame.to_ndarray()
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    else:
        x = x.astype(np.float32, copy=False)
    channels = max(1, len(frame.layout.channels))
    if frame.format.is_planar:                 # (kanal, sampel)
        mono = x.reshape(channels, -1).mean(axis=0)
    else:                                      # (1, sampel * kanal), kanal berselang-seling
        mono = x.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(mono, dtype=np.float32), int(frame.sample_rate)


class BrowserMicrophone:
    """Antarmuka sama dengan LocalMicrophone (recording, active, start, stop), sumbernya audio_receiver WebRTC."""

    def __init__(self):
        self.recording: LiveSession | None = None
        self._thread: Thread | None = None
        self._stop = Event()

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self, receiver, backend, scorer=None, model_name: str = "", device_name: str = "Mikrofon browser (WebRTC)"):
        """Mulai sesi baru yang membaca frame dari `receiver` (ctx.audio_receiver) di thread sendiri."""
        self.stop()
        self._stop = Event()
        session = LiveSession(backend, scorer, model_name=model_name, device_name=device_name)
        self.recording = session
        self._thread = Thread(target=self._pump, args=(receiver, session, self._stop), daemon=True, name="webrtc-audio")
        self._thread.start()
        trace("MIC", "mikrofon browser (WebRTC) mulai")

    def stop(self):
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self.recording is not None:
            self.recording.end()

    @staticmethod
    def _pump(receiver, session: LiveSession, stop: Event):
        """Ambil frame WebRTC -> float32 mono 16 kHz -> potongan 0,1 dtk -> LiveSession.push (antrean, tidak memblokir)."""
        resampler, rate, pending, last_frame = None, None, np.zeros(0, np.float32), perf_counter()
        try:
            while not stop.is_set():
                try:
                    frames = receiver.get_frames(timeout=1.0)
                except queue.Empty:
                    if perf_counter() - last_frame > IDLE_TIMEOUT_SEC:
                        trace("MIC", f"tidak ada audio dari browser {IDLE_TIMEOUT_SEC:.0f} dtk: sesi diakhiri")
                        break
                    continue
                last_frame = perf_counter()
                for frame in frames:
                    mono, sr = frame_to_mono_float(frame)
                    if sr != rate:                     # browser bisa mengganti laju sampel
                        resampler, rate = _Resampler(sr, SR), sr
                    pending = np.concatenate([pending, resampler(mono)])
                    while pending.size >= CHUNK_SAMPLES:
                        session.push(pending[:CHUNK_SAMPLES])
                        pending = pending[CHUNK_SAMPLES:]
        except Exception as exc:  # noqa: BLE001  (receiver ditutup saat koneksi berakhir, dll.)
            logger.info("Penerimaan audio WebRTC berhenti: %s", exc)
            trace("MIC", f"penerimaan audio browser berhenti: {type(exc).__name__}")
        finally:
            if pending.size:
                session.push(pending)
            session.end()

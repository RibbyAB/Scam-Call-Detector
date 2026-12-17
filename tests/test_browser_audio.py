"""
Mikrofon browser lewat WebRTC (src/realtime/browser_audio.py): frame av.AudioFrame -> float32 mono 16 kHz ->
LiveSession yang sama dengan mikrofon lokal (transkrip live + deteksi). Receiver WebRTC ditiru dengan antrean.
"""
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

av = pytest.importorskip("av")
import src.realtime.live_audio as live  # noqa: E402
from src.realtime import browser_audio as B  # noqa: E402
from src.realtime.streaming_asr import DummyBackend  # noqa: E402
from tests.test_streaming_engine import phrases  # noqa: E402


def make_frame(samples_48k: np.ndarray, layout="stereo", fmt="s16"):
    ch = 2 if layout == "stereo" else 1
    if fmt == "s16":
        x = (np.clip(samples_48k, -1, 1) * 32767).astype(np.int16)
        arr = np.repeat(x, ch).reshape(1, -1)                       # packed, berselang-seling
    else:  # fltp (planar float)
        arr = np.tile(samples_48k.astype(np.float32), (ch, 1))
    f = av.AudioFrame.from_ndarray(arr, format=fmt, layout=layout)
    f.sample_rate = 48000
    return f


def test_frame_conversion_packed_and_planar():
    x = 0.5 * np.sin(2 * np.pi * 300 * np.arange(960) / 48000)
    for layout, fmt in [("stereo", "s16"), ("mono", "s16"), ("stereo", "fltp")]:
        mono, sr = B.frame_to_mono_float(make_frame(x, layout, fmt))
        assert sr == 48000 and mono.dtype == np.float32 and mono.size == 960
        assert np.allclose(mono, x, atol=2e-4)


class FakeReceiver:
    """Meniru ctx.audio_receiver: get_frames(timeout) -> list frame, atau queue.Empty."""

    def __init__(self):
        self.q = queue.Queue()

    def get_frames(self, timeout=None):
        frames = [self.q.get(timeout=timeout)]
        while not self.q.empty():
            frames.append(self.q.get_nowait())
        return frames


def test_webrtc_audio_reaches_live_transcript(tmp_path, monkeypatch):
    from src.realtime.live_audio import _Resampler

    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    up = _Resampler(16000, 48000)
    audio48 = up(phrases(6.0))
    rx = FakeReceiver()
    mic = B.BrowserMicrophone()
    mic.start(rx, DummyBackend(delay=0.02))
    assert mic.active
    levels, first = set(), None
    t0 = time.time()
    for i in range(0, len(audio48), 960):                   # 20 ms per frame, seperti WebRTC
        rx.q.put(make_frame(audio48[i:i + 960]))
        if i % (960 * 5) == 0:
            time.sleep(0.1)
            snap = mic.recording.snapshot()
            levels.add(round(snap.level, 3))
            if first is None and snap.transcript:
                first = time.time() - t0
    assert first is not None, "transkrip harus muncul selagi audio browser masih masuk"
    assert len(levels) > 3, "level suara harus bergerak"
    mic.stop()
    t1 = time.time()
    while not mic.recording.snapshot().finished and time.time() - t1 < 10:
        time.sleep(0.05)
    assert mic.recording.snapshot().finished and not mic.active


def test_receiver_error_ends_session_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)

    class Broken:
        def get_frames(self, timeout=None):
            raise RuntimeError("receiver closed")

    mic = B.BrowserMicrophone()
    mic.start(Broken(), DummyBackend(delay=0.01))
    t0 = time.time()
    while not mic.recording.snapshot().finished and time.time() - t0 < 5:
        time.sleep(0.05)
    assert mic.recording.snapshot().finished and not mic.recording.snapshot().error


def test_webrtc_settings():
    assert B.RTC_CONFIGURATION == {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    assert B.MEDIA_STREAM_CONSTRAINTS == {"audio": True, "video": False}
    assert B.AUDIO_RECEIVER_SIZE == 1024

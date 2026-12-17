"""
Tes jalur mikrofon yang dipakai aplikasi (src/realtime/live_audio.py), dengan backend tiruan (bukan ASR sungguhan).

Yang dibuktikan:
  - transkripsi bersifat streaming: teks partial sudah muncul SAAT audio masih masuk, bukan setelah Stop;
  - status Processing/Listening dan metrik latency/RTF terisi;
  - audio tidak dibuang saat model tertinggal; penilai penipuan yang error tidak menghentikan transkripsi;
  - log latency per sesi tersimpan ke CSV.

    python -m pytest tests/test_live_audio.py -q
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.realtime.live_audio as live  # noqa: E402
from src.realtime.live_audio import CHUNK_SAMPLES, LiveSession  # noqa: E402
from src.realtime.streaming_asr import DummyBackend  # noqa: E402
from tests.test_streaming_engine import phrases  # noqa: E402


def stream(session, audio, realtime=True, until=None):
    """Kirim audio per 0,1 dtk seperti callback sounddevice. `until(snapshot)` -> berhenti lebih awal."""
    for i in range(0, len(audio), CHUNK_SAMPLES):
        session.push(audio[i:i + CHUNK_SAMPLES])
        if realtime:
            time.sleep(0.1)
        if until and until(session.snapshot()):
            return i / 16000
    return len(audio) / 16000


def wait_finished(session, timeout=20):
    session.end()
    t0 = time.time()
    while not session.snapshot().finished and time.time() - t0 < timeout:
        time.sleep(0.05)
    return session.snapshot()


def test_partial_transcript_appears_while_user_is_still_speaking(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    s = LiveSession(DummyBackend(delay=0.02))
    audio = phrases(12.0)
    sent = stream(s, audio, until=lambda r: bool(r.partial))
    snap = s.snapshot()
    assert snap.partial, "teks partial harus muncul selagi ucapan berlangsung"
    assert not snap.finished and sent < 6.0, f"partial baru muncul setelah {sent:.1f} dtk audio"
    assert snap.updates >= 1 and snap.latency > 0
    wait_finished(s)


def test_transcript_keeps_growing_and_metrics_are_filled(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    s = LiveSession(DummyBackend(delay=0.05, rtf=0.05))
    seen = []
    stream(s, phrases(8.0), until=lambda r: seen.append(len(r.transcript)) and False)
    snap = wait_finished(s)
    growth = [b for a, b in zip(seen, seen[1:]) if b > a]
    assert len(growth) >= 3, "transkrip harus bertambah beberapa kali selama bicara"
    assert snap.committed and snap.updates >= 3
    assert 0 < snap.latency_avg < 2 and 0 < snap.rtf_avg < 1


def test_processing_status_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    s = LiveSession(DummyBackend(delay=0.3))
    flags = {"processing": False, "speaking": False}

    def watch(r):
        flags["processing"] |= r.processing
        flags["speaking"] |= r.speaking
        return False

    stream(s, phrases(5.0), until=watch)
    wait_finished(s)
    assert flags["processing"] and flags["speaking"]


def test_no_audio_dropped_when_model_lags(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    s = LiveSession(DummyBackend(delay=0.2, rtf=0.5))
    stream(s, phrases(10.0), realtime=False)  # audio datang jauh lebih cepat daripada model
    snap = wait_finished(s, timeout=60)
    assert snap.finished and not snap.dropped_audio and not snap.error
    assert snap.committed


def test_scorer_error_does_not_stop_transcription(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)

    class BrokenScorer:
        def score(self, text):
            raise OverflowError("angka terlalu panjang")

    s = LiveSession(DummyBackend(delay=0.02), BrokenScorer())
    stream(s, phrases(5.0), realtime=False)
    snap = wait_finished(s)
    assert not snap.error and snap.committed and snap.score is None


def test_session_log_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    s = LiveSession(DummyBackend(delay=0.02), model_name="faster-whisper base", device_name="Mic uji")
    stream(s, phrases(5.0), realtime=False)
    snap = wait_finished(s)
    rows = list(csv.DictReader(open(snap.log_path, encoding="utf-8")))
    assert rows and {"latency_s", "rtf", "jenis", "teks_update"} <= set(rows[0])
    assert {r["jenis"] for r in rows} >= {"final"} and rows[0]["model"] == "faster-whisper base"


# ------------------------------------------------------------------ regresi: transkrip baru muncul saat Stop
def continuous_speech(sec, seed=0):
    """Bicara terus tanpa jeda yang jelas (mis. penipu yang menekan korban)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n = int(sec * 16000)
    env = 0.7 + 0.3 * np.sin(np.arange(n) / 16000 * 2 * np.pi * 3)
    return (0.15 * rng.standard_normal(n) * env).astype(np.float32)


def test_continuous_speech_keeps_being_transcribed():
    """Bug lama: setelah ~5 dtk bicara tanpa jeda, lantai noise menyamai suara, ucapan ditutup paksa, dan ucapan
    berikutnya diabaikan sampai Stop. Dengan LIVE_PRESET, update harus terus datang sampai akhir."""
    from src.realtime.streaming_asr import LIVE_PRESET, StreamingASR

    x = continuous_speech(20.0)
    eng = StreamingASR(DummyBackend(delay=0), **LIVE_PRESET)
    times = []
    for i in range(0, len(x), CHUNK_SAMPLES):
        eng.accept(x[i:i + CHUNK_SAMPLES], (i + CHUNK_SAMPLES) / 16000)
        if eng.step():
            times.append((i + CHUNK_SAMPLES) / 16000)
    assert times[-1] > 18, "update harus terus datang sampai detik ke-20"
    assert max(b - a for a, b in zip([0] + times, times)) <= 2.0
    assert len(eng.committed) >= 3  # ucapan panjang dikunci bertahap, tidak menunggu Stop


def test_old_engine_reproduces_the_bug():
    """Dokumentasi penyebab: pengaturan lama (tanpa noise_max) berhenti mendeteksi ucapan panjang."""
    from src.realtime.streaming_asr import StreamingASR

    x = continuous_speech(20.0)
    eng = StreamingASR(DummyBackend(delay=0), soft_utt=6.0, soft_silence=0.2, max_duty=0.5)
    last = 0.0
    for i in range(0, len(x), CHUNK_SAMPLES):
        eng.accept(x[i:i + CHUNK_SAMPLES], (i + CHUNK_SAMPLES) / 16000)
        if eng.step():
            last = (i + CHUNK_SAMPLES) / 16000
    assert last < 8 and not eng._active


def test_live_session_updates_during_long_continuous_speech(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    s = LiveSession(DummyBackend(delay=0.05, rtf=0.1))
    lengths = []
    stream(s, continuous_speech(12.0), until=lambda r: lengths.append(len(r.transcript)) and False)
    # teks harus sudah bertambah di paruh kedua sesi (sebelum Stop), bukan hanya di awal
    second_half = lengths[len(lengths) // 2:]
    assert second_half[-1] > second_half[0] > 0
    wait_finished(s)


def test_ui_only_uses_existing_liveresult_fields():
    """Mencegah AttributeError seperti 'LiveResult' object has no attribute 'updates'."""
    import re
    from dataclasses import fields

    src = (ROOT / "app/streamlit_app.py").read_text(encoding="utf-8")
    used = set(re.findall(r"\bresult\.([a-z_]+)", src))
    defined = {f.name for f in fields(live.LiveResult)}
    assert used and used <= defined, f"atribut tidak terdefinisi di LiveResult: {used - defined}"


def test_backlog_is_dropped_so_transcript_catches_up(tmp_path, monkeypatch):
    """CPU jauh lebih lambat dari suara: audio lama dibuang, transkrip mengikuti suara terbaru, tanpa error."""
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    s = LiveSession(DummyBackend(delay=3.0, rtf=0.5))  # satu inferensi > MAX_BACKLOG_SEC: CPU jelas tertinggal
    lags = []

    def watch(r):
        if r.updates:
            lags.append(r.latency)
        return False

    stream(s, continuous_speech(14.0), until=watch)
    snap = s.snapshot()
    assert snap.skipped_sec > 0 and snap.dropped_audio and not snap.error
    assert "…" in snap.committed
    assert max(lags) < live.MAX_BACKLOG_SEC + 4.0, f"latency tidak boleh terus menumpuk: {max(lags):.1f} s"
    wait_finished(s, timeout=40)

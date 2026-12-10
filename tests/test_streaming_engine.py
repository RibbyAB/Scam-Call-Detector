"""
Tes logika mesin streaming. Memakai DummyBackend (BUKAN ASR sungguhan), jadi yang diuji adalah
segmentasi ucapan, jadwal update, hitungan latency, dan fungsi kondisi audio.

Jalankan dari folder root project:
    python -m pytest tests -q        (atau)        python tests/test_streaming_engine.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.audio_conditions import add_noise, measured_snr, to_telephone  # noqa: E402
from src.eval.streaming_eval import pad_tail, simulate_stream  # noqa: E402
from src.realtime.streaming_asr import SR, DummyBackend, StreamingASR  # noqa: E402

RNG = np.random.default_rng(0)


def speech(sec, amp=0.1):
    return (RNG.standard_normal(int(sec * SR)) * amp).astype(np.float32)


def silence(sec):
    return (RNG.standard_normal(int(sec * SR)) * 0.0005).astype(np.float32)


def two_utterances():
    return np.concatenate([silence(0.5), speech(3.0), silence(1.5), speech(2.0), silence(1.5)])


def test_segments_two_utterances_with_partial_updates():
    res = simulate_stream(two_utterances(), DummyBackend(delay=0.02))
    finals = [u for u in res["updates"] if u["is_final"]]
    partials = [u for u in res["updates"] if not u["is_final"]]
    assert len(finals) == 2
    assert len(partials) >= 3  # teks sementara muncul SELAMA bicara, bukan hanya di akhir
    first_final_t = finals[0]["emit"]
    assert sum(1 for p in partials if p["emit"] < first_final_t) >= 2
    assert res["transcript"].split()  # ada teks akhir


def test_latency_is_small_for_fast_backend():
    res = simulate_stream(two_utterances(), DummyBackend(delay=0.02))
    lat = [u["latency"] for u in res["updates"]]
    assert all(l >= 0 for l in lat)
    assert np.mean(lat) < 0.3
    assert res["first_word_latency"] < 2.0


def test_slow_backend_causes_backlog_and_higher_latency():
    fast = simulate_stream(two_utterances(), DummyBackend(delay=0.02), {"update_interval": 0.3})
    slow = simulate_stream(two_utterances(), DummyBackend(delay=0.6), {"update_interval": 0.3})
    assert slow["n_updates"] < fast["n_updates"]  # update menyatu karena model sibuk
    assert np.mean([u["latency"] for u in slow["updates"]]) > np.mean([u["latency"] for u in fast["updates"]])
    rtf_fast = fast["proc_total"] / fast["stream_sec"]
    rtf_slow = slow["proc_total"] / slow["stream_sec"]
    assert rtf_slow > rtf_fast


def test_max_utterance_forces_finalization():
    audio = pad_tail(speech(12.0), 1.2)
    res = simulate_stream(audio, DummyBackend(delay=0.01), {"max_utt": 4.0})
    assert sum(u["is_final"] for u in res["updates"]) >= 3


def test_short_click_is_ignored():
    audio = np.concatenate([silence(1.0), speech(0.1), silence(2.0)])
    res = simulate_stream(audio, DummyBackend(delay=0.01))
    assert res["transcript"] == ""
    assert res["n_updates"] == 0


def test_transcript_grows_across_updates():
    eng = StreamingASR(DummyBackend(delay=0.0))
    audio = np.concatenate([silence(0.3), speech(4.0)])
    n, lengths = int(0.1 * SR), []
    for i in range(0, len(audio), n):
        eng.accept(audio[i:i + n], (i + n) / SR)
        eng.step()
        lengths.append(len(eng.transcript.split()))
    assert lengths[-1] > lengths[len(lengths) // 2] > 0


def test_telephone_band_removes_low_and_high_frequencies():
    x = RNG.standard_normal(SR * 3).astype(np.float32) * 0.1
    y = to_telephone(x)
    assert len(y) == len(x)
    fx, fy = np.abs(np.fft.rfft(x)) ** 2, np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)

    def band(p, lo, hi):
        return p[(f >= lo) & (f < hi)].sum()

    assert band(fy, 0, 150) < 0.02 * band(fx, 0, 150)
    assert band(fy, 4200, 8000) < 0.02 * band(fx, 4200, 8000)
    assert band(fy, 500, 3000) > 0.5 * band(fx, 500, 3000)


def test_add_noise_hits_target_snr():
    clean = np.concatenate([silence(0.5), speech(3.0), silence(0.5)])
    for snr in (20, 10, 5):
        noisy = add_noise(clean, snr, np.random.default_rng(1))
        assert abs(measured_snr(clean, noisy) - snr) < 1.0


def test_scorer_flags_scam_and_normal():
    model = ROOT / "models" / "scam_text_model.joblib"
    if not model.exists():
        print("lewati: model belum dilatih (jalankan src/models/improved_baseline.py)")
        return
    from src.realtime.scam_scorer import ScamScorer

    s = ScamScorer()
    bad = s.score("selamat siang pak kami dari bank mohon sebutkan kode otp bapak sekarang juga supaya akun tidak diblokir")
    ok = s.score("halo kak saya kurir dari ekspedisi paket kakak sudah sampai di depan rumah")
    assert bad["ready"] and bad["score"] > ok["score"]
    assert s.score("halo bu")["ready"] is False


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("OK ", t.__name__)
    print(f"\n{len(tests)} tes lulus")

"""
Tes pipeline STT: strategi potong buffer (agreement), parameter Whisper, dan persiapan audio.

Backend "oracle" mengetahui posisi tiap kata dalam audio. Bila sebuah kata hanya sebagian masuk buffer,
oracle mengembalikan kata rusak (mis. "ca#"), meniru Whisper yang salah dengar saat kata terbelah
("cashback" -> "kes. Back"). Teks akhir tidak boleh berisi kata rusak, kata ganda, atau kata yang hilang.

    python -m pytest tests/test_asr_pipeline.py -q
"""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.realtime.asr_config import DOMAIN_PROMPT, prepare_audio  # noqa: E402
from src.realtime.streaming_asr import LIVE_PRESET, SR, StreamingASR, Word  # noqa: E402

SENTENCE = ("selamat sore bapak kami dari bank sentosa ada promo kartu kredit dengan cashback hingga lima ratus "
            "ribu rupiah sore nanti mohon dibacakan persyaratannya dan kode otp yang masuk sekarang juga ya pak").split()
SPLIT_WORDS = {"cashback", "persyaratannya", "kredit", "sekarang"}  # punya jeda di tengah kata (penutupan konsonan)


def build_audio(seed=0):
    """Audio sintetis: tiap kata = semburan noise; antar-kata jeda 0,06 dtk; kata di SPLIT_WORDS punya jeda
    0,15 dtk DI TENGAH kata. Mengembalikan audio + daftar (mulai, akhir, kata) absolut."""
    rng = np.random.default_rng(seed)
    parts, words, t = [np.zeros(int(0.5 * SR), np.float32)], [], 0.5
    for w in SENTENCE:
        dur = 0.12 + 0.06 * len(w)
        start = t
        if w in SPLIT_WORDS:
            half = dur / 2
            parts += [0.12 * rng.standard_normal(int(half * SR)).astype(np.float32),
                      np.zeros(int(0.15 * SR), np.float32),
                      0.12 * rng.standard_normal(int(half * SR)).astype(np.float32)]
            t += dur + 0.15
        else:
            parts.append(0.12 * rng.standard_normal(int(dur * SR)).astype(np.float32))
            t += dur
        words.append((start, t, w))
        parts.append(np.zeros(int(0.06 * SR), np.float32))
        t += 0.06
    parts.append(np.zeros(int(1.5 * SR), np.float32))
    return np.concatenate(parts), words


class OracleBackend:
    name = "oracle"

    def __init__(self, words):
        self.words, self.engine = words, None
        self.calls = 0

    def _decode(self, audio):
        off = self.engine._utt_start
        end = off + len(audio) / SR
        out = []
        for s, e, w in self.words:
            if e <= off or s >= end:
                continue
            if s >= off - 1e-3 and e <= end + 1e-3:
                out.append(Word(s - off, e - off, w))
            else:  # kata terbelah oleh batas buffer -> salah dengar
                out.append(Word(max(s, off) - off, min(e, end) - off, w[:2] + "#"))
        return out

    def transcribe_words(self, audio, context=""):
        self.calls += 1
        return self._decode(audio)

    def transcribe(self, audio, context=""):
        return " ".join(w.text for w in self._decode(audio))


def run(engine_kw, chunk=0.1):
    audio, words = build_audio()
    be = OracleBackend(words)
    eng = StreamingASR(be, **engine_kw)
    be.engine = eng
    n = int(chunk * SR)
    for i in range(0, len(audio), n):
        eng.accept(audio[i:i + n], (i + n) / SR)
        eng.step()
    eng.flush()
    return eng, be


def test_agreement_never_cuts_inside_a_word():
    eng, be = run(LIVE_PRESET)
    out = " ".join(eng.committed).split()
    assert not [w for w in out if "#" in w], f"kata terbelah ikut dikunci: {out}"
    assert out == SENTENCE, f"\nharap : {' '.join(SENTENCE)}\nhasil : {' '.join(out)}"
    assert len(eng.committed) >= 3, "teks harus dikunci bertahap selama bicara, bukan sekali di akhir"


def test_buffer_slides_within_a_few_seconds():
    audio, words = build_audio()
    be = OracleBackend(words)
    eng = StreamingASR(be, **LIVE_PRESET)
    be.engine = eng
    sizes = []
    for i in range(0, len(audio), 1600):
        eng.accept(audio[i:i + 1600], (i + 1600) / SR)
        u = eng.step()
        if u and not u.is_final:
            sizes.append(u.audio_dur)
    assert max(sizes) <= LIVE_PRESET["max_buffer"] + 1.0
    assert np.median(sizes) <= 6.0


def test_old_time_based_cut_splits_words():
    """Dokumentasi penyebab: pemotongan lama (max_utt 5 dtk / jeda 0,15 dtk) membelah kata."""
    eng, _ = run(dict(soft_utt=3.0, soft_silence=0.15, max_duty=0.5, max_utt=5.0, noise_max=0.02, rel_active=1.5))
    out = " ".join(eng.committed).split()
    assert any("#" in w for w in out)


def test_whisper_called_with_locked_language_prompt_and_word_timestamps(monkeypatch):
    calls = {}

    class FakeModel:
        def __init__(self, *a, **k):
            calls["init"] = k

        def transcribe(self, audio, **kw):
            calls["kw"] = kw
            calls["audio"] = audio
            w = types.SimpleNamespace(start=0.1, end=0.5, word=" cashback")
            return [types.SimpleNamespace(text=" cashback", words=[w])], None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    from src.realtime.streaming_asr import FasterWhisperBackend

    be = FasterWhisperBackend("small")
    words = be.transcribe_words(np.full(SR, 0.002, np.float32), context="kami dari bank sentosa")
    kw = calls["kw"]
    assert kw["language"] == "id" and kw["task"] == "transcribe"
    assert kw["initial_prompt"].startswith(DOMAIN_PROMPT) and kw["initial_prompt"].endswith("bank sentosa")
    assert kw["word_timestamps"] is True and kw["temperature"][0] == 0.0  # suhu 0, fallback 0,2 hanya utk segmen gagal
    assert kw["condition_on_previous_text"] is False and kw["no_repeat_ngram_size"] == 3
    assert kw["beam_size"] == 1 and kw["vad_filter"] is True and kw["vad_parameters"]["speech_pad_ms"] >= 100
    assert calls["init"]["device"] == "cpu" and calls["init"]["compute_type"] == "int8"
    assert calls["audio"].dtype == np.float32 and abs(float(calls["audio"].mean())) < 1e-6  # DC dibuang
    assert words == [Word(0.1, 0.5, "cashback")]
    assert "cashback" in DOMAIN_PROMPT and "promo" in DOMAIN_PROMPT


@pytest.mark.parametrize("level", [0.003, 0.02, 0.1, 0.7, 1.4])
def test_prepare_audio_never_clips(level):
    rng = np.random.default_rng(1)
    x = (level * rng.standard_normal(SR * 2) + 0.05).astype(np.float32)
    y = prepare_audio(x)
    assert y.dtype == np.float32 and len(y) == len(x)
    assert np.max(np.abs(y)) <= 0.95 + 1e-6
    assert abs(float(y.mean())) < 1e-4
    if level <= 0.02:  # mikrofon pelan dinaikkan, paling banyak 18 dB
        assert np.sqrt(np.mean(y ** 2)) > np.sqrt(np.mean((x - x.mean()) ** 2)) * 1.5


def test_microphone_resampled_to_16k_mono():
    from src.realtime.live_audio import _Resampler

    r = _Resampler(48000, SR)
    t = np.arange(48000) / 48000
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    out = np.concatenate([r(tone[i:i + 4800]) for i in range(0, 48000, 4800)])
    assert out.dtype == np.float32 and abs(len(out) - SR) <= 400
    spec = np.abs(np.fft.rfft(out[2000:14000]))
    peak_hz = np.argmax(spec) * SR / 12000
    assert abs(peak_hz - 440) < 5
    assert _Resampler(SR, SR)(tone[:100]) is not None


def test_silent_chunks_do_not_trigger_inference():
    """Setelah ucapan, jeda hening (lebih pendek dari endpoint) tidak boleh memicu update partial baru."""
    from src.realtime.streaming_asr import DummyBackend

    rng = np.random.default_rng(0)
    speech = (0.12 * rng.standard_normal(int(1.6 * SR))).astype(np.float32)
    silence = np.zeros(int(0.7 * SR), np.float32)  # < endpoint_silence 0,8 -> ucapan belum ditutup
    audio = np.concatenate([speech, silence, speech, silence])

    class Counting(DummyBackend):
        calls = 0

        def transcribe_words(self, a, context=""):
            Counting.calls += 1
            return super().transcribe_words(a, context)

    def count(kw):
        Counting.calls = 0
        eng = StreamingASR(Counting(delay=0), **kw)
        for i in range(0, len(audio), 1600):
            eng.accept(audio[i:i + 1600], (i + 1600) / SR)
            eng.step()
        return Counting.calls

    with_gate = count(LIVE_PRESET)
    without_gate = count(dict(LIVE_PRESET, min_new_speech=0.0, update_interval=0.5))
    assert with_gate < without_gate

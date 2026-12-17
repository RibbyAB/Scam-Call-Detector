"""
Mode Mendalam (IndoBERT) tidak boleh memperlambat transkrip live atau level suara.

Dibuktikan dengan penilai tiruan yang lambat (1,5 dtk per panggilan, setara IndoBERT di CPU):
  - transkrip partial muncul secepat sesi tanpa penilai, jumlah pembaruan tidak turun;
  - penilai di-debounce (tidak dipanggil untuk setiap teks sementara) dan hasil di-cache per teks;
  - skor akhir sesi tetap dihitung dari transkrip lengkap;
  - pemuat IndoBERT memakai GPU bila ada, membatasi thread CPU, inference_mode, dan memotong dari kiri.
"""
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.realtime.live_audio as live  # noqa: E402
from src.realtime.async_scorer import AsyncScorer  # noqa: E402
from src.realtime.live_audio import CHUNK_SAMPLES, LiveSession  # noqa: E402
from src.realtime.streaming_asr import DummyBackend  # noqa: E402
from tests.test_streaming_engine import phrases  # noqa: E402

READY = {"score": 0.5, "model_score": 0.5, "level": "WASPADA", "type": None, "flags": [], "note": None, "ready": True}


class SlowScorer:
    mode = "mendalam"

    def __init__(self, delay=1.5):
        self.delay, self.calls, self.texts = delay, 0, []

    def score(self, text):
        self.calls += 1
        self.texts.append(text)
        time.sleep(self.delay)
        return {**READY, "score": min(1.0, len(text) / 1000)}


def _run(scorer, seconds=10.0):
    s = LiveSession(DummyBackend(delay=0.05, rtf=0.1), scorer)
    audio, first, meter, t0 = phrases(seconds), None, [], time.time()
    for i in range(0, len(audio), CHUNK_SAMPLES):
        s.push(audio[i:i + CHUNK_SAMPLES])
        time.sleep(0.1)
        snap = s.snapshot()
        meter.append(snap.level)
        if first is None and snap.transcript:
            first = time.time() - t0
    during = s.snapshot().updates
    s.end()
    while not s.snapshot().finished:
        time.sleep(0.05)
    return s, first, during, meter


def test_slow_deep_scorer_does_not_delay_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    _, first0, during0, _ = _run(None)
    scorer = SlowScorer()
    s, first, during, meter = _run(scorer)
    assert first <= first0 + 0.4, f"teks pertama {first:.1f}s vs {first0:.1f}s tanpa penilai"
    assert during >= during0 - 1, f"pembaruan saat bicara {during} vs {during0} tanpa penilai"
    assert len(set(round(m, 3) for m in meter)) > 10, "level suara harus terus bergerak"
    final = s.snapshot()
    assert final.score and final.score["ready"] and not final.scoring
    assert scorer.texts[-1] == final.transcript, "skor akhir harus dari transkrip lengkap"
    assert scorer.calls < final.updates, "IndoBERT tidak boleh dijalankan untuk setiap pembaruan teks"


def test_debounce_and_cache():
    scorer = SlowScorer(delay=0.05)
    a = AsyncScorer(scorer, min_interval=0.5)
    t0 = time.time()
    while time.time() - t0 < 1.6:  # teks sementara tiap 50 ms selama 1,6 dtk
        a.submit(f"teks sementara {time.time():.3f}")
        time.sleep(0.05)
    a.close()
    assert scorer.calls <= 5, f"{scorer.calls} panggilan untuk ~32 teks sementara (debounce 0,5 dtk)"

    scorer = SlowScorer(delay=0.05)
    a = AsyncScorer(scorer, min_interval=0.0)
    for _ in range(3):
        a.submit("kalimat yang sama persis", final=True)
        time.sleep(0.15)
    a.close()
    assert scorer.calls == 1, "teks yang sama tidak boleh dinilai ulang"


def test_final_sentence_is_scored_without_waiting_for_interval():
    scorer = SlowScorer(delay=0.01)
    a = AsyncScorer(scorer, min_interval=60)
    a.submit("ini sementara")
    time.sleep(0.1)          # pertama langsung dinilai
    a.submit("ini sementara kedua")
    a.submit("kalimat final", final=True)
    time.sleep(0.2)
    assert a.latest and scorer.texts[-1] == "kalimat final"
    a.close()


def test_scorer_exception_keeps_thread_alive():
    class Flaky(SlowScorer):
        def score(self, text):
            if text == "rusak":
                raise RuntimeError("gagal")
            return super().score(text)

    a = AsyncScorer(Flaky(delay=0.01), min_interval=0)
    a.submit("rusak", final=True)
    time.sleep(0.1)
    a.submit("teks bagus", final=True)
    assert a.close()["ready"]


def test_bert_loader_uses_gpu_limits_threads_and_left_truncation(monkeypatch):
    import src.inference.predict as P

    calls = {}

    class Tensor(dict):
        def to(self, device):
            calls["input_device"] = device
            return self

    class Ctx:
        def __enter__(self):
            calls["inference_mode"] = True

        def __exit__(self, *a):
            return False

    class Logits:
        logits = None

    def make_torch(cuda):
        t = types.ModuleType("torch")
        t.cuda = types.SimpleNamespace(is_available=lambda: cuda)
        t.set_num_threads = lambda n: calls.__setitem__("threads", n)
        t.set_num_interop_threads = lambda n: calls.__setitem__("interop", n)
        t.get_num_threads = lambda: calls.get("threads", 1)
        t.inference_mode = Ctx
        t.softmax = lambda x, dim: {(0, 1): 0.8}
        return t

    class Tok:
        truncation_side = "right"

        def __call__(self, text, **kw):
            calls["tok_kwargs"] = kw
            return Tensor()

    class Model:
        config = types.SimpleNamespace(label2id={"normal": 0, "penipuan": 1}, id2label={0: "normal", 1: "penipuan"})

        def eval(self):
            return self

        def to(self, device):
            calls["model_device"] = device
            return self

        def __call__(self, **kw):
            return Logits()

    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda d: Tok())
    tf.AutoModelForSequenceClassification = types.SimpleNamespace(from_pretrained=lambda d: Model())
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setattr(P, "bert_available", lambda: True)
    monkeypatch.setenv("BERT_CPU_THREADS", "2")

    for cuda in (False, True):
        calls.clear()
        monkeypatch.setitem(sys.modules, "torch", make_torch(cuda))
        monkeypatch.setattr(P, "_bert", None)
        P.bert_score.cache_clear()
        assert P.bert_score("halo ini dari bank") == 0.8
        tok, _, device = P.load_bert()
        assert device == ("cuda" if cuda else "cpu") and calls["model_device"] == device
        assert tok.truncation_side == "left" and calls["tok_kwargs"]["max_length"] == 128
        assert calls["inference_mode"]
        assert ("threads" in calls) == (not cuda) and calls.get("threads", 2) == 2
        # cache per teks: panggilan kedua untuk teks yang sama tidak menjalankan model lagi
        calls.pop("inference_mode")
        P.bert_score("halo ini dari bank")
        assert "inference_mode" not in calls
    P.bert_score.cache_clear()
    monkeypatch.setattr(P, "_bert", None)

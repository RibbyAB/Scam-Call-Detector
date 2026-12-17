"""
Tes pemuatan model STT (src/realtime/model_loader.py) dengan faster-whisper tiruan (tanpa download sungguhan).

    python -m pytest tests/test_model_loader.py -q
"""
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.realtime.model_loader as ml  # noqa: E402


@pytest.fixture
def fake_fw(monkeypatch):
    """faster_whisper tiruan: download 'large' lambat, CUDA bisa dibuat rusak, mencatat semua pemanggilan."""
    state = dict(inits=[], downloads=[], warmups=[], cached={"tiny"}, download_sec={"large-v3-turbo": 1.5},
                 cuda_broken=False)

    def download_model(size, local_files_only=False, **_):
        if local_files_only and size not in state["cached"]:
            raise FileNotFoundError("tidak ada di cache")
        if not local_files_only:
            state["downloads"].append(size)
            time.sleep(state["download_sec"].get(size, 0.05))
            state["cached"].add(size)
        return f"/cache/{size}"

    class WhisperModel:
        def __init__(self, path, device="cpu", compute_type="int8", cpu_threads=0):
            if device == "cuda" and state["cuda_broken"]:
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
            state["inits"].append((path, device, compute_type))
            self.device = device

        def transcribe(self, audio, **kw):
            state["warmups"].append(kw)
            return iter([]), None

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = WhisperModel
    utils = types.ModuleType("faster_whisper.utils")
    utils.download_model = download_model
    fw.utils = utils
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    monkeypatch.setattr(ml, "_models", {})
    monkeypatch.setattr(ml, "_locks", {})
    monkeypatch.setattr(ml, "_cuda_broken", False)
    monkeypatch.setattr(ml, "cuda_available", lambda: False)
    return state


def test_small_model_does_not_wait_for_large_download(fake_fw):
    big = threading.Thread(target=ml.get_model, args=("large-v3-turbo",))
    big.start()
    time.sleep(0.2)  # download large sedang berjalan
    t = time.time()
    ml.get_model("tiny")
    waited = time.time() - t
    big.join()
    assert waited < 0.5, f"tiny menunggu {waited:.1f} s (dulu tertahan kunci global selama download model besar)"


def test_each_size_loaded_once_even_from_many_threads(fake_fw):
    threads = [threading.Thread(target=ml.get_model, args=("small",)) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    ml.get_model("small")
    assert [p for p, _, _ in fake_fw["inits"]].count("/cache/small") == 1
    assert fake_fw["downloads"] == ["small"]


def test_warm_up_is_bounded_and_without_prompt(fake_fw):
    ml.get_model("tiny")
    kw = fake_fw["warmups"][0]
    assert kw["max_new_tokens"] <= 8 and "initial_prompt" not in kw and kw["language"] == "id"


def test_cuda_failure_falls_back_to_cpu(fake_fw, monkeypatch, capsys):
    monkeypatch.setattr(ml, "cuda_available", lambda: True)
    monkeypatch.setattr(ml, "device_and_compute", lambda: ("cuda", "float16"))
    fake_fw["cuda_broken"] = True
    ml.get_model("tiny")
    assert fake_fw["inits"][-1][1:] == ("cpu", "int8")
    assert ml.loaded_info("tiny")["device"] == "cpu"
    assert "CUDA gagal" in capsys.readouterr().out
    ml.get_model("small")  # setelah gagal sekali, CUDA tidak dicoba lagi
    assert fake_fw["inits"][-1][1:] == ("cpu", "int8")


def test_logs_show_download_init_and_total_time(fake_fw, capsys):
    ml.get_model("base")
    out = capsys.readouterr().out
    assert "cache lokal: TIDAK" in out and "download selesai" in out
    assert "inisialisasi CTranslate2 (cpu/int8)" in out and "TOTAL" in out and "[ASR " in out


def test_cpu_is_default_even_with_gpu(monkeypatch):
    """Bawaan proyek: CPU int8 + model small, GPU hanya bila ASR_DEVICE=cuda diminta eksplisit."""
    from src.realtime import asr_config as cfg

    monkeypatch.delenv("ASR_DEVICE", raising=False)
    monkeypatch.delenv("SCAM_ASR_MODEL", raising=False)
    cfg.cuda_available.cache_clear()
    cfg.device_and_compute.cache_clear()
    assert cfg.cuda_available() is False
    assert cfg.device_and_compute() == ("cpu", "int8")
    assert cfg.default_model() == "small" and cfg.BEAM_SIZE == 1

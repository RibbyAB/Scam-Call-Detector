"""
IndoBERT di PROSES TERPISAH untuk mode Mendalam.

Kenapa bukan thread: PyTorch di dalam proses Streamlit berbagi GIL Python, pool thread OpenMP, dan CPU dengan callback
audio (Level suara), Whisper (CTranslate2) dan server Streamlit. Diukur dengan penilai yang menahan GIL ~1 dtk:
UI membeku sampai 1,8 dtk dan jeda suara->teks naik dari 0,5 ke 2,1 dtk, walaupun penilai sudah di thread sendiri
(tests/test_bert_worker.py). Di proses terpisah:
  - proses Streamlit TIDAK PERNAH mengimpor torch; jalur Level suara/transkrip 100% sama dengan mode Cepat;
  - proses IndoBERT berprioritas rendah (nice +10 / BELOW_NORMAL di Windows), jadi OS mendahulukan audio & UI;
  - pemuatan model terjadi di latar belakang; selama belum siap, penilaian mengembalikan "belum siap", tidak menunggu.

Protokol: satu baris JSON per pesan lewat stdin/stdout.
  -> {"id": 1, "text": "..."}                      <- {"id": 1, "score": 0.83, "proc_s": 0.41}
                                                   <- {"event": "ready", "device": "cpu", "load_s": 7.2}
                                                   <- {"event": "error", "msg": "..."}
Log [BERT ...] dicetak ke stderr (terminal yang sama dengan streamlit run).

Untuk tes tanpa torch: BERT_WORKER_FAKE="<detik per penilaian>[,<skor>[,<detik muat>]]"
(BERT_WORKER_FAKE_CPU=1: detik penilaian dihabiskan dengan memakan CPU, seperti inferensi sungguhan).
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class NotReady(RuntimeError):
    """Model Mendalam masih dimuat (atau gagal dimuat)."""


# --------------------------------------------------------------------------- sisi aplikasi (proses Streamlit)
class BertProcess:
    """Klien proses IndoBERT. start() tidak menunggu model selesai dimuat."""

    def __init__(self, extra_env: dict | None = None):
        self._env = {**os.environ, **(extra_env or {})}
        self._proc: subprocess.Popen | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._waiting: dict[int, list] = {}
        self._ids = itertools.count(1)
        self.status = "belum dimulai"
        self.device = None
        self.load_s = None

    def start(self) -> "BertProcess":
        if self._proc is not None and self._proc.poll() is None:
            return self
        env = {**self._env, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "src.realtime.bert_worker"], cwd=str(ROOT), env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,  # stderr -> terminal yang sama
            text=True, encoding="utf-8", bufsize=1,
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
        self.status = "memuat"
        threading.Thread(target=self._read, daemon=True, name="bert-worker-reader").start()
        return self

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def wait_ready(self, timeout: float) -> bool:
        return self._ready.wait(timeout)

    def _read(self):
        for line in self._proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("event") == "ready":
                self.device, self.load_s, self.status = msg.get("device"), msg.get("load_s"), "siap"
                self._ready.set()
            elif msg.get("event") == "error":
                self.status = f"gagal: {msg.get('msg')}"
            elif "id" in msg:
                with self._lock:
                    slot = self._waiting.pop(msg["id"], None)
                if slot is not None:
                    slot[1] = msg
                    slot[0].set()
        if not self.status.startswith("gagal"):
            self.status = "berhenti"
        with self._lock:  # bangunkan semua yang menunggu
            for ev, _ in self._waiting.values():
                ev.set()
            self._waiting.clear()

    def score(self, text: str, timeout: float = 30.0) -> tuple[float, float]:
        """(probabilitas penipuan, lama proses). Memblokir THREAD PEMANGGIL saja (thread penilai, bukan UI).
        NotReady bila model belum siap; TimeoutError bila proses tidak menjawab."""
        if not self.ready or not self.alive:
            raise NotReady(f"model Mendalam {self.status}")
        rid = next(self._ids)
        slot = [threading.Event(), None]
        with self._lock:
            self._waiting[rid] = slot
        try:
            self._proc.stdin.write(json.dumps({"id": rid, "text": text}) + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            with self._lock:
                self._waiting.pop(rid, None)
            raise NotReady(f"proses IndoBERT berhenti: {exc}") from exc
        if not slot[0].wait(timeout):
            with self._lock:
                self._waiting.pop(rid, None)
            raise TimeoutError(f"IndoBERT tidak menjawab dalam {timeout:.0f} dtk")
        if slot[1] is None:
            raise NotReady("proses IndoBERT berhenti")
        if "error" in slot[1]:
            raise RuntimeError(slot[1]["error"])
        return float(slot[1]["score"]), float(slot[1].get("proc_s", 0.0))

    def close(self):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                self._proc.kill()


# --------------------------------------------------------------------------- sisi proses IndoBERT
def _lower_priority():
    try:
        if hasattr(os, "nice"):
            os.nice(10)
    except OSError:
        pass


def _log(msg: str):
    t = time.time()
    print(f"[BERT  {time.strftime('%H:%M:%S', time.localtime(t))}.{int(t % 1 * 1000):03d}] {msg}",
          file=sys.stderr, flush=True)


def _send(out, msg: dict):
    out.write(json.dumps(msg) + "\n")
    out.flush()


def main():
    out = sys.stdout
    sys.stdout = sys.stderr  # semua print/trace dari kode lain ke stderr; stdout khusus protokol
    _lower_priority()
    sys.path.insert(0, str(ROOT))
    fake = os.environ.get("BERT_WORKER_FAKE")
    t0 = time.perf_counter()
    try:
        if fake:
            parts = [float(x) for x in fake.split(",")] + [0.5, 0.5, 0.0][len(fake.split(",")):]
            delay, fixed, load = parts[:3]
            time.sleep(load)

            burn = os.environ.get("BERT_WORKER_FAKE_CPU") == "1"   # tes: makan CPU & GIL seperti inferensi nyata

            def score(text):
                end = time.perf_counter() + delay
                if burn:
                    data = list(range(200_000, 0, -1))
                    while time.perf_counter() < end:
                        sorted(data)
                else:
                    time.sleep(delay)
                return fixed
            device = "fake"
        else:
            from src.inference import predict as P

            _, _, device = P.load_bert()   # GPU bila ada; CPU dengan thread terbatas; pemanasan sekali
            score = P.bert_score
    except Exception as exc:  # noqa: BLE001
        _log(f"GAGAL memuat: {type(exc).__name__}: {exc}")
        _send(out, {"event": "error", "msg": f"{type(exc).__name__}: {exc}"})
        return
    _log(f"proses IndoBERT siap dalam {time.perf_counter() - t0:.1f} s (pid {os.getpid()}, prioritas rendah)")
    _send(out, {"event": "ready", "device": device, "load_s": round(time.perf_counter() - t0, 2)})
    for line in sys.stdin:
        try:
            req = json.loads(line)
        except ValueError:
            continue
        t1 = time.perf_counter()
        try:
            _send(out, {"id": req["id"], "score": float(score(req["text"])), "proc_s": round(time.perf_counter() - t1, 3)})
        except Exception as exc:  # noqa: BLE001
            _send(out, {"id": req.get("id"), "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()

"""
Log bertimestamp untuk jalur mikrofon live, dicetak ke terminal tempat `streamlit run` dijalankan.

    [MIC  14:02:11.532] stream dibuka 48000 Hz
    [ASR  14:02:12.410] whisper mulai | audio baru 1.0 s
    [ASR  14:02:13.122] whisper selesai 0.71 s | update=partial
    [SCORE 14:02:13.130] mendalam mulai | 18 kata
    [WATCH 14:02:21.000] whisper belum selesai 8.0 s

Dari baris terakhir yang tercetak terlihat di tahap mana proses berhenti.
Matikan dengan variabel lingkungan LIVE_TRACE=0. LIVE_TRACE=2 mencetak juga ringkasan audio tiap 2 detik.
"""
from __future__ import annotations

import os
import threading
import time

LEVEL = int(os.environ.get("LIVE_TRACE", "1") or 0)
_lock = threading.Lock()


def trace(tag: str, msg: str, level: int = 1) -> None:
    if LEVEL < level:
        return
    t = time.time()
    stamp = time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t % 1 * 1000):03d}"
    with _lock:
        print(f"[{tag:<5} {stamp}] {msg}", flush=True)

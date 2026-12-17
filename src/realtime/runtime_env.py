"""
Deteksi lingkungan: komputer lokal atau server cloud (mis. Streamlit Community Cloud, RAM ~1 GB, CPU kecil).

Cloud bila (berurutan):
  1. SCAM_CLOUD=1 / SCAM_CLOUD=0 memaksa (mis. laptop tanpa mikrofon yang tetap ingin mode penuh: SCAM_CLOUD=0);
  2. kode berjalan dari /mount/src (lokasi repo di Streamlit Community Cloud);
  3. headless: tidak ada mikrofon fisik/PortAudio DAN tidak ada GPU.

Di cloud aplikasi menghemat memori: Whisper hanya tiny/base int8 (maks. 2 model di RAM), Mode Mendalam (IndoBERT,
torch) dikunci, dan rekaman dibatasi panjangnya.
"""
from __future__ import annotations

import os
from pathlib import Path

CLOUD_MODELS = ("tiny", "base")       # kualitas Whisper yang diizinkan di cloud (int8, ~75 / ~145 MB bobot)
CLOUD_MAX_MODELS = 2                  # paling banyak model Whisper di RAM bersamaan (file + live)
CLOUD_MAX_AUDIO_SEC = 600             # rekaman unggahan / browser maks. 10 menit di cloud


def cloud_mode(local_mic_available: bool, gpu_available: bool) -> tuple[bool, str]:
    """(apakah cloud, alasan) untuk ditampilkan di Info Teknis."""
    env = (os.environ.get("SCAM_CLOUD") or "").strip().lower()
    if env in ("1", "true", "yes", "ya"):
        return True, "dipaksa SCAM_CLOUD=1"
    if env in ("0", "false", "no", "tidak"):
        return False, "dipaksa SCAM_CLOUD=0"
    if str(Path(__file__).resolve()).startswith("/mount/src"):
        return True, "Streamlit Community Cloud"
    if not local_mic_available and not gpu_available:
        return True, "server tanpa mikrofon fisik dan tanpa GPU"
    return False, "komputer lokal"

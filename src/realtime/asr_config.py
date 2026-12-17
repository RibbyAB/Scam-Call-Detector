"""
Konfigurasi Speech-to-Text yang dipakai bersama oleh mikrofon live, tab Upload audio, dan skrip evaluasi.

- Model bawaan: `small`, device="cpu", compute_type="int8", beam_size=1 (ringan, tidak butuh GPU/CUDA).
  GPU hanya dipakai bila diminta eksplisit dengan ASR_DEVICE=cuda.
- vad_filter=True (Silero VAD bawaan faster-whisper): bagian hening di dalam buffer tidak didekode.
- Bahasa dikunci ke Indonesia (language="id"); deteksi bahasa otomatis tidak dipakai.
- initial_prompt bertema telepon/perbankan agar istilah seperti cashback, promo, OTP, rekening dikenali.
- prepare_audio(): float32 mono 16 kHz, buang DC offset, naikkan volume mikrofon yang pelan tanpa clipping.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

SR = 16000
LANGUAGE = "id"

DOMAIN_PROMPT = (
    "Percakapan telepon Bahasa Indonesia mengenai bank, kartu kredit, promo, cashback, iuran tahunan, nasabah, "
    "OTP, rekening, transfer, pinjaman, kurir, paket, hadiah, dan verifikasi keamanan."
)
BEAM_SIZE = 1       # greedy: beam 5 hampir 2x lebih lambat di CPU dengan selisih WER kecil (lihat reports/)
CPU_COMPUTE = "int8"
# Silero VAD di dalam faster-whisper: buang bagian hening di buffer sebelum didekode (hemat CPU).
# speech_pad_ms memberi bantalan agar awal/akhir kata tidak terpotong.
VAD_PARAMS = dict(threshold=0.5, min_silence_duration_ms=300, speech_pad_ms=200)
# Anti-halusinasi pengulangan ("ke -4 -4 -4 -4 ..."), terutama pada model besar di CPU. condition_on_previous_text=False
# sudah dipasang di setiap pemanggilan. compression_ratio_threshold & log_prob_threshold menandai segmen yang
# berulang/tidak yakin; bila suhu 0 gagal, dekode diulang SEKALI dengan suhu 0,2 (hanya untuk segmen gagal itu).
# Sisa pengulangan dibersihkan src/realtime/text_cleanup.py.
ANTI_REPEAT = dict(
    repetition_penalty=1.1,
    no_repeat_ngram_size=3,
    compression_ratio_threshold=2.2,
    log_prob_threshold=-1.0,
    temperature=(0.0, 0.2),
)
CONTEXT_WORDS = 25  # kata terakhir yang sudah dikunci ikut menjadi prompt (kesinambungan antar-potongan)

# urutan pilihan di UI; label ramah awam
MODEL_CHOICES = ("tiny", "base", "small", "medium", "large-v3-turbo")


@lru_cache(maxsize=1)
def cuda_available() -> bool:
    """GPU hanya dipakai bila diminta eksplisit (ASR_DEVICE=cuda) DAN tersedia. Bawaan proyek: CPU saja."""
    if os.environ.get("ASR_DEVICE", "cpu").lower() not in ("cuda", "gpu"):
        return False
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001  (ctranslate2 belum terpasang / driver tidak ada)
        return False


@lru_cache(maxsize=1)
def device_and_compute() -> tuple[str, str]:
    """('cuda', float16 / int8_float16 / int8 sesuai dukungan GPU) bila GPU NVIDIA tersedia, selain itu ('cpu', 'int8').

    GPU lama (compute capability < 7) tidak mendukung float16 di CTranslate2; dulu kasus ini membuat pemuatan gagal.
    """
    if not cuda_available():
        return ("cpu", "int8")
    try:
        import ctranslate2

        supported = ctranslate2.get_supported_compute_types("cuda")
    except Exception:  # noqa: BLE001
        return ("cpu", "int8")
    for compute in ("float16", "int8_float16", "int8"):
        if compute in supported:
            return ("cuda", compute)
    return ("cpu", "int8")


def default_model() -> str:
    """Model bawaan. Bisa dipaksa lewat variabel lingkungan SCAM_ASR_MODEL (mis. base untuk laptop lambat)."""
    env = os.environ.get("SCAM_ASR_MODEL")
    if env:
        return env
    return "small"


def prompt_with_context(committed_text: str = "") -> str:
    """Prompt domain + beberapa kata terakhir yang sudah dikunci (bukan teks sementara, agar salah dengar tidak
    menular ke potongan berikutnya)."""
    tail = " ".join(committed_text.split()[-CONTEXT_WORDS:])
    return f"{DOMAIN_PROMPT} {tail}".strip()


def prepare_audio(x, target_rms: float = 0.08, max_gain: float = 8.0, peak_limit: float = 0.95) -> np.ndarray:
    """Siapkan audio sebelum masuk Whisper: float32 mono, tanpa DC offset, volume dinaikkan bila terlalu pelan.

    Gain dihitung dari bagian yang berisi suara (frame 20 ms paling keras), dibatasi `max_gain` (18 dB) agar noise
    tidak ikut membengkak, lalu dibatasi lagi supaya puncak tidak melewati `peak_limit`: tidak pernah clipping.
    Audio yang sudah cukup keras tidak dikecilkan (gain minimum 1).
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    x = x - np.float32(x.mean())
    n = int(0.02 * SR)
    frames = x[: x.size // n * n].reshape(-1, n) if x.size >= n else x.reshape(1, -1)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    speech = rms[rms >= np.percentile(rms, 70)] if rms.size > 3 else rms
    level = float(np.sqrt(np.mean(speech ** 2))) if speech.size else 0.0
    peak = float(np.max(np.abs(x)))
    if level <= 1e-6 or peak <= 1e-6:
        return x
    gain = min(max(target_rms / level, 1.0), max_gain)  # hanya menaikkan, paling banyak 18 dB
    gain = min(gain, peak_limit / peak)                  # puncak tidak boleh melewati batas (anti-clipping)
    return np.clip(x * np.float32(gain), -1.0, 1.0).astype(np.float32)

"""
Memuat model Faster-Whisper SEKALI per ukuran, dengan log waktu yang jelas di terminal.

Urutan untuk tiap ukuran (dijaga kunci PER UKURAN, jadi memuat `tiny` tidak menunggu download `large-v3-turbo`):
  1. cek cache Hugging Face lokal; bila belum ada -> download (dicatat terpisah, biasanya bagian paling lama)
  2. inisialisasi CTranslate2 di device terpilih (CUDA float16/int8_float16, atau CPU int8)
  3. warm-up singkat (0,5 dtk hening, maks 4 token, tanpa prompt) agar inferensi pertama tidak lambat,
     sekaligus menguji apakah CUDA benar-benar bisa dipakai
  4. bila CUDA gagal di langkah 2/3 (DLL cuBLAS/cuDNN tidak ada, GPU tidak mendukung tipe data, dll.)
     -> otomatis jatuh ke CPU int8, dan CUDA tidak dicoba lagi selama proses berjalan

Variabel lingkungan:
  (bawaan)              CPU int8, tanpa GPU/CUDA
  ASR_DEVICE=cuda       coba GPU NVIDIA (opsional); bila gagal otomatis kembali ke CPU int8
  ASR_CPU_THREADS=N     jumlah thread CPU (0 = bawaan CTranslate2)
  HF_HUB_OFFLINE=1      jangan menghubungi Hugging Face (model harus sudah ada di cache)

Contoh log:
  [ASR 16:40:01.102] load 'small': mulai | device=cpu compute=int8 | cache lokal: TIDAK (download ~480 MB)
  [ASR 16:40:37.950] load 'small': download selesai dalam 36.8 s
  [ASR 16:40:39.210] load 'small': inisialisasi CTranslate2 selesai dalam 1.3 s
  [ASR 16:40:39.640] load 'small': warm-up 0.43 s | TOTAL 38.5 s | device=cpu compute=int8
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np

from src.realtime.asr_config import SR, cuda_available, device_and_compute

APPROX_MB = {"tiny": 75, "base": 145, "small": 480, "medium": 1500, "large-v3": 3100, "large-v3-turbo": 1600}

_models: dict = {}                 # ukuran -> (WhisperModel, info)
_locks: dict = {}                  # ukuran -> Lock (bukan satu kunci global)
_locks_guard = threading.Lock()    # hanya melindungi dict _locks, dipegang sangat singkat
_cuda_broken = False


def log(msg: str) -> None:
    t = time.time()
    print(f"[ASR {time.strftime('%H:%M:%S', time.localtime(t))}.{int(t % 1 * 1000):03d}] {msg}", flush=True)


def _lock_for(size: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(size, threading.Lock())


def _cpu_threads() -> int:
    """Thread CPU untuk Whisper (CTranslate2). Default: semua core kecuali satu (maks. 4), supaya server Streamlit,
    callback audio, dan IndoBERT tetap kebagian CPU. Tanpa ini Level suara/Lama percakapan bisa tersendat saat
    Whisper bekerja. Ubah lewat ASR_CPU_THREADS (0 = bawaan CTranslate2)."""
    raw = os.environ.get("ASR_CPU_THREADS")
    if raw is not None:
        try:
            return max(0, int(raw or 0))
        except ValueError:
            return 0
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def is_cached(size: str) -> bool:
    """True bila model sudah ada di cache Hugging Face lokal (tidak perlu download)."""
    try:
        from faster_whisper.utils import download_model

        download_model(size, local_files_only=True)
        return True
    except Exception:  # noqa: BLE001  (LocalEntryNotFoundError, dll.)
        return False


_max_models: int | None = None   # None = tanpa batas (lokal); di cloud diatur set_max_models(2)


def set_max_models(n: int | None) -> None:
    """Batasi jumlah model Whisper di RAM (cloud: 2). Model paling lama tidak dipakai dilepas lebih dulu."""
    global _max_models
    _max_models = n
    _evict(keep_free=0)


def _evict(keep_free: int) -> None:
    """Lepas model LRU sampai jumlah model + `keep_free` <= batas. Memori benar-benar kembali setelah sesi yang
    masih memakai model itu (bila ada) selesai."""
    import gc

    if _max_models is None:
        return
    removed = []
    while _models and len(_models) + keep_free > _max_models:
        size = next(iter(_models))            # dict menjaga urutan pakai: yang pertama = paling lama tidak dipakai
        _models.pop(size)
        removed.append(size)
    if removed:
        gc.collect()
        log(f"memori: model {', '.join(removed)} dilepas (batas {_max_models} model di RAM)")


def is_loaded(size: str) -> bool:
    return size in _models


def loaded_info(size: str) -> dict | None:
    return _models[size][1] if size in _models else None


def _device_plan() -> list[tuple[str, str]]:
    if _cuda_broken or not cuda_available():  # cuda_available() hanya True bila ASR_DEVICE=cuda
        return [("cpu", "int8")]
    device, compute = device_and_compute()
    return [(device, compute), ("cpu", "int8")]  # CUDA dulu, CPU sebagai cadangan


def _warm_up(model) -> None:
    """Inferensi pendek dan terbatas: tanpa prompt, maks 4 token (tidak bisa berhalusinasi panjang)."""
    segs, _ = model.transcribe(np.zeros(SR // 2, dtype=np.float32), language="id", task="transcribe",
                               beam_size=1, temperature=0.0, without_timestamps=True, max_new_tokens=4,
                               condition_on_previous_text=False, vad_filter=False)
    list(segs)  # generator: dekode terjadi saat diiterasi


def get_model(size: str):
    """Kembalikan WhisperModel untuk `size`; dimuat sekali per proses, aman dipanggil dari thread mana pun."""
    global _cuda_broken
    hit = _models.get(size)
    if hit is not None:
        _models[size] = _models.pop(size)   # tandai baru dipakai (LRU)
        return hit[0]
    lock = _lock_for(size)
    if lock.locked():
        log(f"load '{size}': menunggu pemuatan '{size}' yang sedang berjalan di thread lain")
    with lock:
        hit = _models.get(size)
        if hit is not None:
            return hit[0]
        from faster_whisper import WhisperModel
        from faster_whisper.utils import download_model

        _evict(keep_free=1)  # beri tempat untuk model baru SEBELUM memuat (puncak memori lebih rendah)
        t0 = time.time()
        plan = _device_plan()
        cached = is_cached(size)
        log(f"load '{size}': mulai | device={plan[0][0]} compute={plan[0][1]} | cache lokal: "
            f"{'YA' if cached else 'TIDAK (download ~%s MB dari Hugging Face)' % APPROX_MB.get(size, '?')}")
        t = time.time()
        try:
            path = download_model(size, local_files_only=cached)
        except Exception as exc:  # noqa: BLE001
            log(f"load '{size}': download GAGAL setelah {time.time() - t:.1f} s ({type(exc).__name__}: {exc}). "
                "Periksa koneksi internet / akses ke huggingface.co, atau pilih model yang sudah ada di cache.")
            raise
        t_download = time.time() - t
        if not cached:
            log(f"load '{size}': download selesai dalam {t_download:.1f} s -> {path}")

        last_err = None
        for device, compute in plan:
            try:
                t = time.time()
                model = WhisperModel(path, device=device, compute_type=compute, cpu_threads=_cpu_threads())
                t_init = time.time() - t
                log(f"load '{size}': inisialisasi CTranslate2 ({device}/{compute}) selesai dalam {t_init:.1f} s")
                t = time.time()
                _warm_up(model)
                t_warm = time.time() - t
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if device == "cuda":
                    _cuda_broken = True
                    log(f"load '{size}': CUDA gagal ({type(exc).__name__}: {exc}). Beralih ke CPU int8. "
                        "Set ASR_DEVICE=cpu untuk melewati CUDA sejak awal.")
                    continue
                raise
            info = dict(size=size, device=device, compute_type=compute, path=path, cached=cached,
                        t_download=t_download, t_init=t_init, t_warmup=t_warm, t_total=time.time() - t0)
            _models[size] = (model, info)
            log(f"load '{size}': warm-up {t_warm:.2f} s | TOTAL {info['t_total']:.1f} s | "
                f"device={device} compute={compute}")
            return model
        raise RuntimeError(f"Model '{size}' gagal dimuat: {last_err}")

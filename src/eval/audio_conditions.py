"""
Kondisi audio untuk eksperimen (bagian "Experimental Condition" di brief mata kuliah).

  clean         : audio asli (baseline)
  phone         : kualitas telepon (band 300-3400 Hz, 8 kHz, kompresi mu-law 8 bit)
  noise20/10/5  : noise latar (pink) pada SNR 20 / 10 / 5 dB
  phone_noise10 : kualitas telepon + noise SNR 10 dB

Semua fungsi menerima/mengembalikan float32 mono 16 kHz.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

SR = 16000


def to_telephone(x, sr=SR):
    sos = signal.butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
    y = signal.sosfilt(sos, x)
    y = signal.resample_poly(y, 1, 2)  # 8 kHz
    mu = 255.0
    y = np.clip(y, -1.0, 1.0)
    comp = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    q = np.round((comp + 1) / 2 * 255) / 255 * 2 - 1  # kuantisasi 8 bit
    y = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
    y = signal.resample_poly(y, 2, 1)  # kembali ke 16 kHz
    return y[: len(x)].astype(np.float32) if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y))).astype(np.float32)


def speech_rms(x, frame=0.02, sr=SR):
    """RMS hanya dari frame yang berisi ucapan (bukan jeda), agar SNR bermakna."""
    n = int(frame * sr)
    if len(x) < n:
        return float(np.sqrt(np.mean(x**2))) if len(x) else 0.0
    frames = x[: len(x) // n * n].reshape(-1, n)
    r = np.sqrt(np.mean(frames**2, axis=1))
    sel = r > 0.1 * r.max() if r.max() > 0 else np.ones_like(r, bool)
    return float(np.sqrt(np.mean(frames[sel] ** 2)))


def pink_noise(n, rng):
    white = rng.standard_normal(n)
    f = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1]
    f /= np.sqrt(freqs)
    p = np.fft.irfft(f, n)
    return p / np.sqrt(np.mean(p**2))


def add_noise(x, snr_db, rng=None):
    rng = rng or np.random.default_rng(0)
    sig = speech_rms(x)
    noise = pink_noise(len(x), rng) * (sig / (10 ** (snr_db / 20)))
    return (x + noise).astype(np.float32)


def measured_snr(clean, noisy):
    n = noisy - clean
    return 20 * np.log10(speech_rms(clean) / (np.sqrt(np.mean(n**2)) + 1e-12))


CONDITIONS = {
    "clean": lambda x, rng: x,
    "phone": lambda x, rng: to_telephone(x),
    "noise20": lambda x, rng: add_noise(x, 20, rng),
    "noise10": lambda x, rng: add_noise(x, 10, rng),
    "noise5": lambda x, rng: add_noise(x, 5, rng),
    "phone_noise10": lambda x, rng: add_noise(to_telephone(x), 10, rng),
}

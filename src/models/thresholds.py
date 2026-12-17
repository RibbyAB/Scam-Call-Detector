"""
Ambang tingkat risiko detektor penipuan (dipakai mikrofon live, tab Upload/Teks, dan skrip evaluasi).

Dikalibrasi ulang 18 Des 2026 untuk model versi "4-negasi-dan-otp-seimbang" (TF-IDF n-gram 1-3 + penandaan negasi +
hard negative + 20 contoh permintaan OTP langsung), dari skor out-of-fold cross-validation berbasis grup
(5 fold x 5 ulangan, 60 skrip nyata, teks asli + transkrip Whisper), setelah aturan src/models/risk_guard.py:
  WASPADA_MIN = skor penipuan TERENDAH (0,491) - margin 0,02, dibulatkan ke bawah   -> 0,47
                (tidak ada penipuan di data uji yang jatuh ke AMAN)
  BAHAYA_MIN  = skor percakapan normal TERTINGGI (0,557) + 0,01, dibulatkan ke atas -> 0,57
                (tidak ada percakapan normal di data uji yang jatuh ke BAHAYA)
Hasil CV dengan ambang ini: penipuan AMAN 0%, BAHAYA 97,8%; normal dicurigai 6,7% (teks) / 10,7% (Whisper),
normal BAHAYA 0%. Data kecil (15 skrip normal), jadi ambang ini perkiraan; kalibrasi ulang bila data bertambah:
    python src/eval/detector_before_after.py
Ambang SELALU harus dikalibrasi ulang setiap kali model dilatih dengan data/fitur berbeda (MODEL_VERSION berubah).
"""
WASPADA_MIN = 0.47
BAHAYA_MIN = 0.57

# pilihan "Sensitivitas Peringatan" di UI -> batas mulai WASPADA
SENSITIVITY = {"Rendah": 0.55, "Sedang (disarankan)": WASPADA_MIN, "Tinggi": 0.40}


def level(score: float, waspada_min: float = WASPADA_MIN) -> str:
    bahaya_min = max(BAHAYA_MIN, waspada_min + 0.1)
    if score >= bahaya_min:
        return "BAHAYA"
    return "WASPADA" if score >= waspada_min else "AMAN"

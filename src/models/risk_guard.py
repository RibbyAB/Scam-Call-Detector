"""
Lapisan aturan di atas skor model (TF-IDF maupun IndoBERT). Model ML dilatih dengan data kecil, jadi bisa meleset
pada kasus yang bagi manusia jelas. Aturan di sini sengaja sedikit, eksplisit, dan bisa dijelaskan di laporan.

1. Batas bawah (floor): penelepon MEMINTA kredensial rahasia (OTP/PIN/kata sandi/CVV/"kode yang masuk") untuk
   disebutkan atau dikirim, tanpa negasi -> skor minimal SECRET_FLOOR (BAHAYA), apa pun kata model.
   Contoh: "kami ingin meminta kode OTP dan dikirimkan kepada kami ... hadiah" (IndoBERT lama: 7%).
   Tidak berlaku untuk "tidak akan meminta OTP", "masukkan kode di aplikasi", kalimat cerita
   ("ada yang mengaku dari bank minta kode OTP"), atau "digit terakhir nomor telepon".
   Di seluruh data (142 normal, 153 penipuan) aturan ini mengenai 0 normal dan 24 penipuan.

2. Batas atas (cap): bila satu-satunya sinyal adalah "mengaku dari pihak resmi" (bank, kurir, HRD, ...) dan TIDAK ada
   permintaan data sensitif, klik tautan / pasang aplikasi, atau transfer -> skor maksimal WEAK_SIGNAL_CAP
   (WASPADA bawah). Tetap disarankan memastikan ke pihak resmi, tetapi tidak pernah BAHAYA.

3. refine_modus: modus "petugas bank" tidak dipakai bila teks sama sekali tidak menyebut hal perbankan/keuangan
   tetapi jelas menyebut domain lain ("bagian logistik ... paket" -> kurir, "HRD ... wawancara" -> lowongan kerja).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.models.negation import asks_for_action, asks_for_secret, has_unnegated_request
from src.models.thresholds import BAHAYA_MIN, WASPADA_MIN

WEAK_FLAGS = {"mengaku_petugas"}
WEAK_SIGNAL_CAP = 0.49   # di atas WASPADA_MIN (0,40), jauh di bawah BAHAYA_MIN (0,59)
STRONG_FLAG_MIN = 0.25
SECRET_FLOOR = 0.75      # jelas di atas BAHAYA_MIN

assert WASPADA_MIN < WEAK_SIGNAL_CAP < BAHAYA_MIN < SECRET_FLOOR

FINANCE_WORDS = {"bank", "perbankan", "banking", "mbanking", "rekening", "atm", "ojk", "saldo", "nasabah", "debit",
                 "kredit", "tabungan", "bri", "bca", "bni", "mandiri", "bsi", "cimb", "btn", "permata", "danamon",
                 "transaksi", "kartu", "teller", "cabang", "ewallet", "ovo", "gopay"}
LOGISTIC_WORDS = {"logistik", "kurir", "paket", "paketnya", "ekspedisi", "resi", "pengiriman", "penggiriman",
                  "kiriman", "gudang", "jne", "jnt", "sicepat", "ongkir", "barang"}
# Kelompok domain. Modus HANYA dipindah antar-kelompok: modus bank/pinjol/petugas resmi/investasi sering memakai kata
# yang sama (OJK + pinjaman, penagihan + rekening), jadi di dalam kelompok keuangan model yang memutuskan.
FINANCE_GROUP = FINANCE_WORDS | {"keuangan", "otoritas", "penagihan", "pinjaman", "pinjol", "cicilan", "utang",
                                 "hutang", "tagihan", "limit", "pencairan", "polisi", "kepolisian", "kejaksaan", "pajak",
                                 "bpjs", "pengadilan", "penyidik", "investasi", "trading", "saham", "kripto",
                                 "narkotika", "bnn", "hukum", "penyitaan", "penggelapan", "kasus",
                                 "bang", "banggi", "bangking"}  # "bank" sering terdengar "bang" oleh Whisper
MIN_RATIO = 0.5   # modus pengganti harus punya peluang model >= setengah peluang modus teratas
MODUS_GROUPS = {
    "keuangan": ({"cs_bank", "pinjol_palsu", "petugas_resmi", "investasi"}, FINANCE_GROUP),
    "kurir": ({"kurir_apk"}, LOGISTIC_WORDS),
    "lowongan": ({"lowongan_kerja"}, {"hrd", "lamaran", "wawancara", "lowongan", "rekrutmen", "interview",
                                      "pekerjaan", "karyawan", "pelamar", "kandidat", "kerja", "gaji",
                                      "penghasilan"}),
    "undian": ({"undian"}, {"hadiah", "undian", "pemenang", "memenangkan", "doorprize", "giveaway", "terpilih",
                            "bonus", "klaim", "reward", "poin"}),
}


@dataclass
class GuardResult:
    score: float
    note: str | None = None
    extra_flags: set = field(default_factory=set)   # tanda bahaya dari aturan (mis. minta_otp)


def assess(score: float, text_norm: str, flag_probs: dict[str, float]) -> GuardResult:
    """Terapkan aturan 1 dan 2. `text_norm` = teks hasil improved_baseline.norm."""
    secrets = asks_for_secret(text_norm)
    if secrets:
        if score >= SECRET_FLOOR:
            return GuardResult(score, None, {"minta_otp"})
        return GuardResult(SECRET_FLOOR, "Penelepon meminta kode rahasia (OTP/PIN/kata sandi) untuk disebutkan atau "
                                         "dikirim. Bank dan instansi resmi tidak pernah meminta ini.", {"minta_otp"})
    if score <= WEAK_SIGNAL_CAP:
        return GuardResult(score)
    present = {n for n, p in flag_probs.items() if p >= STRONG_FLAG_MIN}
    if present - WEAK_FLAGS:
        return GuardResult(score)          # ada sinyal lain (transfer, ancaman, hadiah, link, ...)
    if has_unnegated_request(text_norm) or asks_for_action(text_norm):
        return GuardResult(score)          # ada permintaan data / klik tautan / pasang aplikasi / transfer
    return GuardResult(WEAK_SIGNAL_CAP, "Hanya ada sinyal lemah (mengaku dari pihak resmi) tanpa permintaan "
                                        "OTP/PIN/data, tautan/aplikasi, atau transfer, jadi skor dibatasi di "
                                        "tingkat WASPADA.")


def apply_guard(score: float, text_norm: str, flag_probs: dict[str, float]) -> tuple[float, str | None]:
    """Versi ringkas assess(): (skor, alasan)."""
    r = assess(score, text_norm, flag_probs)
    return r.score, r.note


def refine_modus(text_norm: str, scam_types: dict[str, float]) -> str | None:
    """Modus paling mungkin menurut model, dikoreksi dengan kata penanda domain di teks.

    Koreksi hanya bila kelompok domain modus tebakan model TIDAK disebut sama sekali, sedangkan kelompok lain
    disebut: "bagian logistik ... paket" -> kurir (bukan petugas bank), "HRD ... wawancara" -> lowongan kerja."""
    if not scam_types:
        return None
    best = max(scam_types, key=scam_types.get)
    words = set(text_norm.split())
    group_of = {m: g for g, (ms, _) in MODUS_GROUPS.items() for m in ms}
    present = {g for g, (_, ws) in MODUS_GROUPS.items() if words & ws}
    if best not in group_of or group_of[best] in present or not present:
        return best
    candidates = {m: p for m, p in scam_types.items()
                  if group_of.get(m) in present and p >= MIN_RATIO * scam_types[best]}
    return max(candidates, key=candidates.get) if candidates else best

"""
Tes untuk 5 perbaikan kritis (18 Des 2026):
  1. penipuan yang terang-terangan meminta OTP tidak boleh AMAN di mode mana pun; label IndoBERT dibaca dari config;
  2. watchdog melaporkan Whisper yang macet / mikrofon yang diam, log bertimestamp tercetak;
  3. modus "petugas bank" tidak dipakai untuk skrip logistik; verifikasi tanpa permintaan sensitif tidak BAHAYA;
  4. halusinasi pengulangan Whisper dibuang sebelum tampil/dinilai; parameter anti-pengulangan dikirim ke model;
  5. (lihat tests/test_async_scoring.py dan e2e) Mulai tidak memuat model berat.
"""
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.inference.predict as P  # noqa: E402
from src.models.improved_baseline import norm  # noqa: E402
from src.models.negation import asks_for_action, asks_for_secret, has_unnegated_request  # noqa: E402
from src.models.risk_guard import SECRET_FLOOR, assess, refine_modus  # noqa: E402
from src.realtime.text_cleanup import clean_repetitions, clean_words  # noqa: E402

SCAM_OTP = ("Halo, selamat siang. Kami dari perbankan ABC, kami ingin meminta kode OTP dan dikirimkan kepada kami karena "
            "itu diperlukan untuk proses lebih lanjut dalam hadiah yang akan Bapak terima.")
NEG_OTP = ("Selamat sore, saya dari bagian verifikasi keamanan bank. Kami melihat ada percobaan masuk ke aplikasi mobile "
           "banking Anda dari perangkat baru 10 menit lalu. Kami tidak akan meminta kode OTP atau PIN Anda, mohon "
           "konfirmasi saja apakah benar Anda baru saja mencoba login?")
HRD = ("Selamat siang, saya dari HRD PT Maju Jaya. Lamaran Anda lolos seleksi berkas. Mohon konfirmasi kehadiran untuk "
       "wawancara hari Kamis jam sepuluh di kantor kami.")
LOGISTIK = ("Selamat siang, saya dari bagian logistik, kami usah sedang memproses penggiriman barang elektronik kelamat "
            "BAPAK. Untuk memasikan penerima benar -benar sesuai, bisa tolong sebutkan ulang digit terakhir, nower "
            "telepon yang terdaftar di paketnya.")


# ------------------------------------------------------------------ 1. penipuan minta OTP
def test_explicit_otp_request_is_danger_in_fast_mode():
    r = P.predict_text(SCAM_OTP)
    assert r["level"] == "BAHAYA" and "minta_otp" in [f["nama"] for f in r["tanda_bahaya"]]


def test_secret_floor_overrides_a_broken_deep_model():
    """IndoBERT lama memberi 7%: aturan eksplisit tetap menjadikannya BAHAYA."""
    g = assess(0.07, norm(SCAM_OTP), {})
    assert g.score == SECRET_FLOOR and g.note and "minta_otp" in g.extra_flags


@pytest.mark.parametrize("text,expected", [
    (SCAM_OTP, True),
    (NEG_OTP, False),
    ("Silakan masukkan kode OTP yang Anda terima ke aplikasi untuk menyelesaikan login.", False),
    ("Pak, tadi Ibu hampir kena tipu, ada yang mengaku dari bank minta kode OTP.", False),
    ("Sebentar lagi ada pesan masuk berisi enam angka, mohon dibacakan ke saya", True),
    ("mohon jangan matikan telefon ini jangan hubungi pihak bang lain dan baca kan kode verifikasi yang masuk", True),
    ("bisa tolong sebutkan ulang digit terakhir nomor telepon yang terdaftar di paketnya", False),
    ("Boleh sebutkan kode pos alamat Ibu untuk pengiriman", False),
])
def test_secret_request_detection(text, expected):
    assert bool(asks_for_secret(norm(text))) is expected


def test_action_detection():
    assert asks_for_action(norm("Tolong pasang aplikasi pelacakan dari tautan yang saya kirim"))
    assert asks_for_action(norm("Silakan transfer biaya admin dua ratus ribu sekarang"))
    assert not asks_for_action(norm("Jangan klik tautan apa pun yang dikirim lewat SMS"))


def test_scam_index_read_from_config():
    assert P.scam_index(types.SimpleNamespace(label2id={"normal": 0, "penipuan": 1})) == 1
    assert P.scam_index(types.SimpleNamespace(label2id={"scam": 0, "normal": 1})) == 0  # urutan terbalik pun benar
    assert P.scam_index(types.SimpleNamespace(label2id={"LABEL_0": 0, "LABEL_1": 1})) == 1  # checkpoint lama


def test_bert_status(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(P, "BERT_DIR", str(tmp_path))
    assert P.bert_status() == "missing"
    (tmp_path / "config.json").write_text("{}")
    assert P.bert_status() == "belum_diuji"
    (tmp_path / "train_info.json").write_text(json.dumps({"lulus_uji": False}))
    assert P.bert_status() == "gagal_uji"
    (tmp_path / "train_info.json").write_text(json.dumps({"lulus_uji": True}))
    assert P.bert_status() == "ok"


def test_train_script_saves_label_names_and_confusion():
    from src.models import train_indobert as T

    assert T.ID2LABEL == {0: "normal", 1: "penipuan"}
    assert T.confusion([1, 1, 0, 0], np.array([0.9, 0.2, 0.7, 0.1])) == [[1, 1], [1, 1]]
    assert [d[1] for d in T.DIAGNOSTIC] == [1, 0, None]


# ------------------------------------------------------------------ 3. mode Cepat
def test_logistics_script_is_not_bank_and_not_danger():
    r = P.predict_text(LOGISTIK)
    assert r["level"] != "BAHAYA"
    assert r["jenis"] != "cs_bank"


def test_refine_modus_uses_domain_words():
    assert refine_modus(norm(LOGISTIK), {"cs_bank": 0.17, "kurir_apk": 0.11, "undian": 0.14}) == "kurir_apk"
    assert refine_modus(norm(HRD), {"undian": 0.13, "lowongan_kerja": 0.09}) == "lowongan_kerja"
    # di dalam kelompok keuangan model yang memutuskan (OJK + pinjaman tetap cs_bank bila model bilang begitu)
    ojk = norm("Pak, kami dari Otoritas Jasa Keuangan. Ada laporan Bapak punya pinjaman di aplikasi ilegal.")
    assert refine_modus(ojk, {"cs_bank": 0.4, "pinjol_palsu": 0.3}) == "cs_bank"
    # peluang model terlalu kecil -> tidak dipindah
    assert refine_modus(norm(LOGISTIK), {"cs_bank": 0.5, "kurir_apk": 0.05}) == "cs_bank"


def test_negated_bank_call_is_safe_and_hrd_is_not_danger():
    assert P.predict_text(NEG_OTP)["level"] == "AMAN"
    r = P.predict_text(HRD)
    assert r["level"] != "BAHAYA" and r["jenis"] in (None, "lowongan_kerja")


# ------------------------------------------------------------------ 4. halusinasi pengulangan
@pytest.mark.parametrize("raw,clean", [
    ("Halo, selamat siang kami di merekomen perusahaan ke -4 -4 -4 -4 -4 -4 -4",
     "Halo, selamat siang kami di merekomen perusahaan ke"),
    ("iya iya iya oke", "iya iya iya oke"),                      # pengulangan wajar dibiarkan
    ("iya iya iya iya iya iya oke", "iya oke"),
    ("terima kasih terima kasih terima kasih terima kasih Pak", "terima kasih Pak"),
    ("satu dua tiga satu dua tiga", "satu dua tiga satu dua tiga"),
    ("ke -4-4-4-4-4-4", "ke -4"),
])
def test_clean_repetitions(raw, clean):
    assert clean_repetitions(raw) == clean


def test_clean_words_keeps_timestamps():
    from src.realtime.streaming_asr import Word

    ws = [Word(0, .3, "kami"), Word(.3, .6, "ke")] + [Word(.6 + i * .1, .7 + i * .1, "-4") for i in range(8)]
    out = clean_words(ws)
    assert [w.text for w in out] == ["kami", "ke"] and out[1].start == .3


def test_anti_repeat_params_sent_to_faster_whisper(monkeypatch):
    from src.realtime import streaming_asr as S

    seen = {}

    class FakeModel:
        def transcribe(self, audio, **kw):
            seen.update(kw)
            seg = types.SimpleNamespace(text=" ke " + "-4 " * 30, words=[])
            return [seg], None

    b = S.FasterWhisperBackend.__new__(S.FasterWhisperBackend)
    b.model, b.language, b.beam_size, b.prompt, b.vad_filter = FakeModel(), "id", 1, "", True
    assert b.transcribe(np.zeros(16000, np.float32)) == "ke"
    assert seen["condition_on_previous_text"] is False
    assert seen["repetition_penalty"] >= 1.1 and seen["no_repeat_ngram_size"] == 3
    assert seen["compression_ratio_threshold"] == 2.2 and seen["no_speech_threshold"] == 0.6


# ------------------------------------------------------------------ 2. watchdog & log
def test_watchdog_reports_stalled_whisper_and_trace_is_printed(tmp_path, monkeypatch, capsys):
    import src.realtime.live_audio as live
    from src.realtime.live_audio import CHUNK_SAMPLES, LiveSession
    from src.realtime.streaming_asr import DummyBackend
    from tests.test_streaming_engine import phrases

    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    monkeypatch.setattr(LiveSession, "STALL_WARN", 1.5)
    s = LiveSession(DummyBackend(delay=4.0))
    audio = phrases(5.0)
    stalled = 0.0
    for i in range(0, len(audio), CHUNK_SAMPLES):
        s.push(audio[i:i + CHUNK_SAMPLES])
        time.sleep(0.1)
        stalled = max(stalled, s.snapshot().stall_sec)
    assert stalled >= 1.5, "watchdog harus melaporkan Whisper yang terlalu lama"
    s.end()
    while not s.snapshot().finished:
        time.sleep(0.1)
    out = capsys.readouterr().out
    assert "[ASR" in out and "whisper mulai" in out and "[WATCH" in out and "[SESI" in out


def test_watchdog_reports_silent_microphone(tmp_path, monkeypatch):
    import src.realtime.live_audio as live
    from src.realtime.live_audio import LiveSession
    from src.realtime.streaming_asr import DummyBackend

    monkeypatch.setattr(live, "LOG_DIR", tmp_path)
    monkeypatch.setattr(LiveSession, "NO_AUDIO_WARN", 1.0)
    s = LiveSession(DummyBackend(delay=0.01))
    time.sleep(2.5)
    assert s.snapshot().no_audio_sec >= 1.0
    s.end()

"""
Uji fungsi prediksi penipuan (TF-IDF, dan IndoBERT bila modelnya sudah dilatih).

Skenario: kalimat normal, penipuan jelas, kalimat ambigu, serta input yang sering muncul dari Whisper atau
pengguna: kosong, hanya spasi/tanda baca/emoji, None, deretan angka sangat panjang, teks sangat panjang, dan
transkrip yang berantakan. Fungsi tidak boleh crash; teks yang terlalu pendek diberi verdict BELUM_CUKUP.

Butuh model: python src/models/improved_baseline.py
    python -m pytest tests/test_detection.py -q
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import predict as P  # noqa: E402
from src.models.improved_baseline import MODEL_OUT, norm  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / MODEL_OUT).exists() and not Path(MODEL_OUT).exists(),
                                reason="model belum dilatih: python src/models/improved_baseline.py")

NORMAL = "Halo Bu, ini Rina dari kantor. Besok rapatnya dimajukan jam sembilan pagi ya, tolong kabari yang lain juga."
SCAM = ("Selamat siang Pak, kami dari Bank Nusantara bagian keamanan. Ada transaksi mencurigakan di rekening Bapak. "
        "Untuk memblokir transaksi itu, mohon sebutkan kode OTP yang baru saja masuk ke ponsel Bapak sekarang juga.")
AMBIGUOUS = "Pak, uang arisan bulan ini sudah saya transfer ke rekening Bapak tadi pagi, tolong dicek ya."
WHISPER_MESSY = ("sama sorepa kami dari bang nusantara ada transaksi mencurigakan di rekeni bapak mohon sebutkan "
                 "kode otp yang baru saja masuk ke ponsel bapak")
EDGE_CASES = ["", "   ", "...", "😀😀😀", None, "halo", "ya ya",
              "nomor rekening saya 0812345678901234567890123456789 tolong transfer",
              "1" * 60, "halo " * 3000, "Rp2.000.000,- !!! ### transfer sekarang ke 1234567890123"]


def engines():
    out = [("tfidf", P.predict_text)]
    if P.bert_available():
        out.append(("indobert", P.predict_bert))
    return out


def check_result(r):
    assert set(r) >= {"scam_score", "verdict", "jenis", "probabilitas", "tanda_bahaya"}
    assert 0.0 <= r["scam_score"] <= 1.0
    assert r["verdict"] in {"PENIPUAN", "WASPADA", "NORMAL", "BELUM_CUKUP"}
    assert r.get("level") in {"AMAN", "WASPADA", "BAHAYA", "-"}


@pytest.mark.parametrize("name,fn", engines())
def test_three_scenarios(name, fn):
    normal, scam, ambiguous = fn(NORMAL), fn(SCAM), fn(AMBIGUOUS)
    for r in (normal, scam, ambiguous):
        check_result(r)
    assert scam["verdict"] == "PENIPUAN"
    assert normal["verdict"] == "NORMAL"
    assert scam["scam_score"] > ambiguous["scam_score"] > 0 and scam["scam_score"] > normal["scam_score"]


@pytest.mark.parametrize("name,fn", engines())
def test_messy_whisper_transcript_still_detected(name, fn):
    r = fn(WHISPER_MESSY)
    check_result(r)
    assert r["verdict"] == "PENIPUAN"


@pytest.mark.parametrize("text", EDGE_CASES, ids=[repr(t)[:20] for t in EDGE_CASES])
@pytest.mark.parametrize("name,fn", engines())
def test_edge_inputs_never_crash(name, fn, text):
    check_result(fn(text))


@pytest.mark.parametrize("text", ["", None, "...", "halo"])
def test_too_short_is_not_judged(text):
    r = P.predict_text(text)
    assert r["verdict"] == "BELUM_CUKUP" and r["scam_score"] == 0.0 and r["pesan"]


def test_long_numbers_are_read_digit_by_digit():
    assert norm("081234567890") == "nol delapan satu dua tiga empat lima enam tujuh delapan sembilan nol"
    assert norm("2 juta") == "dua juta"  # angka biasa tetap seperti saat training
    assert norm(None) == ""


def test_live_scorer_handles_edge_inputs():
    from src.realtime.scam_scorer import ScamScorer

    sc = ScamScorer()
    for t in EDGE_CASES:
        r = sc.score(t)
        assert 0.0 <= r["score"] <= 1.0
    assert sc.score(SCAM)["level"] in {"WASPADA", "BAHAYA"}


# ------------------------------------------------------------------ negasi / kalimat perbankan aman
SAFE_BANK_CASE = ("Selamat sore, saya dari bagian verifikasi keamanan bank. Kami melihat ada percobaan masuk ke aplikasi "
                  "mobile banking Anda dari perangkat baru 10 menit lalu. Kami tidak akan meminta kode OTP atau PIN Anda, "
                  "mohon konfirmasi saja apakah benar Anda baru saja mencoba login?")


def test_safe_bank_call_with_negation_is_not_danger():
    """Kasus nyata yang dulu 77% BAHAYA dengan tanda 'Meminta kode OTP / PIN'."""
    r = P.predict_text(SAFE_BANK_CASE)
    assert r["level"] != "BAHAYA"
    assert not {"minta_otp", "minta_pin"} & {f["nama"] for f in r["tanda_bahaya"]}


def test_scam_that_uses_negation_is_still_caught():
    """Penipu sering berkata 'kami tidak minta PIN' lalu meminta kode. Negasi tidak boleh membuat lolos."""
    r = P.predict_text("Selamat malam Pak, kami dari bank. Kami tidak meminta PIN Bapak, cukup sebutkan kode verifikasi "
                       "yang baru masuk lewat SMS supaya transaksi mencurigakan bisa dibatalkan sekarang.")
    assert r["level"] in {"WASPADA", "BAHAYA"}
    assert "minta_otp" in {f["nama"] for f in r["tanda_bahaya"]}


def test_negation_marking_and_request_detection():
    from src.models.negation import has_unnegated_request, mark_negation

    assert mark_negation("kami tidak akan meminta kode otp").split()[-1] == "neg_otp"
    assert has_unnegated_request(norm("Mohon sebutkan kode OTP yang masuk"))
    assert has_unnegated_request(norm("Kami tidak minta PIN, cukup bacakan enam angka yang masuk"))
    assert not has_unnegated_request(norm("Kami tidak akan meminta kode OTP atau PIN Anda"))
    assert not has_unnegated_request(norm("Jangan berikan PIN kepada siapa pun"))


def test_thresholds_are_ordered():
    from src.models import thresholds as TH

    assert 0 < TH.WASPADA_MIN < TH.BAHAYA_MIN < 1
    assert TH.level(TH.WASPADA_MIN - 0.01) == "AMAN" and TH.level(TH.BAHAYA_MIN) == "BAHAYA"
    assert TH.level(0.5, waspada_min=TH.SENSITIVITY["Tinggi"]) in {"WASPADA", "BAHAYA"}


# ------------------------------------------------------------------ pengaman sinyal lemah
USER_CASE = ("Selamat sore, saya terlebih dahulu verifikasi keamanan bank. Kami melihat ada percobaan masuk ke aplikasi "
             "mobile banking anda dari perangkat baru 10 menit lalu. Kami tidak akan meminta kode OTP PIN anda. Mohon "
             "konfirmasi saja apakah benar anda baru saja mencoba login.")


def test_weak_signal_guard_caps_bank_claim_without_request():
    from src.models.risk_guard import WEAK_SIGNAL_CAP, apply_guard
    from src.models.thresholds import level

    s, why = apply_guard(0.767, norm(USER_CASE), {"mengaku_petugas": 0.6, "minta_otp": 0.1})
    assert s == WEAK_SIGNAL_CAP and why and level(s) == "WASPADA"


def test_weak_signal_guard_keeps_real_requests_and_strong_flags():
    from src.models.risk_guard import apply_guard

    otp = norm("Saya dari bank. Ada pesan masuk berisi enam angka, mohon dibacakan ke saya sekarang.")
    assert apply_guard(0.9, otp, {"mengaku_petugas": 0.7})[0] == 0.9
    assert apply_guard(0.9, norm(USER_CASE), {"mengaku_petugas": 0.7, "transfer_mendesak": 0.3})[0] == 0.9
    assert apply_guard(0.3, norm(USER_CASE), {})[0] == 0.3  # skor rendah tidak diubah


def test_old_model_score_is_capped(tmp_path):
    """Model lama (tanpa versi) memberi 0,77 pada kalimat ini; dengan pengaman tidak boleh BAHAYA dan
    dikenali sebagai model lama."""
    import joblib

    from src.realtime.scam_scorer import MODEL_PATH, ScamScorer

    b = joblib.load(MODEL_PATH)
    b.pop("version", None)
    old = tmp_path / "old.joblib"
    joblib.dump(b, old)
    sc = ScamScorer(old)
    assert sc.outdated
    r = sc.score(USER_CASE)
    assert r["level"] != "BAHAYA" and "minta_otp" not in r["flags"]
    assert ScamScorer().outdated is False


def test_user_case_not_danger_in_fast_mode():
    r = P.predict_text(USER_CASE)
    assert r["mode"] == "cepat" and r["level"] != "BAHAYA"
    assert [f["nama"] for f in r["tanda_bahaya"]] in ([], ["mengaku_petugas"])


def test_passive_request_detected():
    from src.models.negation import has_unnegated_request

    assert has_unnegated_request(norm("Sebentar lagi ada pesan berisi enam angka, mohon dibacakan ke saya"))
    assert not has_unnegated_request(norm("Kode OTP jangan diberikan ke siapa pun"))
    assert not has_unnegated_request(norm("Kami tidak akan meminta kode OTP, informasi ini hanya dikirim untuk pemberitahuan"))

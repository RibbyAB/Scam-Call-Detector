"""
Penanganan negasi untuk detektor penipuan.

1. mark_negation(): penandaan negasi gaya Das & Chen (2001) untuk fitur TF-IDF kata. Kata setelah penanda negasi
   ("tidak", "jangan", "bukan", ...) diberi awalan "neg_" sampai batas klausa atau NEG_SCOPE kata, sehingga
   "tidak akan meminta kode otp" menjadi "tidak neg_akan neg_meminta neg_kode neg_otp" dan TIDAK sama dengan
   "minta kode otp". Batas klausa ("cukup", "tapi", "sebutkan", ...) menghentikan cakupan, sehingga penipuan
   yang memakai negasi ("kami tidak minta pin, cukup bacakan kode") tetap terbaca sebagai permintaan kode.
2. has_unnegated_request(): pengaman untuk tanda bahaya. Label "Meminta kode OTP / PIN" hanya ditampilkan bila
   memang ada kata kerja permintaan yang TIDAK dinegasikan di dekat objek sensitif.

Input diasumsikan sudah dinormalisasi oleh improved_baseline.norm (huruf kecil, tanpa tanda baca).
"""
from __future__ import annotations

NEGATORS = {"tidak", "tak", "tdk", "jangan", "bukan", "tanpa", "belum", "nggak", "ngga", "gak", "enggak", "ga",
            "ndak", "usah"}
# kata yang mengakhiri cakupan negasi (awal klausa baru atau permintaan baru)
CLAUSE_BREAKERS = {"tapi", "tetapi", "namun", "melainkan", "cukup", "hanya", "saja", "sekadar", "kecuali",
                   "tolong", "mohon", "silakan", "segera", "sekarang", "lalu", "kemudian", "supaya", "agar",
                   "karena", "kalau", "jika", "bila", "apabila"}
NEG_SCOPE = 6

REQUEST_VERBS = {"sebutkan", "sebut", "bacakan", "baca", "berikan", "beri", "kasih", "kasihkan", "kirim", "kirimkan",
                 "beritahu", "beritahukan", "masukkan", "ketik", "ketikkan", "sampaikan", "infokan", "minta", "meminta",
                 "butuh", "membutuhkan", "perlu", "memerlukan", "konfirmasikan", "fotokan", "screenshot", "share",
                 "menyebutkan", "membacakan", "memberikan", "mengirim", "mengirimkan", "memasukkan", "menanyakan",
                 "tanyakan", "sebutin", "bacain", "kasihin", "kirimin", "infoin", "kasihtau", "kasitau", "tau"}
SENSITIVE_OBJECTS = {"otp", "pin", "kode", "password", "sandi", "cvv", "cvc", "angka", "digit", "token",
                     "kartu", "rekening", "ktp", "ibu kandung"}
# bentuk pasif: objeknya biasanya DI DEPAN kata kerja ("ada enam angka masuk, mohon dibacakan ke saya")
PASSIVE_REQUEST_VERBS = {"dibacakan", "dibaca", "disebutkan", "disebut", "diberikan", "diberi", "dikirim",
                         "dikirimkan", "diinfokan", "dimasukkan", "diketik", "diketikkan", "diberitahukan",
                         "disampaikan", "difotokan", "difoto", "dikasih", "dikasihkan", "dibacain", "disebutin",
                         "dikirimin", "dikonfirmasi", "dikonfirmasikan"}
SENSITIVE_FLAGS = {"minta_otp", "minta_pin", "minta_data_pribadi"}
REQUEST_WINDOW = 6


def _join_split_verbs(toks: list[str]) -> list[str]:
    """Whisper kadang memisah akhiran: "baca kan" -> "bacakan", "sebut in" -> "sebutin"."""
    known = REQUEST_VERBS | PASSIVE_REQUEST_VERBS | ACTION_VERBS
    out, i = [], 0
    while i < len(toks):
        if i + 1 < len(toks) and toks[i + 1] in ("kan", "in") and toks[i] + toks[i + 1] in known:
            out.append(toks[i] + toks[i + 1])
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out


def mark_negation(text: str) -> str:
    out, scope = [], 0
    toks = _join_split_verbs(str(text).split())
    for k, tok in enumerate(toks):
        if tok in NEGATORS:
            out.append(tok)
            scope = NEG_SCOPE
            continue
        nxt = toks[k + 1] if k + 1 < len(toks) else ""
        # "jangan matikan telepon DAN bacakan kode": "dan" + kata kerja perintah baru = klausa baru, negasi berhenti
        if tok in CLAUSE_BREAKERS or (tok in ("dan", "terus") and nxt in (REQUEST_VERBS | ACTION_VERBS)):
            scope = 0
        if scope > 0:
            out.append("neg_" + tok)
            scope -= 1
        else:
            out.append(tok)
    return " ".join(out)


# "angka/digit/kode" bukan rahasia bila jelas merujuk ke nomor telepon, resi, kode pos, promo, dsb.
# ("sebutkan ulang digit terakhir nomor telepon yang terdaftar di paket" = verifikasi kurir, bukan minta OTP)
NON_SECRET_QUALIFIERS = {"nomor", "nower", "no", "telepon", "telpon", "hp", "handphone", "wa", "whatsapp", "resi",
                         "paket", "pesanan", "order", "rumah", "kamar", "pos", "promo", "booking", "voucher",
                         "referal", "referral", "kupon", "antrean", "antrian", "meja"}
QUALIFIABLE = {"angka", "digit", "kode"}
QUALIFIER_WINDOW = 4
# kredensial rahasia: permintaan yang tidak dinegasikan untuk MENYEBUTKAN/MENGIRIM ini hampir pasti penipuan
SECRET_OBJECTS = {"otp", "pin", "password", "sandi", "cvv", "cvc", "token", "kode", "angka", "digit"}
# "masukkan/ketik kode OTP di aplikasi" = petunjuk resmi (nasabah mengetik sendiri), bukan menyerahkan kode
SELF_ENTRY_VERBS = {"masukkan", "memasukkan", "ketik", "ketikkan", "dimasukkan", "diketik", "diketikkan"}
# aksi berisiko: klik tautan / pasang APK / transfer uang
ACTION_VERBS = {"klik", "buka", "bukain", "pasang", "instal", "install", "unduh", "download", "transfer",
                "transferkan", "bayar", "bayarkan", "setor", "setorkan", "kirimkan", "kirim", "dikirim", "dikirimkan",
                "diklik", "dibuka", "dipasang", "diinstal", "diunduh", "ditransfer", "dibayar"}
ACTION_OBJECTS = {"tautan", "link", "apk", "aplikasi", "file", "uang", "dana", "biaya", "rekening", "ribu", "juta",
                  "rupiah", "rp", "admin", "ongkir", "deposit"}


def _qualified(toks, j) -> bool:
    """True bila objek di posisi j (angka/digit/kode) jelas merujuk ke hal yang bukan rahasia."""
    near = [t.removeprefix("neg_") for t in toks[j + 1:j + 1 + QUALIFIER_WINDOW]]
    return toks[j].removeprefix("neg_") in QUALIFIABLE and any(w in NON_SECRET_QUALIFIERS for w in near)


REPORTED_MARKERS = {("ada", "yang"), ("orang", "yang"), ("pihak", "yang"), ("penipu", "yang"), ("nomor", "yang")}
REPORTED_WINDOW = 10


def _reported(toks, i) -> bool:
    """Kalimat cerita tentang orang lain ("kalau ada yang menelepon ... minta kode") bukan permintaan langsung."""
    before = [t.removeprefix("neg_") for t in toks[max(0, i - REPORTED_WINDOW):i]]
    return any(pair in REPORTED_MARKERS for pair in zip(before, before[1:]))


def find_requests(text: str, objects=SENSITIVE_OBJECTS, verbs=None, passive=None, skip_reported=False) -> set[str]:
    """Objek dari `objects` yang DIMINTA tanpa negasi. Kata kerja aktif: objek dicari di belakangnya;
    kata kerja pasif ("mohon dibacakan"): objek dicari di depannya. Objek yang dinegasikan tidak dihitung.
    skip_reported: abaikan permintaan di dalam kalimat cerita ("ada yang mengaku dari bank minta kode otp")."""
    verbs = REQUEST_VERBS if verbs is None else verbs
    passive = PASSIVE_REQUEST_VERBS if passive is None else passive
    toks = mark_negation(text).split()
    found: set[str] = set()
    for i, tok in enumerate(toks):
        if skip_reported and (tok in verbs or tok in passive) and _reported(toks, i):
            continue
        if tok in verbs and not tok.startswith("di"):  # tok berawalan neg_ tidak cocok -> permintaan dinegasikan
            for j in range(i + 1, min(len(toks), i + 1 + REQUEST_WINDOW)):
                w = toks[j].removeprefix("neg_")
                if w in objects and not _qualified(toks, j):
                    found.add(w)
        elif tok in passive:
            for j in range(max(0, i - REQUEST_WINDOW - 2), i):
                if toks[j] in objects and not _qualified(toks, j):  # objek neg_ (dinegasikan) tidak cocok
                    found.add(toks[j])
    return found


def has_unnegated_request(text: str) -> bool:
    """True bila ada kata kerja permintaan (tidak dinegasikan) dengan objek sensitif di dekatnya.

    "mohon sebutkan kode otp" -> True; "kami tidak akan meminta kode otp" -> False;
    "kami tidak minta pin cukup bacakan enam angka" -> True (permintaan kedua tidak dinegasikan);
    "sebutkan ulang digit terakhir nomor telepon" -> False (bukan kode rahasia).
    """
    return bool(find_requests(text))


def asks_for_secret(text: str) -> set[str]:
    """Kredensial rahasia (OTP/PIN/sandi/CVV/kode yang masuk) yang diminta untuk DISEBUTKAN atau DIKIRIM ke
    penelepon, tanpa negasi. "Masukkan kode OTP di aplikasi" tidak dihitung (nasabah mengetik sendiri)."""
    return find_requests(text, SECRET_OBJECTS, REQUEST_VERBS - SELF_ENTRY_VERBS,
                         PASSIVE_REQUEST_VERBS - SELF_ENTRY_VERBS, skip_reported=True)


def asks_for_action(text: str) -> set[str]:
    """Permintaan klik tautan / pasang aplikasi / transfer uang yang tidak dinegasikan."""
    return find_requests(text, ACTION_OBJECTS, ACTION_VERBS, {v for v in ACTION_VERBS if v.startswith("di")},
                         skip_reported=True)


def filter_flags(text: str, flags: list) -> list:
    """Buang tanda bahaya 'meminta OTP/PIN/data' bila kalimat tidak benar-benar meminta (mis. hanya menegaskan
    'tidak akan meminta OTP'). Tanda lain tidak diubah. `flags` boleh berisi str atau dict {'nama': ...}."""
    if has_unnegated_request(text):
        return list(flags)
    name = (lambda f: f["nama"]) if flags and isinstance(flags[0], dict) else (lambda f: f)
    return [f for f in flags if name(f) not in SENSITIVE_FLAGS]

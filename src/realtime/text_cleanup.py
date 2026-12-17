"""
Pembersih halusinasi pengulangan Whisper ("ke -4 -4 -4 -4 -4 ...", "iya iya iya iya iya", "terima kasih terima kasih
terima kasih terima kasih").

Dipakai di backend faster-whisper (sebelum kata masuk transkrip, konteks prompt, maupun model deteksi) dan sekali
lagi pada teks yang ditampilkan/dinilai, untuk berjaga-jaga.

Aturan (MAX_REPEAT = 3):
  - rangkaian 1-4 kata yang sama berturut-turut LEBIH dari 3 kali -> disisakan satu kali;
    bila rangkaian itu tidak mengandung huruf sama sekali ("-4", "...", "1"), seluruhnya dibuang;
  - pengulangan di dalam satu token ("-4-4-4-4", "hahahahaha") dipendekkan.
Pengulangan wajar (≤ 3 kali, mis. "iya iya iya") tidak diubah.
"""
from __future__ import annotations

import re

MAX_REPEAT = 3
MAX_NGRAM = 4
_INNER = re.compile(r"(\S{1,6}?)\1{%d,}" % MAX_REPEAT)   # pola pendek berulang > 3 kali di dalam satu token


def _key(tok: str) -> str:
    return re.sub(r"[^\w-]", "", tok.lower()) or tok


def keep_mask(tokens: list[str]) -> list[bool]:
    """True = token dipertahankan. Mendeteksi n-gram (1..MAX_NGRAM) yang berulang > MAX_REPEAT kali berturut-turut."""
    keys = [_key(t) for t in tokens]
    keep = [True] * len(tokens)
    i = 0
    while i < len(tokens):
        best = None
        for n in range(1, MAX_NGRAM + 1):
            gram = keys[i:i + n]
            if len(gram) < n:
                break
            reps = 1
            while keys[i + reps * n:i + (reps + 1) * n] == gram:
                reps += 1
            if reps > MAX_REPEAT and (best is None or reps * n > best[0] * best[1]):
                best = (reps, n)
        if best is None:
            i += 1
            continue
        reps, n = best
        has_letters = any(re.search(r"[^\W\d_]", t) for t in tokens[i:i + n])
        start_drop = i + n if has_letters else i   # sisakan satu salinan bila berupa kata
        for j in range(start_drop, i + reps * n):
            keep[j] = False
        i += reps * n
    return keep


def clean_repetitions(text: str) -> str:
    """Bersihkan pengulangan tidak wajar dari sebuah teks."""
    if not text:
        return text
    tokens = [_INNER.sub(r"\1", t) for t in text.split()]
    return " ".join(t for t, k in zip(tokens, keep_mask(tokens)) if k)


def clean_words(words: list) -> list:
    """Sama seperti clean_repetitions, untuk daftar objek Word (atribut .text) dari mode agreement."""
    if not words:
        return words
    for w in words:
        w.text = _INNER.sub(r"\1", w.text)
    return [w for w, k in zip(words, keep_mask([w.text for w in words])) if k]

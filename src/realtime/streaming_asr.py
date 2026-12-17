"""
Mesin streaming ASR lokal (tanpa API eksternal).

Alur kerja:
  mikrofon -> potongan audio ~0,1 dtk -> VAD energi -> buffer ucapan (utterance)
  * tiap `update_interval` dtk selama orang berbicara: transkripsi ulang seluruh buffer
    -> teks SEMENTARA (partial) yang terus diperbarui
  * saat jeda >= `endpoint_silence` dtk (atau buffer >= `max_utt` dtk):
    transkripsi akhir -> teks TETAP (committed), buffer dikosongkan

Pengukuran:
  latency satu update = waktu teks muncul - waktu sampel audio terakhir yang ikut ditranskripsi
  RTF (stream)        = total waktu proses / total durasi audio yang masuk (RTF < 1 = sanggup real-time)

Mesin ini sama persis dipakai oleh aplikasi live (app/realtime_app.py) dan skrip
eksperimen (src/eval/streaming_eval.py), jadi angka eksperimen mewakili aplikasinya.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.realtime.asr_config import (ANTI_REPEAT, BEAM_SIZE, DOMAIN_PROMPT, LANGUAGE, VAD_PARAMS,
                                     device_and_compute, prepare_audio, prompt_with_context)
from src.realtime.text_cleanup import clean_repetitions, clean_words

SR = 16000

# Pengaturan untuk aplikasi live. Sengaja TIDAK jadi default StreamingASR supaya hasil eksperimen lama (reports/*)
# tetap bisa direproduksi. Dipakai oleh aplikasi (src/realtime/live_audio.py) dan scripts/evaluate_asr.py.
#
#   agreement     : sliding window + LocalAgreement (lihat __init__). Buffer dipotong di akhir kata yang sudah
#                   disepakati dua hipotesis, bukan di batas waktu, jadi kata panjang tidak terbelah.
#   overlap 0,5   : audio 0,5 dtk sebelum titik potong disimpan sebagai konteks akustik.
#   max_buffer 10 : jendela maksimum; bila belum ada kesepakatan, kata yang jauh dari ujung dikunci paksa.
#   edge_guard 0,3: kata yang berakhir < 0,3 dtk dari ujung buffer belum dikunci (bisa jadi masih terpotong).
#   max_utt 30    : batas keras pengaman saja (pada praktiknya buffer sudah dipangkas oleh agreement).
#   max_duty 0,5  : model sibuk paling banyak 50% waktu; sisanya untuk audio baru.
#   noise_max 0,02: lantai noise tidak boleh naik ke level suara (bicara panjang tanpa jeda tetap terdeteksi).
#   rel_active 1,5: histeresis VAD selama ucapan berlangsung.
#   min_new_speech 0,2: partial baru hanya bila ada >= 0,2 dtk suara baru (potongan hening tidak memicu inferensi).
#   max_wait 2    : jeda antar-update paling lama 2 dtk audio; bila CPU tetap tidak sanggup, antrean menumpuk dan
#                   LiveSession membuang audio lama (live_audio.MAX_BACKLOG_SEC) agar teks mengejar suara terbaru.
# soft_utt (memotong di jeda 0,15-0,2 dtk) TIDAK dipakai lagi: jeda sesingkat itu juga ada DI DALAM kata
# (penutupan konsonan k/p/t/b, mis. "cash|back"), sehingga potongan bisa jatuh di tengah kata.
LIVE_PRESET = dict(agreement=True, overlap=0.5, max_buffer=10.0, edge_guard=0.3, max_utt=30.0, max_duty=0.5,
                   noise_max=0.02, rel_active=1.5, min_new_speech=0.2, max_wait=2.0)


# --------------------------------------------------------------------------- backends
class FasterWhisperBackend:
    """Whisper lokal via faster-whisper (CTranslate2). CPU int8, atau CUDA float16 bila GPU tersedia.

    Bahasa dikunci (language="id", tanpa deteksi otomatis), prompt domain telepon/perbankan dipakai sebagai
    initial_prompt, dan audio dinormalisasi tanpa clipping sebelum masuk model (asr_config.prepare_audio).
    """

    name = "faster-whisper"

    def __init__(self, model="small", language=LANGUAGE, device=None, compute_type=None, beam_size=BEAM_SIZE,
                 prompt=DOMAIN_PROMPT, vad_filter=True, **_):
        from faster_whisper import WhisperModel

        auto_device, auto_compute = device_and_compute()
        self.language = language
        self.beam_size = beam_size
        self.prompt = prompt
        self.vad_filter = vad_filter
        self.model = WhisperModel(model, device=device or auto_device, compute_type=compute_type or auto_compute)

    def _segments(self, audio, context="", words=False):
        segs, _ = self.model.transcribe(
            prepare_audio(audio),
            language=self.language,          # dikunci: tidak ada deteksi bahasa otomatis
            task="transcribe",
            beam_size=self.beam_size,
            condition_on_previous_text=False,
            initial_prompt=prompt_with_context(context) if self.prompt else None,
            word_timestamps=words,
            without_timestamps=not words,
            # Silero VAD: bagian hening di dalam buffer dibuang sebelum didekode (hemat CPU, kurangi halusinasi).
            # Timestamp kata dikembalikan ke posisi asli oleh faster-whisper, jadi mode agreement tetap benar.
            vad_filter=getattr(self, "vad_filter", True),
            vad_parameters=VAD_PARAMS,
            no_speech_threshold=0.6,
            **ANTI_REPEAT,
            # batas token: ~12 token/dtk ucapan sudah longgar untuk Bahasa Indonesia. Mencegah halusinasi panjang
            # (mis. mengulang isi prompt) yang membuat satu panggilan berjalan belasan detik.
            max_new_tokens=min(200, int(12 * len(audio) / SR) + 20),
        )
        return list(segs)

    def transcribe(self, audio: np.ndarray, context: str = "") -> str:
        return clean_repetitions(" ".join(s.text.strip() for s in self._segments(audio, context)).strip())

    def transcribe_words(self, audio: np.ndarray, context: str = ""):
        """Kata + waktu mulai/selesai (detik, relatif terhadap awal `audio`). Dipakai mode agreement.
        Halusinasi pengulangan ("-4 -4 -4 -4 ...") dibuang DI SINI, sebelum kata masuk transkrip, konteks prompt
        berikutnya, atau model deteksi."""
        out = []
        for seg in self._segments(audio, context, words=True):
            for w in seg.words or []:
                text = w.word.strip()
                if text:
                    out.append(Word(float(w.start), float(w.end), text))
        return clean_words(out)


class OpenAIWhisperBackend:
    """Whisper lokal via paket `openai-whisper` (yang sudah kamu pakai). Lebih lambat di CPU."""

    name = "openai-whisper"

    def __init__(self, model="small", language=LANGUAGE, **_):
        import whisper

        self.language = language
        self.model = whisper.load_model(model)

    def transcribe(self, audio: np.ndarray, context: str = "") -> str:
        r = self.model.transcribe(
            prepare_audio(audio),
            language=self.language,
            fp16=False,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt_with_context(context),
        )
        return r["text"].strip()


@dataclass
class Word:
    start: float
    end: float
    text: str


class DummyBackend:
    """HANYA untuk menguji kode tanpa model. BUKAN ASR sungguhan; jangan dipakai untuk laporan."""

    name = "dummy"
    WORDS = "halo selamat siang bu kami dari bank mohon sebutkan kode otp sekarang".split()

    def __init__(self, delay=0.02, words_per_sec=2.5, rtf=0.0, **_):
        # rtf > 0: waktu proses = delay + rtf * durasi audio (meniru model asli yang makin lambat untuk audio panjang)
        self.delay, self.wps, self.rtf = delay, words_per_sec, rtf

    def transcribe(self, audio: np.ndarray, context: str = "") -> str:
        time.sleep(self.delay + self.rtf * len(audio) / SR)
        n = int(len(audio) / SR * self.wps)
        return " ".join(self.WORDS[i % len(self.WORDS)] for i in range(n))

    def transcribe_words(self, audio: np.ndarray, context: str = ""):
        time.sleep(self.delay + self.rtf * len(audio) / SR)
        n = int(len(audio) / SR * self.wps)
        step = 1.0 / self.wps
        return [Word(i * step, i * step + 0.8 * step, self.WORDS[i % len(self.WORDS)]) for i in range(n)]


def load_backend(name="auto", model="small", language="id", **kw):
    if name == "dummy":
        print("!! BACKEND DUMMY: hasil BUKAN transkripsi sungguhan (hanya uji kode) !!")
        return DummyBackend(**kw)
    if name in ("auto", "faster"):
        try:
            return FasterWhisperBackend(model=model, language=language, **kw)
        except ImportError:
            if name == "faster":
                raise
            print("faster-whisper tidak ada, memakai openai-whisper (lebih lambat). "
                  "Disarankan: pip install faster-whisper")
    return OpenAIWhisperBackend(model=model, language=language)


# --------------------------------------------------------------------------- engine
@dataclass
class Update:
    partial: str       # teks sementara utterance yang sedang berjalan ("" jika final)
    committed: str     # seluruh teks tetap sejauh ini
    is_final: bool
    proc_time: float   # detik yang dipakai model untuk update ini
    audio_dur: float   # detik audio yang ditranskripsi pada update ini
    audio_end: float   # waktu (jam pemanggil) sampel terakhir yang ikut diproses
    utt_start: float   # waktu (jam pemanggil) ucapan ini mulai

    @property
    def rtf(self) -> float:
        return self.proc_time / self.audio_dur if self.audio_dur else 0.0


class StreamingASR:
    def __init__(
        self,
        backend,
        update_interval=1.0,
        endpoint_silence=0.8,
        max_utt=15.0,
        min_speech=0.3,
        preroll=0.3,
        abs_threshold=0.008,
        rel_threshold=2.5,  # 3.0 membuang ucapan pada SNR ~5 dB; <2.0 membuat jeda tak terdeteksi (uji sintetis)
        noise_init_cap=0.01,
        noise_win=5.0,
        timer=time.perf_counter,
        noise_max=None,
        rel_active=None,
        agreement=False,
        min_new_speech=0.0,
        max_wait=None,
        overlap=0.5,
        max_buffer=10.0,
        edge_guard=0.3,
        soft_utt=None,
        soft_silence=0.2,
        max_duty=None,
    ):
        self.backend = backend
        self.update_interval = update_interval
        self.endpoint_silence = endpoint_silence
        self.max_utt = max_utt
        self.min_speech = min_speech
        self.preroll = preroll
        self.abs_threshold = abs_threshold
        self.rel_threshold = rel_threshold
        self.noise_init_cap = noise_init_cap  # batas awal estimasi noise (agar audio yang langsung diawali ucapan tetap terdeteksi)
        # Lantai noise = energi terendah dalam `noise_win` dtk terakhir (minimum statistics). Ucapan selalu punya
        # lembah (antar kata/kalimat), noise latar tidak. Versi lama hanya boleh naik 0,2% per potongan, sehingga
        # ruangan/mikrofon yang lebih keras dari `noise_init_cap` dianggap "ucapan terus-menerus" selama ~1 menit
        # dan ucapan baru ditutup paksa di `max_utt` (latency membengkak).
        self.noise_win = noise_win
        # noise_max: batas atas lantai noise (None = tanpa batas, perilaku lama untuk reproduksi hasil eksperimen).
        # rel_active: pengali ambang yang lebih rendah selama ucapan berlangsung (histeresis); None = sama.
        self.noise_max = noise_max
        self.rel_active = rel_active
        # Mode agreement (sliding window + LocalAgreement-2, seperti whisper_streaming, Machacek dkk. 2023):
        #  - tiap update, buffer ditranskripsi dengan timestamp kata;
        #  - kata yang SAMA pada dua hipotesis berturut-turut (awalan bersama) dikunci;
        #  - buffer dipotong tepat di AKHIR kata terakhir yang dikunci (tidak pernah di tengah kata), menyisakan
        #    `overlap` detik audio sebelumnya sebagai konteks; kata di area overlap tidak dihitung dua kali;
        #  - kata yang berakhir < `edge_guard` dtk dari ujung buffer belum dikunci (mungkin masih terpotong);
        #  - bila buffer > `max_buffer` tanpa kesepakatan, kata yang sudah jauh dari ujung dikunci paksa.
        # Butuh backend dengan transcribe_words(); bila tidak ada, mesin kembali ke mode lama.
        self.agreement = bool(agreement) and hasattr(backend, "transcribe_words")
        # min_new_speech: update partial hanya bila sejak update terakhir ada >= N dtk audio BERSUARA baru.
        # Potongan yang hanya berisi hening tidak memicu inferensi (hemat CPU). 0 = perilaku lama.
        self.min_new_speech = min_new_speech
        # max_wait: batas atas jeda antar-update yang diatur max_duty. Tanpa batas ini, CPU yang lambat membuat
        # audio menumpuk di buffer mesin (tidak terlihat sebagai antrean), sehingga teks makin tertinggal.
        self.max_wait = max_wait
        self.overlap = overlap
        self.max_buffer = max_buffer
        self.edge_guard = edge_guard
        # Biaya transkripsi ulang seluruh buffer tumbuh kuadratik terhadap panjang ucapan (tiap update memproses ulang
        # dari awal ucapan). Dua pengaman, keduanya nonaktif secara default:
        #  - soft_utt: kalau ucapan sudah >= soft_utt dtk dan ada jeda >= soft_silence dtk, tutup di jeda alami itu
        #    (buffer jadi pendek, biaya per update dibatasi). max_utt tetap batas keras.
        #  - max_duty: model tidak boleh sibuk lebih dari fraksi ini; update berikutnya menunggu audio baru
        #    sebanyak waktu_proses / max_duty. Tanpa ini, model yang lebih lambat dari audio memproses ulang
        #    tanpa henti, antrean menumpuk, dan latency terus naik.
        self.soft_utt = soft_utt
        self.soft_silence = soft_silence
        self.max_duty = max_duty
        self._hist: deque = deque()  # (durasi, rms) beberapa detik terakhir
        self._hist_len = 0.0
        self.timer = timer

        self.committed: list[str] = []
        self._noise = None
        self._preroll: deque = deque()
        self._preroll_len = 0
        self._last_audio_end = 0.0
        self._reset_utt()

    # ---- state
    def _reset_utt(self):
        self._buf: list[np.ndarray] = []
        self._buf_len = 0
        self._last_len = 0
        self._active = False
        self._speech_time = 0.0
        self._new_speech = 0.0
        self._silence_run = 0.0
        self._utt_start = 0.0
        self._min_new = self.update_interval
        self.partial = ""
        self._prev_words: list = []   # hipotesis sebelumnya (kata belum dikunci, waktu relatif buffer)
        self._prev_dur = 0.0          # panjang buffer (dtk) saat hipotesis itu dibuat
        self._skip = 0.0              # detik awal buffer yang berisi audio kata yang sudah dikunci (overlap)

    @property
    def transcript(self) -> str:
        return " ".join(self.committed + ([self.partial] if self.partial else [])).strip()

    def _update_noise_floor(self, dur, rms):
        self._hist.append((dur, rms))
        self._hist_len += dur
        while len(self._hist) > 1 and self._hist_len - self._hist[0][0] >= self.noise_win:
            self._hist_len -= self._hist.popleft()[0]
        floor = min(v for _, v in self._hist)
        if self._hist_len < self.noise_win:
            # jendela belum penuh: batasi agar audio yang langsung diawali ucapan tetap terdeteksi
            floor = min(floor, self.noise_init_cap)
        if self.noise_max is not None:
            floor = min(floor, self.noise_max)
        return floor

    # ---- input
    def accept(self, samples, audio_end: float):
        """Masukkan satu potongan audio (float32, mono, 16 kHz). `audio_end` = waktu potongan ini selesai direkam."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(x) == 0:
            return
        dur = len(x) / SR
        rms = float(np.sqrt(np.mean(x * x)))
        self._noise = self._update_noise_floor(dur, rms)
        rel = self.rel_active if (self._active and self.rel_active) else self.rel_threshold
        thr = max(self.abs_threshold, rel * self._noise)
        is_speech = rms > thr
        self._last_audio_end = audio_end

        if not self._active:
            self._preroll.append(x)
            self._preroll_len += len(x)
            while self._preroll_len > self.preroll * SR and len(self._preroll) > 1:
                self._preroll_len -= len(self._preroll.popleft())
            if is_speech:
                self._active = True
                self._buf = list(self._preroll)
                self._buf_len = self._preroll_len
                self._utt_start = audio_end - self._preroll_len / SR
                self._speech_time = dur
                self._silence_run = 0.0
                self._preroll.clear()
                self._preroll_len = 0
            return

        self._buf.append(x)
        self._buf_len += len(x)
        if is_speech:
            self._speech_time += dur
            self._new_speech += dur
            self._silence_run = 0.0
        else:
            self._silence_run += dur

    # ---- decision
    def step(self):
        """Panggil setelah accept(). Mengembalikan Update jika ada teks baru, selain itu None."""
        if not self._active:
            return None
        buf_dur = self._buf_len / SR
        endpoint = self._silence_run >= self.endpoint_silence or buf_dur >= self.max_utt
        if not endpoint and self.soft_utt and buf_dur >= self.soft_utt and self._silence_run >= self.soft_silence:
            endpoint = True  # jeda alami di tengah ucapan panjang
        if endpoint:
            if self._speech_time < self.min_speech:  # bunyi singkat (klik/batuk), abaikan
                self._reset_utt()
                return None
            return self._transcribe(final=True)
        new_audio = (self._buf_len - self._last_len) / SR
        if (new_audio >= self._min_new and self._speech_time >= self.min_speech
                and self._new_speech >= self.min_new_speech):
            return self._transcribe(final=False)
        return None

    def abandon(self) -> int:
        """Tutup ucapan TANPA inferensi baru. Dipakai saat CPU tertinggal dan audio lama harus dilewati.

        Mode agreement: hanya kata yang SUDAH UTUH (berakhir >= edge_guard sebelum ujung buffer) yang dikunci; kata
        di ujung buffer yang mungkin terpotong dibuang, supaya transkrip tidak berisi potongan kata ("transf…").
        Mengembalikan jumlah kata yang dibuang."""
        dropped = 0
        if self.agreement and self._prev_words:
            limit = self._prev_dur - self.edge_guard
            whole = [w for w in self._prev_words if w.end <= limit]
            dropped = len(self._prev_words) - len(whole)
            if whole:
                self.committed.append(" ".join(w.text for w in whole))
        elif self.partial:
            self.committed.append(self.partial)
        self._reset_utt()
        return dropped

    def flush(self):
        """Paksa menutup ucapan yang masih berjalan (saat Stop / akhir audio)."""
        if self._active and self._speech_time >= self.min_speech:
            return self._transcribe(final=True)
        self._reset_utt()
        return None

    # ---- inference
    def _transcribe(self, final: bool) -> Update:
        if self.agreement:
            return self._transcribe_agreement(final)
        audio = np.concatenate(self._buf) if self._buf else np.zeros(0, np.float32)
        self._new_speech = 0.0
        t0 = self.timer()
        text = self.backend.transcribe(audio).strip()
        proc = self.timer() - t0
        audio_end, utt_start, dur = self._last_audio_end, self._utt_start, len(audio) / SR
        self._last_len = self._buf_len
        if final:
            if text:
                self.committed.append(text)
            self._reset_utt()
        else:
            self.partial = text
            if self.max_duty:
                self._min_new = max(self.update_interval, proc / self.max_duty)
                if self.max_wait:
                    self._min_new = min(self._min_new, self.max_wait)
                if self.max_wait:
                    self._min_new = min(self._min_new, self.max_wait)
        return Update(
            partial=self.partial,
            committed=" ".join(self.committed),
            is_final=final,
            proc_time=proc,
            audio_dur=dur,
            audio_end=audio_end,
            utt_start=utt_start,
        )

    # ---- mode agreement
    @staticmethod
    def _key(word) -> str:
        return "".join(ch for ch in word.text.lower() if ch.isalnum())

    def _commit_words(self, words):
        text = " ".join(w.text for w in words).strip()
        if text:
            self.committed.append(text)

    def _trim_buffer(self, cut_sec: float):
        """Buang audio sampai `cut_sec` dikurangi overlap. cut_sec = akhir kata terakhir yang dikunci."""
        audio = np.concatenate(self._buf) if self._buf else np.zeros(0, np.float32)
        start = max(0.0, cut_sec - self.overlap)
        k = int(start * SR)
        self._buf = [audio[k:]]
        self._buf_len = len(audio) - k
        self._last_len = self._buf_len
        self._skip = cut_sec - start  # kata yang berakhir sebelum titik ini sudah dikunci
        self._utt_start += start
        return start

    def _transcribe_agreement(self, final: bool) -> Update:
        audio = np.concatenate(self._buf) if self._buf else np.zeros(0, np.float32)
        dur = len(audio) / SR
        self._new_speech = 0.0
        t0 = self.timer()
        words = self.backend.transcribe_words(audio, context=" ".join(self.committed))
        proc = self.timer() - t0
        audio_end, utt_start = self._last_audio_end, self._utt_start
        self._last_len = self._buf_len
        # kata di area overlap (sudah dikunci pada potongan sebelumnya) dibuang
        words = [w for w in words if w.end > self._skip + 0.05 and w.text]

        if final:
            self._commit_words(words)
            self._reset_utt()
        else:
            prev = self._prev_words
            n = 0
            while n < min(len(prev), len(words)) and self._key(prev[n]) == self._key(words[n]):
                n += 1
            agreed = [w for w in words[:n] if w.end <= dur - self.edge_guard]
            if not agreed and dur >= self.max_buffer:
                agreed = [w for w in words if w.end <= dur - 1.0]
            if agreed:
                self._commit_words(agreed)
                shift = self._trim_buffer(agreed[-1].end)
                rest = words[len(agreed):]
                self._prev_words = [Word(w.start - shift, w.end - shift, w.text) for w in rest]
                self._prev_dur = dur - shift
            else:
                self._prev_words = words
                self._prev_dur = dur
            self.partial = " ".join(w.text for w in self._prev_words)
            if self.max_duty:
                self._min_new = max(self.update_interval, proc / self.max_duty)
                if self.max_wait:
                    self._min_new = min(self._min_new, self.max_wait)
        return Update(
            partial=self.partial,
            committed=" ".join(self.committed),
            is_final=final,
            proc_time=proc,
            audio_dur=dur,
            audio_end=audio_end,
            utt_start=utt_start,
        )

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

SR = 16000

# Pengaturan untuk aplikasi live (Streamlit/browser). Sengaja TIDAK jadi default StreamingASR supaya hasil eksperimen
# lama (reports/*) tetap bisa direproduksi. Untuk mengevaluasi pengaturan ini: streaming_eval.py --soft-utt 6 --max-duty 0.5
LIVE_PRESET = dict(soft_utt=6.0, soft_silence=0.2, max_duty=0.5)


# --------------------------------------------------------------------------- backends
class FasterWhisperBackend:
    """Whisper lokal via faster-whisper (CTranslate2). Disarankan: cepat di CPU."""

    name = "faster-whisper"

    def __init__(self, model="small", language="id", device="cpu", compute_type="int8", beam_size=1, **_):
        from faster_whisper import WhisperModel

        self.language = language
        self.beam_size = beam_size
        self.model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray) -> str:
        segs, _ = self.model.transcribe(
            audio.astype(np.float32),
            language=self.language,
            beam_size=self.beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segs).strip()


class OpenAIWhisperBackend:
    """Whisper lokal via paket `openai-whisper` (yang sudah kamu pakai). Lebih lambat di CPU."""

    name = "openai-whisper"

    def __init__(self, model="small", language="id", **_):
        import whisper

        self.language = language
        self.model = whisper.load_model(model)

    def transcribe(self, audio: np.ndarray) -> str:
        r = self.model.transcribe(
            audio.astype(np.float32),
            language=self.language,
            fp16=False,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        return r["text"].strip()


class DummyBackend:
    """HANYA untuk menguji kode tanpa model. BUKAN ASR sungguhan; jangan dipakai untuk laporan."""

    name = "dummy"
    WORDS = "halo selamat siang bu kami dari bank mohon sebutkan kode otp sekarang".split()

    def __init__(self, delay=0.02, words_per_sec=2.5, rtf=0.0, **_):
        # rtf > 0: waktu proses = delay + rtf * durasi audio (meniru model asli yang makin lambat untuk audio panjang)
        self.delay, self.wps, self.rtf = delay, words_per_sec, rtf

    def transcribe(self, audio: np.ndarray) -> str:
        time.sleep(self.delay + self.rtf * len(audio) / SR)
        n = int(len(audio) / SR * self.wps)
        return " ".join(self.WORDS[i % len(self.WORDS)] for i in range(n))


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
        self._silence_run = 0.0
        self._utt_start = 0.0
        self._min_new = self.update_interval
        self.partial = ""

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
        thr = max(self.abs_threshold, self.rel_threshold * self._noise)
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
        if new_audio >= self._min_new and self._speech_time >= self.min_speech:
            return self._transcribe(final=False)
        return None

    def flush(self):
        """Paksa menutup ucapan yang masih berjalan (saat Stop / akhir audio)."""
        if self._active and self._speech_time >= self.min_speech:
            return self._transcribe(final=True)
        self._reset_utt()
        return None

    # ---- inference
    def _transcribe(self, final: bool) -> Update:
        audio = np.concatenate(self._buf) if self._buf else np.zeros(0, np.float32)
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
        return Update(
            partial=self.partial,
            committed=" ".join(self.committed),
            is_final=final,
            proc_time=proc,
            audio_dur=dur,
            audio_end=audio_end,
            utt_start=utt_start,
        )

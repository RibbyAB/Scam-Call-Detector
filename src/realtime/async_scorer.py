"""
Penilaian penipuan di thread terpisah untuk mikrofon live.

Sebelumnya LiveSession memanggil `scorer.score(transcript)` langsung di thread transkripsi untuk SETIAP pembaruan
(teks sementara maupun final). Dengan IndoBERT di CPU (0,5-2 dtk per panggilan, dan PyTorch memakai semua core),
Whisper harus menunggu IndoBERT selesai sebelum memproses audio berikutnya, transkrip baru dipublikasikan setelah
skor selesai, dan CPU rebutan dengan CTranslate2 serta server Streamlit -> transkrip & level suara tersendat.

AsyncScorer:
  - submit(text, final) TIDAK PERNAH menunggu: hanya menyimpan teks terbaru (teks lama yang belum dinilai ditimpa).
  - thread "live-scam-score" menilai teks terbaru bila (a) ada kalimat final baru, atau (b) sudah lewat
    `min_interval` detik sejak penilaian terakhir (debounce untuk teks sementara). Mode Mendalam: 2,5 dtk.
  - hasil disimpan per teks (cache LRU), teks yang sama tidak pernah dinilai dua kali.
  - hasil terakhir dikirim lewat `on_result(score_dict)`; UI tinggal membaca snapshot.
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from threading import Condition, Thread
from time import monotonic, perf_counter

from src.realtime.trace import trace

logger = logging.getLogger(__name__)

MIN_INTERVAL = {"mendalam": 2.5, "cepat": 0.5}   # jeda minimum antar-penilaian untuk teks sementara (detik)
CACHE_SIZE = 64


class AsyncScorer:
    def __init__(self, scorer, on_result=None, min_interval: float | None = None):
        self.scorer = scorer
        self.mode = getattr(scorer, "mode", "cepat")
        self.min_interval = MIN_INTERVAL.get(self.mode, 1.0) if min_interval is None else min_interval
        self._on_result = on_result
        self._cv = Condition()
        self._pending: tuple[str, bool] | None = None   # (teks, ada final baru)
        self._closed = False
        self._last_run = -1e9
        self._busy = False
        self.busy_since: float | None = None   # perf_counter() saat penilaian berjalan dimulai (untuk watchdog)
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self.latest: dict | None = None
        self.calls = 0            # jumlah inferensi model sungguhan (bukan dari cache)
        self.last_proc_s = 0.0    # lama inferensi terakhir
        self._thread = Thread(target=self._run, daemon=True, name="live-scam-score")
        self._thread.start()

    # ---------------------------------------------------------------- dipanggil dari thread transkripsi
    def submit(self, text: str, final: bool = False) -> None:
        """Non-blocking. Teks yang belum sempat dinilai digantikan teks terbaru; tanda `final` dipertahankan."""
        with self._cv:
            if self._closed:
                return
            prev_final = self._pending[1] if self._pending else False
            self._pending = (text, final or prev_final)
            self._cv.notify()

    def close(self, timeout: float = 10.0) -> dict | None:
        """Nilai teks terakhir (bila ada) lalu hentikan thread. Menunggu paling lama `timeout` detik."""
        with self._cv:
            if self._pending:
                self._pending = (self._pending[0], True)  # skor akhir sesi harus mencakup seluruh transkrip
            self._closed = True
            self._cv.notify()
        self._thread.join(timeout)
        return self.latest

    @property
    def busy(self) -> bool:
        return self._busy

    # ---------------------------------------------------------------- thread penilai
    def _due(self) -> float:
        """Detik sampai teks pending boleh dinilai (0 = sekarang)."""
        text, final = self._pending
        if final or self._closed or text in self._cache:
            return 0.0
        return max(0.0, self.min_interval - (monotonic() - self._last_run))

    def _run(self):
        while True:
            with self._cv:
                while True:
                    if self._pending is None:
                        if self._closed:
                            return
                        self._cv.wait()
                        continue
                    wait = self._due()
                    if wait <= 0:
                        break
                    self._cv.wait(wait)  # debounce: teks baru boleh menimpa selama menunggu
                text, _ = self._pending
                self._pending = None
                self._busy = True
                self.busy_since = perf_counter()
            try:
                result = self._score(text)
            except Exception as exc:  # noqa: BLE001  (penilai tidak boleh menghentikan sesi)
                logger.exception("Penilaian penipuan gagal untuk teks ini")
                trace("SCORE", f"GAGAL: {type(exc).__name__}: {exc}")
                result = None
            finally:
                self._busy = False
                self.busy_since = None
                self._last_run = monotonic()
            if result is not None:
                self.latest = result
                if self._on_result:
                    self._on_result(result)

    def _score(self, text: str) -> dict:
        hit = self._cache.get(text)
        if hit is not None:
            self._cache.move_to_end(text)
            return hit
        t0 = perf_counter()
        trace("SCORE", f"{self.mode} mulai | {len(text.split())} kata")
        result = self.scorer.score(text)
        self.last_proc_s = perf_counter() - t0
        trace("SCORE", f"{self.mode} selesai {self.last_proc_s:.2f} s | skor {result.get('score')}")
        self.calls += 1
        result = {**result, "proc_s": round(self.last_proc_s, 3), "words": len(text.split())}
        if result.get("loading"):
            return result   # model masih dimuat: jangan di-cache, teks yang sama dinilai lagi setelah siap
        self._cache[text] = result
        if len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return result

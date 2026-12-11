"""
Scam Call Detector - aplikasi real-time (ASR lokal, tanpa API eksternal).

Jalankan dari folder root project:
    python app/realtime_app.py --model small
    python app/realtime_app.py --list-devices          # lihat nomor mikrofon
    python app/realtime_app.py --device 2 --model base # pilih mikrofon / model lebih ringan

Cara pakai: tunggu status "Siap", klik Mulai, lalu bicara (atau putar telepon lewat speaker).
Teks abu-abu = sementara (partial), teks hitam = tetap. Saat Berhenti, log latency disimpan
ke reports/session_log_*.csv (dipakai sebagai bukti pengukuran latency di laporan).
Saat user testing, beri kode responden: python app/realtime_app.py --user U1  -> reports/session_log_U1_*.csv
"""
import argparse
import csv
import queue
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.realtime.scam_scorer import ScamScorer  # noqa: E402
from src.realtime.streaming_asr import SR, StreamingASR, load_backend  # noqa: E402

LEVEL_COLOR = {"AMAN": "#1a7f37", "WASPADA": "#b7791f", "BAHAYA": "#c62828", "-": "#666666", "OFF": "#b7791f"}
LEVEL_TEXT = {
    "AMAN": "AMAN - belum ada tanda penipuan",
    "WASPADA": "WASPADA - ada tanda mencurigakan",
    "BAHAYA": "BAHAYA - kemungkinan besar penipuan",
    "-": "Menunggu cukup ucapan...",
    "OFF": "Deteksi penipuan NONAKTIF - model teks belum ada (jalankan: python src/models/improved_baseline.py)",
}
SCAM_OFF = {"score": 0.0, "level": "OFF", "flags": [], "type": None}
LOW_LEVEL = 0.008      # sama dengan abs_threshold mesin: di bawah ini suara tidak dianggap ucapan
LATENCY_WARN_S = 3.0  # di atas ini label latency jadi oranye + peringatan model tertinggal


def list_input_devices():
    """Daftar mikrofon: ([(indeks, label)], indeks_default atau None)."""
    import sounddevice as sd

    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, f"{i}: {d['name']} [{apis[d['hostapi']]['name']}]"))
    try:
        default = int(sd.default.device[0])
        default = default if default >= 0 else None
    except Exception:  # noqa: BLE001
        default = None
    return out, default


class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.audio_q: queue.Queue = queue.Queue()
        self.ui_q: queue.Queue = queue.Queue()
        self.stop_evt = threading.Event()
        self.backend = self.scorer = self.engine = self.stream = self.worker = None
        self.log_rows, self.recent_lat = [], []
        self.devices, self.recent_level, self.test_stream = [], [], None
        self._build_ui()
        self._refresh_devices()
        threading.Thread(target=self._load_models, daemon=True).start()
        self.root.after(100, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        r = self.root
        r.title("Scam Call Detector - Real-Time Speech Recognition")
        r.geometry("820x720")
        pad = {"padx": 12, "pady": 6}

        top = ttk.Frame(r)
        top.pack(fill="x", **pad)
        self.status = tk.Label(top, text="Memuat model...", font=("Segoe UI", 12, "bold"), fg="#666")
        self.status.pack(side="left")
        self.model_lbl = ttk.Label(top, text="")
        self.model_lbl.pack(side="right")

        dev = ttk.Frame(r)
        dev.pack(fill="x", **pad)
        ttk.Label(dev, text="Mikrofon:").pack(side="left")
        self.dev_var = tk.StringVar()
        self.dev_box = ttk.Combobox(dev, textvariable=self.dev_var, state="readonly", width=58)
        self.dev_box.pack(side="left", padx=8)
        self.btn_refresh = ttk.Button(dev, text="Segarkan", command=self._refresh_devices)
        self.btn_refresh.pack(side="left")
        self.btn_test = ttk.Button(dev, text="Tes mikrofon (3 dtk)", command=self.test_mic)
        self.btn_test.pack(side="left", padx=8)

        lv = ttk.Frame(r)
        lv.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(lv, text="Level suara:").pack(side="left")
        self.level_bar = ttk.Progressbar(lv, maximum=100, length=220)
        self.level_bar.pack(side="left", padx=8)
        self.level_lbl = ttk.Label(lv, text="-")
        self.level_lbl.pack(side="left")

        self.text = tk.Text(r, height=12, wrap="word", font=("Segoe UI", 13), padx=8, pady=8)
        self.text.tag_configure("partial", foreground="#8a8a8a")
        self.text.pack(fill="both", expand=True, **pad)
        self.text.configure(state="disabled")

        metrics = ttk.Frame(r)
        metrics.pack(fill="x", **pad)
        self.lat_lbl = ttk.Label(metrics, text="Latency: -")
        self.lat_lbl.pack(side="left", padx=(0, 24))
        self.rtf_lbl = ttk.Label(metrics, text="RTF update: -")
        self.rtf_lbl.pack(side="left")

        box = ttk.LabelFrame(r, text="Deteksi penipuan (dari teks yang sudah dikenali)")
        box.pack(fill="x", **pad)
        self.bar = ttk.Progressbar(box, maximum=100, length=300)
        self.bar.pack(fill="x", padx=10, pady=(10, 4))
        self.verdict = tk.Label(box, text=LEVEL_TEXT["-"], font=("Segoe UI", 12, "bold"), fg=LEVEL_COLOR["-"])
        self.verdict.pack(anchor="w", padx=10)
        self.flags_lbl = ttk.Label(box, text="Tanda bahaya: -", wraplength=760)
        self.flags_lbl.pack(anchor="w", padx=10, pady=(2, 10))

        btns = ttk.Frame(r)
        btns.pack(fill="x", **pad)
        self.btn_start = ttk.Button(btns, text="Mulai", command=self.start, state="disabled")
        self.btn_start.pack(side="left", padx=(0, 8))
        self.btn_stop = ttk.Button(btns, text="Berhenti", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="Bersihkan", command=self.clear).pack(side="left")
        ttk.Label(r, text="Latency = jeda dari ucapan terakhir yang diproses sampai teks tampil.",
                  foreground="#777").pack(anchor="w", padx=12, pady=(0, 8))

    # ------------------------------------------------------------------ mikrofon
    def _refresh_devices(self):
        try:
            self.devices, default = list_input_devices()
        except Exception as e:  # noqa: BLE001
            self.devices = []
            self.dev_box.configure(values=[])
            self.dev_var.set(f"(mikrofon tidak terbaca: {e})")
            return
        labels = [lbl for _, lbl in self.devices]
        self.dev_box.configure(values=labels)
        want = self.args.device if self.args.device is not None else default
        pick = None
        for i, lbl in self.devices:
            if (isinstance(want, int) and i == want) or (isinstance(want, str) and want.lower() in lbl.lower()):
                pick = lbl
                break
        self.dev_var.set(pick or (labels[0] if labels else "(tidak ada mikrofon)"))

    def selected_device(self):
        head = self.dev_var.get().split(":", 1)[0].strip()
        return int(head) if head.isdigit() else self.args.device

    def _level_callback(self, indata, frames, t, status):  # thread audio
        self.ui_q.put(("level", float(np.sqrt(np.mean(indata ** 2)))))

    def _set_level(self, rms):
        self.recent_level = (self.recent_level + [rms])[-20:]  # ~2 dtk terakhir
        self.level_bar["value"] = min(100.0, rms / 0.1 * 100)
        hint = ""
        if len(self.recent_level) >= 10 and max(self.recent_level) < LOW_LEVEL:
            hint = "  <- belum ada suara terdengar (cek pilihan mikrofon / volume input Windows)"
        self.level_lbl.config(text=f"{rms:.3f}{hint}")

    def test_mic(self):
        if self.stream is not None or self.test_stream is not None:
            return
        try:
            import sounddevice as sd
            self.recent_level.clear()
            self.test_stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                              blocksize=int(SR * 0.1), device=self.selected_device(),
                                              callback=self._level_callback)
            self.test_stream.start()
        except Exception as e:  # noqa: BLE001
            self.test_stream = None
            messagebox.showerror("Mikrofon gagal dibuka", f"{e}\n\nCoba pilih mikrofon lain (biasanya yang berlabel MME).")
            return
        self.btn_test.config(state="disabled")
        self.status.config(text="Tes mikrofon: bicara sekarang...", fg="#666")
        self.root.after(3000, self._stop_test)

    def _stop_test(self):
        if self.test_stream is not None:
            try:
                self.test_stream.stop()
                self.test_stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.test_stream = None
        self.btn_test.config(state="normal")
        if self.stream is None and self.backend is not None:
            self.status.config(text="Siap - klik Mulai", fg="#1a7f37")

    def _set_text(self, committed, partial):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("end", committed)
        if partial:
            self.text.insert("end", (" " if committed else "") + partial, "partial")
        self.text.see("end")
        self.text.configure(state="disabled")

    def clear(self):
        self._set_text("", "")
        self.recent_lat.clear()
        self.lat_lbl.config(text="Latency: -")
        self.rtf_lbl.config(text="RTF update: -")
        self._set_scam(dict(SCAM_OFF) if self.scorer is None else {"score": 0.0, "level": "-", "flags": [], "type": None})

    def _set_scam(self, s):
        self.bar["value"] = s["score"] * 100
        lvl = s["level"]
        self.verdict.config(text=LEVEL_TEXT[lvl], fg=LEVEL_COLOR[lvl])
        extra = f" | jenis: {s['type']}" if s.get("type") else ""
        self.flags_lbl.config(text="Tanda bahaya: " + (", ".join(s["flags"]) if s["flags"] else "-") + extra)

    # ------------------------------------------------------------------ models
    def _load_models(self):
        try:
            self.backend = load_backend(self.args.backend, self.args.model, self.args.language,
                                        beam_size=self.args.beam_size, compute_type=self.args.compute_type)
        except Exception as e:  # noqa: BLE001
            self.ui_q.put(("error", f"Gagal memuat model ASR: {e}"))
            return
        try:
            self.scorer = ScamScorer()
            note = ""
        except FileNotFoundError as e:
            self.scorer = None
            note = f" (deteksi penipuan nonaktif: {e})"
        self.ui_q.put(("ready", f"{self.backend.name} / {self.args.model}{note}"))
        if self.scorer is None:
            self.ui_q.put(("scam_off", None))

    # ------------------------------------------------------------------ record
    def start(self):
        if self.test_stream is not None:
            self._stop_test()
        self.recent_level.clear()
        try:
            import sounddevice as sd
        except ImportError:
            messagebox.showerror("sounddevice belum terpasang", "Jalankan: pip install sounddevice")
            return
        self.engine = StreamingASR(
            self.backend,
            update_interval=self.args.interval,
            endpoint_silence=self.args.endpoint,
            max_utt=self.args.max_utt,
        )
        self.audio_q = queue.Queue()
        self.stop_evt.clear()
        self.log_rows.clear()

        def callback(indata, frames, t, status):  # thread audio: hanya taruh ke antrean
            self.audio_q.put((indata[:, 0].copy(), time.perf_counter()))
            self._level_callback(indata, frames, t, status)

        try:
            self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                         blocksize=int(SR * 0.1), device=self.selected_device(), callback=callback)
            self.stream.start()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Mikrofon gagal dibuka", f"{e}\n\nCoba: python app/realtime_app.py --list-devices")
            return
        self.worker = threading.Thread(target=self._worker, daemon=True)
        self.worker.start()
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.dev_box.config(state="disabled")
        self.btn_test.config(state="disabled")
        self.btn_refresh.config(state="disabled")
        self.status.config(text="● Recording - mendengarkan", fg="#c62828")

    def stop(self):
        self.btn_stop.config(state="disabled")
        self.status.config(text="Menyelesaikan transkripsi...", fg="#666")
        self.stop_evt.set()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None

    # ------------------------------------------------------------------ worker thread
    def _worker(self):
        eng = self.engine
        while not self.stop_evt.is_set():
            try:
                chunk, t = self.audio_q.get(timeout=0.2)
            except queue.Empty:
                continue
            eng.accept(chunk, t)
            while True:  # kuras antrean supaya tidak tertinggal saat model sedang sibuk
                try:
                    chunk, t = self.audio_q.get_nowait()
                except queue.Empty:
                    break
                eng.accept(chunk, t)
            upd = eng.step()
            if upd:
                self._emit(upd)
        while True:  # sisa audio di antrean setelah Berhenti
            try:
                chunk, t = self.audio_q.get_nowait()
            except queue.Empty:
                break
            eng.accept(chunk, t)
        upd = eng.flush()
        if upd:
            self._emit(upd)
        self.ui_q.put(("stopped", None))

    def _emit(self, upd):
        latency = time.perf_counter() - upd.audio_end
        full = (upd.committed + " " + upd.partial).strip()
        scam = self.scorer.score(full) if self.scorer else dict(SCAM_OFF)
        self.ui_q.put(("update", {"upd": upd, "latency": latency, "scam": scam, "full": full}))

    # ------------------------------------------------------------------ UI polling
    def _poll(self):
        try:
            while True:
                kind, data = self.ui_q.get_nowait()
                if kind == "ready":
                    self.status.config(text="Siap - klik Mulai", fg="#1a7f37")
                    self.model_lbl.config(text=data)
                    self.btn_start.config(state="normal")
                elif kind == "error":
                    self.status.config(text="Error", fg="#c62828")
                    messagebox.showerror("Error", data)
                elif kind == "scam_off":
                    self._set_scam(dict(SCAM_OFF))
                elif kind == "level":
                    self._set_level(data)
                elif kind == "update":
                    self._on_update(data)
                elif kind == "stopped":
                    self._save_log()
                    self.btn_start.config(state="normal")
                    self.dev_box.config(state="readonly")
                    self.btn_test.config(state="normal")
                    self.btn_refresh.config(state="normal")
                    self.status.config(text="Siap - klik Mulai", fg="#1a7f37")
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _on_update(self, d):
        upd, lat = d["upd"], d["latency"]
        self._set_text(upd.committed, upd.partial)
        self.recent_lat = (self.recent_lat + [lat])[-10:]
        self.lat_lbl.config(text=f"Latency: {lat:.2f} s (rata-rata 10 terakhir: {sum(self.recent_lat)/len(self.recent_lat):.2f} s)")
        slow = lat > LATENCY_WARN_S or upd.rtf > 1.0
        self.lat_lbl.config(foreground="#c0392b" if slow else "")
        self.rtf_lbl.config(text=f"RTF update: {upd.rtf:.2f}" + ("   ! model tertinggal dari suara" if slow else ""),
                            foreground="#c0392b" if slow else "")
        self._set_scam(d["scam"])
        self.log_rows.append([datetime.now().isoformat(timespec="milliseconds"), int(upd.is_final),
                              round(lat, 3), round(upd.proc_time, 3), round(upd.audio_dur, 3),
                              round(upd.rtf, 3), "n/a" if d["scam"]["level"] == "OFF" else d["scam"]["score"], d["full"],
                              self.args.user, self.args.model, self.args.beam_size, self.args.interval, self.args.max_utt])

    def _save_log(self):
        if not self.log_rows:
            return
        out = ROOT / "reports"
        out.mkdir(exist_ok=True)
        who = f"{self.args.user}_" if self.args.user else ""
        path = out / f"session_log_{who}{datetime.now():%Y%m%d_%H%M%S}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["wall_time", "is_final", "latency_s", "proc_s", "audio_dur_s", "rtf_update", "scam_score", "text",
                        "user", "model", "beam_size", "interval", "max_utt"])
            w.writerows(self.log_rows)
        self.model_lbl.config(text=f"log: {path.name}")

    def _on_close(self):
        self.stop_evt.set()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "faster", "openai"])
    ap.add_argument("--model", default="small", help="tiny/base/small/medium (lebih kecil = lebih cepat)")
    ap.add_argument("--language", default="id")
    ap.add_argument("--beam-size", type=int, default=1, help="1 = tercepat; 5 = lebih akurat tapi lebih lambat")
    ap.add_argument("--compute-type", default="int8", help="int8 (cepat) / float32 (lebih akurat, lebih lambat)")
    ap.add_argument("--interval", type=float, default=1.0, help="detik antar update teks sementara")
    ap.add_argument("--endpoint", type=float, default=0.8, help="detik jeda untuk menutup satu ucapan")
    ap.add_argument("--max-utt", type=float, default=15.0, help="batas panjang satu ucapan (detik)")
    ap.add_argument("--device", type=lambda s: int(s) if s.isdigit() else s, default=None, help="nomor/nama mikrofon")
    ap.add_argument("--user", default="", help="kode responden saat user testing (mis. U1); masuk ke nama & isi log sesi")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()

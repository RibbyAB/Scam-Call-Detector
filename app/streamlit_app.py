"""UI: upload audio, mikrofon real-time, dan deteksi dari teks.

Jalankan dari folder root project:
    streamlit run app/streamlit_app.py
"""
import gc
import hashlib
import html
import os
import sys
import time
from pathlib import Path

# supaya `import src...` jalan walau streamlit dijalankan dari folder lain
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from src.inference.predict import (RETRAIN_CMD, bert_available, bert_status, model_mtime, model_status,
                                   predict_bert, predict_text)
from src.realtime.trace import trace
from src.models.thresholds import SENSITIVITY, WASPADA_MIN
from src.models.thresholds import level as risk_level

st.set_page_config(
    page_title="HaloAman",
    page_icon="📞",
    layout="wide",
)

JENIS = {
    "cs_bank": "Mengaku petugas bank / instansi keuangan",
    "undian": "Undian / hadiah palsu",
    "pinjol_palsu": "Penagih pinjol palsu",
    "kurir_apk": "Kurir palsu / file atau aplikasi berbahaya",
    "keluarga_darurat": "Pura-pura keluarga atau kerabat dalam keadaan darurat",
    "investasi": "Investasi bodong",
    "lowongan_kerja": "Lowongan kerja palsu",
    "petugas_resmi": "Mengaku instansi (pajak, polisi, BPJS, dll.)",
}
FLAGS = {
    "ancaman": "Ada ancaman",
    "biaya_di_muka": "Meminta biaya di muka",
    "iming_iming": "Iming-iming hadiah / keuntungan",
    "mengaku_petugas": "Mengaku sebagai petugas / pihak resmi",
    "minta_data_pribadi": "Meminta data pribadi",
    "minta_otp": "Meminta kode OTP / PIN",
    "sebar_data": "Mengancam menyebar data",
    "tekanan_waktu": "Menekan agar bertindak cepat",
    "transfer_mendesak": "Mendesak transfer uang",
    "mengaku_kerabat": "Mengaku sebagai keluarga / kerabat",
    "link_mencurigakan": "Meminta membuka link / memasang aplikasi",
    "minta_rahasiakan": "Meminta dirahasiakan dari orang lain",
    "minta_pin": "Meminta PIN",
    "denda_tidak_wajar": "Denda / biaya tidak wajar",
    "rekening_pribadi": "Meminta transfer ke rekening pribadi",
    "intimidasi_alamat": "Mengintimidasi dengan alamat korban",
    "instruksi_ke_atm": "Menyuruh ke ATM",
}
EXAMPLES = {
    "Contoh penipuan (CS bank)": "Selamat siang Pak, kami dari Bank Nusantara bagian keamanan. Ada transaksi mencurigakan "
    "di rekening Bapak. Untuk memblokir transaksi itu, mohon sebutkan kode OTP yang baru saja masuk ke ponsel Bapak.",
    "Contoh penipuan (undian)": "Selamat Bu, nomor Ibu terpilih memenangkan hadiah mobil dari undian nasional. "
    "Untuk mencairkan hadiah, Ibu harus transfer biaya administrasi dua juta rupiah hari ini.",
    "Contoh normal": "Halo Bu, ini Rina dari kantor. Besok rapatnya dimajukan jam sembilan pagi ya, "
    "tolong kabari yang lain juga. Terima kasih.",
}


def transcribe_upload(uploaded, size: str, on_progress=None):
    """`uploaded`: bytes rekaman, atau UploadedFile / hasil st.audio_input."""
    """Rekaman unggahan / st.audio_input -> transkrip. Bytes didekode sendiri menjadi array NumPy 16 kHz
    (src/inference/audio_io.py), jadi faster-whisper tidak pernah memanggil av.open(..., metadata_errors=...)."""
    from src.inference.transcribe import transcribe_file

    data = uploaded if isinstance(uploaded, (bytes, bytearray)) else uploaded.getvalue()
    return transcribe_file(data, size, on_progress=on_progress, max_seconds=MAX_AUDIO_SEC)


def analyze_audio(uploaded, size: str, key: str, threshold: float, auto: bool = False):
    """Rekaman (file unggahan atau st.audio_input) -> Faster-Whisper -> deteksi penipuan (TF-IDF / IndoBERT).

    auto=True: langsung diproses begitu rekaman baru masuk (perekam browser). auto=False: tunggu tombol (tab Upload).
    Hasil disimpan per isi rekaman (hash), jadi rerun Streamlit tidak mentranskripsi ulang rekaman yang sama.
    """
    if uploaded is None:
        return
    data = uploaded.getvalue()
    digest = hashlib.sha1(data).hexdigest()
    if auto:
        run = st.session_state.get(f"{key}_digest") != digest
    else:
        st.audio(uploaded)
        run = st.button("Analisis audio", type="primary", key=f"{key}_analyze")
    if not run:
        del data  # tidak diproses pada rerun ini: jangan simpan salinan bytes rekaman selama render
    if run:
        bar = st.progress(0.0, text="Memuat model (hanya lambat pada pemakaian pertama)…")
        preview = st.empty()

        def on_progress(frac, text):
            bar.progress(frac, text=f"Mengubah rekaman jadi tulisan… {frac:.0%}")
            preview.caption(text[-300:])

        try:
            res = transcribe_upload(data, size, on_progress)  # bytes yang sama, tanpa salinan kedua
            st.session_state[f"{key}_transcript"] = res.text
            st.session_state[f"{key}_stats"] = (res.audio_sec, res.elapsed_sec, res.rtf, res.backend)
            st.session_state[f"{key}_digest"] = digest
        except ImportError:
            st.error("Pasang faster-whisper: pip install faster-whisper")
        except ValueError as e:  # rekaman terlalu panjang untuk server ini
            st.warning(str(e))
        except Exception as e:  # noqa: BLE001  (file rusak, model gagal diunduh, dll.)
            st.error(f"Gagal memproses rekaman: {e}")
        finally:
            bar.empty()
            preview.empty()
            del data
            gc.collect()  # lepas audio hasil dekode (float32) dan buffer Whisper segera, jangan tunggu GC

    if st.session_state.get(f"{key}_digest") != digest:
        return
    stats = st.session_state.get(f"{key}_stats")
    if stats:
        st.caption(f"Selesai diproses dalam {stats[1]:.0f} detik (rekaman {stats[0]:.0f} detik).")
    transcript = st.session_state.get(f"{key}_transcript", "")
    if not transcript.strip():
        st.info("Tidak ada ucapan yang terdengar pada rekaman ini. Coba rekam lagi lebih dekat ke mikrofon.")
        return
    text = st.text_area("Transkrip (boleh dikoreksi, hasil dihitung ulang otomatis)", value=transcript, height=150,
                        key=f"{key}_edit_{digest[:10]}")
    try:
        show_result(run_predict(text, threshold))
    except Exception as e:  # noqa: BLE001
        st.error(str(e))


def run_predict(text: str, threshold: float) -> dict:
    if engine != ENGINE_AI or IS_CLOUD:  # di cloud IndoBERT/torch tidak pernah dimuat
        return predict_text(text, threshold=threshold)
    client = bert_process()  # IndoBERT di proses terpisah; torch tidak dimuat di proses Streamlit
    if not client.ready:
        with st.spinner("Menunggu model Mendalam selesai disiapkan (hanya sekali)…", show_time=True):
            client.wait_ready(300)
    if not client.ready:
        raise RuntimeError(f"Model Mendalam belum bisa dipakai ({client.status}). Lihat terminal (baris [BERT]).")
    return predict_bert(text, threshold=threshold, raw_score=lambda t: client.score(t, timeout=120)[0])


MODE_NOTE = {
    "cepat": "Mode Cepat: skor, kemungkinan modus, dan tanda bahaya dari model TF-IDF.",
    "mendalam": "Mode Mendalam: hanya tingkat risiko dari model IndoBERT (memahami alur percakapan).",
}


LEVEL_STYLE = {
    "BAHAYA": ("error", "⚠️ BAHAYA: kuat terindikasi penipuan"),
    "WASPADA": ("warning", "⚠️ WASPADA: ada ciri yang mencurigakan, pastikan dulu ke pihak resmi"),
    "AMAN": ("success", "✅ AMAN: tidak tampak ciri penipuan"),
}


def show_result(res: dict):
    if res.get("verdict") == "BELUM_CUKUP":
        st.info(res.get("pesan", "Teks terlalu pendek untuk dinilai."))
        return
    score = res["scam_score"]
    lvl = res.get("level") or ("BAHAYA" if res["verdict"] == "PENIPUAN" else "AMAN")
    mode = res.get("mode", "cepat")
    st.caption(MODE_NOTE.get(mode, ""))
    kind, msg = LEVEL_STYLE[lvl]
    getattr(st, kind)(f"{msg} (skor {score:.0%})")
    if res.get("catatan"):
        st.caption(res["catatan"])
    if mode == "mendalam":  # mode Mendalam sengaja hanya menampilkan tingkat risiko
        st.progress(min(max(score, 0.0), 1.0))
        with st.expander("Info Teknis"):
            st.json({"skor_model": res.get("skor_model"), "skor_akhir": score, **res["probabilitas"]})
        return
    if res["jenis"]:
        st.write(f"**Kemungkinan modus:** {JENIS.get(res['jenis'], res['jenis'])}")
    st.progress(min(max(score, 0.0), 1.0))

    if res["tanda_bahaya"]:
        st.write("**Tanda bahaya terdeteksi:**")
        for f in res["tanda_bahaya"]:
            st.write(f"- {FLAGS.get(f['nama'], f['nama'])} ({f['prob']:.0%})")
    elif lvl != "AMAN" and res["jenis"]:
        st.write("Tidak ada tanda bahaya spesifik yang cukup kuat.")

    with st.expander("Info Teknis"):
        st.json({"skor_model": res.get("skor_model"), "skor_akhir": score, "versi_model": res.get("model_version"),
                 "probabilitas_jenis": res["probabilitas"]})


# --------------------------------------------------------------------------- model (dimuat sekali)
from src.realtime.asr_config import cuda_available, default_model  # noqa: E402

QUALITY_LABELS = {
    "tiny": "Tercepat (Kurang Akurat)",
    "base": "Lebih Cepat (Akurasi Sedang)",
    "small": "Cepat & Seimbang (Direkomendasikan)",
    "medium": "Lebih Akurat (Lambat)",
    "large-v3-turbo": "Paling Akurat (Lebih Berat)",
}
DEFAULT_MODEL = default_model()  # small, kecuali diubah lewat SCAM_ASR_MODEL
ON_CPU = not cuda_available()
# Mikrofon live di CPU: SELALU small. medium/large-v3-turbo di CPU tertinggal 4-8 dtk dari suara, audio lama terpaksa
# dilewati, dan transkrip meleset/berhalusinasi.
DEFAULT_LIVE_MODEL = "small" if ON_CPU or DEFAULT_MODEL not in ("tiny", "base", "small", "medium", "large-v3-turbo") else DEFAULT_MODEL
HEAVY_ON_CPU = {"medium", "large-v3-turbo"}
ENGINE_FAST = "Cepat (Tampilkan Alasan & Tanda Bahaya)"
ENGINE_AI = "Mendalam (Pahami Alur Percakapan)"


@st.cache_resource(show_spinner=False, max_entries=2)  # maks. 2 model Whisper dirujuk cache (hemat RAM)
def load_whisper(size: str):
    """Model Whisper per ukuran, dimuat SEKALI untuk seluruh aplikasi (cache_resource, berlaku lintas sesi/rerun).

    Hanya dipanggil dari thread utama skrip Streamlit (ensure_whisper saat halaman dirender dan callback tombol
    Mulai), tidak pernah dari fragment run_every atau dari thread transkripsi. Bobot model dipakai bersama
    dengan tab Upload audio. Log waktu download/inisialisasi/warm-up dicetak di terminal oleh model_loader.
    """
    from src.realtime.live_audio import build_backend
    from src.realtime.model_loader import log

    log(f"cache_resource MISS untuk '{size}': memuat model (seharusnya hanya sekali per ukuran)")
    return build_backend(size)


def ensure_whisper(size: str):
    """Pastikan model siap, dengan pesan yang menjelaskan apa yang sedang terjadi (download atau memuat)."""
    from src.realtime.model_loader import APPROX_MB, is_cached, is_loaded, log

    st.session_state["_full_reruns"] = st.session_state.get("_full_reruns", 0) + 1
    if is_loaded(size):
        t = time.time()
        backend = load_whisper(size)
        if st.session_state["_full_reruns"] % 50 == 1:  # bukti tidak ada rerun loop yang memuat ulang model
            log(f"rerun #{st.session_state['_full_reruns']}: model '{size}' diambil dari cache "
                f"dalam {time.time() - t:.4f} s")
        return backend
    if is_cached(size):
        msg = "Menyiapkan pengenal suara (hanya sekali)…"
    else:
        msg = (f"Mengunduh data pengenal suara (~{APPROX_MB.get(size, '?')} MB). Ini hanya terjadi sekali; "
               "berikutnya langsung siap dipakai…")
    with st.spinner(msg, show_time=True):
        return load_whisper(size)


@st.cache_resource(show_spinner=False)
def bert_process():
    """Proses IndoBERT (mode Mendalam), dijalankan SEKALI per server Streamlit. Langsung kembali: model dimuat di
    proses itu sendiri di latar belakang (prioritas rendah), jadi tidak ada yang menunggu di thread UI."""
    from src.realtime.bert_worker import BertProcess

    trace("UI", "menjalankan proses IndoBERT terpisah (mode Mendalam)")
    return BertProcess().start()


@st.cache_resource(show_spinner=False)
def _load_scorer(mode: str, mtime: float | None):
    """Model deteksi penipuan untuk mikrofon. `mtime` (waktu ubah file model) ikut jadi kunci cache, jadi setelah
    model dilatih ulang Streamlit langsung memakai model baru tanpa perlu restart. None bila belum dilatih.
    Mode Mendalam: hanya klien ke proses IndoBERT (ringan, tidak memuat torch)."""
    from src.realtime.scam_scorer import make_scorer

    return make_scorer(mode, client=bert_process() if mode == "mendalam" else None)


@st.fragment(run_every=1.0)
def show_bert_status():
    """Status proses IndoBERT di sidebar. Fragment ringan sendiri: tidak memicu rerun halaman."""
    client = bert_process()
    if client.ready:
        st.caption(f"Model Mendalam siap ({client.device}, dimuat {client.load_s:.0f} dtk) · berjalan di proses "
                   "terpisah, tidak memperlambat mikrofon.")
    elif client.status.startswith("gagal") or not client.alive:
        st.error(f"Model Mendalam tidak bisa dipakai: {client.status}. Detail di terminal (baris [BERT]).")
    else:
        st.caption("Model Mendalam sedang disiapkan di latar belakang… Mikrofon bisa langsung dipakai; skor "
                   "Mendalam muncul setelah model siap.")


def load_scorer():
    mode = "mendalam" if (st.session_state.get("engine") == ENGINE_AI and bert_available()
                          and not st.session_state.get("_is_cloud", False)) else "cepat"
    return _load_scorer(mode, model_mtime())


try:
    from src.realtime.live_audio import LiveResult, LocalMicrophone, list_input_devices, microphone_support
except Exception:  # noqa: BLE001  (numpy/faster-whisper belum terpasang, dsb.): pakai perekam browser
    LiveResult = LocalMicrophone = list_input_devices = microphone_support = None


# --------------------------------------------------------------------------- lokal vs cloud (hemat memori)
from src.realtime.runtime_env import (CLOUD_MAX_AUDIO_SEC, CLOUD_MAX_MODELS, CLOUD_MODELS,  # noqa: E402
                                      cloud_mode)

LOCAL_MIC_AVAILABLE = bool(microphone_support is not None and microphone_support()[0])
IS_CLOUD, CLOUD_REASON = cloud_mode(LOCAL_MIC_AVAILABLE, cuda_available())
if IS_CLOUD:
    # Streamlit Community Cloud (~1 GB RAM): hanya Whisper tiny/base int8, paling banyak 2 model di RAM,
    # Mode Mendalam (IndoBERT/torch) dikunci, rekaman dibatasi 10 menit.
    from src.realtime.model_loader import set_max_models

    set_max_models(CLOUD_MAX_MODELS)
    QUALITY_OPTIONS = [m for m in QUALITY_LABELS if m in CLOUD_MODELS]
    _env_live = os.environ.get("SCAM_LIVE_MODEL")
    DEFAULT_LIVE_MODEL = _env_live if _env_live in CLOUD_MODELS else "tiny"
    DEFAULT_MODEL = DEFAULT_MODEL if DEFAULT_MODEL in CLOUD_MODELS else "base"
    MAX_AUDIO_SEC = CLOUD_MAX_AUDIO_SEC
else:
    QUALITY_OPTIONS = list(QUALITY_LABELS)
    MAX_AUDIO_SEC = None


# --------------------------------------------------------------------------- mikrofon
def _start_microphone():
    """Callback tombol Mulai. Harus cepat: semua model sudah dimuat sebelumnya (Whisper saat halaman dibuka,
    IndoBERT saat mode Mendalam dipilih), di sini hanya diambil dari cache."""
    t0 = time.perf_counter()
    st.session_state["mic_error"] = None
    microphone = st.session_state["local_microphone"]
    try:
        model = st.session_state.get("live_model", DEFAULT_LIVE_MODEL)
        backend = load_whisper(model)  # dari cache, tidak memuat ulang
        device = st.session_state.get("local_device")
        scorer = load_scorer()
        trace("UI", f"Mulai: model siap dalam {time.perf_counter() - t0:.2f} s")
        st.session_state["live_mode"] = getattr(scorer, "mode", "cepat")
        microphone.start(backend, scorer, device, model_name=f"faster-whisper {model}",
                         device_name=st.session_state.get("local_device_labels", {}).get(device, str(device)))
    except Exception as exc:  # noqa: BLE001  (mikrofon dipakai aplikasi lain, device tidak valid, dll.)
        st.session_state["mic_error"] = f"Mikrofon gagal dibuka: {exc}. Coba pilih mikrofon lain di daftar."
        return
    st.session_state["mic_on"] = True


def _stop_microphone():
    st.session_state["local_microphone"].stop()
    st.session_state["mic_on"] = False
    gc.collect()


def _live_state(microphone):
    """Status dibaca ulang tiap kali fragment berjalan, bukan dari nilai saat halaman terakhir dirender."""
    recording = microphone.recording
    result = recording.snapshot() if recording is not None else LiveResult()
    on = st.session_state.get("mic_on", False)
    busy = recording is not None and not result.finished
    return result, on, busy


def render_live_meter(microphone, mic_on: bool):
    """Level suara + metrik live (fragment ringan). Dipakai mikrofon lokal DAN mikrofon browser (WebRTC)."""
    # Fragment dijalankan ulang secara berkala dan membaca snapshot terbaru dari LiveSession (thread-safe, objek
    # immutable). Thread transkripsi tidak pernah menyentuh elemen Streamlit secara langsung.
    interval = 0.25 if (mic_on or _live_state(microphone)[2]) else None

    @st.fragment(run_every=interval)
    def show_input_meter():
        result, on, busy = _live_state(microphone)
        if not on and not busy and interval is not None:
            st.rerun()  # sesi selesai: hentikan pembaruan berkala
        with st.container(key="input_meter", gap="xxsmall"):
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.markdown("**Level suara**")
                if result.error:
                    st.badge("Mikrofon bermasalah", color="red")
                elif on and result.processing:
                    st.badge("Processing… (mengubah suara jadi tulisan)", icon=":material/memory:", color="orange")
                elif on and result.speaking:
                    st.badge("Listening… (mendengar suara)", icon=":material/graphic_eq:", color="green")
                elif on:
                    st.badge("Listening…", icon=":material/mic:", color="green")
                elif busy:
                    st.badge("Menyelesaikan tulisan…", color="blue")
                elif result.finished:
                    st.badge("Sesi selesai", icon=":material/check:", color="gray")
                else:
                    st.badge("Siap", color="gray")
            st.progress(round(result.level * 100) if on else 0)

        if on or busy or result.updates:
            # metrik real-time: diperbarui ~7x per detik selama mikrofon aktif (mudah di-screenshot untuk laporan)
            with st.container(key="live_metrics", horizontal=True, gap="small"):
                st.metric("Jeda suara ke teks", f"{result.latency:.1f} detik" if result.updates else "-",
                          help="Berapa lama setelah Anda bicara sampai tulisannya muncul.")
                st.metric("Rata-rata jeda", f"{result.latency_avg:.1f} detik" if result.updates else "-")
                st.metric("Jumlah pembaruan", str(result.updates),
                          help="Berapa kali tulisan diperbarui selama percakapan.")
                st.metric("Lama percakapan", f"{result.elapsed:.0f} detik")

    show_input_meter()
    return interval


def render_live_result(microphone, interval):
    """Transkrip langsung + panel deteksi (fragment). Sama untuk mikrofon lokal dan browser."""

    @st.fragment(run_every=0.3 if interval is not None else None)
    def show_live_result():
        result, _, _ = _live_state(microphone)

        if result.error:
            st.error(f"Pemrosesan mikrofon gagal. Klik Berhenti lalu coba lagi. {result.error}")

        if result.stall_sec:
            st.warning(f"Pengenal suara sudah {result.stall_sec:.0f} detik memproses satu potongan suara. Komputer "
                       "kemungkinan terlalu lambat untuk kualitas ini: klik Berhenti lalu pilih kualitas yang lebih "
                       "ringan di sidebar. Detail tahap yang macet tercetak di terminal (baris [WATCH]).")
        if result.no_audio_sec and st.session_state.get("mic_on", False):
            st.warning(f"Tidak ada suara dari mikrofon selama {result.no_audio_sec:.0f} detik. Coba pilih mikrofon "
                       "lain atau periksa izin mikrofon di pengaturan Windows.")

        if result.clipping:
            st.warning("Suara mikrofon terlalu keras sampai pecah, sehingga tulisan bisa salah. "
                       "Turunkan volume input mikrofon di pengaturan suara Windows atau jauhkan mikrofon sedikit.")

        if result.skipped_sec:
            st.warning(f"CPU sempat tertinggal: {result.skipped_sec:.1f} detik audio lama dilewati (ditandai \"…\" "
                       "di transkrip) agar tulisan tetap mengikuti suara terbaru. Jika sering terjadi, pilih "
                       "kualitas yang lebih ringan di sidebar.")
        elif result.dropped_audio:
            st.warning("Beberapa potongan audio terlewat karena pemrosesan tertinggal.")

        transcript_col, risk_col = st.columns([1.6, 1], gap="medium")
        with transcript_col, st.container(key="transcript_panel", border=True):
            st.subheader("Transkrip langsung")
            with st.container(key="transcript_body", height=160, border=True, autoscroll=True):
                if result.transcript:
                    # teks tetap ditulis biasa; teks sementara (partial) dimiringkan dan terus diperbarui
                    partial = f' <span class="partial-text">{html.escape(result.partial)}…</span>' if result.partial else ""
                    st.markdown(f'<div class="live-transcript">{html.escape(result.committed)}{partial}</div>',
                                unsafe_allow_html=True)
                elif result.finished:
                    st.caption("Tidak ada ucapan yang terdeteksi pada sesi ini.")
                else:
                    st.caption("Ucapan akan muncul di sini saat mikrofon aktif.")
            if result.transcript:
                st.caption("Tulisan miring masih bisa berubah selama Anda berbicara.")
                if result.rtf > 1.0 or result.latency > 4.0:
                    st.warning("Tulisan tertinggal dari suara. Pilih kualitas yang lebih ringan di sidebar "
                               "(**Kualitas Teks (Live Mikrofon)**), lalu klik Berhenti dan Mulai lagi.")

            if result.updates:
                with st.expander("Info Teknis & Riwayat"):
                    st.metric("Kecepatan proses (RTF)", f"{result.rtf_avg:.2f}",
                              help="Waktu proses dibagi lama suara. Di bawah 1 berarti komputer sanggup mengikuti "
                                   "suara secara langsung.")
                    st.caption(f"Model: Faster-Whisper {st.session_state.get('live_model', DEFAULT_LIVE_MODEL)}, "
                               f"{'GPU' if cuda_available() else 'CPU int8'}, beam 1, VAD, Bahasa Indonesia. "
                               f"Mikrofon dibaca pada {result.input_rate} Hz lalu diubah ke 16 kHz.")
                    if result.finished and result.log_path:
                        st.caption(f"Log jeda per pembaruan tersimpan di `{result.log_path}`.")
                        try:
                            st.download_button("Unduh riwayat sesi (CSV)", Path(result.log_path).read_bytes(),
                                               file_name=Path(result.log_path).name, mime="text/csv",
                                               icon=":material/download:")
                        except OSError:
                            pass

        with risk_col, st.container(key="risk_panel", border=True):
            st.subheader("Deteksi penipuan")
            live_mode = st.session_state.get("live_mode", "cepat")
            st.caption(MODE_NOTE[live_mode])
            if not result.scoring_available:
                st.warning("Model deteksi belum ada. Jalankan `python src/models/train_baseline.py`.")
            elif result.score and result.score["ready"]:
                score = result.score
                level = risk_level(score["score"], st.session_state.get("waspada_min", WASPADA_MIN))
                color = {"AMAN": "green", "WASPADA": "orange", "BAHAYA": "red"}[level]
                with st.container(horizontal=True, gap="small"):
                    st.badge(level, color=color)
                    if result.scoring:
                        st.badge("Menilai ulang…", icon=":material/hourglass_top:", color="gray")
                st.metric("Skor penipuan", f"{score['score']:.0%}")
                if live_mode == "mendalam":
                    # skor dihitung di thread terpisah (tiap kalimat final / maks. tiap 2,5 dtk), jadi bisa sedikit
                    # tertinggal dari transkrip; transkrip dan level suara tidak pernah menunggu skor ini
                    st.caption(f"Dinilai dari {score.get('words', 0)} kata transkrip"
                               + (f" · proses {score['proc_s']:.1f} dtk" if score.get("proc_s") else ""))
                with st.container(key=f"risk_{level.lower()}"):
                    st.progress(score["score"])
                if score.get("note"):
                    st.caption(score["note"])
                if live_mode == "cepat" and score["type"] and level != "AMAN":
                    st.write(f"Kemungkinan modus: {JENIS.get(score['type'], score['type'])}")
                if live_mode == "cepat" and score["flags"] and level != "AMAN":
                    st.markdown("**Tanda bahaya**")
                    for flag in score["flags"]:
                        st.write(f"- {FLAGS.get(flag, flag)}")
            elif result.score and result.score.get("loading"):
                st.caption(result.score["note"])
            elif result.scoring:
                st.caption("Menilai percakapan…")
            elif result.finished:
                st.caption("Ucapan pada sesi ini belum cukup untuk dinilai.")
            else:
                st.caption("Skor dan tanda bahaya muncul setelah ada cukup ucapan.")

    show_live_result()


def browser_recorder_body():
    """Perekam cepat bawaan browser (st.audio_input): rekaman -> Faster-Whisper -> deteksi penipuan."""
    rec = st.audio_input("Rekam suara langsung dari browser", key="browser_recording")
    size = st.session_state.get("live_model", DEFAULT_LIVE_MODEL)
    analyze_audio(rec, size, key="browser", threshold=st.session_state.get("waspada_min", WASPADA_MIN), auto=True)


def show_browser_recorder(reason: str | None):
    """Cadangan terakhir bila streamlit-webrtc tidak tersedia: hanya perekam bawaan browser (tanpa live)."""
    with st.container(key="microphone_panel", border=True, gap="small"):
        st.subheader("Rekam dari browser")
        st.info("Transkrip langsung saat Anda berbicara tidak tersedia di server ini. Rekam suara lewat browser; "
                "setelah rekaman selesai, suara langsung diubah menjadi tulisan dan dinilai.", icon=":material/info:")
        browser_recorder_body()
        if reason:
            with st.expander("Info Teknis"):
                st.caption(f"Mikrofon komputer tidak dipakai: {reason}.")
                if "tidak ada mikrofon" in reason:  # dijalankan lokal tapi mikrofon belum dicolok
                    st.button("Periksa ulang mikrofon komputer", key="mic_recheck",
                              on_click=lambda: st.session_state.update(mic_refresh=True))


def show_browser_live(reason: str | None):
    """Server tanpa mikrofon fisik (Streamlit Cloud): mikrofon BROWSER pengunjung lewat WebRTC, transkrip live.

    Audio browser masuk ke LiveSession yang sama dengan mikrofon lokal (src/realtime/browser_audio.py), dan
    tampilannya memakai render_live_meter / render_live_result yang sama. Di bawahnya ada perekam cepat
    st.audio_input sebagai cadangan bila WebRTC tidak tersambung."""
    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer

        from src.realtime.browser_audio import (AUDIO_RECEIVER_SIZE, MEDIA_STREAM_CONSTRAINTS, RTC_CONFIGURATION,
                                                TRANSLATIONS, BrowserMicrophone)
    except Exception as exc:  # noqa: BLE001  (streamlit-webrtc/aiortc tidak terpasang)
        show_browser_recorder(f"{reason}; streamlit-webrtc tidak tersedia ({type(exc).__name__})")
        return
    live_model = st.session_state.get("live_model", DEFAULT_LIVE_MODEL)
    try:
        ensure_whisper(live_model)
    except Exception as exc:  # noqa: BLE001
        st.error("Pengenal suara gagal disiapkan. Periksa koneksi internet server, atau pilih kualitas lain di "
                 f"sidebar. Detail: {exc}")
        return
    if "browser_microphone" not in st.session_state:
        st.session_state["browser_microphone"] = BrowserMicrophone()
    microphone = st.session_state["browser_microphone"]

    with st.container(key="microphone_panel", border=True, gap="small"):
        st.subheader("Mikrofon (dari browser)")
        st.caption("Server ini tidak punya mikrofon, jadi suara diambil dari mikrofon browser Anda (WebRTC) lalu "
                   "diubah menjadi tulisan secara langsung. Klik Mulai, lalu izinkan akses mikrofon.")
        try:
            ctx = webrtc_streamer(
                key="browser-mic", mode=WebRtcMode.SENDONLY, audio_receiver_size=AUDIO_RECEIVER_SIZE,
                media_stream_constraints=MEDIA_STREAM_CONSTRAINTS, rtc_configuration=RTC_CONFIGURATION,
                translations=TRANSLATIONS,
            )
        except Exception as exc:  # noqa: BLE001  (komponen WebRTC gagal dimuat di server ini)
            trace("UI", f"komponen WebRTC gagal: {type(exc).__name__}: {exc}")
            st.info("Transkrip langsung lewat WebRTC tidak bisa dimulai di server ini. Rekam suara di bawah; "
                    "setelah rekaman selesai, suara langsung diubah menjadi tulisan dan dinilai.",
                    icon=":material/info:")
            browser_recorder_body()
            return
        playing = bool(ctx.state.playing) and ctx.audio_receiver is not None
        if playing and not microphone.active:
            try:
                scorer = load_scorer()
                st.session_state["live_mode"] = getattr(scorer, "mode", "cepat")
                microphone.start(ctx.audio_receiver, load_whisper(live_model), scorer,
                                 model_name=f"faster-whisper {live_model}")
                trace("UI", "mikrofon browser tersambung, sesi live dimulai")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Sesi live gagal dimulai: {exc}")
        elif not playing and microphone.active:
            microphone.stop()
            gc.collect()
        st.session_state["mic_on"] = playing
        if ctx.state.signalling and not ctx.state.playing:
            st.caption("Menghubungkan ke browser… Bila tidak tersambung dalam beberapa detik, pakai perekam cepat di "
                       "bawah.")
        interval = render_live_meter(microphone, playing)

    render_live_result(microphone, interval)

    with st.expander("Rekam cepat tanpa streaming (bila Mulai tidak tersambung)", icon=":material/keyboard_voice:"):
        browser_recorder_body()
        if reason:
            st.caption(f"Mikrofon komputer server tidak dipakai: {reason}.")


def show_microphone():
    # Deteksi otomatis sumber mikrofon. Pengecekan ini tidak pernah melempar error (tidak ada pesan merah
    # "PortAudio library not found"). Sumber dikunci selama sesi berjalan agar tidak berpindah di tengah sesi.
    source = st.session_state.get("mic_source")
    if not st.session_state.get("mic_on", False) or source is None:
        if LocalMicrophone is None or microphone_support is None:
            source, reason = "browser", "modul mikrofon lokal tidak bisa dimuat"
        else:
            available, reason, _, _ = microphone_support(refresh=st.session_state.pop("mic_refresh", False))
            source = "local" if available else "browser"
        st.session_state["mic_source"], st.session_state["mic_source_reason"] = source, reason
    if source == "browser":
        # cloud / tanpa mikrofon fisik: mikrofon browser lewat WebRTC (live), cadangan st.audio_input
        show_browser_live(st.session_state.get("mic_source_reason"))
        return
    if not hasattr(LiveResult(), "updates"):
        # app/streamlit_app.py lebih baru daripada src/realtime/live_audio.py yang sedang termuat
        st.error("Versi `src/realtime/live_audio.py` yang sedang termuat sudah lama dan tidak cocok dengan aplikasi. "
                 "Pastikan file itu sudah diganti dengan versi terbaru, lalu **hentikan Streamlit (Ctrl+C) dan "
                 "jalankan ulang** `streamlit run app/streamlit_app.py`. Streamlit tidak memuat ulang modul di "
                 "folder `src/` yang diganti saat aplikasi masih berjalan.")
        return
    st.session_state.setdefault("mic_on", False)
    if "local_microphone" not in st.session_state:
        st.session_state["local_microphone"] = LocalMicrophone()
    microphone = st.session_state["local_microphone"]
    mic_on = st.session_state["mic_on"]
    live_model = st.session_state.get("live_model", DEFAULT_LIVE_MODEL)
    try:
        ensure_whisper(live_model)  # thread utama; pertama kali: download/muat sekali, setelahnya dari cache
    except Exception as exc:  # noqa: BLE001  (download gagal, model tidak dikenal, dll.)
        st.error("Pengenal suara gagal disiapkan. Periksa koneksi internet (hanya diperlukan saat pertama kali), "
                 f"atau pilih kualitas lain di sidebar. Detail: {exc}")
        return

    with st.container(key="microphone_panel", border=True, gap="small"):
        st.subheader("Mikrofon")
        refresh = st.session_state.pop("mic_refresh", False)
        try:
            devices, default = list_input_devices(refresh=refresh)
        except Exception as exc:  # noqa: BLE001  (sounddevice/PortAudio tidak tersedia)
            devices, default = [], None
            st.error(f"Mikrofon tidak bisa dibaca: {exc}. Pastikan `sounddevice` sudah terpasang.")

        if devices:
            ids = [i for i, _ in devices]
            labels = dict(devices)
            st.session_state["local_device_labels"] = labels
            if st.session_state.get("local_device") not in ids:
                st.session_state["local_device"] = default if default in ids else ids[0]
            with st.container(horizontal=True, vertical_alignment="bottom"):
                st.selectbox("Pilih mikrofon", ids, key="local_device", format_func=labels.get,
                             disabled=mic_on, width="stretch",
                             help="Kalau level suara tidak bergerak, coba mikrofon lain. Di Windows, yang berlabel "
                                  "MME biasanya paling aman.")
                st.button("Muat ulang", icon=":material/refresh:", key="mic_refresh_btn", disabled=mic_on,
                          help="Muat ulang daftar mikrofon (mis. setelah headset dicolok).",
                          on_click=lambda: st.session_state.update(mic_refresh=True))
        else:
            st.warning("Tidak ada mikrofon yang terdeteksi. Colokkan mikrofon lalu klik tombol muat ulang.")
            st.button("Muat ulang daftar mikrofon", icon=":material/refresh:",
                      on_click=lambda: st.session_state.update(mic_refresh=True))

        st.caption("Suara diproses langsung di komputer Anda dan tidak dikirim ke internet.")
        if mic_on:
            st.button("Berhenti", icon=":material/stop_circle:", key="mic_stop", on_click=_stop_microphone)
        else:
            st.button("Mulai", type="primary", icon=":material/mic:", key="mic_start",
                      on_click=_start_microphone, disabled=not devices)
        if st.session_state.get("mic_error"):
            st.error(st.session_state["mic_error"])

        interval = render_live_meter(microphone, mic_on)

    render_live_result(microphone, interval)


st.html(Path(__file__).with_name("streamlit.css"))
st.html(
    '<header class="detector-hero">'
    '<h1>Scam Call Detector</h1>'
    '<p>Analisis percakapan telepon berbahasa Indonesia.</p>'
    '</header>'
)

with st.sidebar:
    st.header("Pengaturan")
    st.session_state["_is_cloud"] = IS_CLOUD
    if st.session_state.get("live_model") not in QUALITY_OPTIONS:  # pilihan lama yang tidak diizinkan di cloud
        st.session_state.pop("live_model", None)
    whisper_size = st.selectbox(
        "Kualitas Teks (File Rekaman)", QUALITY_OPTIONS, index=QUALITY_OPTIONS.index(DEFAULT_MODEL)
        if DEFAULT_MODEL in QUALITY_OPTIONS else 0, format_func=QUALITY_LABELS.get,
        help="Seberapa teliti rekaman diubah menjadi tulisan. Makin akurat, makin lama prosesnya.")
    if ON_CPU and whisper_size in HEAVY_ON_CPU:
        st.caption(":orange[Tanpa GPU, rekaman akan diproses jauh lebih lama dengan pilihan ini.]")
    live_choice = st.selectbox(
        "Kualitas Teks (Live Mikrofon)", QUALITY_OPTIONS, index=QUALITY_OPTIONS.index(DEFAULT_LIVE_MODEL),
        format_func=QUALITY_LABELS.get,
        key="live_model", disabled=st.session_state.get("mic_on", False),
        help="Seberapa teliti suara dari mikrofon diubah menjadi tulisan. Kalau tulisan muncul terlambat, pilih "
             "yang lebih cepat. Bisa diganti saat mikrofon sedang tidak dipakai.")
    if ON_CPU and live_choice in HEAVY_ON_CPU:
        st.warning("Komputer ini tanpa GPU: pilihan ini biasanya tertinggal 4–8 detik dari suara, sebagian audio "
                   "terpaksa dilewati, dan tulisan bisa meleset. Untuk mikrofon langsung pakai **Cepat & Seimbang "
                   "(Direkomendasikan)**.", icon=":material/speed:")
    st.caption("Pilih kualitas pengenalan suara sesuai kecepatan komputer Anda. "
               "Bahasa otomatis diatur ke Bahasa Indonesia.")
    if IS_CLOUD:
        st.caption(":orange[Versi online (memori server terbatas): hanya kualitas Tercepat dan Lebih Cepat. Kualitas "
                   "lebih tinggi tersedia saat aplikasi dijalankan di komputer sendiri.]")
    st.divider()
    bert_ok = bert_available() and not IS_CLOUD
    if IS_CLOUD:
        st.session_state["engine"] = ENGINE_FAST  # Mode Mendalam dikunci: IndoBERT/torch terlalu besar untuk RAM 1 GB
    engine = st.radio(
        "Jenis Analisis Penipuan", [ENGINE_FAST, ENGINE_AI], index=0, key="engine",
        disabled=not bert_ok or st.session_state.get("mic_on", False),
        captions=[
            "Ringan. Menunjukkan kemungkinan modus dan kalimat yang mencurigakan.",
            "Memahami alur percakapan lebih dalam, tetapi hanya menampilkan tingkat risiko.",
        ],
        help="Berlaku untuk semua tab, termasuk mikrofon. Saat mikrofon aktif pilihan ini dikunci; "
             "berhentikan mikrofon dulu untuk mengganti mode.")
    if IS_CLOUD:
        engine = ENGINE_FAST
        st.caption("Mode Mendalam (IndoBERT) tersedia saat aplikasi dijalankan di komputer sendiri. Versi online "
                   "memakai Mode Cepat agar memori server cukup.")
    elif not bert_ok:
        engine = ENGINE_FAST
        st.caption("Mode Mendalam belum tersedia di komputer ini.")
    elif engine == ENGINE_AI:
        status = bert_status()
        if status == "gagal_uji":
            st.error("Model Mendalam di komputer ini GAGAL uji kewajaran saat dilatih, jadi skornya tidak bisa "
                     "dipercaya. Latih ulang: `python src/models/train_indobert.py --mode final`.")
        elif status == "belum_diuji":
            st.warning("Model Mendalam dilatih dengan skrip lama tanpa uji kewajaran. Cek dengan "
                       "`python scripts/diagnose_models.py`, lalu latih ulang bila skornya janggal.")
        bert_process()  # mulai memuat di proses terpisah sekarang (tidak menunggu)
        show_bert_status()
    sensitivity = st.select_slider(
        "Sensitivitas Peringatan", options=list(SENSITIVITY), value="Sedang (disarankan)",
        help="Tinggi: lebih cepat memberi peringatan, tetapi lebih sering salah curiga. "
             "Rendah: hanya memperingatkan bila sangat yakin.")
    threshold = SENSITIVITY[sensitivity]
    st.session_state["waspada_min"] = threshold
    st.info("Alat ini hanya membantu mendeteksi ciri penipuan. Tetap berhati-hati dan verifikasi langsung ke "
            "pihak resmi.")

_status = model_status()
if _status == "outdated":
    st.error("Model deteksi yang terpasang masih versi lama (belum dilatih ulang dengan data dan aturan negasi "
             "terbaru), sehingga skornya bisa terlalu tinggi untuk kalimat seperti \"kami tidak akan meminta OTP\". "
             "Latih ulang model sekali saja:")
    st.code(RETRAIN_CMD, language="bash")
    if st.button("Latih ulang model sekarang (± 1 menit)", disabled=st.session_state.get("mic_on", False)):
        import subprocess

        root = Path(__file__).resolve().parents[1]
        with st.spinner("Melatih ulang model deteksi…", show_time=True):
            ok = all(subprocess.run([sys.executable, script], cwd=root).returncode == 0 for script in (
                "src/data/build_hard_negatives.py", "src/data/merge_dataset.py", "src/models/improved_baseline.py"))
        if ok:
            st.rerun()  # model baru otomatis dimuat (cache mengikuti waktu ubah file model)
        st.error("Pelatihan ulang gagal. Jalankan perintah di atas dari terminal untuk melihat pesannya.")

tab_live, tab_audio, tab_text = st.tabs([
    ":material/mic: Mikrofon real-time",
    ":material/upload_file: Upload audio",
    ":material/notes: Tempel teks",
])

with tab_live:
    show_microphone()

with tab_audio, st.container(key="upload_panel", border=True):
    st.subheader("Analisis rekaman")
    up = st.file_uploader("Rekaman telepon", type=["wav", "mp3", "m4a", "ogg", "flac"])
    analyze_audio(up, whisper_size, key="upload", threshold=threshold)

with tab_text, st.container(key="text_panel", border=True):
    st.subheader("Analisis transkrip")
    choice = st.selectbox("Contoh", ["(tulis sendiri)"] + list(EXAMPLES))
    default = EXAMPLES.get(choice, "")
    text_in = st.text_area("Teks percakapan", value=default, height=150, key=f"text_{choice}")
    if st.button("Analisis teks", type="primary"):
        if not text_in.strip():
            st.warning("Isi teks dulu.")
        else:
            try:
                show_result(run_predict(text_in, threshold))
            except Exception as e:
                st.error(str(e))

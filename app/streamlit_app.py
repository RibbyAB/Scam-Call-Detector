"""UI: upload audio, mikrofon real-time, dan deteksi dari teks.

Jalankan dari folder root project:
    streamlit run app/streamlit_app.py
"""
import os
import sys
import tempfile
from pathlib import Path

# supaya `import src...` jalan walau streamlit dijalankan dari folder lain
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from src.inference.predict import bert_available, predict_bert, predict_text

st.set_page_config(
    page_title="Scam Call Detector",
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
    """Simpan unggahan ke file sementara lalu transkripsi lokal (faster-whisper, lihat src/inference/transcribe.py)."""
    from src.inference.transcribe import transcribe_file

    suffix = os.path.splitext(uploaded.name)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded.getvalue())
        path = f.name
    try:
        return transcribe_file(path, size, on_progress=on_progress)
    finally:
        os.remove(path)


def run_predict(text: str, threshold: float) -> dict:
    fn = predict_bert if engine.startswith("IndoBERT") else predict_text
    return fn(text, threshold=threshold)


def show_result(res: dict):
    score = res["scam_score"]
    if res["verdict"] == "PENIPUAN":
        st.error(f"⚠️ Terindikasi PENIPUAN — skor {score:.0%}")
        if res["jenis"]:
            st.write(f"**Jenis:** {JENIS.get(res['jenis'], res['jenis'])}")
    else:
        st.success(f"✅ Tampak NORMAL — skor penipuan {score:.0%}")
    st.progress(min(max(score, 0.0), 1.0))

    if res["tanda_bahaya"]:
        st.write("**Tanda bahaya terdeteksi:**")
        for f in res["tanda_bahaya"]:
            st.write(f"- {FLAGS.get(f['nama'], f['nama'])} ({f['prob']:.0%})")
    elif res["verdict"] == "PENIPUAN" and res["jenis"]:
        st.write("Tidak ada tanda bahaya spesifik yang melewati ambang batas.")

    with st.expander("Probabilitas per kelas"):
        st.json(res["probabilitas"])


def show_microphone():
    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer

        from src.realtime.browser_audio import (MODEL_SIZE, BrowserMicrophone, LiveResult,
                                                preload_browser_backend)
    except ImportError:
        st.error("Pasang dependensi mikrofon dengan `pip install -r requirements.txt`.")
        return

    if "live_microphone_sink" not in st.session_state:
        st.session_state["live_microphone_sink"] = BrowserMicrophone()
    microphone = st.session_state["live_microphone_sink"]
    live_model = st.session_state.get("live_model", MODEL_SIZE)
    microphone.model_size = live_model  # dipakai saat Mulai berikutnya
    preload_browser_backend(live_model)  # muat + hangatkan model di thread latar, supaya ucapan pertama tidak menunggu
    with st.container(key="microphone_panel", border=True, gap="small"):
        st.subheader("Mikrofon")
        st.caption("Klik **Mulai**, lalu izinkan browser mengakses mikrofon saat diminta.")
        stream = webrtc_streamer(
            key="live_microphone",
            mode=WebRtcMode.SENDONLY,
            media_stream_constraints={"video": False, "audio": True},
            rtc_configuration={"iceServers": []},
            sink_audio_track=microphone,
            translations={
                "start": "Mulai",
                "stop": "Berhenti",
                "select_device": "Pilih mikrofon",
                "select_microphone": "Pilih mikrofon",
                "mute_microphone": "Bisukan mikrofon",
                "unmute_microphone": "Aktifkan suara mikrofon",
            },
        )
        recording = microphone.recording
        playing = stream.state.playing
        refreshing = recording is not None and not recording.snapshot().finished

        @st.fragment(run_every=0.1 if playing and refreshing else None)
        def show_input_meter():
            result = recording.snapshot() if recording is not None else LiveResult()
            with st.container(key="input_meter", gap="xxsmall"):
                with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                    st.markdown("**Level suara**")
                    if result.error:
                        st.badge("Mikrofon bermasalah", color="red")
                    elif result.finished:
                        st.badge("Sesi selesai", icon=":material/check:", color="gray")
                    elif recording is None and not playing:
                        st.badge("Siap", color="gray")
                    elif not playing:
                        st.badge("Menyelesaikan transkripsi…", color="blue")
                    elif result.ready:
                        st.badge("Mendengarkan", icon=":material/graphic_eq:", color="green")
                    else:
                        st.badge(f"Memuat Faster-Whisper {live_model}…", color="blue")
                st.progress(round(result.level * 100) if playing else 0)

        show_input_meter()

    @st.fragment(run_every=0.5 if refreshing else None)
    def show_live_result():
        result = recording.snapshot() if recording is not None else LiveResult()
        if result.finished and refreshing:
            st.rerun()

        if result.error:
            st.error(f"Pemrosesan mikrofon gagal. Klik Berhenti lalu coba lagi. {result.error}")

        if result.dropped_audio:
            st.warning("Beberapa potongan audio terlewat karena pemrosesan tertinggal.")

        transcript_col, risk_col = st.columns([1.6, 1], gap="medium")
        with transcript_col, st.container(key="transcript_panel", border=True):
            st.subheader("Transkrip langsung")
            with st.container(key="transcript_body", height=160, border=True, autoscroll=True):
                if result.transcript:
                    st.text(result.transcript)
                elif result.finished:
                    st.caption("Tidak ada ucapan yang terdeteksi pada sesi ini.")
                else:
                    st.caption("Ucapan akan muncul di sini saat mikrofon aktif.")
            if result.transcript:
                st.caption(f"Jeda pemrosesan {result.latency:.2f} dtk · RTF {result.rtf:.2f}")
                if result.rtf > 1.0 or result.latency > 4.0:
                    st.warning("Model tertinggal dari suara (RTF > 1 atau jeda > 4 dtk). Pilih model yang lebih kecil "
                               "di sidebar (**Model mikrofon**), lalu klik Berhenti dan Mulai lagi.")

        with risk_col, st.container(key="risk_panel", border=True):
            st.subheader("Deteksi penipuan")
            if not result.scoring_available:
                st.warning("Model deteksi belum ada. Jalankan `python src/models/train_baseline.py`.")
            elif result.score and result.score["ready"]:
                score = result.score
                level = score["level"]
                color = {"AMAN": "green", "WASPADA": "orange", "BAHAYA": "red"}[level]
                st.badge(level, color=color)
                st.metric("Skor penipuan", f"{score['score']:.0%}")
                with st.container(key=f"risk_{level.lower()}"):
                    st.progress(score["score"])
                if score["type"]:
                    st.write(JENIS.get(score["type"], score["type"]))
                if score["flags"]:
                    st.markdown("**Tanda bahaya**")
                    for flag in score["flags"]:
                        st.write(f"- {FLAGS.get(flag, flag)}")
            elif result.finished:
                st.caption("Ucapan pada sesi ini belum cukup untuk dinilai.")
            else:
                st.caption("Skor dan tanda bahaya muncul setelah ada cukup ucapan.")

    show_live_result()


st.html(Path(__file__).with_name("streamlit.css"))
st.html(
    '<header class="detector-hero">'
    '<h1>Scam Call Detector</h1>'
    '<p>Analisis percakapan telepon berbahasa Indonesia.</p>'
    '</header>'
)

with st.sidebar:
    st.header("Pengaturan")
    st.caption("Untuk analisis unggahan audio dan teks.")
    whisper_size = st.selectbox("Ukuran Whisper untuk unggahan", ["tiny", "base", "small"], index=1,
                                help="tiny paling cepat, small paling akurat tetapi paling lambat di CPU. "
                                     "Waktu proses ditampilkan setelah transkripsi selesai.")
    threshold = st.slider("Ambang skor penipuan", 0.1, 0.9, 0.5, 0.05,
                          help="Turunkan agar lebih sensitif (lebih banyak penipuan tertangkap, lebih banyak salah tuduh).")
    engine = "Baseline TF-IDF (jenis + tanda bahaya)"
    if bert_available():
        engine = st.radio("Model", ["Baseline TF-IDF (jenis + tanda bahaya)", "IndoBERT (hanya skor)"])
    st.selectbox("Model mikrofon", ["tiny", "base", "small"], index=1, key="live_model",
                 help="Berlaku saat Mulai berikutnya. Jika panel transkrip menampilkan RTF > 1, pilih yang lebih kecil.")
    st.caption("Mikrofon real-time memakai Faster-Whisper lokal dan deteksi TF-IDF.")
    st.info("Model baseline dilatih dari 60 skrip nyata dan data sintetis. Gunakan konteks percakapan sebelum mengambil keputusan.")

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
    if up is not None:
        st.audio(up)
        if st.button("Analisis audio", type="primary"):
            bar = st.progress(0.0, text="Memuat model (hanya lambat pada pemakaian pertama)…")
            preview = st.empty()

            def on_progress(frac, text):
                bar.progress(frac, text=f"Mentranskripsi… {frac:.0%}")
                preview.caption(text[-300:])

            try:
                res = transcribe_upload(up, whisper_size, on_progress)
                st.session_state["transcript"] = res.text
                st.session_state["transcript_src"] = up.name
                st.session_state["transcript_stats"] = (res.audio_sec, res.elapsed_sec, res.rtf, res.backend)
            except ImportError:
                st.error("Pasang faster-whisper: pip install faster-whisper")
            except Exception as e:  # file rusak, model gagal diunduh, dll.
                st.error(f"Gagal mentranskripsi: {e}")
            finally:
                bar.empty()
                preview.empty()

    if st.session_state.get("transcript") and st.session_state.get("transcript_src") == getattr(up, "name", None):
        stats = st.session_state.get("transcript_stats")
        if stats:
            st.caption(f"Selesai dalam {stats[1]:.1f} dtk untuk audio {stats[0]:.1f} dtk "
                       f"(RTF {stats[2]:.2f}) · {stats[3]}")
        text = st.text_area("Transkrip (boleh dikoreksi, hasil dihitung ulang otomatis)",
                            value=st.session_state["transcript"], height=150, key="transcript_edit")
        try:
            show_result(run_predict(text, threshold))
        except Exception as e:
            st.error(str(e))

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

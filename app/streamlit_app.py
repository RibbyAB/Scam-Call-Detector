"""UI: upload audio / tempel teks -> transkrip -> hasil deteksi.

Jalankan dari folder root project:
    streamlit run app/streamlit_app.py
"""
import os
import sys
import tempfile

# supaya `import src...` jalan walau streamlit dijalankan dari folder lain
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from src.inference.predict import bert_available, predict_bert, predict_text

st.set_page_config(page_title="Scam Call Detector", page_icon="📞", layout="centered")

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


@st.cache_resource(show_spinner="Memuat model Whisper...")
def get_whisper(size: str):
    import whisper

    return whisper.load_model(size)


def transcribe_upload(uploaded, size: str) -> str:
    suffix = os.path.splitext(uploaded.name)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded.getvalue())
        path = f.name
    try:
        model = get_whisper(size)
        result = model.transcribe(path, language="id", fp16=False)
        return " ".join(result["text"].split())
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


st.title("📞 Scam Call Detector")
st.caption("Deteksi telepon penipuan berbahasa Indonesia: audio → Whisper → model teks → hasil.")

with st.sidebar:
    st.header("Pengaturan")
    whisper_size = st.selectbox("Ukuran model Whisper", ["tiny", "base", "small", "medium"], index=2,
                                help="Makin besar makin akurat tapi makin lambat.")
    threshold = st.slider("Ambang skor penipuan", 0.1, 0.9, 0.5, 0.05,
                          help="Turunkan agar lebih sensitif (lebih banyak penipuan tertangkap, lebih banyak salah tuduh).")
    engine = "Baseline TF-IDF (jenis + tanda bahaya)"
    if bert_available():
        engine = st.radio("Model", ["Baseline TF-IDF (jenis + tanda bahaya)", "IndoBERT (hanya skor)"])
    st.info("Model baseline ini dilatih dari 60 skrip nyata + data sintetis. Jangan dijadikan satu-satunya dasar keputusan.")

tab_audio, tab_text = st.tabs(["🎙️ Upload audio", "✍️ Tempel teks"])

with tab_audio:
    up = st.file_uploader("Rekaman telepon", type=["wav", "mp3", "m4a", "ogg", "flac"])
    if up is not None:
        st.audio(up)
        if st.button("Analisis audio", type="primary"):
            try:
                with st.spinner("Mentranskripsi audio..."):
                    st.session_state["transcript"] = transcribe_upload(up, whisper_size)
                st.session_state["transcript_src"] = up.name
            except ImportError:
                st.error("Whisper belum terpasang. Jalankan: pip install openai-whisper (dan pasang ffmpeg).")
            except Exception as e:  # ffmpeg hilang, file rusak, dll.
                st.error(f"Gagal mentranskripsi: {e}")

    if st.session_state.get("transcript") and st.session_state.get("transcript_src") == getattr(up, "name", None):
        text = st.text_area("Transkrip (boleh dikoreksi, hasil dihitung ulang otomatis)",
                            value=st.session_state["transcript"], height=150, key="transcript_edit")
        try:
            show_result(run_predict(text, threshold))
        except Exception as e:
            st.error(str(e))

with tab_text:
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

# AI Usage Log - COMP6822001 Final Project (Scam Call Detector)

Format mengikuti brief (bagian 21.2). **Kolom "Student Verification" HARUS kamu isi sendiri dengan apa yang
benar-benar kamu lakukan** (apa yang kamu jalankan, ukur, ubah, atau tolak). Jangan menyalin teks contoh.
Tambahkan baris baru setiap kali memakai AI. Dosen bisa meminta kamu menjelaskan kode ini saat demo.

| No. | AI Tool | Purpose | Prompt/Instruction Summary | Output Used | Student Verification |
|---|---|---|---|---|---|
| 1 | Claude (LLM) | Brainstorming ide project | Minta ide project speech recognition yang unik; mendiskusikan beberapa alternatif (filler detector, ASR code-switching, KRL assistant, stuttering tutor) | Dipakai sebagian: topik akhir scam call detector | (isi) |
| 2 | Claude (LLM) | Merancang dataset | Minta skrip percakapan penipuan (bank/OJK, hadiah palsu, pinjol) dan percakapan normal yang menjebak, 60 skrip + kolom red_flags | Dipakai, lalu direkam sendiri | (isi: apa yang kamu ubah/baca ulang dari skrip) |
| 3 | Claude (LLM) | Kode baseline klasifikasi teks | Minta kode TF-IDF + Logistic Regression dengan cross-validation | Dipakai | (isi: hasil yang kamu jalankan sendiri) |
| 4 | Claude (LLM) | Kode transkripsi Whisper + WER | Minta kode notebook untuk menggabungkan transkrip dengan referensi dan menghitung WER/CER | Dipakai | (isi) |
| 5 | Claude (LLM) | Analisis error ASR | Minta interpretasi hasil WER dan contoh transkrip terburuk (temuan: kata tambahan yang diucapkan di luar skrip) | Dipakai sebagai analisis awal | (isi: bagaimana kamu membandingkan dengan rekaman asli) |
| 6 | Claude (LLM) | Kode improved_baseline.py | Minta fitur n-gram karakter, deteksi red flags, evaluasi cross-validation berulang | Dipakai | (isi) |
| 7 | Claude (LLM) | Memeriksa kesesuaian dengan brief | Mengunggah brief final project dan minta checklist kesesuaian | Dipakai untuk menyusun rencana | (isi) |
| 8 | Claude (LLM) | Aplikasi real-time dan skrip eksperimen | Minta mesin streaming ASR lokal, aplikasi Tkinter, skrip eksperimen WER/latency/RTF pada beberapa kondisi audio, dan tes | Dipakai | (isi: tes yang kamu jalankan, bug yang kamu temukan, parameter yang kamu ubah) |

## AI Usage Declaration (letakkan di akhir Technical Report)

I acknowledge that AI tools were used during the development of this project. I have disclosed the relevant AI
tools and their purposes in the AI Usage Log. I remain responsible for the correctness of the application,
experimental results, analysis, user testing, and conclusions presented in this report.

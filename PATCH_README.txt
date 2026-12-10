Patch real-time untuk Scam-Call-Detector
=========================================
1. Ekstrak zip ini ke FOLDER ROOT project (folder yang berisi src/, data/, notebooks/). Folder baru:
     app/realtime_app.py         aplikasi live (mikrofon -> ASR lokal -> transkripsi + deteksi penipuan)
     src/realtime/               mesin streaming + penilai penipuan
     src/eval/                   eksperimen (kondisi audio + WER/latency/RTF)
     tests/                      tes logika
     docs/AI_USAGE_LOG.md        template AI Usage Log
2. pip install -r requirements-realtime.txt
3. Pastikan model teks ada:  python src/models/improved_baseline.py   (membuat models/scam_text_model.joblib)
4. Tes logika (tanpa model, tanpa mikrofon):  python -m pytest tests -q
5. Aplikasi:  python app/realtime_app.py --list-devices   lalu   python app/realtime_app.py --model small
6. Eksperimen:  python src/eval/streaming_eval.py --model small --limit 12 --conditions clean,phone,noise10

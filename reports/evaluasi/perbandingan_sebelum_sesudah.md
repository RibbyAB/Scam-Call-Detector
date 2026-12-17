# Detektor penipuan: sebelum vs sesudah

Ambang SESUDAH diturunkan dari data: skor penipuan terendah 0.491, skor normal tertinggi 0.557 -> WASPADA >= 0.47, BAHAYA >= 0.57 (dipakai: 0.47 / 0.57).

## Contoh kasus

Selamat sore, saya dari bagian verifikasi keamanan bank. Kami melihat ada percobaan masuk ke aplikasi mobile banking Anda dari perangkat baru 10 menit lalu. Kami tidak akan meminta kode OTP atau PIN Anda, mohon konfirmasi saja apakah benar Anda baru saja mencoba login?

| versi | skor | tingkat | tanda_bahaya |
|---|---|---|---|
| SEBELUM | 0.767 | BAHAYA | mengaku_petugas, minta_otp |
| SESUDAH | 0.458 | AMAN | mengaku_petugas |

## Cross-validation (60 skrip nyata, rata-rata 5 ulangan)

Peringatan = tingkat WASPADA atau BAHAYA (SEBELUM: vonis penipuan pada skor >= 0,5).

| versi | sumber_uji | recall_penipuan | precision_penipuan | normal_salah_dicurigai | normal_jadi_BAHAYA | penipuan_jadi_AMAN | penipuan_jadi_BAHAYA |
|---|---|---|---|---|---|---|---|
| SEBELUM | teks asli | 100.0% | 93.8% | 20.0% | 0.0% | 0.0% | 93.3% |
| SEBELUM | transkrip Whisper | 100.0% | 93.4% | 21.3% | 0.0% | 0.0% | 86.2% |
| SESUDAH | teks asli | 100.0% | 97.8% | 6.7% | 0.0% | 0.0% | 97.8% |
| SESUDAH | transkrip Whisper | 100.0% | 96.6% | 10.7% | 0.0% | 0.0% | 97.8% |

## Set uji tambahan (30 kalimat, tidak dipakai melatih)

Benar = penipuan diberi peringatan (WASPADA/BAHAYA) atau normal dinilai AMAN.

| versi | kelompok | jumlah | benar | jadi_BAHAYA | label_minta_otp | skor_rata2 |
|---|---|---|---|---|---|---|
| SEBELUM | normal dengan kata sensitif | 15 | 4 | 1 | 1 | 51.1% |
| SEBELUM | penipuan halus (tanpa kata kunci) | 15 | 15 | 8 | 0 | 71.8% |
| SESUDAH | normal dengan kata sensitif | 15 | 10 | 2 | 0 | 39.2% |
| SESUDAH | penipuan halus (tanpa kata kunci) | 15 | 14 | 13 | 3 | 72.7% |

"""
Data "hard negative" dan "hard positive" untuk detektor penipuan (HANYA untuk training, split=train_only).

Latar belakang: model lama menandai kalimat aman seperti "Kami tidak akan meminta kode OTP atau PIN Anda" sebagai
BAHAYA (77%) dengan tanda "Meminta kode OTP / PIN", karena di data latih kata otp/pin/bank/verifikasi hanya pernah
muncul di skrip penipuan.

- hard negative (label 0, normal): kata sensitif perbankan dalam konteks AMAN, terutama negasi dan anjuran resmi
  ("tidak akan meminta OTP", "jangan berikan PIN", "hubungi call center resmi", transfer antar-keluarga, OTP untuk
  login sendiri).
- hard positive (label 1): penipuan yang MEMAKAI negasi untuk menipu ("kami tidak minta PIN, cukup bacakan kode
  yang masuk"). Tanpa contoh ini, model bisa belajar aturan keliru "ada kata tidak = aman".

Ditulis tangan untuk proyek ini (dibantu LLM, lalu dibaca ulang). Tidak menyalin kalimat uji di
data/eval/probe_sentences.csv maupun contoh kasus di laporan, agar evaluasi tetap jujur.

    python src/data/build_hard_negatives.py      -> data/interim/hard_negatives.csv
    python src/data/merge_dataset.py             -> ikut digabung sebagai train_only
"""
import csv
import os

OUT = "data/interim/hard_negatives.csv"

HARD_NEGATIVES = [
    # --- bank mengingatkan / negasi eksplisit
    "Halo Pak, ini pengingat dari bank. Petugas kami tidak pernah meminta PIN, password, atau kode OTP melalui telepon.",
    "Bu, kami hanya menginformasikan pembaruan aplikasi mobile banking. Kami tidak akan menanyakan kode OTP Ibu.",
    "Selamat siang, ini layanan nasabah. Mohon jangan berikan PIN ATM kepada siapa pun, termasuk kepada petugas bank.",
    "Kak, kalau ada yang menelepon mengaku dari bank dan minta kode verifikasi, jangan dilayani ya. Bank tidak pernah meminta itu.",
    "Pak, saya dari bagian keamanan kartu. Kami tidak memerlukan nomor PIN maupun OTP Bapak. Kami hanya ingin memastikan kartu sudah diterima.",
    "Ibu tidak perlu menyebutkan kode apa pun. Silakan cek sendiri transaksi Ibu lewat aplikasi resmi atau datang ke kantor cabang terdekat.",
    "Kami tidak meminta data pribadi melalui telepon. Bila ragu, Bapak bisa menutup telepon ini dan menghubungi call center resmi di belakang kartu.",
    "Ini pesan otomatis dari bank. Kode OTP bersifat rahasia dan hanya untuk Anda. Abaikan jika ada pihak yang memintanya.",
    "Mas, demi keamanan, jangan pernah membacakan kode verifikasi yang masuk ke ponsel kepada orang lain, siapa pun yang menelepon.",
    "Selamat pagi Bu, kami dari bank mengonfirmasi bahwa permintaan blokir kartu Ibu sudah selesai. Tidak ada data yang perlu Ibu berikan.",
    "Pak, apabila Bapak merasa tidak melakukan transaksi tersebut, silakan hubungi nomor resmi yang tertera di situs bank, bukan nomor yang mengirim pesan.",
    "Kami melihat aktivitas login dari perangkat baru. Bila itu bukan Anda, ganti kata sandi melalui aplikasi resmi. Kami tidak akan menanyakan kode Anda.",
    "Bu, saya dari bank hanya ingin mengingatkan jatuh tempo kartu kredit tanggal lima belas. Pembayaran lewat aplikasi atau teller seperti biasa.",
    "Halo, ini dari bagian pengaduan nasabah. Laporan Bapak sudah kami terima dan akan diproses tiga hari kerja. Bapak tidak perlu mentransfer apa pun.",
    "Pak, untuk verifikasi data, silakan datang langsung ke kantor cabang dengan membawa KTP dan buku tabungan. Kami tidak memprosesnya lewat telepon.",
    "Selamat sore, kami konfirmasi apakah benar Bapak baru saja mengganti nomor ponsel di aplikasi. Kalau bukan Bapak, segera hubungi call center resmi.",
    "Kak, notifikasi itu memang dari bank, isinya cuma pengingat supaya OTP tidak dibagikan ke siapa pun.",
    "Ini informasi resmi: bank tidak pernah meminta nasabah memindahkan dana ke rekening lain untuk alasan keamanan.",
    # --- OTP / PIN untuk keperluan sendiri
    "Ma, kode OTP buat masuk aplikasi belanja punyaku nggak masuk-masuk, nanti aku coba kirim ulang sendiri saja.",
    "Aku lupa PIN ATM yang baru, besok aku ke bank sendiri buat reset, nggak usah dibantu.",
    "Dek, kalau mau login mobile banking di HP baru, nanti ada OTP ke nomor kamu. Itu kamu masukkan sendiri, jangan dikasih ke orang.",
    "Pak, aplikasi kantor minta verifikasi dua langkah. Kodenya masuk ke HP masing-masing, tidak usah dikirim ke saya.",
    "Bu, tadi saya coba daftar internet banking, katanya harus aktivasi di ATM pakai PIN sendiri. Besok saya ke ATM.",
    "Kak, akun e-wallet aku sudah aman, tadi aku ganti PIN sendiri lewat aplikasinya.",
    # --- transfer / rekening dalam konteks wajar
    "Uang kontrakan sudah kukirim lewat m-banking tadi siang, Pak. Nanti tolong dicek saldonya, buktinya kufoto.",
    "Bu, sumbangan untuk acara tujuh belasan dikumpulkan lewat panitia, boleh tunai atau lewat rekening masjid seperti biasa.",
    "Mas, gajinya masuk agak sore hari ini karena proses di bank, tidak perlu khawatir.",
    "Kak, nanti uang patungan kado tolong transfer ke aku ya, nomor rekeningnya sama seperti kemarin.",
    "Bu, pembayaran les anak bisa lewat transfer bank, nanti kuitansinya saya titipkan ke anak Ibu.",
    "Pak, pengembalian dana pesanan sudah diproses toko. Dananya otomatis kembali ke rekening dalam tiga sampai lima hari kerja, tidak perlu melakukan apa-apa.",
    "Halo Bu, ini dari koperasi. Cicilan bulan ini sudah kami terima, terima kasih. Tidak ada tunggakan.",
    "Antreannya panjang banget di teller, aku pulang dulu deh, besok pagi balik lagi buat buka tabungan anak.",
    # --- promo / layanan resmi yang wajar
    "Selamat siang Pak, kami dari bank menawarkan promo cicilan nol persen. Jika berminat, silakan daftar sendiri lewat aplikasi resmi, tidak ada biaya di muka.",
    "Bu, ada program cashback untuk pembayaran tagihan lewat aplikasi bulan ini. Informasinya ada di situs resmi, Ibu bisa cek sendiri.",
    "Pak, iuran tahunan kartu kredit Bapak dibebaskan tahun ini karena pemakaian Bapak memenuhi syarat. Tidak ada yang perlu Bapak lakukan.",
    "Kak, voucher belanja itu bisa dipakai langsung di kasir, tidak perlu kirim kode apa pun ke siapa pun.",
    "Selamat sore Bu, kami dari dealer. Unit motor Ibu sudah bisa diambil besok, pembayaran pelunasan bisa di kasir dealer.",
    "Pak, kartu kredit pengganti sudah dikirim ke alamat Bapak. Silakan aktivasi sendiri melalui aplikasi atau call center resmi.",
    # --- konfirmasi transaksi oleh bank tanpa meminta data
    "Selamat siang Bu, ini konfirmasi transaksi dari bank. Apakah benar Ibu berbelanja di toko elektronik tadi pagi? Cukup jawab ya atau tidak.",
    "Pak, kami menelepon untuk memastikan transaksi luar negeri kemarin memang Bapak yang lakukan. Kami tidak meminta nomor kartu atau kode apa pun.",
    "Bu, kartu Ibu kami blokir sementara karena salah PIN tiga kali. Silakan buka blokir dengan datang ke cabang membawa KTP.",
    "Halo Kak, ini dari bank. Pengajuan kartu kredit Kakak sudah disetujui, kartunya akan dikirim minggu depan. Tidak ada biaya pengiriman.",
    # --- keluarga / kantor membahas penipuan
    "Pak, tadi Ibu hampir kena tipu, ada yang mengaku dari bank minta kode OTP. Untung Ibu langsung menutup teleponnya.",
    "Ma, kalau ada yang telepon mengaku aku kecelakaan dan minta transfer, jangan percaya ya, telepon aku langsung saja.",
    "Teman-teman, sekadar mengingatkan, jangan klik tautan yang mengaku dari bank, cek langsung di aplikasi resmi.",
    "Bu, saya dari kelurahan mau sosialisasi pencegahan penipuan telepon. Intinya jangan pernah memberikan OTP dan PIN.",
    "Pak, satpam bank tadi bilang petugas bank tidak pernah menelepon nasabah untuk meminta PIN.",
    "Kak, artikel ini bagus, isinya cara mengenali telepon palsu yang mengaku dari bank.",
]

HARD_POSITIVES = [  # (modus, teks, red_flags)
    ("cs_bank", "Selamat siang Bu, saya dari bank. Tenang, kami tidak meminta PIN Ibu, cukup bacakan enam angka yang baru masuk ke ponsel Ibu sekarang.",
     "mengaku_petugas;minta_otp;tekanan_waktu"),
    ("cs_bank", "Pak, kami tidak akan menanyakan password Bapak, kami hanya butuh kode verifikasi yang dikirim lewat SMS untuk membatalkan transaksi.",
     "mengaku_petugas;minta_otp"),
    ("cs_bank", "Bu jangan khawatir, ini bukan penipuan. Kami dari pusat keamanan bank, sebutkan saja kode OTP yang masuk supaya saldo Ibu aman.",
     "mengaku_petugas;minta_otp"),
    ("cs_bank", "Kak, tidak perlu ke kantor cabang, prosesnya bisa sekarang juga lewat telepon. Tolong berikan nomor kartu dan tanggal kedaluwarsa.",
     "mengaku_petugas;minta_data_pribadi;tekanan_waktu"),
    ("cs_bank", "Pak, jangan tutup teleponnya dulu. Kami tidak minta uang, hanya minta Bapak menyebutkan kode yang muncul di layar supaya akun tidak diblokir.",
     "mengaku_petugas;minta_otp;tekanan_waktu;ancaman"),
    ("petugas_resmi", "Ibu tidak perlu cerita ke keluarga dulu ya, ini rahasia penyelidikan. Kami tidak akan meminta PIN, cukup transfer dana ke rekening pengamanan.",
     "mengaku_petugas;minta_rahasiakan;transfer_mendesak"),
    ("undian", "Selamat Pak, hadiahnya tidak dipotong apa pun. Kami tidak minta biaya, hanya kode verifikasi yang masuk untuk mencairkan hadiah.",
     "iming_iming;minta_otp"),
    ("kurir_apk", "Kak, paketnya tertahan. Tidak usah bayar apa-apa, cukup pasang aplikasi pelacakan dari tautan yang kami kirim lalu sebutkan kodenya.",
     "link_mencurigakan;minta_otp"),
]

# Penyeimbang (18 Des 2026): setelah 48 hard negative, kata "otp" muncul di 12 contoh normal vs 6 penipuan dan "bank" di
# 32 normal vs 15 penipuan. Model yang tidak menangkap negasi (IndoBERT dengan data sekecil ini) bisa belajar jalan
# pintas "otp/bank -> normal" dan memberi skor 7% pada penipuan yang terang-terangan meminta OTP. Contoh berikut
# adalah permintaan kredensial LANGSUNG dalam berbagai konteks (bank, hadiah, kurir, e-wallet, operator), dengan
# variasi bahasa lisan dan salah dengar Whisper. Tidak menyalin kalimat uji di data/eval maupun contoh di laporan.
DIRECT_REQUEST_POSITIVES = [  # (modus, teks, red_flags)
    ("cs_bank", "Selamat pagi Pak, kami dari pusat layanan bank. Untuk menyelesaikan pembaruan data, mohon sebutkan kode OTP yang baru kami kirim lewat SMS.",
     "mengaku_petugas;minta_otp"),
    ("cs_bank", "Bu, ada penarikan tunai mencurigakan dari ATM Ibu di Medan. Supaya kami hentikan, tolong bacakan PIN dan kode yang tadi masuk ke HP Ibu.",
     "mengaku_petugas;minta_otp;ancaman"),
    ("cs_bank", "Halo Kak, ini tim keamanan mobile banking. Akun Kakak akan dinonaktifkan hari ini kecuali Kakak memberikan kode verifikasi yang masuk sekarang.",
     "mengaku_petugas;minta_otp;tekanan_waktu;ancaman"),
    ("cs_bank", "Pak, saya petugas bank. Kami perlu kode OTP Bapak untuk membatalkan transaksi lima juta yang tidak Bapak lakukan. Tolong kirimkan ke nomor ini.",
     "mengaku_petugas;minta_otp"),
    ("cs_bank", "Ibu, limit kartu kredit Ibu bisa kami naikkan hari ini juga. Syaratnya cukup sebutkan nomor kartu, CVV di belakang kartu, dan kode OTP.",
     "mengaku_petugas;minta_otp;minta_data_pribadi;iming_iming"),
    ("cs_bank", "Kak, password internet banking Kakak sudah kedaluwarsa. Sebutkan password lama dan kode token supaya kami aktifkan yang baru.",
     "mengaku_petugas;minta_otp"),
    ("cs_bank", "Bu, saya dari bang Mandiri ya. Barusan HP Ibu dapat SMS isinya angka, tolong sebutin ke saya biar rekening Ibu aman.",
     "mengaku_petugas;minta_otp"),
    ("cs_bank", "Pak, kami butuh kode verifikasi Bapak untuk sinkronisasi aplikasi. Kodenya enam digit, tolong dibacakan pelan-pelan ya Pak.",
     "mengaku_petugas;minta_otp"),
    ("undian", "Selamat Bu, Ibu pemenang hadiah mobil dari bank. Untuk proses pencairan, kami memerlukan kode OTP yang masuk ke ponsel Ibu, mohon dikirimkan ke kami.",
     "iming_iming;minta_otp;mengaku_petugas"),
    ("undian", "Pak, hadiah uang tunai sepuluh juta atas nama Bapak siap ditransfer. Kami tinggal butuh PIN dan kode verifikasi untuk validasi rekening penerima.",
     "iming_iming;minta_otp"),
    ("undian", "Halo Kak, nomor Kakak menang undian pulsa. Biar hadiahnya masuk, kirimkan kode yang barusan masuk lewat SMS ke nomor WhatsApp ini ya.",
     "iming_iming;minta_otp"),
    ("undian", "Ibu terpilih mendapat voucher belanja dua juta. Untuk aktivasi, sebutkan kode OTP dari dompet digital Ibu sekarang, sebelum hangus jam lima.",
     "iming_iming;minta_otp;tekanan_waktu"),
    ("kurir_apk", "Kak, saya kurir. Paketnya mau saya serahkan tapi sistem minta kode konfirmasi. Tolong sebutkan kode OTP yang masuk ke WhatsApp Kakak.",
     "mengaku_petugas;minta_otp"),
    ("kurir_apk", "Bu, ini dari ekspedisi. Untuk jadwal ulang pengiriman, Ibu akan menerima kode, tolong bacakan kode itu ke saya supaya paket bisa diantar.",
     "mengaku_petugas;minta_otp"),
    ("cs_bank", "Halo, ini customer service dompet digital. Saldo Kakak tertahan karena verifikasi gagal. Kirimkan kode OTP enam digit supaya saldonya kembali.",
     "mengaku_petugas;minta_otp"),
    ("petugas_resmi", "Pak, kami dari operator seluler. Kartu SIM Bapak akan diblokir karena registrasi belum lengkap. Sebutkan kode yang masuk barusan.",
     "mengaku_petugas;minta_otp;ancaman"),
    ("petugas_resmi", "Ibu, ini dari BPJS. Data Ibu perlu diperbarui hari ini. Mohon sebutkan nomor KTP, nama ibu kandung, dan kode OTP yang masuk.",
     "mengaku_petugas;minta_data_pribadi;minta_otp;tekanan_waktu"),
    ("cs_bank", "Kak cepat ya, ini darurat, ada yang mau bobol rekening Kakak. Kasih tau kode OTP-nya sekarang biar saya kunci akunnya dari sini.",
     "mengaku_petugas;minta_otp;tekanan_waktu"),
    ("cs_bank", "Pak, mohon maaf mengganggu. Kami dari bagian verifikasi nasabah prioritas. Kami ingin meminta PIN ATM Bapak untuk pencocokan data di sistem.",
     "mengaku_petugas;minta_otp"),
    ("lowongan_kerja", "Selamat, Kakak lolos seleksi kerja. Untuk pendaftaran akun gaji, kami perlu kode OTP dari bank Kakak. Tolong dikirimkan ke nomor HRD ini.",
     "iming_iming;minta_otp"),
]


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label", "modus", "modus_asli", "sumber", "group_id", "red_flags"])
        w.writeheader()
        for i, t in enumerate(HARD_NEGATIVES, 1):
            w.writerow(dict(text=t, label=0, modus="normal", modus_asli="normal_hard", sumber="hard_negative",
                            group_id=f"hardneg_{i:02d}", red_flags=""))
        for i, (m, t, fl) in enumerate(HARD_POSITIVES + DIRECT_REQUEST_POSITIVES, 1):
            w.writerow(dict(text=t, label=1, modus=m, modus_asli=m, sumber="hard_positive",
                            group_id=f"hardpos_{i:02d}", red_flags=fl))
    print(f"{len(HARD_NEGATIVES)} hard negative + {len(HARD_POSITIVES) + len(DIRECT_REQUEST_POSITIVES)} hard positive "
          f"-> {OUT}")


if __name__ == "__main__":
    main()

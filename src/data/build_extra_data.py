"""
Data tambahan yang ditulis tangan (oleh Claude), TANPA perlu API key.

Isi:
  - 49 skrip NORMAL (7 jenis x 7), termasuk "hard negative": CS bank asli yang justru
    mengingatkan jangan beri OTP, kurir asli, tagihan resmi, wawancara kerja asli, dst.
  - 40 skrip PENIPUAN untuk 5 modus yang belum ada di rekaman Anda:
    kurir_apk, keluarga_darurat, investasi, lowongan_kerja, petugas_resmi (8 per modus).

PENTING:
  - Ini data SINTETIS (sumber = "sintetis_claude"), bukan panggilan sungguhan dan bukan rekaman Anda.
  - Pakai hanya untuk TRAINING. Evaluasi (src/models/evaluate.py) selalu di data nyata Anda.
  - Nama modus normal mengikuti generate_synthetic.py (keluarga, teman, cs_bank_asli, ...).
  - Kolom red_flags memakai kosakata yang sama dengan data manual (+ "mengaku_kerabat").

Jalankan dari folder root project:
    python src/data/build_extra_data.py
Output: data/interim/extra_calls.csv
"""
import pandas as pd

OUTPUT = "data/interim/extra_calls.csv"

# (modus, text, red_flags)
SCAM = [
    # --- kurir_apk -------------------------------------------------------------------
    ("kurir_apk", "Halo Kak, saya dari ekspedisi. Paket Kakak tertahan karena alamat kurang jelas. Silakan buka file resi yang saya kirim lewat WhatsApp untuk melihat detailnya, nanti paketnya langsung kami antar.", "mengaku_petugas;link_mencurigakan"),
    ("kurir_apk", "Selamat siang, ini kurir paket. Ada paket atas nama Bapak yang belum bisa dikirim. Tolong pasang aplikasi cek resi dari tautan yang saya kirim, kalau tidak paket dikembalikan hari ini.", "mengaku_petugas;link_mencurigakan;tekanan_waktu"),
    ("kurir_apk", "Halo Bu, paket Ibu sudah sampai di gudang tapi ada selisih ongkos kirim lima belas ribu. Tolong transfer sekarang ke nomor yang saya kirim, kalau tidak paketnya kami retur.", "mengaku_petugas;biaya_di_muka;rekening_pribadi;tekanan_waktu"),
    ("kurir_apk", "Kak, saya driver dari jasa pengiriman. Foto resi paketnya ada di file undangan yang saya kirim, tolong diinstal dulu supaya bisa konfirmasi lokasi Kakak.", "mengaku_petugas;link_mencurigakan"),
    ("kurir_apk", "Selamat pagi, paket Anda berisi barang yang kena bea cukai. Anda harus bayar biaya tiga ratus ribu hari ini lewat link yang saya kirim, jika tidak paket kami musnahkan.", "mengaku_petugas;biaya_di_muka;link_mencurigakan;tekanan_waktu;ancaman"),
    ("kurir_apk", "Halo, ini kurir. Alamat Kakak tidak ketemu. Tolong klik tautan di pesan saya lalu masukkan nomor HP dan kode verifikasi yang masuk supaya sistem bisa melacak lokasi.", "mengaku_petugas;link_mencurigakan;minta_otp;minta_data_pribadi"),
    ("kurir_apk", "Pak, paket COD atas nama Bapak sudah di kantor pos tapi pembayarannya belum masuk. Mohon kirim dulu uangnya ke nomor saya, setelah itu kami antar ke rumah, cepat ya Pak sebelum jam lima.", "mengaku_petugas;biaya_di_muka;rekening_pribadi;tekanan_waktu"),
    ("kurir_apk", "Kak, saya dari kantor ekspedisi pusat, ada paket besar buat Kakak. Supaya bisa kami antar, tolong download aplikasi pelacak di link yang saya kirim, cuma sebentar kok Kak.", "mengaku_petugas;link_mencurigakan"),
    # --- keluarga_darurat ----------------------------------------------------------
    ("keluarga_darurat", "Halo Bu, ini teman anak Ibu. Dia baru saja kecelakaan dan sekarang di rumah sakit, harus segera bayar uang muka operasi. Tolong transfer sekarang ya Bu, jangan bilang siapa-siapa dulu.", "mengaku_kerabat;tekanan_waktu;transfer_mendesak;minta_rahasiakan"),
    ("keluarga_darurat", "Pah, ini aku. Nomor aku ganti, HP lama hilang. Aku lagi butuh transfer buat bayar sesuatu, urgent banget, tolong kirim dulu dua juta ya, nanti aku jelasin.", "mengaku_kerabat;transfer_mendesak;tekanan_waktu"),
    ("keluarga_darurat", "Selamat malam Pak, saya dari kepolisian. Putra Bapak ditahan karena kasus narkoba. Kalau mau dilepas malam ini, Bapak harus bayar uang jaminan lima juta, dan jangan hubungi siapa pun.", "mengaku_petugas;transfer_mendesak;tekanan_waktu;minta_rahasiakan"),
    ("keluarga_darurat", "Halo Tante, ini Doni temannya Rizal. Rizal lagi di UGD, tadi jatuh dari motor. Dokter minta biaya sekarang. Tante transfer aja dulu ke rekening saya, nanti Rizal ganti. Cepat ya Tante.", "mengaku_kerabat;transfer_mendesak;tekanan_waktu;rekening_pribadi"),
    ("keluarga_darurat", "Ma, ini Papa. Papa lagi ditahan di bandara, ada masalah dokumen. Cepat kirim uang tiga juta ke rekening yang Papa kirim, jangan kasih tahu kakak dan adik-adik.", "mengaku_kerabat;transfer_mendesak;minta_rahasiakan;tekanan_waktu;rekening_pribadi"),
    ("keluarga_darurat", "Halo Om, ini aku keponakan Om. Aku lagi di luar kota dompetku dicopet. Tolong transfer sejuta dulu buat ongkos pulang, plis jangan kasih tahu Mama ya Om.", "mengaku_kerabat;transfer_mendesak;minta_rahasiakan"),
    ("keluarga_darurat", "Selamat siang Bu, saya dari rumah sakit. Suami Ibu kecelakaan dan harus segera dioperasi. Ibu transfer biaya awal sekarang juga ke rekening ini supaya langsung ditangani.", "mengaku_petugas;transfer_mendesak;tekanan_waktu;rekening_pribadi"),
    ("keluarga_darurat", "Dek, ini Kakak. Kakak lagi bermasalah sama polisi, jangan bilang Mama. Tolong transfer dulu satu setengah juta sekarang, nanti Kakak balikin pas sampai rumah.", "mengaku_kerabat;minta_rahasiakan;transfer_mendesak;tekanan_waktu"),
    # --- investasi -------------------------------------------------------------------
    ("investasi", "Selamat siang Pak, kami menawarkan investasi emas digital dengan keuntungan pasti dua puluh persen per minggu tanpa risiko. Kuota tinggal tiga orang, setor minimal lima juta hari ini.", "iming_iming;tekanan_waktu;transfer_mendesak"),
    ("investasi", "Halo Bu, Ibu kami undang ke program investasi kripto khusus. Modal sepuluh juta jadi tiga puluh juta dalam sebulan, dijamin. Yang daftar hari ini dapat bonus, ayo setor sekarang ya Bu.", "iming_iming;tekanan_waktu;transfer_mendesak"),
    ("investasi", "Kak, saya dari tim analis. Saham ini pasti naik dua kali lipat minggu depan. Kakak transfer dulu dana ke rekening pribadi saya, nanti saya yang kelola. Jangan sampai ketinggalan ya.", "iming_iming;rekening_pribadi;tekanan_waktu;transfer_mendesak"),
    ("investasi", "Pak, ini peluang langka. Setor satu juta, tiap hari Bapak dapat seratus ribu tanpa kerja apa-apa. Sudah banyak yang berhasil. Tapi pendaftaran ditutup malam ini, segera transfer.", "iming_iming;tekanan_waktu;transfer_mendesak"),
    ("investasi", "Selamat pagi Bu, kami mengelola dana bersama dengan bagi hasil tetap tiga puluh persen sebulan, tanpa risiko rugi. Ibu cukup kirim modal awal dan kami yang bekerja. Slot terbatas, Bu.", "iming_iming;tekanan_waktu"),
    ("investasi", "Halo, saya mentor trading. Ikut grup VIP saya, bayar biaya gabung dua juta di depan, dijamin Anda profit tiap hari. Kalau tidak hari ini harganya naik dua kali lipat.", "iming_iming;biaya_di_muka;tekanan_waktu"),
    ("investasi", "Pak, ada investasi properti dengan untung pasti dua kali lipat dalam tiga bulan. Bapak harus transfer uang muka malam ini ke rekening atas nama pribadi, rahasiakan dari orang lain supaya tidak rebutan ya Pak.", "iming_iming;transfer_mendesak;rekening_pribadi;minta_rahasiakan;tekanan_waktu"),
    ("investasi", "Kak, member lama kami sudah untung puluhan juta. Kakak tinggal deposit lima ratus ribu lewat link ini, tarik dana kapan saja, dijamin cair. Daftar sekarang sebelum promonya habis.", "iming_iming;link_mencurigakan;tekanan_waktu"),
    # --- lowongan_kerja ----------------------------------------------------------------
    ("lowongan_kerja", "Selamat siang, Anda lolos seleksi lowongan admin online dengan gaji delapan juta per bulan. Untuk lanjut, Anda harus transfer biaya pendaftaran dan seragam dua ratus ribu hari ini.", "iming_iming;biaya_di_muka;tekanan_waktu"),
    ("lowongan_kerja", "Halo Kak, kami butuh tim penilai produk dari rumah, gaji harian tiga ratus ribu, tanpa pengalaman. Cukup bayar biaya pelatihan lima ratus ribu dulu, nanti dikembalikan setelah kerja.", "iming_iming;biaya_di_muka"),
    ("lowongan_kerja", "Selamat pagi Bu, Ibu diterima kerja di perusahaan kami, gaji besar tanpa tes. Mohon kirim foto KTP, nomor rekening, dan transfer biaya administrasi tiga ratus ribu supaya kontrak diproses.", "iming_iming;biaya_di_muka;minta_data_pribadi"),
    ("lowongan_kerja", "Halo, kami buka lowongan kerja luar negeri, gaji sepuluh juta, berangkat bulan depan. Untuk amankan kursi, bayar uang muka tiga juta ke rekening saya sekarang, tinggal dua slot.", "iming_iming;biaya_di_muka;rekening_pribadi;tekanan_waktu"),
    ("lowongan_kerja", "Kak, kerja sampingan cuma like dan subscribe, bayaran seratus ribu per tugas. Tapi harus setor deposit dulu lima ratus ribu supaya akun tugasnya aktif, nanti kami kembalikan.", "iming_iming;biaya_di_muka"),
    ("lowongan_kerja", "Selamat siang Pak, Bapak terpilih jadi karyawan tetap, gaji dua belas juta. Bapak cukup bayar biaya medical check up dan seragam dulu dua juta lewat transfer, besok langsung mulai kerja.", "iming_iming;biaya_di_muka;tekanan_waktu"),
    ("lowongan_kerja", "Halo, saya HRD perusahaan besar. CV Anda menarik, gaji lima belas juta. Wawancara lewat chat saja, tolong kirim data KTP dan KK serta bayar biaya pendaftaran seratus lima puluh ribu hari ini.", "iming_iming;mengaku_petugas;minta_data_pribadi;biaya_di_muka;tekanan_waktu"),
    ("lowongan_kerja", "Kak, mau kerja dari rumah? Cuma modal HP, penghasilan lima juta seminggu. Syaratnya beli paket starter dulu seharga tiga ratus ribu. Daftar sekarang karena kuota hampir penuh.", "iming_iming;biaya_di_muka;tekanan_waktu"),
    # --- petugas_resmi -----------------------------------------------------------------
    ("petugas_resmi", "Selamat siang Pak, saya dari kantor pajak. Bapak terindikasi menunggak pajak penghasilan. Kalau tidak bayar denda dua juta hari ini, rekening Bapak kami blokir.", "mengaku_petugas;denda_tidak_wajar;tekanan_waktu;ancaman;transfer_mendesak"),
    ("petugas_resmi", "Halo Bu, saya dari BPJS. Kartu Ibu akan dinonaktifkan. Untuk mengaktifkan kembali mohon sebutkan nomor KTP, tanggal lahir, dan kode verifikasi yang masuk ke ponsel Ibu sekarang.", "mengaku_petugas;minta_data_pribadi;minta_otp;tekanan_waktu"),
    ("petugas_resmi", "Selamat malam, kami dari kepolisian. Nomor Anda terlibat kasus penipuan. Untuk membersihkan nama, Anda harus transfer uang jaminan ke rekening penyidik dan jangan memberi tahu siapa pun.", "mengaku_petugas;ancaman;transfer_mendesak;rekening_pribadi;minta_rahasiakan"),
    ("petugas_resmi", "Pak, saya dari kejaksaan, ada surat panggilan atas nama Bapak. Bapak bisa menghindari sidang kalau membayar denda administrasi satu juta lima ratus ribu sekarang juga.", "mengaku_petugas;denda_tidak_wajar;transfer_mendesak;tekanan_waktu"),
    ("petugas_resmi", "Halo, saya petugas imigrasi. Paspor Anda terblokir. Segera kirim foto paspor dan KTP, serta bayar biaya normalisasi satu juta, atau Anda tidak bisa bepergian dan terkena sanksi.", "mengaku_petugas;minta_data_pribadi;biaya_di_muka;ancaman;tekanan_waktu"),
    ("petugas_resmi", "Selamat pagi Bu, kami dari dinas kependudukan. Data Ibu bermasalah dan akan dihapus dari sistem. Tolong sebutkan nomor KK dan data lengkap Ibu sekarang, kalau tidak Ibu tidak bisa mengurus dokumen apa pun.", "mengaku_petugas;minta_data_pribadi;ancaman;tekanan_waktu"),
    ("petugas_resmi", "Pak, kami dari badan narkotika. Paket atas nama Bapak berisi barang terlarang. Kasus ini bisa selesai kalau Bapak setor uang damai sekarang. Jangan beritahu keluarga, ini rahasia penyidikan.", "mengaku_petugas;ancaman;transfer_mendesak;minta_rahasiakan;tekanan_waktu"),
    ("petugas_resmi", "Halo Pak, saya dari kantor pajak pusat. Ada kelebihan bayar pajak yang bisa dikembalikan ke Bapak. Mohon sebutkan nomor rekening dan kode OTP supaya dana bisa kami transfer sekarang.", "mengaku_petugas;iming_iming;minta_otp;minta_data_pribadi"),
]

NORMAL = [
    # --- keluarga -----------------------------------------------------------------------
    ("keluarga", "Halo Ma, aku udah sampai kos. Tadi macet banget di tol. Mama udah makan belum? Minggu depan aku pulang ya, mau dibawain apa?"),
    ("keluarga", "Pah, nanti pulang kantor tolong mampir beli gas elpiji ya, yang tiga kilo. Uangnya Mama transfer lewat aplikasi nanti malam ya."),
    ("keluarga", "Halo Dek, Kakak lagi di jalan mau jemput kamu. Tunggu di depan sekolah aja ya, jangan ke mana-mana. Sepuluh menit lagi sampai."),
    ("keluarga", "Bu, ini Rudi. Besok Ibu jadi ke dokter kan? Aku antar jam delapan. Nanti kita sarapan dulu di warung dekat rumah."),
    ("keluarga", "Halo Nak, Bapak mau tanya, kamu sudah bayar uang kuliah semester ini belum? Kalau belum bilang ya, nanti Bapak kirim lewat bank hari Jumat."),
    ("keluarga", "Eh Mbak, Ibu titip pesan, lebaran nanti kita kumpul di rumah Nenek ya. Jangan lupa kabari Mas Anto juga."),
    ("keluarga", "Halo Om, selamat ulang tahun ya! Maaf baru telepon, kemarin sibuk sekali. Semoga sehat terus dan rezekinya lancar."),
    # --- teman --------------------------------------------------------------------------
    ("teman", "Woi, jadi nggak nonton nanti malam? Gue udah beli tiketnya dua, tinggal lo transfer separuh aja nanti kalau udah sampai rumah."),
    ("teman", "Halo Sa, kamu udah ngerjain tugas basis data belum? Aku masih bingung bagian normalisasinya. Nanti sore bisa belajar bareng nggak?"),
    ("teman", "Eh bro, motor lo masih di bengkel? Kalau iya gue jemput deh besok pagi, kita barengan ke kampus."),
    ("teman", "Hai Put, minggu depan reuni SMA jadi di kafe yang lama ya. Uang patungannya seratus ribu per orang, bayarnya nanti aja pas ketemu."),
    ("teman", "Halo Gi, lagi di mana? Anak-anak pada ngumpul di rumah Beni nih, lo ikut nggak? Bawa gitar ya sekalian."),
    ("teman", "Mbak Tia, makasih ya kemarin udah dipinjemin catatan kuliah. Nanti aku balikin hari Senin. Oh iya, kamu mau titip sesuatu dari kantin?"),
    ("teman", "Hei, besok jadi naik gunung nggak? Cuaca katanya cerah. Gue udah siapin tenda, lo bawa makanan aja ya."),
    # --- cs_bank_asli (hard negative) ----------------------------------------------
    ("cs_bank_asli", "Selamat siang Bapak, dengan Rani dari layanan nasabah Bank Cakrawala. Terkait keluhan Bapak soal kartu yang tertelan di ATM, kartu sedang kami proses. Kami ingatkan, jangan berikan PIN atau OTP kepada siapa pun, termasuk kepada kami."),
    ("cs_bank_asli", "Halo Ibu, kami dari bank menindaklanjuti pengaduan Ibu tentang biaya admin. Sudah kami koreksi dan dananya akan kembali ke rekening dalam tiga hari kerja. Tidak ada yang perlu Ibu lakukan, ya Bu."),
    ("cs_bank_asli", "Selamat pagi Pak, kami dari layanan pelanggan Bank Mentari. Kami mengonfirmasi pengajuan perubahan data Bapak lewat cabang kemarin. Untuk keamanan, kami tidak akan meminta OTP atau PIN lewat telepon."),
    ("cs_bank_asli", "Selamat sore, saya dari Bank Pelita, hanya menginformasikan bahwa aplikasi mobile banking akan diperbarui. Silakan unduh pembaruan lewat toko aplikasi resmi di ponsel Bapak kalau berkenan."),
    ("cs_bank_asli", "Halo Bu, ini bank, Ibu tadi menghubungi kami soal transaksi yang tidak dikenali. Laporan Ibu sudah kami catat dan kartu sudah diblokir sementara. Ibu bisa ambil kartu baru di cabang terdekat membawa KTP."),
    ("cs_bank_asli", "Selamat siang Pak, kami dari tim kartu kredit. Pengajuan limit Bapak sudah disetujui. Informasi lengkap bisa Bapak lihat di aplikasi resmi, dan ingat jangan bagikan kode verifikasi ke siapa pun."),
    ("cs_bank_asli", "Halo Bapak, saya dari bank, menanggapi permintaan Bapak ke kami kemarin. Buku tabungan baru bisa diambil di cabang mulai besok. Kalau butuh bantuan lain Bapak boleh menelepon nomor resmi di kartu."),
    # --- kurir_asli (hard negative) ------------------------------------------------
    ("kurir_asli", "Halo Kak, kurir dari ekspedisi cepat. Paket Kakak sudah di depan rumah, tolong keluar sebentar ya, atau saya titipkan ke satpam?"),
    ("kurir_asli", "Selamat siang Pak, saya mau antar paket atas nama Bapak ke alamat di Jalan Melati nomor dua belas. Betul di situ ya Pak? Saya sampai sekitar sepuluh menit lagi."),
    ("kurir_asli", "Halo Bu, paket Ibu tadi nggak ada orang di rumah. Mau saya antar ulang sore ini atau besok pagi? Kabari saja ya Bu."),
    ("kurir_asli", "Kak, saya driver pengantar makanan. Pesanan Kakak sudah sampai di lobi apartemen. Boleh turun ambil ya Kak, atau saya naik ke lantai berapa?"),
    ("kurir_asli", "Selamat pagi, ini dari kantor pos. Ada surat tercatat untuk Bapak. Bapak bisa ambil di kantor kami dengan membawa KTP, atau kami antar besok kalau Bapak ada di rumah."),
    ("kurir_asli", "Halo Mbak, paket COD atas nama Mbak totalnya seratus dua puluh ribu sesuai di aplikasi. Bayarnya langsung ke saya waktu paket diterima ya, Mbak."),
    ("kurir_asli", "Kak, saya kurir. Alamatnya agak masuk gang ya, patokannya apa? Saya sudah di depan warung biru, lanjut lurus atau belok?"),
    # --- kantor -----------------------------------------------------------------------
    ("kantor", "Selamat pagi Pak Budi, saya mau konfirmasi rapat evaluasi proyek hari Kamis jam sepuluh di ruang tiga. Bahan presentasinya tolong dikirim lewat email paling lambat Rabu sore ya."),
    ("kantor", "Halo Mbak, laporan bulanan sudah saya terima, tapi ada selisih di bagian pengeluaran. Nanti kita cek bareng habis makan siang, bisa?"),
    ("kantor", "Eh Mas, klien minta jadwal presentasi dimajukan ke Senin. Tim kita sanggup nggak? Kalau nggak, aku coba negosiasi."),
    ("kantor", "Selamat siang Bu Sari, ini dari bagian keuangan. Reimburse perjalanan dinas Ibu sudah diproses dan akan masuk ke rekening gaji Ibu minggu ini."),
    ("kantor", "Halo, deadline desain jadi tanggal lima belas ya, bukan dua puluh. Maaf mendadak, tapi klien memang minta begitu. Kabari kalau ada kendala."),
    ("kantor", "Pak, saya sudah sampai di kantor klien, tapi ruang rapatnya masih dipakai. Saya tunggu di lobi dulu ya, nanti kabari kalau sudah bisa masuk."),
    ("kantor", "Selamat sore, saya Dina dari tim rekrutmen. Wawancara Bapak dijadwalkan Rabu jam dua siang secara daring. Link rapat akan kami kirim lewat email resmi perusahaan, tidak ada biaya apa pun."),
    # --- toko_layanan -----------------------------------------------------------------
    ("toko_layanan", "Halo, bengkel Jaya Motor ya? Saya mau servis motor besok pagi, kira-kira antre nggak? Sekalian tanya ganti oli berapa biayanya."),
    ("toko_layanan", "Selamat malam, saya mau reservasi meja untuk enam orang hari Sabtu jam tujuh malam atas nama Pak Hendra, bisa ya?"),
    ("toko_layanan", "Halo, apotek Sehat ya? Obat yang saya pesan kemarin sudah bisa diambil belum? Kalau sudah saya mampir sebelum tutup."),
    ("toko_layanan", "Selamat siang, saya mau tanya, laundry sepatu bisa selesai berapa hari? Terus apakah ada antar jemput ke perumahan Griya Asri?"),
    ("toko_layanan", "Halo Kak, ini salon Cantik. Kami mengonfirmasi jadwal potong rambut Kakak besok jam tiga sore. Kalau mau diubah, kabari kami ya."),
    ("toko_layanan", "Halo, toko bangunan ya? Saya mau pesan semen dua puluh sak dan cat tembok. Bisa diantar ke rumah? Bayarnya nanti waktu barang sampai."),
    ("toko_layanan", "Selamat pagi, kami dari dealer. Motor Bapak sudah selesai diservis dan bisa diambil hari ini sampai jam lima sore. Pembayaran di kasir saja ya Pak."),
    # --- tagihan_resmi (hard negative) -------------------------------------------------
    ("tagihan_resmi", "Selamat siang Bapak, kami mengingatkan tagihan listrik bulan ini sebesar tiga ratus dua puluh ribu rupiah jatuh tempo tanggal dua puluh. Pembayaran bisa lewat aplikasi resmi atau loket terdekat."),
    ("tagihan_resmi", "Halo Bu, kami dari penyedia air minum. Tagihan bulan ini belum tercatat. Mungkin Ibu lupa, silakan dibayar lewat kanal resmi kami. Kalau sudah bayar abaikan telepon ini ya."),
    ("tagihan_resmi", "Selamat pagi Pak, kami dari perusahaan pembiayaan. Cicilan motor Bapak jatuh tempo lusa. Silakan bayar lewat minimarket atau aplikasi resmi. Kalau ada kesulitan, Bapak bisa mengajukan keringanan di kantor kami."),
    ("tagihan_resmi", "Halo Kak, ini dari penyedia internet. Tagihan bulan ini sudah terbit di aplikasi. Total dua ratus sembilan puluh sembilan ribu, jatuh tempo tanggal lima. Terima kasih."),
    ("tagihan_resmi", "Selamat siang Bu, kami dari sekolah. Pembayaran SPP bulan ini bisa dilakukan lewat virtual account yang tertera di surat edaran. Mohon maaf kalau ada keterlambatan, bisa dibicarakan dengan bagian tata usaha."),
    ("tagihan_resmi", "Selamat sore Pak, kami dari asuransi. Premi Bapak jatuh tempo akhir bulan. Pembayaran bisa dengan autodebet atau lewat kantor cabang. Terima kasih atas kepercayaan Bapak."),
    ("tagihan_resmi", "Halo Bu, kami dari layanan kartu kredit. Tagihan Ibu bulan ini sudah bisa dilihat di aplikasi. Pembayaran minimum tanggal dua puluh lima. Kami tidak pernah meminta transfer ke rekening pribadi."),
]


def build() -> pd.DataFrame:
    rows, counter = [], {}
    for modus, text, flags in SCAM:
        counter[modus] = counter.get(modus, 0) + 1
        rows.append(dict(text=text, label=1, modus=modus, modus_asli=modus, sumber="sintetis_claude",
                         group_id=f"extra_{modus}_{counter[modus]:02d}", red_flags=flags))
    for modus_asli, text in NORMAL:
        counter[modus_asli] = counter.get(modus_asli, 0) + 1
        rows.append(dict(text=text, label=0, modus="normal", modus_asli=modus_asli, sumber="sintetis_claude",
                         group_id=f"extra_{modus_asli}_{counter[modus_asli]:02d}", red_flags=""))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build()
    assert df["text"].is_unique, "ada teks duplikat"
    df.to_csv(OUTPUT, index=False)
    print(len(df), "baris ->", OUTPUT)
    print(df.groupby(["label", "modus_asli"]).size())

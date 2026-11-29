# PRA-REGISTRASI PUTARAN 62 (referensi acak berimbang era di bawah nesting ketat; ditulis SEBELUM menghitung; 2026-11-29)

Status analisis: **lanjutan** (sesudah putaran 3--61 diketahui). Perintah pemilik 2026-11-29 pada telaah naskah versi Neuroscience Informatics, prioritas 3, analisis A ("iyaa sudah kerjakan A"). Pada 2026-11-20 pemilik memilih tidak menjalankan referensi acak seimbang era (PRAREGISTRASI_putaran61.md, status); kini analisis itu diperintahkan.

## 0. Yang SUDAH dilihat sebelum dokumen ini ditulis

1. Putaran 61, mode ketat (H1, 100 replikasi, benih 29100+r, AUC gabungan): C1 50.6, V0 55.0, VR 52.3, V4 50.2; V0 − C1 +4.33 poin (95% CI +3.84 sampai +4.82, R2 "kebocoran"); V0 − VR +2.65 (+2.36 sampai +2.94); VR − C1 +1.68 (R2 "tidak pasti").
2. Diagnostik desain putaran 56 (lipatan luar): referensi V0 memuat 3--6 pasien di era terkecil (rerata 4.8) dengan leverage maksimum 0.205--0.361 (rerata 0.248); referensi VR memuat 7--15 (rerata 10.9) dengan leverage maksimum 0.129--0.232 (rerata 0.165).
3. Putaran 55 (simulasi): desain cermin (sel era jarang dipindah ke kasus) bocor +6.1 poin, 0.8 poin lebih kecil daripada desain jarang (p Holm 0.11).
4. Hitungan pasien per era × label (kontrol/epilepsi): ≤2009 6/25, 2010 16/16, 2011 22/20, 2012 24/24, 2013 32/15. Pencocokan era layak di semua 50 lipatan luar dan 250 lipatan dalam (jumlah kontrol latih per era tidak pernah melebihi jumlah pasien latih di era itu; di sebagian lipatan dalam era terkecil berisi 0 kontrol).
5. **Tidak ada** AUC referensi berimbang era yang pernah dihitung atau dilihat.

## 1. Pertanyaan

Di putaran 61, referensi kontrol (V0) melebihi referensi acak berukuran sama (VR) sebesar +2.65 poin. Kontras itu juga memuat perbedaan komposisi era: referensi kontrol menutup sel era terkecil dengan lebih sedikit pasien dan memiliki leverage maksimum lebih tinggi. Apakah kelebihan V0 atas referensi acak bertahan bila komposisi era referensi acak disamakan persis dengan komposisi era kontrol latih, sehingga yang tersisa hanya seleksi menurut label (ditambah perbedaan usia dan jenis kelamin yang tidak dicocokkan)?

## 2. Metode

Data, pengacakan, lipatan luar, model, dan nesting identik dengan putaran 61 mode ketat (H1: `round28_analisis.shuffle_cols` pada BP, kelompok semua pasien, benih `29100 + r`, r = 0..99; 50 lipatan kanonik; regresi logistik L2 berbobot kelas seimbang, C dari `evalkit.CS`; tanpa usia/jenis kelamin di masukan; penyesuaian `round29.fit_norm` dengan desain `D_I2`; CV dalam StratifiedKFold(5) tanpa acak; referensi dan scaler dipasang ulang dari pasien latih-dalam; model akhir dengan referensi luar dan scaler luar).

**Varian baru VE (referensi acak berimbang era):** di setiap himpunan pemasangan (pasien latih luar untuk model akhir; pasien latih-dalam di tiap lipatan dalam), referensi = subset acak pasien himpunan itu, **tanpa memandang label**, dengan jumlah per era sama persis dengan jumlah kontrol per era di himpunan yang sama. Pengambilan per era tanpa pengembalian dari semua pasien era itu (kedua kelas), urutan era tetap (urutan leksikografis label era). Benih: `62000 + 10·lipatan + k` untuk lipatan dalam k, `62500 + lipatan` untuk referensi luar; tetap di semua replikasi (seperti VR).

**Varian pembanding** C1, V0, VR dihitung ulang dengan kode yang sama (mode ketat, benih VR putaran 61) agar semua kontras berpasangan pada permutasi dan lipatan yang sama.

**Pemeriksaan sebelum run (`--check`):** (a) replikasi 0 mode ketat mereproduksi AUC gabungan C1, V0, VR putaran 61 (`hasil61/replikasi_ketat.csv`; |selisih| < 1e-9, atau < 0.005 dan dilaporkan); (b) di 3 lipatan luar (0, 13, 49) dan semua lipatan dalamnya, referensi VE: ukuran sama dengan jumlah kontrol himpunan itu, hitungan per era identik dengan kontrol, subset himpunan itu, tidak memuat pasien validasi dalam atau uji luar, memuat kedua kelas bila ukurannya ≥ 10; (c) AUC VE tidak dicetak.

**Diagnostik desain (deskriptif, per lipatan luar, untuk V0, VR, VE):** ukuran, jumlah pasien di era terkecil, leverage maksimum desain referensi (diagonal matriks topi, seperti putaran 56), fraksi epilepsi, rerata usia, fraksi laki-laki.

## 3. Titik akhir

**Kontras utama (satu, dibekukan):** V0 − VE (AUC gabungan, mode ketat), berpasangan atas 100 replikasi; uji t satu sampel dua sisi dan 95% CI (Monte Carlo, bersyarat pada 200 pasien yang sama).

**Dilaporkan (deskriptif, 95% CI berpasangan atas replikasi):** VE − C1 dengan keputusan R2; VE − VR; AUC gabungan dan per lipatan VE dengan keputusan R1; ulang kontras putaran 61 (V0 − C1, V0 − VR, VR − C1) sebagai pemeriksaan reproduksi; ringkasan diagnostik desain; sebaran C terpilih.

**Prediksi (ditulis sebelum run):** V0 − VE > 0 dengan 95% CI tidak memuat 0; |VE − VR| < 1 poin.

## 4. Tafsir yang ditetapkan sebelumnya

(a) **CI V0 − VE seluruhnya di atas 0:** kelebihan referensi kontrol atas referensi acak bertahan setelah komposisi era disamakan. Naskah: Hasil 4.3 melaporkan VE; kalimat bahwa cakupan sel era terkecil dan leverage "remain confounded with control selection" diganti dengan hasil VE; klaim (ii) tetap, dengan sisa perancu usia dan jenis kelamin disebut.

(b) **CI V0 − VE memuat 0 atau seluruhnya di bawah 0:** kelebihan referensi kontrol atas referensi acak tidak dapat dibedakan dari efek komposisi era. Naskah: atribusi ke seleksi menurut label dicabut di Hasil 4.3, Pembahasan 5.1, dan Kesimpulan; hasil VR (kontrol melebihi referensi acak berukuran sama) tetap dilaporkan apa adanya, ditambah bahwa referensi acak berimbang era bocor setara.

Hasil dilaporkan di suplemen (bagian baru) dan di Hasil 4.3 serta Tabel 2 (baris VE pada blok nesting ketat), apa pun arahnya. Angka lain tidak diubah.

## 5. Batas

Hanya era yang dicocokkan (usia dan jenis kelamin tidak); satu arsip; satu representasi (I2, kolom diacak); satu pengklasifikasi linear; satu set benih referensi per lipatan; lipatan dalam tidak diacak.

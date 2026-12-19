# Prediksi Kategori ISPU Hari Berikutnya di DKI Jakarta dengan Random Forest

Repositori ini berisi kode skripsi **"Evaluasi Kinerja Random Forest Berbasis Grid Search Cross-Validation untuk Klasifikasi Kategori ISPU Hari Berikutnya di DKI Jakarta"**.

- Penulis: Ahmad Rafi Kannajmi (NIM 333722031)
- Program Studi Informatika, Fakultas Teknik, Universitas Sultan Ageng Tirtayasa

> **[TANDAI: opsional]** Tempel badge atau tautan di sini kalau ada, misalnya tautan skripsi, tautan demo dashboard, atau lisensi.

---

## Latar Belakang Singkat

Informasi Indeks Standar Pencemar Udara (ISPU) harian hanya menggambarkan kondisi udara yang sudah terukur pada hari berjalan. Penelitian ini memprediksi **kategori ISPU hari berikutnya (H+1)** dari data tiga hari sebelumnya. Kategori ISPU cenderung bertahan dari hari ke hari dan sebarannya sangat timpang (kategori Sedang mendominasi), sehingga model baru hanya layak dinilai bila mampu mengungguli pembanding sederhana, yaitu **baseline persistence** (kategori besok dianggap sama dengan kategori hari ini).

Yang diuji:

1. Random Forest default, Random Forest hasil Grid Search Cross-Validation, dan baseline persistence.
2. Stabilitas kinerja antar-lipatan validasi berurutan dan antar-random seed.
3. Pengaruh penanganan ketimpangan kelas dengan `class_weight` dan SMOTENC, terutama pada kelas Tidak Sehat.

## Data

- Sumber: portal [Satu Data Jakarta](https://satudata.jakarta.go.id), data sekunder ISPU harian dari lima Stasiun Pemantauan Kualitas Udara (DKI1 sampai DKI5).
- Periode: Januari 2021 sampai November 2025.
- Parameter: PM10, PM2.5, SO2, CO, O3, dan NO2 dalam bentuk **sub-indeks ISPU** (bukan konsentrasi mentah), ditambah nilai `max`. Parameter HC tidak tersedia pada data.
- Kelas: Baik, Sedang, Tidak Sehat (kategori Sangat Tidak Sehat, hanya empat kejadian, digabung ke Tidak Sehat).
- Fitur: 24 fitur lag (8 variabel dikali lag 1 sampai 3 hari). Target: kategori hari D, dengan hari acuan D-1.
- Pembagian kronologis: data latih 2021 sampai 2024 (4.579 baris), data uji Januari sampai November 2025 (1.511 baris, 1.498 baris dipakai untuk evaluasi bersama persistence).

## Alur Penelitian

> **[TANDAI: TEMPEL GAMBAR]** Gambar 3.4 "Arsitektur Alur Data ke Model" (berkas `Gambar_3.4_Arsitektur_Alur_Data_ke_Model.png`).
> Contoh sintaks: `![Arsitektur Alur Data ke Model](docs/gambar_3_4_arsitektur_model.png)`

Ringkasan skenario:

| Skenario | Keterangan |
|---|---|
| 1 | Baseline persistence (dan baseline kelas mayoritas) |
| 2 | Random Forest default |
| 3 | Random Forest + Grid Search CV (720 kombinasi, TimeSeriesSplit 5 lipatan) |
| 4a | Skenario 2 dan 3 + `class_weight` |
| 4b | Skenario 3 + SMOTENC (dalam pipeline imbalanced-learn, hanya pada data latih tiap lipatan) |

Setiap model dijalankan pada lima random seed (0 sampai 4). Seed 42 dipakai untuk model yang disimpan dan ditampilkan di dashboard.

## Hasil Utama

Rata-rata lima seed pada data uji 2025:

| Model | Accuracy | F1-weighted | F1-macro | Recall Tidak Sehat |
|---|---|---|---|---|
| Persistence | 0,7423 | 0,7426 | 0,6076 | 0,3935 |
| RF default | 0,7543 | 0,7199 | 0,5091 | 0,0903 |
| RF Grid Search | 0,7593 | 0,7218 | 0,5069 | 0,0852 |
| RF GS + class_weight (F1-weighted) | 0,7354 | 0,7318 | 0,5875 | 0,2671 |
| RF GS + SMOTENC (F1-weighted) | 0,6792 | 0,6896 | 0,5635 | 0,3574 |

Temuan pokok:

- Grid Search belum memberikan peningkatan kinerja yang berarti dibanding parameter default.
- Tidak ada varian Random Forest yang melampaui persistence pada F1-weighted maupun F1-macro.
- `class_weight` dan SMOTENC menaikkan recall kelas Tidak Sehat, dengan keseimbangan precision dan recall yang lebih baik pada `class_weight`.
- Variasi antar-lipatan validasi jauh lebih besar daripada variasi antar-seed.
- Analisis per kelas dan per stasiun (notebook 08) menunjukkan persistence unggul terutama pada kelas Tidak Sehat. Random Forest unggul jelas hanya pada stasiun DKI3 yang didominasi kelas Sedang.

Temuan ini berlaku pada data, periode, fitur, dan konfigurasi pengujian yang digunakan.

## Struktur Folder

```
Skripsi/
├── Notebook/    # notebook 01 sampai 08 (dijalankan berurutan)
├── Data/        # data mentah, data bersih, dan hasil eksperimen (CSV, JSON)
├── Model/       # model terlatih (.joblib)
├── Gambar/      # grafik keluaran notebook
└── Dashboard/
    ├── app.py          # dashboard versi standar
    ├── appPlus.py      # dashboard versi Plus (ada fitur prediksi data baru)
    ├── requirements.txt
    └── .streamlit/config.toml
```

> **[TANDAI: CEK]** Sesuaikan pohon folder di atas dengan isi repositori yang benar-benar di-push. Nama `appPlus.py` kutulis sesuai penyebutanmu, ganti kalau nama berkasnya berbeda.
> **[TANDAI: KEPUTUSAN]** Putuskan apakah folder `Data/` dan `Model/` ikut di-push. Batas GitHub adalah 100 MB per berkas, dan berkas `.joblib` Random Forest bisa besar. Kalau tidak ikut, tulis di bawah cara membuatnya (jalankan notebook 01 sampai 07).

## Notebook

| No | Notebook | Isi |
|---|---|---|
| 01 | Pengumpulan dan EDA | Gabung tiga berkas mentah, eksplorasi data |
| 02 | Preprocessing | Kalender harian, forward fill maksimal 2 hari, fitur lag, pembagian kronologis |
| 03 | Skenario 1 Persistence | Baseline persistence dan kelas mayoritas |
| 04 | Skenario 2 RF Default | Random Forest parameter bawaan |
| 05 | Skenario 3 RF Grid Search | Grid Search CV dengan TimeSeriesSplit |
| 06a | Skenario 4a class_weight | Pembobotan kelas |
| 06b | Skenario 4b SMOTENC | Oversampling dalam pipeline |
| 07 | Perbandingan dan Evaluasi Akhir | Tabel perbandingan, stabilitas, pemilihan model dashboard |
| 08 | Analisis Per Kelas dan Per Stasiun | Analisis lima seed per kelas dan per stasiun |

Urutan menjalankan: 01, 02, 03, 04, 05, 06a, 06b, 07, lalu 08.

## Instalasi

Disarankan Python 3.10 atau lebih baru.

```bash
git clone <URL-REPOSITORI>
cd <NAMA-REPOSITORI>
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r Dashboard/requirements.txt
```

> **[TANDAI: ISI]** Ganti `<URL-REPOSITORI>` dan `<NAMA-REPOSITORI>` setelah repositori dibuat.

---

## Dashboard

Dashboard dibuat dengan Streamlit dan tersedia dalam **dua versi yang dipisah**. Keduanya menampilkan hasil evaluasi pada data historis (data uji Januari sampai November 2025). Bukan prakiraan kualitas udara resmi.

Jalankan dari folder `Dashboard`:

```bash
# Versi standar
streamlit run app.py

# Versi Plus
streamlit run appPlus.py
```

### Versi standar (`app.py`)

Tidak memiliki fitur prediksi manual. Terdiri dari tiga halaman:

| Halaman | Isi |
|---|---|
| Beranda | Peta interaktif lima stasiun, kategori hari acuan, hasil prediksi H+1 dibanding kategori sebenarnya, dan probabilitas per kelas |
| Evaluasi model | Perbandingan kinerja semua model termasuk persistence, stabilitas (antar-seed dan antar-lipatan), matriks konfusi per stasiun, dan feature importance |
| Info ISPU dan kesehatan | Kategori ISPU beserta anjuran kesehatan berdasarkan Permen LHK Nomor 14 Tahun 2020 |

Halaman Beranda dan Evaluasi model membaca prediksi yang sudah tersimpan (seed 42). Berkas `.joblib` dipakai untuk feature importance.

> **[TANDAI: TEMPEL GAMBAR]** Tangkapan layar halaman Beranda versi standar.
> **[TANDAI: TEMPEL GAMBAR]** Tangkapan layar halaman Evaluasi model.
> **[TANDAI: TEMPEL GAMBAR]** Gambar 3.5 "Arsitektur Alur Data ke Dashboard" (`Gambar_3.5_Arsitektur_Alur_Data_ke_Dashboard.png`). Gambar ini baru menggambarkan versi standar.

### Versi Plus (`appPlus.py`)

Berisi semua halaman versi standar, **ditambah satu halaman: Prediksi data baru** (fitur prediksi manual). Total empat halaman: Beranda, Evaluasi model, Prediksi data baru, Info ISPU dan kesehatan.

**Cara memakai halaman Prediksi data baru**

1. Siapkan **tiga berkas ISPU per jam** dari satu stasiun untuk tiga hari berurutan (d-1, d-2, d-3). Berkas diunduh dari portal Satu Data Jakarta.
2. Nama berkas harus memuat kode stasiun (`DKI1` sampai `DKI5`) dan tanggal berformat `YYYY-MM-DD`, misalnya `ISPU-DKI1-BUNDARAN-HI-2026-12-16-....xls`. Stasiun dan tanggal dibaca dari nama berkas.
3. Unggah ketiga berkas. Dashboard melakukan preprocessing sendiri, yaitu mengubah data per jam menjadi nilai harian, mengisi kekosongan kecil, lalu menyusun 24 fitur lag.
4. Dashboard menampilkan kategori hari acuan, prediksi kategori hari berikutnya, probabilitas per kelas, perbandingan keluaran semua model termasuk persistence, serta tabel sub-indeks tiga hari terakhir (nilai yang kosong ditulis "tidak tercatat").

**Pemeriksaan otomatis.** Dashboard menolak masukan dan menampilkan pesan galat bila:

- stasiun pada salah satu berkas berbeda dari berkas lainnya,
- tanggal ketiga berkas tidak benar-benar berurutan (d-1, d-2, d-3),
- nama berkas tidak memuat kode stasiun atau tanggal, atau berkas tidak bisa dibaca.

**Catatan.**

- Cara mengubah data per jam menjadi nilai harian dapat dipilih (rata-rata, median, atau tertinggi). Bawaannya rata-rata, dan cara agregasi resmi portal belum diverifikasi. Hasil prediksi manual sebaiknya dianggap indikatif.
- Kategori sebenarnya untuk hari yang diprediksi ditampilkan sebagai "Belum diketahui".
- Berkas `.xls` dari portal dibaca dengan `python-calamine`. Berkas `.csv` dan `.xlsx` juga didukung.
- Versi Plus memuat model dari folder `Model/`: `rf_default.joblib`, `rf_gridsearch.joblib`, `rf_cw_f1w.joblib`, dan `rf_smote_f1w.joblib`.

> **[TANDAI: TEMPEL GAMBAR]** Tangkapan layar halaman Prediksi data baru (tampilan unggah tiga berkas).
> **[TANDAI: TEMPEL GAMBAR]** Tangkapan layar hasil prediksi manual (kategori prediksi, probabilitas, tabel perbandingan model).
> **[TANDAI: TEMPEL GAMBAR]** Contoh pesan galat (misalnya stasiun berbeda atau tanggal tidak berurutan).
> **[TANDAI: OPSIONAL]** Diagram alur data ke dashboard untuk versi Plus belum dibuat. Gambar 3.5 saat ini hanya menggambarkan versi standar.

### Perbedaan Singkat

| | `app.py` (standar) | `appPlus.py` (Plus) |
|---|---|---|
| Beranda, Evaluasi model, Info ISPU | Ada | Ada |
| Prediksi data baru (unggah 3 berkas per jam) | Tidak ada | Ada |
| Memuat model dari berkas `.joblib` saat dijalankan | Hanya untuk feature importance | Ya, untuk prediksi manual |
| Dependensi tambahan | Tidak ada | `python-calamine`, `openpyxl` |

---

## Keterbatasan

- Hanya data ISPU lima stasiun DKI Jakarta, tanpa data meteorologi.
- Evaluasi pada satu periode data uji (Januari sampai November 2025).
- Jumlah hari Tidak Sehat per stasiun kecil (12 sampai 47 hari), sehingga hasil per stasiun dibaca sebagai gambaran deskriptif.
- SMOTENC hanya diuji dengan satu pengaturan, dan algoritma yang dibandingkan hanya Random Forest.
- Dashboard bukan sistem prakiraan kualitas udara operasional.

## Sitasi

> **[TANDAI: ISI]** Tulis format sitasi skripsi setelah judul final, tahun, dan tautan repositori institusi tersedia.

## Lisensi

> **[TANDAI: PUTUSKAN]** Pilih lisensi (misalnya MIT untuk kode) atau tulis bahwa repositori ini untuk keperluan akademik. Data ISPU berasal dari portal Satu Data Jakarta, jadi cek ketentuan penggunaan datanya sebelum mengunggah berkas data.

## Kontak

Ahmad Rafi Kannajmi. **[TANDAI: ISI]** email atau profil yang mau ditampilkan.

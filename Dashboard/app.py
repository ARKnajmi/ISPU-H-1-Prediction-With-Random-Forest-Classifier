# =====================================================================
# DASHBOARD EVALUASI MODEL PREDIKSI KATEGORI ISPU HARI BERIKUTNYA (H+1)
# Studi Kasus: DKI Jakarta (Data Uji Januari - November 2025)
#
# Cara menjalankan lewat Terminal (pastikan berada di folder Dashboard):
#     pip install streamlit pandas numpy matplotlib scikit-learn joblib
#     streamlit run app.py
#
# Struktur folder yang wajib ada agar program tidak error:
#     Skripsi/
#     ├── Data/       (berisi file .csv dan .json)
#     ├── Model/      (berisi file model .joblib)
#     ├── Notebook/
#     └── Dashboard/
#         └── app.py  (file kode ini)
# =====================================================================

# --- MENGIMPOR LIBRARY (ALAT BANTU) ---
import json                      # Untuk membaca file pengaturan berformat .json
from pathlib import Path         # Untuk mengatur alamat/lokasi folder lintas OS (Windows/Mac/Linux)

import joblib                    # Untuk memuat model Machine Learning yang sudah disimpan (.joblib)
import matplotlib.pyplot as plt  # Untuk menggambar grafik batang, garis, dan matriks
import numpy as np               # Untuk perhitungan angka dan array matriks
import pandas as pd              # Untuk membaca dan mengolah tabel data (seperti Excel/CSV)
import streamlit as st           # Framework utama untuk mengubah kode Python menjadi web dashboard

# Mengimpor rumus-rumus penilaian kinerja model Machine Learning
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# ---------------------------------------------------------------------
# 1. PENGATURAN AWAL DAN KONSTANTA (DATA TETAP)
# ---------------------------------------------------------------------
# __file__ adalah lokasi file app.py ini berada.
# .parent pertama = folder 'Dashboard', .parent kedua = folder 'Skripsi'.
FOLDER_UTAMA = Path(__file__).resolve().parent.parent
FOLDER_DATA = FOLDER_UTAMA / 'Data'
FOLDER_MODEL = FOLDER_UTAMA / 'Model'

# Daftar kelas kualitas udara: urutan indeks 0 = Baik, 1 = Sedang, 2 = Tidak Sehat
NAMA_KELAS = ['Baik', 'Sedang', 'Tidak Sehat']
WARNA_KELAS = ['#4caf7d', '#4a90d9', '#e0b04a']   # Kode warna hex: Hijau, Biru, Kuning
WARNA_TEKS = ['black', 'black', 'black']

# Kamus (Dictionary) berisi info 5 stasiun pemantau udara di Jakarta
# Format: 'KODE': ('Nama Lokasi', 'Wilayah', garis_lintang/lat, garis_bujur/lon)
# Lokasi titik stasiun pemantau kualitas udara (SPKU) DLH DKI Jakarta
STASIUN = {
    'DKI1': ('Bundaran HI', 'Jakarta Pusat', -6.1963, 106.8229),
    'DKI2': ('Kelapa Gading', 'Jakarta Utara', -6.1545, 106.9108),
    'DKI3': ('Jagakarsa', 'Jakarta Selatan', -6.3563, 106.8047),
    'DKI4': ('Lubang Buaya', 'Jakarta Timur', -6.2903, 106.9086),
    'DKI5': ('Kebon Jeruk', 'Jakarta Barat', -6.2092, 106.7534),
}

# Membuat kamus baru untuk label dropdown, contoh: {'DKI1': 'DKI1 (Bundaran HI)', ...}
NAMA_STASIUN = {}
for kode, info in STASIUN.items():
    nama_lokasi = info[0]
    NAMA_STASIUN[kode] = f'{kode} ({nama_lokasi})'

# Standar kategori ISPU resmi berdasarkan Lampiran II Permen LHK No. 14 Tahun 2020
KATEGORI_ISPU = [
    {
        'nama': 'Baik',
        'rentang': '1 - 50',
        'warna': 'Hijau',
        'keterangan': 'Tingkat kualitas udara yang sangat baik, tidak memberikan efek negatif terhadap manusia, hewan, tumbuhan.',
        'sensitif': [],
        'semua': ['Sangat baik melakukan kegiatan di luar.'],
    },
    {
        'nama': 'Sedang',
        'rentang': '51 - 100',
        'warna': 'Biru',
        'keterangan': 'Tingkat kualitas udara masih dapat diterima pada kesehatan manusia, hewan dan tumbuhan.',
        'sensitif': ['Kurangi aktivitas fisik yang terlalu lama atau berat.'],
        'semua': ['Masih dapat beraktivitas di luar.'],
    },
    {
        'nama': 'Tidak Sehat',
        'rentang': '101 - 200',
        'warna': 'Kuning',
        'keterangan': 'Tingkat kualitas udara yang bersifat merugikan pada manusia, hewan dan tumbuhan.',
        'sensitif': [
            'Boleh melakukan aktivitas di luar, tetapi mengambil rehat lebih sering dan melakukan aktivitas ringan.',
            'Amati gejala berupa batuk atau nafas sesak.',
            'Penderita asma harus mengikuti petunjuk kesehatan untuk asma dan menyimpan obat asma.',
            'Penderita penyakit jantung: gejala seperti palpitasi/jantung berdetak lebih cepat, sesak nafas, '
            'atau kelelahan yang tidak biasa mungkin mengindikasikan masalah serius.',
        ],
        'semua': ['Mengurangi aktivitas fisik yang terlalu lama di luar ruangan.'],
    },
    {
        'nama': 'Sangat Tidak Sehat',
        'rentang': '201 - 300',
        'warna': 'Merah',
        'keterangan': 'Tingkat kualitas udara yang dapat meningkatkan risiko kesehatan pada sejumlah segmen populasi yang terpapar.',
        'sensitif': [
            'Hindari semua aktivitas di luar.',
            'Perbanyak aktivitas di dalam ruangan atau lakukan penjadwalan ulang pada waktu dengan kualitas udara yang baik.',
        ],
        'semua': ['Hindari aktivitas fisik yang terlalu lama di luar ruangan, pertimbangkan untuk melakukan aktivitas di dalam ruangan.'],
    },
    {
        'nama': 'Berbahaya',
        'rentang': '301 atau lebih',
        'warna': 'Hitam',
        'keterangan': 'Tingkat kualitas udara yang dapat merugikan kesehatan serius pada populasi dan perlu penanganan cepat.',
        'sensitif': ['Tetap di dalam ruangan dan hanya melakukan sedikit aktivitas.'],
        'semua': ['Hindari semua aktivitas di luar.'],
    },
]

# Daftar polutan udara yang diukur ('max' adalah nilai tertinggi dari semua polutan)
VARIABEL = ['pm10', 'pm25', 'so2', 'co', 'o3', 'no2', 'max']

# Menentukan model utama yang dipakai di Beranda.
# Jika ada file 'model_dashboard.json', nama model bawaan akan diganti sesuai isi file tersebut.
MODEL_UTAMA = 'RF GS + class_weight (F1 weighted)'
FILE_MODEL = 'rf_cw_f1w.joblib'
berkas_pilihan = FOLDER_DATA / 'model_dashboard.json'

if berkas_pilihan.exists():
    with open(berkas_pilihan) as file_json:
        info_pilihan = json.load(file_json)
    MODEL_UTAMA = info_pilihan.get('model_dashboard', MODEL_UTAMA)
    FILE_MODEL = info_pilihan.get('file_model', FILE_MODEL)

# Daftar file CSV berisi hasil tebakan masing-masing model pada data uji 2025
PREDIKSI = {
    'RF default': 'prediksi_rf_default.csv',
    'RF Grid Search': 'prediksi_rf_gridsearch.csv',
    'RF GS + class_weight (F1 weighted)': 'prediksi_rf_cw_f1w.csv',
    'RF GS + SMOTENC (F1 weighted)': 'prediksi_rf_smote_f1w.csv',
}

CATATAN = 'Dashboard ini mengevaluasi model pada data historis (data uji Januari sampai November 2025).'

# Pengaturan awal halaman web Streamlit (harus dipanggil paling awal sebelum elemen UI lain)
st.set_page_config(
    page_title='ISPU H+1 Jakarta',
    page_icon='🌫️',
    layout='wide',
    initial_sidebar_state='collapsed',
)

# Mengatur agar warna latar dan teks grafik Matplotlib serasi dengan tema gelap (dark mode) web
plt.rcParams.update({
    'figure.facecolor': '#1a1d27',
    'axes.facecolor': '#1a1d27',
    'savefig.facecolor': '#1a1d27',
    'axes.edgecolor': '#555555',
    'axes.labelcolor': '#cccccc',
    'text.color': '#e8e8e8',
    'xtick.color': '#aaaaaa',
    'ytick.color': '#aaaaaa',
    'grid.color': '#2a2a3a',
    'axes.titlecolor': '#e8e8e8',
    'legend.facecolor': '#1a1d27',
    'legend.edgecolor': '#333333',
})


# ---------------------------------------------------------------------
# 2. FUNGSI MEMBACA DATA DARI FOLDER
# ---------------------------------------------------------------------
# Setiap kali pengguna mengklik tombol di Streamlit, kode dijalankan ulang dari atas ke bawah.
# Dekorator '@st.cache_data' berfungsi menyimpan hasil baca file di memori sementara (RAM),
# sehingga komputer tidak perlu membaca ulang file CSV dari harddisk berulang-ulang (dashboard jadi cepat).

@st.cache_data
def baca_tabel_angka():
    # File CSV ini memiliki 2 baris judul (baris 0 = nama metrik, baris 1 = mean/std),
    # sehingga perlu disusun ulang secara manual menggunakan MultiIndex.
    mentah = pd.read_csv(FOLDER_DATA / 'tabel_perbandingan_akhir_angka.csv', header=None)
    kolom = list(zip(mentah.iloc[0, 1:], mentah.iloc[1, 1:]))
    isi = mentah.iloc[3:].copy()
    isi.index = isi.iloc[:, 0]
    isi = isi.iloc[:, 1:]
    isi.columns = pd.MultiIndex.from_tuples(kolom)
    return isi.apply(pd.to_numeric, errors='coerce')


@st.cache_data
def baca_tabel_teks():
    return pd.read_csv(FOLDER_DATA / 'tabel_perbandingan_akhir_teks.csv', index_col=0)


@st.cache_data
def baca_prediksi():
    # Membaca semua file CSV prediksi dan menyimpannya ke dalam satu dictionary:
    # {'Nama Model': tabel_dataframe, ...}
    kumpulan_tabel = {}
    for nama_model, nama_berkas in PREDIKSI.items():
        lokasi_file = FOLDER_DATA / nama_berkas
        kumpulan_tabel[nama_model] = pd.read_csv(lokasi_file, parse_dates=['tanggal'])
    return kumpulan_tabel


@st.cache_data
def baca_lipatan():
    # Mencari semua file yang berawalan 'hasil_lipatan_skenario' lalu menggabungkannya jadi satu tabel
    daftar_berkas = sorted(FOLDER_DATA.glob('hasil_lipatan_skenario*.csv'))
    if not daftar_berkas:
        return pd.DataFrame()  # Kembalikan tabel kosong jika file tidak ditemukan

    daftar_tabel = [pd.read_csv(b) for b in daftar_berkas]
    return pd.concat(daftar_tabel, ignore_index=True)


@st.cache_data
def baca_master():
    berkas = FOLDER_DATA / 'ISPU_Jakarta_Master_Clean.csv'
    if berkas.exists():
        return pd.read_csv(berkas, parse_dates=['tanggal'])
    return pd.DataFrame()


@st.cache_resource  # Mirip cache_data, tapi khusus untuk menyimpan objek berat seperti model AI
def muat_model(nama_berkas):
    return joblib.load(FOLDER_MODEL / nama_berkas)


# ---------------------------------------------------------------------
# 3. FUNGSI BANTU PERHITUNGAN DAN PEMBUATAN GRAFIK
# ---------------------------------------------------------------------
def tabel_model(prediksi, nama, saring=True):
    """
    Mengambil tabel (tanggal, stasiun, target asli, hasil prediksi) untuk model tertentu.
    - 'Persistence' adalah model pembanding sederhana yang menebak: "kualitas udara besok = hari ini".
    - 'saring=True' menyamakan jumlah baris evaluasi dengan Persistence agar perbandingannya adil.
    """
    tabel_dasar = next(iter(prediksi.values()))  # Ambil salah satu tabel sebagai patokan tanggal

    if nama == 'Persistence':
        hasil = tabel_dasar[['tanggal', 'kode_stasiun', 'target_kode', 'kemarin_asli']].dropna(subset=['kemarin_asli']).copy()
        hasil['prediksi'] = hasil['kemarin_asli'].astype(int)
        return hasil.drop(columns='kemarin_asli')

    hasil = prediksi[nama][['tanggal', 'kode_stasiun', 'target_kode', 'prediksi']].copy()
    if saring:
        baris_sah = tabel_dasar.loc[tabel_dasar['kemarin_asli'].notna(), ['tanggal', 'kode_stasiun']]
        hasil = hasil.merge(baris_sah, on=['tanggal', 'kode_stasiun'], how='inner')
    return hasil


def hitung_metrik(y_asli, y_prediksi):
    """Menghitung 5 nilai evaluasi dengan membandingkan kunci jawaban (y_asli) vs tebakan model (y_prediksi)."""
    return {
        'Akurasi': accuracy_score(y_asli, y_prediksi),
        'F1 weighted': f1_score(y_asli, y_prediksi, average='weighted', zero_division=0),
        'F1 macro': f1_score(y_asli, y_prediksi, average='macro', zero_division=0),
        'Recall Tidak Sehat': float(recall_score(y_asli, y_prediksi, labels=[2], average=None, zero_division=0)[0]),
        'Presisi Tidak Sehat': float(precision_score(y_asli, y_prediksi, labels=[2], average=None, zero_division=0)[0]),
    }


def gambar_konfusi(y_asli, y_prediksi, judul):
    """
    Membuat 2 gambar Confusion Matrix (tabel pencocokan tebakan vs kenyataan):
    - Gambar kiri: jumlah hari asli.
    - Gambar kanan: persentase per baris (diagonalnya menunjukkan tingkat keberhasilan/recall tiap kelas).
    """
    cm = confusion_matrix(y_asli, y_prediksi, labels=[0, 1, 2])
    total_per_baris = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_persen = cm / total_per_baris

    fig, sumbu = plt.subplots(1, 2, figsize=(10, 4))
    daftar_plot = [
        (sumbu[0], cm, '{:d}', 'Jumlah hari'),
        (sumbu[1], cm_persen, '{:.0%}', 'Persentase per baris'),
    ]

    for ax, nilai, format_teks, subjudul in daftar_plot:
        ax.imshow(nilai, cmap='Blues')
        ax.set_xticks(range(3))
        ax.set_xticklabels(NAMA_KELAS)
        ax.set_yticks(range(3))
        ax.set_yticklabels(NAMA_KELAS)
        ax.set_xlabel('Kelas prediksi')
        ax.set_ylabel('Kelas sebenarnya')
        ax.set_title(subjudul)
        ax.grid(False)

        # Menuliskan angka di dalam setiap kotak matriks
        batas_warna = nilai.max() / 2
        for baris in range(3):
            for kolom in range(3):
                angka_kotak = nilai[baris, kolom]
                warna_angka = 'white' if angka_kotak > batas_warna else 'black'
                ax.text(
                    kolom,
                    baris,
                    format_teks.format(angka_kotak),
                    ha='center',
                    va='center',
                    color=warna_angka,
                    fontsize=11,
                )

    fig.suptitle(judul)
    fig.tight_layout()
    return fig


def tampilkan(fig):
    """Menampilkan grafik ke layar lalu menutupnya dari memori agar RAM tidak penuh."""
    st.pyplot(fig)
    plt.close(fig)


def lencana(kode):
    """Membuat kotak HTML berwarna untuk menampilkan nama kategori kualitas udara."""
    return f'<div class="kat-besar kat-{KAT_CLS[kode]}">{NAMA_KELAS[kode]}</div>'


# ---------------------------------------------------------------------
# 4. HALAMAN EVALUASI - TAB 1: PERBANDINGAN MODEL
# ---------------------------------------------------------------------
def halaman_perbandingan(prediksi):
    st.subheader('Perbandingan model')
    st.write(
        'Semua model diuji pada baris data uji yang sama dengan baseline persistence. '
        'Nilai Random Forest adalah rata-rata lima seed acak, diikuti simpangan baku antar seed.'
    )
    st.dataframe(baca_tabel_teks())

    # Dropdown untuk memilih metrik yang ingin dilihat grafiknya
    angka = baca_tabel_angka()
    pilihan_metrik = {
        'F1 weighted': 'f1w',
        'F1 macro': 'f1m',
        'Recall Tidak Sehat': 'rec_ts',
        'Presisi Tidak Sehat': 'prec_ts',
        'Akurasi': 'acc',
    }
    nama_ukuran = st.selectbox('Ukuran kinerja', list(pilihan_metrik), index=0)
    kode = pilihan_metrik[nama_ukuran]

    rata = angka[(kode, 'mean')]
    simpang = angka[(kode, 'std')].fillna(0)

    # Menentukan warna batang untuk setiap model
    daftar_warna = []
    for nama_m in rata.index:
        if nama_m == MODEL_UTAMA:
            daftar_warna.append('#dd8452')  # Oranye untuk model utama dashboard
        elif nama_m in ('Kelas mayoritas', 'Persistence'):
            daftar_warna.append('#999999')  # Abu-abu untuk model pembanding dasar
        else:
            daftar_warna.append('#4c72b0')  # Biru untuk model Random Forest lainnya

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rata) + 1.5))
    ax.barh(range(len(rata)), rata.values, xerr=simpang.values, color=daftar_warna, capsize=3)
    ax.axvline(rata['Persistence'], color='#e8e8e8', linestyle='--', label='Persistence')
    ax.set_yticks(range(len(rata)))
    ax.set_yticklabels(list(rata.index))
    ax.invert_yaxis()  # Membalik urutan agar model teratas berada di posisi paling atas grafik
    ax.set_xlabel(nama_ukuran)
    ax.set_title(f'{nama_ukuran} pada data uji 2025 (oranye = model dashboard)')
    ax.legend()
    fig.tight_layout()
    tampilkan(fig)

    # Bagian bawah: melihat Confusion Matrix spesifik per model dan per stasiun
    st.subheader('Matriks konfusi dan kinerja per stasiun')
    kolom1, kolom2 = st.columns(2)
    daftar_semua_model = ['Persistence'] + list(PREDIKSI)
    indeks_default = daftar_semua_model.index(MODEL_UTAMA) if MODEL_UTAMA in daftar_semua_model else 0

    with kolom1:
        nama_model = st.selectbox('Model', daftar_semua_model, index=indeks_default)
    with kolom2:
        stasiun = st.selectbox(
            'Stasiun',
            ['Semua stasiun'] + list(NAMA_STASIUN),
            format_func=lambda k: NAMA_STASIUN.get(k, k),
        )

    tabel_hasil = tabel_model(prediksi, nama_model)
    if stasiun != 'Semua stasiun':
        tabel_hasil = tabel_hasil[tabel_hasil['kode_stasiun'] == stasiun]

    st.caption(
        f'{len(tabel_hasil)} baris data uji. Dihitung dari prediksi satu model (seed 42), jadi bisa sedikit berbeda '
        'dari rata-rata lima seed di tabel atas.'
    )
    metrik_df = pd.DataFrame(hitung_metrik(tabel_hasil['target_kode'], tabel_hasil['prediksi']), index=[nama_model]).round(4)
    st.dataframe(metrik_df)
    tampilkan(gambar_konfusi(tabel_hasil['target_kode'], tabel_hasil['prediksi'], f'{nama_model} ({stasiun})'))


# ---------------------------------------------------------------------
# 5. HALAMAN EVALUASI - TAB 2: STABILITAS MODEL
# ---------------------------------------------------------------------
def halaman_stabilitas():
    st.subheader('Stabilitas model')

    st.subheader('Antar seed acak (data uji 2025)')
    st.write('Titik adalah rata-rata lima seed dan garis adalah simpangan baku. Garis pendek berarti hasilnya stabil.')
    angka = baca_tabel_angka()

    fig, sumbu = plt.subplots(1, 2, figsize=(11, 0.45 * len(angka) + 1.5), sharey=True)
    for ax, (kode, nama) in zip(sumbu, [('f1w', 'F1 weighted'), ('rec_ts', 'Recall Tidak Sehat')]):
        ax.errorbar(
            angka[(kode, 'mean')].values,
            range(len(angka)),
            xerr=angka[(kode, 'std')].fillna(0).values,
            fmt='o',
            color='#4c72b0',
            capsize=3,
        )
        ax.set_yticks(range(len(angka)))
        ax.set_yticklabels(list(angka.index))
        ax.set_title(nama)
        ax.invert_yaxis()
    fig.tight_layout()
    tampilkan(fig)

    st.subheader('Antar lipatan validasi kronologis (data latih)')
    lipatan = baca_lipatan()
    if lipatan.empty:
        st.info('Berkas hasil_lipatan_skenario*.csv belum ditemukan di folder Data.')
        return

    model_ada = list(lipatan['model'].unique())
    default_pilihan = [m for m in ['Persistence', 'RF default', 'RF Grid Search', MODEL_UTAMA] if m in model_ada]
    terpilih = st.multiselect('Model yang ditampilkan', model_ada, default=default_pilihan)

    ukuran = st.selectbox('Ukuran', ['F1 weighted', 'Recall Tidak Sehat'], index=0)
    kolom = 'f1w' if ukuran == 'F1 weighted' else 'rec_ts'

    fig2, ax2 = plt.subplots(figsize=(8, 4.2))
    for m in terpilih:
        data_model = lipatan[lipatan['model'] == m]
        label_garis = f"{m} (rata-rata {data_model[kolom].mean():.3f}, sd {data_model[kolom].std():.3f})"
        ax2.plot(data_model['lipatan'], data_model[kolom], marker='o', label=label_garis)

    ax2.set_xlabel('Lipatan validasi (urut waktu)')
    ax2.set_ylabel(ukuran)
    ax2.set_xticks(sorted(lipatan['lipatan'].unique()))
    ax2.legend(fontsize=8)
    fig2.tight_layout()
    tampilkan(fig2)
    st.dataframe(lipatan.groupby('model')[['f1w', 'f1m', 'rec_ts', 'prec_ts']].agg(['mean', 'std']).round(4))


# ---------------------------------------------------------------------
# 6. HALAMAN EVALUASI - TAB 3: FEATURE IMPORTANCE (FITUR PALING BERPENGARUH)
# ---------------------------------------------------------------------
def halaman_importance():
    st.subheader('Feature importance')
    if not (FOLDER_MODEL / FILE_MODEL).exists():
        st.warning(f'Berkas model {FILE_MODEL} tidak ditemukan di folder Model.')
        return

    model = muat_model(FILE_MODEL)
    # Jika model dibungkus dalam Pipeline (seperti SMOTENC), ambil bagian Random Forest-nya ('rf')
    rf = model.named_steps['rf'] if hasattr(model, 'named_steps') else model
    penting = pd.Series(rf.feature_importances_, index=list(rf.feature_names_in_)).sort_values(ascending=False)

    st.write(
        f'Model: {MODEL_UTAMA}. Nilai berbasis penurunan impurity (MDI) dan menunjukkan seberapa sering fitur '
        'dipakai pohon, bukan bukti sebab akibat. Kategori ISPU adalah versi kasar dari nilai max, '
        'jadi kode kategori sering tampak kurang penting.'
    )

    top = st.slider('Jumlah fitur ditampilkan', 5, len(penting), 15)
    bagian = penting.head(top)

    fig, ax = plt.subplots(figsize=(8, 0.3 * top + 1.5))
    ax.barh(list(bagian.index[::-1]), bagian.values[::-1], color='#4c72b0')
    ax.set_xlabel('Importance (MDI)')
    fig.tight_layout()
    tampilkan(fig)

    # Mengelompokkan tingkat kepentingan berdasarkan jenis polutan dan waktu (lag)
    # Contoh nama fitur: 'pm25_lag1' -> variabelnya 'pm25', lag-nya 'lag1' (hari acuan 't')
    kelompok_variabel = []
    kelompok_waktu = []
    for nama_fitur in penting.index:
        nama_var = nama_fitur.rsplit('_lag', 1)[0]
        kelompok_variabel.append(nama_var)

        angka_lag = int(nama_fitur[-1])  # Ambil angka terakhir (1, 2, atau 3)
        if angka_lag == 1:
            kelompok_waktu.append('t')
        else:
            kelompok_waktu.append(f't - {angka_lag - 1}')

    per_variabel = penting.groupby(kelompok_variabel).sum().sort_values()
    per_lag = penting.groupby(kelompok_waktu).sum()

    kolom1, kolom2 = st.columns(2)
    with kolom1:
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        ax2.barh(list(per_variabel.index), per_variabel.values, color='#55a868')
        ax2.set_title('Jumlah importance per variabel')
        fig2.tight_layout()
        tampilkan(fig2)
    with kolom2:
        fig3, ax3 = plt.subplots(figsize=(5, 3.5))
        ax3.bar(list(per_lag.index), per_lag.values, color='#c44e52')
        ax3.set_title('Jumlah importance per lag (t adalah hari acuan)')
        fig3.tight_layout()
        tampilkan(fig3)


# ---------------------------------------------------------------------
# 7. TAMPILAN VISUAL: CSS, KARTU HTML, DAN PETA INTERAKTIF
# ---------------------------------------------------------------------
KAT_CLS = {0: 'baik', 1: 'sedang', 2: 'tidaksehat'}
HARI = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
BULAN = [
    'Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni',
    'Juli', 'Agustus', 'September', 'Oktober', 'November', 'Desember',
]

# Kode CSS di bawah ini bertugas mengatur tampilan visual web (warna gelap, bentuk kartu, font, dan lencana)
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.stApp { background-color: #0f1117; color: #e8e8e8; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.2rem 2rem 2rem 2rem; max-width: 1200px; }
.nav-logo { font-family: 'IBM Plex Mono', monospace; font-size: 1.05rem; font-weight: 600; color: #4fc3f7; }
.nav-logo span { color: #e8e8e8; font-weight: 400; }
.banner { background: #1a1d27; border: 1px solid #2a3a4a; border-left: 4px solid #4fc3f7; border-radius: 8px;
          padding: 0.6rem 1rem; margin: 0.6rem 0 1rem 0; font-size: 0.78rem; color: #8ab8d0; }
.section-title { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; letter-spacing: 0.12em;
                 text-transform: uppercase; color: #777; margin: 0.4rem 0 0.7rem 0; }
.section-box { background: #1a1d27; border: 1px solid #2a2a3a; border-radius: 12px; padding: 0.9rem 1rem; margin-bottom: 1rem; }
.metric-card { background: #1a1d27; border: 1px solid #2a2a3a; border-radius: 10px; padding: 0.9rem 1rem;
               min-height: 128px; display: flex; flex-direction: column; align-items: center; justify-content: space-between;
               text-align: center; }
.metric-label { font-size: 0.7rem; color: #888; text-transform: uppercase; letter-spacing: 0.08em; }
.metric-value { font-family: 'IBM Plex Mono', monospace; font-size: 1.7rem; font-weight: 600; line-height: 1.1; }
.metric-sub { font-size: 0.74rem; color: #aaa; min-height: 1.1rem; }
.badge { display: inline-block; padding: 0.15rem 0.6rem; border-radius: 20px; font-size: 0.74rem; font-weight: 600; }
.badge-baik, .kat-baik { background: #1a3a2a; color: #4caf7d; }
.badge-sedang, .kat-sedang { background: #1a2d44; color: #5aa0e6; }
.badge-tidaksehat, .kat-tidaksehat { background: #3a3010; color: #e0b04a; }
.badge-sangat { background: #3a1c1c; color: #ef5350; }
.badge-berbahaya { background: #262626; color: #cfcfcf; border: 1px solid #555; }
.badge-kosong { background: #23262f; color: #8a8f9c; }
.kat-besar { border-radius: 8px; padding: 0.7rem 0.4rem; text-align: center; font-weight: 600; font-size: 1.1rem; }
.station-row { display: flex; justify-content: space-between; align-items: center; padding: 0.6rem 0; border-bottom: 1px solid #23273a; }
.station-row.aktif { background: #20243a; border-radius: 6px; padding-left: 0.5rem; padding-right: 0.5rem; }
.station-name { font-size: 0.9rem; font-weight: 500; }
.station-loc { font-size: 0.72rem; color: #8a8f9c; }
.station-right { text-align: right; font-size: 0.72rem; color: #8a8f9c; }
.bar-row { display: flex; align-items: center; gap: 0.7rem; margin-bottom: 0.5rem; }
.bar-label { width: 90px; font-size: 0.78rem; color: #bbb; }
.bar-bg { flex: 1; background: #12151e; border-radius: 4px; height: 9px; }
.bar-pct { width: 42px; text-align: right; font-size: 0.8rem; font-family: 'IBM Plex Mono', monospace; }
.ispu-card { border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 0.8rem; border-left: 4px solid transparent; }
.ispu-baik { background: #0d2018; border-color: #4caf7d; }
.ispu-sedang { background: #0f1c2e; border-color: #4a90d9; }
.ispu-tidaksehat { background: #221d0b; border-color: #e0b04a; }
.ispu-sangat { background: #260d0d; border-color: #ef5350; }
.ispu-berbahaya { background: #1c1c1c; border-color: #888; }
.ispu-title { font-weight: 600; font-size: 0.95rem; margin-bottom: 0.3rem; }
.ispu-desc { font-size: 0.8rem; color: #c4c4c4; margin-bottom: 0.4rem; }
.ispu-sub { font-size: 0.74rem; color: #8a8f9c; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 0.5rem; }
.ispu-card ul { margin: 0.2rem 0 0 1.1rem; padding: 0; font-size: 0.8rem; color: #d6d6d6; }
.ispu-src { font-size: 0.7rem; color: #777; margin-top: 0.6rem; }
div[data-testid="stHorizontalBlock"] .stButton > button { width: 100%; border-radius: 6px; font-size: 0.82rem; }
div[data-testid="stAlert"] div[data-testid="stMarkdownContainer"] { width: 100%; text-align: center; }
</style>
"""


def tgl_id(ts):
    """Mengubah format tanggal menjadi bahasa Indonesia, contoh: 'Senin, 10 Februari 2025'."""
    ts = pd.Timestamp(ts)
    return f'{HARI[ts.weekday()]}, {ts.day} {BULAN[ts.month - 1]} {ts.year}'


def angka_id(x, desimal=4):
    """Mengubah titik desimal menjadi koma sesuai ejaan Indonesia (contoh: 0.8123 -> 0,8123)."""
    return f'{x:.{desimal}f}'.replace('.', ',')


def pil(kode):
    """Membuat lencana kecil (pill badge) untuk daftar stasiun di sebelah kanan peta."""
    if kode is None:
        return '<span class="badge badge-kosong">Tidak ada data</span>'
    return f'<span class="badge badge-{KAT_CLS[kode]}">{NAMA_KELAS[kode]}</span>'


def kartu(label, nilai, sub='', warna='#e8e8e8'):
    """Membuat kartu ringkasan angka di bagian atas Beranda."""
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{warna}">{nilai}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f'</div>'
    )


def kartu_ispu(info, kelas_css, judul_tambahan=''):
    """Membuat kotak panduan kesehatan berdasarkan kategori ISPU."""
    daftar_sensitif = ''.join(f'<li>{b}</li>' for b in info['sensitif'])
    daftar_semua = ''.join(f'<li>{b}</li>' for b in info['semua'])
    blok_sens = f'<div class="ispu-sub">Kelompok sensitif</div><ul>{daftar_sensitif}</ul>' if daftar_sensitif else ''

    return (
        f'<div class="ispu-card ispu-{kelas_css}">'
        f'<div class="ispu-title">{info["nama"]} (ISPU {info["rentang"]}, warna {info["warna"].lower()}){judul_tambahan}</div>'
        f'<div class="ispu-desc">{info["keterangan"]}</div>'
        f'<div class="ispu-sub">Apa yang harus dilakukan</div>'
        f'{blok_sens}'
        f'<div class="ispu-sub">Setiap orang</div><ul>{daftar_semua}</ul>'
        f'</div>'
    )


def gambar_peta(tabel_hari, terpilih):
    """
    Menggambar peta Jakarta beserta titik 5 stasiun pemantau.
    Warna titik mengikuti hasil prediksi model. Jika titik diklik, fungsi mengembalikan kode stasiunnya.
    """
    kode_list = list(STASIUN)
    warna_hex = {0: '#4caf7d', 1: '#4a90d9', 2: '#e0b04a', None: '#6b7280'}

    # Menyiapkan data setiap titik stasiun sebelum digambar ke peta
    baris_peta = []
    for kode in kode_list:
        nama_tempat, wilayah, lat, lon = STASIUN[kode]

        if kode in tabel_hari.index:
            kelas_pred = int(tabel_hari.loc[kode, 'prediksi'])
            label_pred = NAMA_KELAS[kelas_pred]
        else:
            kelas_pred = None
            label_pred = 'Tidak ada data'

        # Titik stasiun yang sedang dipilih dibuat lebih besar (26) dibanding lainnya (19)
        ukuran_titik = 45 if kode == terpilih else 30

        baris_peta.append({
            'kode': kode,
            'lat': lat,
            'lon': lon,
            'warna': warna_hex[kelas_pred],
            'label': label_pred,
            'nama': f'{kode} {nama_tempat}',
            'ukuran': ukuran_titik,
        })

    peta = pd.DataFrame(baris_peta)

    try:
        import plotly.graph_objects as go
        jenis = getattr(go, 'Scattermap', None) or go.Scattermapbox  # Menyesuaikan versi library Plotly
        kunci = 'map' if hasattr(go, 'Scattermap') else 'mapbox'

        fig = go.Figure(
            jenis(
                lat=peta['lat'],
                lon=peta['lon'],
                mode='markers+text',
                marker=dict(size=peta['ukuran'], color=peta['warna'], opacity=0.95),
                text=peta['kode'],
                textposition='top center',
                textfont=dict(color='#ffffff', size=11),
                customdata=peta[['nama', 'label']].values,
                hovertemplate='<b>%{customdata[0]}</b><br>Prediksi: %{customdata[1]}<extra></extra>',
            )
        )
        fig.update_layout(
            **{kunci: dict(style='carto-darkmatter', center=dict(lat=-6.25, lon=106.83), zoom=9.6)},
            margin=dict(l=0, r=0, t=0, b=0),
            height=340,
            paper_bgcolor='#1a1d27',
            clickmode='event+select',
        )
    except Exception:
        # Peta cadangan jika library Plotly belum terpasang di komputer
        st.map(peta.assign(warna=peta['warna']), latitude='lat', longitude='lon', color='warna', size=1300)
        return None

    try:
        kejadian = st.plotly_chart(fig, on_select='rerun', selection_mode='points', key='peta_stasiun')
    except TypeError:
        st.plotly_chart(fig)  # Jika versi Streamlit lama, peta tampil tanpa fitur klik
        return None

    # Mengecek apakah pengguna mengklik salah satu titik stasiun di peta
    try:
        titik = kejadian.selection.points
        if titik:
            indeks_klik = int(titik[0]['point_index'])
            return kode_list[indeks_klik]
        return None
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------------
# 8. HALAMAN BERANDA: PETA, HASIL PREDIKSI HARIAN, DAN ANJURAN KESEHATAN
# ---------------------------------------------------------------------
def halaman_beranda(prediksi, angka):
    utama = prediksi.get(MODEL_UTAMA, next(iter(prediksi.values())))
    daftar_hari = sorted(utama['tanggal'].dt.date.unique())
    per_hari = utama.groupby(utama['tanggal'].dt.date).size()

    # st.session_state adalah "ingatan sementara" browser agar pilihan tanggal & stasiun
    # tidak ter-reset ke awal saat halaman dimuat ulang.
    if 'hari_pilih' not in st.session_state:
        hari_lengkap = [d for d in daftar_hari if per_hari[d] == len(STASIUN)]
        st.session_state['hari_pilih'] = hari_lengkap[0] if hari_lengkap else daftar_hari[0]

    if 'stasiun_dipilih' not in st.session_state:
        st.session_state['stasiun_dipilih'] = 'DKI1'

    def geser(langkah):
        """Fungsi untuk tombol 'Hari sebelumnya' (-1) dan 'Hari berikutnya' (+1)."""
        indeks_baru = daftar_hari.index(st.session_state['hari_pilih']) + langkah
        if 0 <= indeks_baru < len(daftar_hari):
            st.session_state['hari_pilih'] = daftar_hari[indeks_baru]

    # --- Baris 1: Pemilihan Tanggal ---
    st.markdown('<div class="section-title">Pilih hari yang diprediksi</div>', unsafe_allow_html=True)
    
    # use_container_width=True membuat sisi kanan tombol rata dengan card
    kiri, tengah, kanan = st.columns([4.5, 1.2, 1.2])
    with kiri:
        st.selectbox(
            'Tanggal yang diprediksi (t+1)',
            daftar_hari,
            key='hari_pilih',
            format_func=tgl_id,
            label_visibility='collapsed',
        )
    with tengah:
        st.button('◀ Hari sebelumnya', on_click=geser, args=(-1,), use_container_width=True)
    with kanan:
        st.button('Hari berikutnya ▶', on_click=geser, args=(1,), use_container_width=True)

    # Mengambil data khusus pada tanggal yang dipilih
    target = pd.Timestamp(st.session_state['hari_pilih'])
    hari_acuan = (target - pd.Timedelta(days=1)).date()
    tabel_hari = utama[utama['tanggal'] == target].set_index('kode_stasiun')

    stasiun_tersedia = tabel_hari.index.tolist()
    jumlah_sesuai = int((tabel_hari['prediksi'] == tabel_hari['target_kode']).sum())
    jumlah_tidak_sehat = int((tabel_hari['prediksi'] == 2).sum())

    # --- Baris 2: Empat Kartu Ringkasan ---
    kartu1, kartu2, kartu3, kartu4 = st.columns(4)
    kartu1.markdown(
        kartu('Hari yang diprediksi', f'{target.day} {BULAN[target.month - 1][:3]} {target.year}', f'acuan (t): {hari_acuan}', '#4fc3f7'),
        unsafe_allow_html=True,
    )
    kartu2.markdown(
        kartu('Prediksi sesuai kenyataan', f'{jumlah_sesuai} dari {len(stasiun_tersedia)}', 'stasiun pada hari ini'),
        unsafe_allow_html=True,
    )
    kartu3.markdown(
        kartu('Diprediksi Tidak Sehat', str(jumlah_tidak_sehat), 'stasiun pada hari ini', '#e0b04a'),
        unsafe_allow_html=True,
    )
    f1_model = angka.loc[MODEL_UTAMA, ('f1w', 'mean')]
    f1_pers = angka.loc['Persistence', ('f1w', 'mean')]
    kartu4.markdown(
        kartu('F1 weighted model (seluruh data uji)', angka_id(f1_model), f'persistence: {angka_id(f1_pers)}'),
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:0.8rem"></div>', unsafe_allow_html=True)

    # --- Baris 3: Peta (Kiri) dan Daftar Status 5 Stasiun (Kanan) ---
    kol_peta, kol_status = st.columns([1.1, 1])
    with kol_peta:
        st.markdown('<div class="section-title">Peta stasiun (warna = prediksi model)</div>', unsafe_allow_html=True)
        klik_peta = gambar_peta(tabel_hari, st.session_state['stasiun_dipilih'])

        # Jika titik baru diklik di peta, perbarui stasiun yang aktif
        if klik_peta and klik_peta != st.session_state.get('_klik_terakhir'):
            st.session_state['stasiun_dipilih'] = klik_peta
            st.session_state['_klik_terakhir'] = klik_peta
        elif not klik_peta:
            st.session_state['_klik_terakhir'] = None

        st.caption('Hijau Baik, biru Sedang, kuning Tidak Sehat, abu-abu tidak ada data')

    with kol_status:
        st.markdown('<div class="section-title">Status per stasiun</div>', unsafe_allow_html=True)
        aktif = st.session_state['stasiun_dipilih']

        for kode, (nama, wilayah, _, _) in STASIUN.items():
            if kode in tabel_hari.index:
                data_stasiun = tabel_hari.loc[kode]
                kode_pred = int(data_stasiun['prediksi'])
                kode_asli = int(data_stasiun['target_kode'])
                tanda_cocok = '✔' if kode_pred == kode_asli else '✖'
                kanan_html = f'{pil(kode_pred)}<div>sebenarnya: {NAMA_KELAS[kode_asli]} {tanda_cocok}</div>'
            else:
                kanan_html = pil(None)

            kelas_aktif = ' aktif' if kode == aktif else ''
            st.markdown(
                f'<div class="station-row{kelas_aktif}">'
                f'<div><div class="station-name">{kode} {nama}</div><div class="station-loc">{wilayah}</div></div>'
                f'<div class="station-right">{kanan_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.radio('Pilih stasiun', list(STASIUN), key='stasiun_dipilih', horizontal=True, format_func=lambda k: k)

    stasiun = st.session_state['stasiun_dipilih']

    # --- Baris 4: Detail Prediksi & Peluang untuk 1 Stasiun Terpilih ---
    st.markdown(
        f'<div class="section-title">Detail {NAMA_STASIUN[stasiun]}, {STASIUN[stasiun][1]}</div>',
        unsafe_allow_html=True,
    )
    if stasiun not in tabel_hari.index:
        st.warning('Stasiun ini tidak punya data pada hari yang dipilih. Coba hari lain atau stasiun lain.')
        return

    baris = tabel_hari.loc[stasiun]
    kode_acuan = int(baris['kemarin_asli']) if pd.notna(baris['kemarin_asli']) else None
    kode_prediksi = int(baris['prediksi'])
    kode_asli = int(baris['target_kode'])

    kiri_detail, kanan_detail = st.columns([1.2, 1])
    with kiri_detail:
        kotak_acuan, kotak_prediksi, kotak_asli = st.columns(3)

        lencana_acuan = (
            lencana(kode_acuan)
            if kode_acuan is not None
            else '<div class="kat-besar badge-kosong">Tidak tercatat</div>'
        )
        kotak_acuan.markdown(
            f'<div class="metric-label" style="text-align:center">Hari acuan ({hari_acuan})</div>{lencana_acuan}',
            unsafe_allow_html=True,
        )
        kotak_prediksi.markdown(
            f'<div class="metric-label" style="text-align:center">Prediksi {target.date()}</div>{lencana(kode_prediksi)}',
            unsafe_allow_html=True,
        )
        kotak_asli.markdown(
            f'<div class="metric-label" style="text-align:center">Kategori sebenarnya</div>{lencana(kode_asli)}',
            unsafe_allow_html=True,
        )

        st.markdown('<div style="height: 5px;"></div>', unsafe_allow_html=True)
        if kode_prediksi == kode_asli:
            st.success('Prediksi model sesuai dengan kategori sebenarnya.')
        else:
            st.error(f'Prediksi model ({NAMA_KELAS[kode_prediksi]}) berbeda dari kategori sebenarnya ({NAMA_KELAS[kode_asli]}).')

    with kanan_detail:
        st.markdown('<div style="height: 5px;"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Peluang prediksi model</div>', unsafe_allow_html=True)

        # Menampilkan grafik batang horizontal untuk probabilitas (tingkat keyakinan) model
        peluang = [baris['p_baik'], baris['p_sedang'], baris['p_tidak_sehat']]
        html_bar = ''
        for i in range(3):
            persen_lebar = peluang[i] * 100
            html_bar += (
                f'<div class="bar-row">'
                f'<div class="bar-label">{NAMA_KELAS[i]}</div>'
                f'<div class="bar-bg">'
                f'<div style="width:{persen_lebar:.1f}%;background:{WARNA_KELAS[i]};height:9px;border-radius:4px"></div>'
                f'</div>'
                f'<div class="bar-pct">{peluang[i]:.0%}</div>'
                f'</div>'
            )
        st.markdown(html_bar, unsafe_allow_html=True)

    # --- Baris 5: Perbandingan Semua Model & Data Masukan Polutan ---
    baris_model = []
    for nama in ['Persistence'] + list(PREDIKSI):
        tabel_m = tabel_model(prediksi, nama, saring=False)
        hasil_filter = tabel_m[(tabel_m['kode_stasiun'] == stasiun) & (tabel_m['tanggal'] == target)]
        if hasil_filter.empty:
            continue
        p = int(hasil_filter.iloc[0]['prediksi'])
        baris_model.append({
            'Model': nama,
            'Prediksi': NAMA_KELAS[p],
            'Hasil': 'Sesuai' if p == kode_asli else 'Berbeda',
        })

    kol_m, kol_i = st.columns(2)
    with kol_m:
        st.markdown('<div class="section-title">Semua model pada hari ini</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(baris_model), hide_index=True)

    with kol_i:
        master = baca_master()
        if not master.empty:
            hasil_master = master[(master['kode_stasiun'] == stasiun) & (master['tanggal'] == target)]
            if not hasil_master.empty:
                baris_m = hasil_master.iloc[0]
                masukan = pd.DataFrame(
                    {
                        't': [baris_m[f'{v}_lag1'] for v in VARIABEL],
                        't - 1': [baris_m[f'{v}_lag2'] for v in VARIABEL],
                        't - 2': [baris_m[f'{v}_lag3'] for v in VARIABEL],
                    },
                    index=VARIABEL,
                )
                st.markdown('<div class="section-title">Sub-indeks ISPU masukan model</div>', unsafe_allow_html=True)
                st.dataframe(masukan)
                st.caption(
                    'Nilai adalah sub-indeks ISPU, bukan konsentrasi mentah. Nilai kosong sempat diisi dengan nilai '
                    'hari sebelumnya (maksimal 2 hari berurutan).'
                )

    # --- Baris 6: Anjuran Kesehatan Berdasarkan Kategori Prediksi ---
    st.markdown(
        f'<div class="section-title">Apa artinya dan apa yang perlu dilakukan (prediksi {target.date()})</div>',
        unsafe_allow_html=True,
    )
    st.markdown(kartu_ispu(KATEGORI_ISPU[kode_prediksi], KAT_CLS[kode_prediksi]), unsafe_allow_html=True)

    catatan_tambahan = (
        'Pada penelitian ini kelas Tidak Sehat juga mencakup Sangat Tidak Sehat (4 kejadian). Anjuran untuk kategori yang '
        'lebih buruk ada di halaman Info ISPU dan kesehatan. '
        if kode_prediksi == 2
        else ''
    )
    st.caption(
        catatan_tambahan
        + 'Sumber: Lampiran II Permen LHK No. 14 Tahun 2020. Anjuran mengikuti kategori hasil prediksi, '
        'padahal prediksi bisa keliru (lihat Evaluasi model)'
    )


# ---------------------------------------------------------------------
# 9. HALAMAN EVALUASI MODEL (MEMBUNGKUS 3 TAB EVALUASI)
# ---------------------------------------------------------------------
def halaman_evaluasi(prediksi):
    st.markdown(
        '<div class="section-title">Evaluasi model pada data uji Januari sampai November 2025</div>',
        unsafe_allow_html=True,
    )
    tab1, tab2, tab3 = st.tabs(['Perbandingan model', 'Stabilitas', 'Feature importance'])
    with tab1:
        halaman_perbandingan(prediksi)
    with tab2:
        halaman_stabilitas()
    with tab3:
        halaman_importance()


# ---------------------------------------------------------------------
# 10. HALAMAN INFO ISPU DAN KESEHATAN
# ---------------------------------------------------------------------
def halaman_info():
    st.markdown('<div class="section-title">Panduan kategori ISPU</div>', unsafe_allow_html=True)
    st.write(
        'ISPU adalah angka tanpa satuan yang menggambarkan mutu udara ambien dan dampaknya bagi kesehatan. '
        'Kategori suatu hari ditentukan dari nilai ISPU tertinggi di antara parameter yang diukur. Isi halaman ini '
        'mengikuti Lampiran II Peraturan Menteri LHK Nomor 14 Tahun 2020 (Berita Negara Republik Indonesia Tahun 2020 Nomor 774).'
    )
    kelas_css = ['baik', 'sedang', 'tidaksehat', 'sangat', 'berbahaya']
    for info, css in zip(KATEGORI_ISPU, kelas_css):
        st.markdown(kartu_ispu(info, css), unsafe_allow_html=True)

    st.caption(
        'Penelitian ini memakai tiga kelas. Sangat Tidak Sehat (4 kejadian pada data) digabung ke Tidak Sehat. '
        'Informasi ini bersifat umum dan bukan nasihat medis.'
    )


# ---------------------------------------------------------------------
# 11. PROGRAM UTAMA (PINTU MASUK EKSEKUSI APLIKASI)
# ---------------------------------------------------------------------
def main():
    # Langkah 1: Pastikan semua file CSV yang wajib ada benar-benar tersedia di folder Data
    berkas_wajib = ['tabel_perbandingan_akhir_angka.csv', 'tabel_perbandingan_akhir_teks.csv'] + list(PREDIKSI.values())
    berkas_hilang = [b for b in berkas_wajib if not (FOLDER_DATA / b).exists()]
    if berkas_hilang:
        st.error('Berkas berikut belum ada di folder Data: ' + ', '.join(berkas_hilang))
        st.stop()  # Hentikan program secara aman agar tidak muncul pesan error yang membingungkan

    # Langkah 2: Terapkan tema CSS dan muat dataset utama
    st.markdown(CSS, unsafe_allow_html=True)
    prediksi = baca_prediksi()
    angka = baca_tabel_angka()

    # Langkah 3: Tampilkan header dan banner peringatan di bagian paling atas
    st.markdown('<div class="nav-logo">ISPU H+1 <span>Jakarta, prediksi kategori hari berikutnya</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="banner"><b>Evaluasi pada data historis.</b> Dashboard ini menampilkan hasil model pada data uji '
        '2025, bukan prakiraan resmi. Setiap prediksi ditampilkan berdampingan dengan kategori sebenarnya.</div>',
        unsafe_allow_html=True,
    )

    # Langkah 4: Buat tombol navigasi dan tampilkan halaman sesuai pilihan pengguna
    halaman = st.radio(
        'Navigasi',
        ['Beranda', 'Evaluasi model', 'Info ISPU dan kesehatan'],
        horizontal=True,
        label_visibility='collapsed',
        key='nav',
    )

    if halaman == 'Beranda':
        halaman_beranda(prediksi, angka)
    elif halaman == 'Evaluasi model':
        halaman_evaluasi(prediksi)
    else:
        halaman_info()

    st.caption(CATATAN)


# Baris standar Python: jalankan fungsi main() hanya jika file ini dijalankan langsung (bukan di-import)
if __name__ == '__main__':
    main()
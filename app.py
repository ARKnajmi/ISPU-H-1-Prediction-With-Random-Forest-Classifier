# =====================================================================
# DASHBOARD EVALUASI MODEL PREDIKSI KATEGORI ISPU HARI BERIKUTNYA (H+1)
# DKI Jakarta, data uji Januari sampai November 2025
#
# Cara menjalankan (dari folder Dashboard):
#     pip install streamlit pandas numpy matplotlib scikit-learn joblib
#     streamlit run app.py
#
# Struktur folder yang dibutuhkan (sama dengan folder notebook):
#     Skripsi/Notebook, Skripsi/Data, Skripsi/Model, Skripsi/Dashboard/app.py
# =====================================================================
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

# ---------------------------------------------------------------------
# 1. PENGATURAN DAN KONSTANTA
# ---------------------------------------------------------------------
BASE = Path(__file__).resolve().parent.parent   # folder Skripsi (satu tingkat di atas Dashboard)
DATA = BASE / 'Data'
MODEL = BASE / 'Model'

NAMA_KELAS = ['Baik', 'Sedang', 'Tidak Sehat']           # kode 0, 1, 2
WARNA_KELAS = ['#2e9e44', '#2f6fb5', '#e0a800']           # warna kategori ISPU
WARNA_TEKS = ['white', 'white', 'black']                   # warna huruf agar tetap terbaca
NAMA_STASIUN = {'DKI1': 'DKI1 (Bundaran HI)', 'DKI2': 'DKI2 (Kelapa Gading)', 'DKI3': 'DKI3 (Jagakarsa)',
                'DKI4': 'DKI4 (Lubang Buaya)', 'DKI5': 'DKI5 (Kebon Jeruk)'}
VARIABEL = ['pm10', 'pm25', 'so2', 'co', 'o3', 'no2', 'max']

# Model utama dashboard. Nilainya bisa ditimpa oleh Data/model_dashboard.json dari notebook 07
MODEL_UTAMA = 'RF GS + class_weight (F1 weighted)'
FILE_MODEL = 'rf_cw_f1w.joblib'
berkas_pilihan = DATA / 'model_dashboard.json'
if berkas_pilihan.exists():
    with open(berkas_pilihan) as f:
        info_pilihan = json.load(f)
    MODEL_UTAMA = info_pilihan.get('model_dashboard', MODEL_UTAMA)
    FILE_MODEL = info_pilihan.get('file_model', FILE_MODEL)

# Berkas prediksi data uji (seed 42) dari notebook 04, 05, 06a, dan 06b
PREDIKSI = {'RF default': 'prediksi_rf_default.csv',
            'RF Grid Search': 'prediksi_rf_gridsearch.csv',
            'RF GS + class_weight (F1 weighted)': 'prediksi_rf_cw_f1w.csv',
            'RF GS + SMOTENC (F1 weighted)': 'prediksi_rf_smote_f1w.csv'}

CATATAN = ('Dashboard ini mengevaluasi model pada data historis (data uji Januari sampai November 2025). '
           'Ini bukan prakiraan kualitas udara. Untuk informasi resmi, rujuk portal resmi Pemprov DKI Jakarta.')

st.set_page_config(page_title='Evaluasi Model ISPU H+1 Jakarta', layout='wide')


# ---------------------------------------------------------------------
# 2. FUNGSI MEMBACA DATA (hasilnya disimpan sementara agar dashboard cepat)
# ---------------------------------------------------------------------
@st.cache_data
def baca_tabel_angka():
    # File angka punya dua baris judul (nama ukuran, lalu mean atau std), jadi dirapikan manual
    mentah = pd.read_csv(DATA / 'tabel_perbandingan_akhir_angka.csv', header=None)
    kolom = list(zip(mentah.iloc[0, 1:], mentah.iloc[1, 1:]))
    isi = mentah.iloc[3:].copy()
    isi.index = isi.iloc[:, 0]
    isi = isi.iloc[:, 1:]
    isi.columns = pd.MultiIndex.from_tuples(kolom)
    return isi.apply(pd.to_numeric, errors='coerce')


@st.cache_data
def baca_tabel_teks():
    return pd.read_csv(DATA / 'tabel_perbandingan_akhir_teks.csv', index_col=0)


@st.cache_data
def baca_prediksi():
    # Satu tabel per model. Kolom: tanggal, kode_stasiun, target_kode, kemarin_asli, prediksi, p_baik, dst
    return {nama: pd.read_csv(DATA / berkas, parse_dates=['tanggal']) for nama, berkas in PREDIKSI.items()}


@st.cache_data
def baca_lipatan():
    berkas = sorted(DATA.glob('hasil_lipatan_skenario*.csv'))
    return pd.concat([pd.read_csv(b) for b in berkas], ignore_index=True) if berkas else pd.DataFrame()


@st.cache_data
def baca_master():
    berkas = DATA / 'ISPU_Jakarta_Master_Clean.csv'
    return pd.read_csv(berkas, parse_dates=['tanggal']) if berkas.exists() else pd.DataFrame()


@st.cache_resource
def muat_model(nama_berkas):
    return joblib.load(MODEL / nama_berkas)


# ---------------------------------------------------------------------
# 3. FUNGSI BANTU PERHITUNGAN DAN GAMBAR
# ---------------------------------------------------------------------
def tabel_model(prediksi, nama):
    # Tabel (target, prediksi) untuk satu model. Persistence memakai kategori kemarin sebagai tebakan
    dasar = next(iter(prediksi.values()))   # semua model punya baris dan kolom kemarin_asli yang sama
    if nama == 'Persistence':
        hasil = dasar[['tanggal', 'kode_stasiun', 'target_kode']].copy()
        hasil['prediksi'] = dasar['kemarin_asli'].astype(int)
        return hasil
    return prediksi[nama][['tanggal', 'kode_stasiun', 'target_kode', 'prediksi']].copy()


def hitung_metrik(y, p):
    return {'Akurasi': accuracy_score(y, p),
            'F1 weighted': f1_score(y, p, average='weighted', zero_division=0),
            'F1 macro': f1_score(y, p, average='macro', zero_division=0),
            'Recall Tidak Sehat': float(recall_score(y, p, labels=[2], average=None, zero_division=0)[0]),
            'Presisi Tidak Sehat': float(precision_score(y, p, labels=[2], average=None, zero_division=0)[0])}


def gambar_konfusi(y, p, judul):
    # Kiri jumlah hari, kanan persentase per baris (diagonal sama dengan recall tiap kelas)
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    cm_persen = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, sumbu = plt.subplots(1, 2, figsize=(10, 4))
    for ax, nilai, fmt, sub in [(sumbu[0], cm, '{:d}', 'Jumlah hari'),
                                (sumbu[1], cm_persen, '{:.0%}', 'Persentase per baris')]:
        ax.imshow(nilai, cmap='Blues')
        ax.set_xticks(range(3))
        ax.set_xticklabels(NAMA_KELAS)
        ax.set_yticks(range(3))
        ax.set_yticklabels(NAMA_KELAS)
        ax.set_xlabel('Kelas prediksi')
        ax.set_ylabel('Kelas sebenarnya')
        ax.set_title(sub)
        ax.grid(False)
        batas = nilai.max() / 2
        for i in range(3):
            for j in range(3):
                ax.text(j, i, fmt.format(nilai[i, j]), ha='center', va='center',
                        color='white' if nilai[i, j] > batas else 'black', fontsize=11)
    fig.suptitle(judul)
    fig.tight_layout()
    return fig


def lencana(kode):
    # Kotak berwarna berisi nama kategori
    return (f"<div style='background:{WARNA_KELAS[kode]};color:{WARNA_TEKS[kode]};padding:10px;"
            f"border-radius:8px;text-align:center;font-weight:bold;font-size:20px'>{NAMA_KELAS[kode]}</div>")


# ---------------------------------------------------------------------
# 4. HALAMAN 1: PERBANDINGAN MODEL
# ---------------------------------------------------------------------
def halaman_perbandingan(prediksi):
    st.header('Perbandingan model')
    st.write('Semua model diuji pada baris data uji yang sama dengan baseline persistence. '
             'Nilai Random Forest adalah rata-rata lima seed acak, diikuti simpangan baku antar seed.')
    st.dataframe(baca_tabel_teks())

    # Grafik batang satu ukuran kinerja. Sumbu dimulai dari nol agar selisih tidak tampak dilebih-lebihkan
    angka = baca_tabel_angka()
    pilihan = {'F1 weighted': 'f1w', 'F1 macro': 'f1m', 'Recall Tidak Sehat': 'rec_ts',
               'Presisi Tidak Sehat': 'prec_ts', 'Akurasi': 'acc'}
    nama_ukuran = st.selectbox('Ukuran kinerja', list(pilihan), index=0)
    kode = pilihan[nama_ukuran]
    rata = angka[(kode, 'mean')]
    simpang = angka[(kode, 'std')].fillna(0)
    warna = ['#dd8452' if m == MODEL_UTAMA else '#999999' if m in ('Kelas mayoritas', 'Persistence') else '#4c72b0'
             for m in rata.index]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rata) + 1.5))
    ax.barh(range(len(rata)), rata.values, xerr=simpang.values, color=warna, capsize=3)
    ax.axvline(rata['Persistence'], color='black', linestyle='--', label='Persistence')
    ax.set_yticks(range(len(rata)))
    ax.set_yticklabels(list(rata.index))
    ax.invert_yaxis()
    ax.set_xlabel(nama_ukuran)
    ax.set_title(f'{nama_ukuran} pada data uji 2025 (oranye = model dashboard)')
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)

    # Matriks konfusi dan ukuran per stasiun, dihitung dari prediksi seed 42
    st.subheader('Matriks konfusi dan kinerja per stasiun')
    kolom1, kolom2 = st.columns(2)
    with kolom1:
        nama_model = st.selectbox('Model', ['Persistence'] + list(PREDIKSI), index=1 + list(PREDIKSI).index(MODEL_UTAMA)
                                  if MODEL_UTAMA in PREDIKSI else 0)
    with kolom2:
        stasiun = st.selectbox('Stasiun', ['Semua stasiun'] + list(NAMA_STASIUN), format_func=lambda k: NAMA_STASIUN.get(k, k))
    data = tabel_model(prediksi, nama_model)
    if stasiun != 'Semua stasiun':
        data = data[data['kode_stasiun'] == stasiun]
    st.caption(f'{len(data)} baris data uji. Dihitung dari prediksi satu model (seed 42), jadi bisa sedikit berbeda '
               'dari rata-rata lima seed di tabel atas.')
    st.dataframe(pd.DataFrame(hitung_metrik(data['target_kode'], data['prediksi']), index=[nama_model]).round(4))
    st.pyplot(gambar_konfusi(data['target_kode'], data['prediksi'], f'{nama_model} ({stasiun})'))


# ---------------------------------------------------------------------
# 5. HALAMAN 2: STABILITAS
# ---------------------------------------------------------------------
def halaman_stabilitas():
    st.header('Stabilitas model')

    st.subheader('Antar seed acak (data uji 2025)')
    st.write('Titik adalah rata-rata lima seed dan garis adalah simpangan baku. Garis pendek berarti hasilnya stabil.')
    angka = baca_tabel_angka()
    fig, sumbu = plt.subplots(1, 2, figsize=(11, 0.45 * len(angka) + 1.5), sharey=True)
    for ax, (kode, nama) in zip(sumbu, [('f1w', 'F1 weighted'), ('rec_ts', 'Recall Tidak Sehat')]):
        ax.errorbar(angka[(kode, 'mean')].values, range(len(angka)), xerr=angka[(kode, 'std')].fillna(0).values,
                    fmt='o', color='#4c72b0', capsize=3)
        ax.set_yticks(range(len(angka)))
        ax.set_yticklabels(list(angka.index))
        ax.set_title(nama)
        ax.invert_yaxis()
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader('Antar lipatan validasi kronologis (data latih)')
    lipatan = baca_lipatan()
    if lipatan.empty:
        st.info('Berkas hasil_lipatan_skenario*.csv belum ditemukan di folder Data.')
        return
    model_ada = list(lipatan['model'].unique())
    terpilih = st.multiselect('Model yang ditampilkan', model_ada,
                              default=[m for m in ['Persistence', 'RF default', 'RF Grid Search', MODEL_UTAMA] if m in model_ada])
    ukuran = st.selectbox('Ukuran', ['F1 weighted', 'Recall Tidak Sehat'], index=0)
    kolom = 'f1w' if ukuran == 'F1 weighted' else 'rec_ts'
    fig2, ax2 = plt.subplots(figsize=(8, 4.2))
    for m in terpilih:
        d = lipatan[lipatan['model'] == m]
        ax2.plot(d['lipatan'], d[kolom], marker='o', label=f"{m} (rata-rata {d[kolom].mean():.3f}, sd {d[kolom].std():.3f})")
    ax2.set_xlabel('Lipatan validasi (urut waktu)')
    ax2.set_ylabel(ukuran)
    ax2.set_xticks(sorted(lipatan['lipatan'].unique()))
    ax2.legend(fontsize=8)
    fig2.tight_layout()
    st.pyplot(fig2)
    st.dataframe(lipatan.groupby('model')[['f1w', 'f1m', 'rec_ts', 'prec_ts']].agg(['mean', 'std']).round(4))


# ---------------------------------------------------------------------
# 6. HALAMAN 3: FEATURE IMPORTANCE
# ---------------------------------------------------------------------
def halaman_importance():
    st.header('Feature importance')
    if not (MODEL / FILE_MODEL).exists():
        st.warning(f'Berkas model {FILE_MODEL} tidak ditemukan di folder Model.')
        return
    model = muat_model(FILE_MODEL)
    rf = model.named_steps['rf'] if hasattr(model, 'named_steps') else model   # pipeline SMOTENC menyimpan RF di langkah rf
    penting = pd.Series(rf.feature_importances_, index=list(rf.feature_names_in_)).sort_values(ascending=False)

    st.write(f'Model: {MODEL_UTAMA}. Nilai berbasis penurunan impurity (MDI) dan menunjukkan seberapa sering fitur '
             'dipakai pohon, bukan bukti sebab akibat. Kategori ISPU adalah versi kasar dari nilai max, '
             'jadi kode kategori sering tampak kurang penting.')
    top = st.slider('Jumlah fitur ditampilkan', 5, len(penting), 15)
    bagian = penting.head(top)
    fig, ax = plt.subplots(figsize=(8, 0.3 * top + 1.5))
    ax.barh(list(bagian.index[::-1]), bagian.values[::-1], color='#4c72b0')
    ax.set_xlabel('Importance (MDI)')
    fig.tight_layout()
    st.pyplot(fig)

    # Ringkasan per variabel dan per lag (jumlah importance tiap kelompok)
    per_variabel = penting.groupby([n.rsplit('_lag', 1)[0] for n in penting.index]).sum().sort_values()
    per_lag = penting.groupby([f't - {int(n[-1]) - 1}' if int(n[-1]) > 1 else 't' for n in penting.index]).sum()
    kolom1, kolom2 = st.columns(2)
    with kolom1:
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        ax2.barh(list(per_variabel.index), per_variabel.values, color='#55a868')
        ax2.set_title('Jumlah importance per variabel')
        fig2.tight_layout()
        st.pyplot(fig2)
    with kolom2:
        fig3, ax3 = plt.subplots(figsize=(5, 3.5))
        ax3.bar(list(per_lag.index), per_lag.values, color='#c44e52')
        ax3.set_title('Jumlah importance per lag (t adalah hari acuan)')
        fig3.tight_layout()
        st.pyplot(fig3)


# ---------------------------------------------------------------------
# 7. HALAMAN 4: PREDIKSI LAWAN KENYATAAN
# ---------------------------------------------------------------------
def halaman_prediksi(prediksi):
    st.header('Prediksi lawan kenyataan')
    st.write('Pilih stasiun dan hari acuan (t). Model memprediksi kategori ISPU hari berikutnya (t+1) dari nilai '
             'sub-indeks ISPU pada hari t, t-1, dan t-2. Hasilnya langsung dibandingkan dengan kategori sebenarnya.')
    utama = prediksi.get(MODEL_UTAMA, next(iter(prediksi.values())))
    kolom1, kolom2 = st.columns(2)
    with kolom1:
        stasiun = st.selectbox('Stasiun', list(NAMA_STASIUN), format_func=lambda k: NAMA_STASIUN[k])
    data_st = utama[utama['kode_stasiun'] == stasiun].sort_values('tanggal')
    if data_st.empty:
        st.warning('Tidak ada data uji untuk stasiun ini.')
        return
    # Hari acuan adalah sehari sebelum tanggal target yang tersedia
    pilihan_t = (data_st['tanggal'] - pd.Timedelta(days=1)).dt.date.tolist()
    with kolom2:
        t = st.selectbox('Hari acuan (t)', pilihan_t, format_func=lambda d: d.strftime('%Y-%m-%d'))
    tanggal_target = pd.Timestamp(t) + pd.Timedelta(days=1)
    baris = data_st[data_st['tanggal'] == tanggal_target].iloc[0]

    kode_t, kode_prediksi, kode_asli = int(baris['kemarin_asli']), int(baris['prediksi']), int(baris['target_kode'])
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f'**Kategori hari acuan (t): {t}**')
        st.markdown(lencana(kode_t), unsafe_allow_html=True)
    with k2:
        st.markdown(f'**Prediksi untuk t+1: {tanggal_target.date()}**')
        st.markdown(lencana(kode_prediksi), unsafe_allow_html=True)
    with k3:
        st.markdown('**Kategori sebenarnya (t+1)**')
        st.markdown(lencana(kode_asli), unsafe_allow_html=True)

    if kode_prediksi == kode_asli:
        st.success('Prediksi model sesuai dengan kategori sebenarnya.')
    else:
        st.error(f'Prediksi model ({NAMA_KELAS[kode_prediksi]}) berbeda dari kategori sebenarnya ({NAMA_KELAS[kode_asli]}).')

    # Peluang yang diberikan model untuk tiap kategori
    st.markdown('**Peluang prediksi model**')
    peluang = pd.DataFrame({'Kategori': NAMA_KELAS,
                            'Peluang': [baris['p_baik'], baris['p_sedang'], baris['p_tidak_sehat']]})
    fig, ax = plt.subplots(figsize=(6, 2.2))
    ax.barh(peluang['Kategori'], peluang['Peluang'], color=WARNA_KELAS)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    for i, v in enumerate(peluang['Peluang']):
        ax.text(v, i, f' {v:.0%}', va='center')
    fig.tight_layout()
    st.pyplot(fig)

    # Perbandingan semua model pada hari yang sama
    st.markdown('**Semua model pada hari ini**')
    baris_model = []
    for nama in ['Persistence'] + list(PREDIKSI):
        d = tabel_model(prediksi, nama)
        r = d[(d['kode_stasiun'] == stasiun) & (d['tanggal'] == tanggal_target)].iloc[0]
        baris_model.append({'Model': nama, 'Prediksi t+1': NAMA_KELAS[int(r['prediksi'])],
                            'Hasil': 'Sesuai' if int(r['prediksi']) == kode_asli else 'Berbeda'})
    st.dataframe(pd.DataFrame(baris_model))

    # Nilai masukan model (sub-indeks ISPU), diambil dari data siap model
    master = baca_master()
    if not master.empty:
        r = master[(master['kode_stasiun'] == stasiun) & (master['tanggal'] == tanggal_target)]
        if not r.empty:
            r = r.iloc[0]
            masukan = pd.DataFrame({'t': [r[f'{v}_lag1'] for v in VARIABEL],
                                    't - 1': [r[f'{v}_lag2'] for v in VARIABEL],
                                    't - 2': [r[f'{v}_lag3'] for v in VARIABEL]}, index=VARIABEL)
            masukan.loc['kategori (kode 0 sampai 2)'] = [r['target_kode_lag1'], r['target_kode_lag2'], r['target_kode_lag3']]
            st.markdown('**Nilai sub-indeks ISPU yang menjadi masukan model**')
            st.dataframe(masukan)
            st.caption('Nilai kosong pada sensor dapat terisi oleh imputasi maksimal 2 hari berurutan saat preprocessing.')

    with st.expander('Informasi kategori ISPU'):
        st.table(pd.DataFrame({'Kategori': ['Baik', 'Sedang', 'Tidak Sehat', 'Sangat Tidak Sehat', 'Berbahaya'],
                               'Rentang ISPU': ['1 - 50', '51 - 100', '101 - 200', '201 - 300', '301 atau lebih']}))
        st.caption('Rentang mengikuti Lampiran II Permen LHK No. 14 Tahun 2020 tentang Indeks Standar Pencemar Udara. '
                   'Kategori suatu hari ditentukan oleh nilai sub-indeks tertinggi dari semua parameter. '
                   'Penelitian ini menggabungkan Sangat Tidak Sehat ke Tidak Sehat sehingga ada tiga kelas.')


# ---------------------------------------------------------------------
# 8. PROGRAM UTAMA
# ---------------------------------------------------------------------
def main():
    # Pastikan semua berkas yang dibutuhkan ada sebelum halaman dibuat
    wajib = ['tabel_perbandingan_akhir_angka.csv', 'tabel_perbandingan_akhir_teks.csv'] + list(PREDIKSI.values())
    hilang = [b for b in wajib if not (DATA / b).exists()]
    if hilang:
        st.error('Berkas berikut belum ada di folder Data: ' + ', '.join(hilang))
        st.stop()
    prediksi = baca_prediksi()

    st.title('Evaluasi Model Prediksi Kategori ISPU Hari Berikutnya (H+1)')
    st.caption('DKI Jakarta, lima stasiun SPKU, Random Forest dibandingkan dengan baseline persistence')

    halaman = st.sidebar.radio('Halaman', ['Perbandingan model', 'Stabilitas', 'Feature importance',
                                           'Prediksi lawan kenyataan'])
    angka = baca_tabel_angka()
    st.sidebar.markdown('**Model dashboard**')
    st.sidebar.write(MODEL_UTAMA)
    st.sidebar.write(f"F1 weighted: {angka.loc[MODEL_UTAMA, ('f1w', 'mean')]:.4f}")
    st.sidebar.write(f"Persistence: {angka.loc['Persistence', ('f1w', 'mean')]:.4f}")
    st.sidebar.caption('Persistence tetap menjadi pembanding utama. Selisih kecil atau negatif tetap dilaporkan apa adanya.')

    if halaman == 'Perbandingan model':
        halaman_perbandingan(prediksi)
    elif halaman == 'Stabilitas':
        halaman_stabilitas()
    elif halaman == 'Feature importance':
        halaman_importance()
    else:
        halaman_prediksi(prediksi)
    st.caption(CATATAN)


if __name__ == '__main__':
    main()

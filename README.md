# Klasifikasi Tingkat Kemiskinan Kabupaten/Kota dengan Algoritma Non-ANN

Tugas Kelompok PKA. Membandingkan **Decision Tree, KNN, SVM (RBF), Regresi Logistik, Naive Bayes, dan Gradient Boosting**
(tanpa Random Forest) pada 514 kabupaten/kota, dengan Grid Search dan nested cross-validation.

## Isi repositori
```
notebooks/eksperimen_kemiskinan.ipynb   notebook untuk Google Colab (mandiri)
src/eksperimen_kemiskinan.py            versi skrip (jalankan dari terminal)
data/                                   taruh CSV di sini (tidak di-commit, lihat data/README.md)
hasil/                                  keluaran JSON
requirements.txt
```

## Menjalankan di Google Colab
1. Buka notebook dari GitHub: `https://colab.research.google.com/github/<USERNAME>/<NAMA-REPO>/blob/main/notebooks/eksperimen_kemiskinan.ipynb`
2. *Runtime → Run all*. Saat diminta, unggah file CSV dataset.
3. Evaluasi memakai beberapa menit. Untuk uji cepat ubah `N_REPEATS = 1` pada sel konfigurasi.

## Menjalankan di komputer sendiri
```bash
pip install -r requirements.txt
python src/eksperimen_kemiskinan.py data/Klasifikasi_Tingkat_Kemiskinan_di_Indonesia.csv
```

## Temuan utama
- Kelas miskin hanya 62 dari 514 daerah (12,1%); menebak semua "tidak miskin" sudah 87,9% akurat, jadi dipakai F1, recall, balanced accuracy, dan ROC-AUC.
- Kolom `P0` tidak dipakai sebagai fitur karena hampir identik dengan label (kebocoran label).
- Selisih antaralgoritma lebih kecil daripada simpangan baku; Grid Search tidak memberi perbaikan yang konsisten.
- Pada uji antar-provinsi F1 turun tajam (28-43%): daerah miskin terkonsentrasi di Papua, NTT, Papua Barat, dan Maluku.

## Sumber data
Berkas CSV yang sama tersedia di https://github.com/nailah-nur/klasifikasi-kemiskinan-miniprojectAI.

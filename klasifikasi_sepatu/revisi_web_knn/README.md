# LAB-CV // UTM — versi satu algoritma KNN

## Instalasi (Windows)
1. Ekstrak ZIP ini ke folder baru. Salin folder `dataset` dari website asli (berisi folder `Rapi` dan `Berantakan`) ke dalam folder `revisi_web_knn`, sejajar dengan `app.py`. CSV sudah disertakan. Jangan menyalin app.py atau train_dataset.py lama ke proyek baru.
2. Buka folder `revisi_web_knn` di VS Code. Gunakan Python 3.10–3.12.
3. Jalankan dari terminal PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
```

4. Buka http://127.0.0.1:8029. Tailwind, Chart.js, dan font menggunakan CDN sebagaimana website asli; koneksi internet diperlukan untuk styling/grafik lengkap. API tetap bekerja tanpa CDN.

## Evaluasi dan dataset
- CSV asli tetap 146 baris, 56 Rapi / 90 Berantakan. Satu salinan foto identik terkonfirmasi SHA-256, dikeluarkan saat pelatihan/evaluasi, bukan dihapus dari sumber. Model memakai 145 sampel.
- Pipeline StandardScaler + KNeighborsClassifier, Euclidean, voting seragam. Kandidat K 1,3,5,7,9,11; pemilihan dengan macro-F1. Nested Stratified CV outer 5-fold inner 3-fold, seed 42. Model aplikasi dilatih ulang menggunakan seluruh data unik dengan K hasil pencarian (K=1 pada CSV awal). Evaluasi tidak berasal dari model yang dilatih pada seluruh data.
- Sampel galeri berasal dari data latih (demo), sehingga jarak nol bisa terjadi. Bukan bukti generalisasi; gunakan foto baru untuk pengujian aplikasi.
- Grafik RGB adalah statistik deskriptif, bukan perhitungan klasifikasi. Tabel tetangga dan detail jarak menggunakan 24 fitur z-score backend (6 RGB + 5 GLCM 4-arah d=5 + 5 Warna/Spasial + 8 HOG). Energy mengikuti definisi sum(P^2) pada paper.
- `hasil_evaluasi.json` menyimpan hasil dari CSV terbaru (`dataset_24_fitur_sepatu.csv`). Untuk menjalankan eksperimen RGB dan RGB+GLCM+Spasial+HOG (24 fitur) lagi:

```powershell
.venv\Scripts\python model_knn.py
```

- Jika folder foto berubah, jalankan ekstraksi ulang terlebih dahulu (memproses gambar ukuran asli, dapat membutuhkan RAM dan waktu):

```powershell
.venv\Scripts\python ekstraksi_fitur_rgb_glcm.py
```

Kemudian klik **Muat Ulang CSV** pada website. Tombol hanya melatih ulang dari CSV; tidak memindai foto. Foto dengan lebih dari 20 megapiksel atau lebar kurang dari 2 piksel ditolak. Upload maksimum 10 MB.

## Pengujian
Sintaks Python dan JavaScript, endpoint dataset, dua upload foto asli (masing-masing kelas), kesamaan 11 fitur dengan CSV untuk dua foto itu, perhitungan jarak, endpoint sampel, akses foto statis, file rusak, dan retraining lulus. Chromium sistem tersedia, tetapi navigasi localhost diblokir oleh kebijakan lingkungan pengujian (ERR_BLOCKED_BY_ADMINISTRATOR); rendering dan interaksi browser lengkap belum diuji. Foto asli yang digunakan adalah data latih, bukan data uji independen. Foto burst/adegan serupa dapat memengaruhi estimasi CV; evaluasi per kelompok sesi belum dilakukan. Paper belum direvisi.

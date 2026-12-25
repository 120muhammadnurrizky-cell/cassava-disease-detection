# Cassava Leaf Doctor

Implementasi MobileNetV2 terkuantisasi untuk deteksi penyakit daun singkong pada aplikasi web dan desktop.

Proyek UAS Kecerdasan Buatan (TIN7127), *Development & Deployment of Multi-Platform AI Solutions*, domain Smart Agriculture.

## Anggota kelompok

| Nama | NIM |
|---|---|
| Muhammad Nur Rizky | 24552010120 |
| Dede Sulaiman | 24552010121 |
| Alim Dwi Widiyanto | 24552010100 |
| Rofif Ardiwan Prasetya | 24552010071 |
| Rafli Pasha Saputra | 24552010088 |

## Tautan

- **Demo web (publik):** https://cassava-leaf-doctor.streamlit.app
- **Repositori:** https://github.com/120muhammadnurrizky-cell/cassava-disease-detection
- **Video demo:** _(tautan menyusul)_

> Aplikasi gratis di Streamlit Cloud akan "tidur" bila lama tidak dibuka. Jika muncul tombol *Yes, get this app back up!*, klik tombol itu dan tunggu sekitar 1 menit.

## Daftar isi

- [Deskripsi](#deskripsi)
- [Fitur](#fitur)
- [Struktur repositori](#struktur-repositori)
- [Dataset dan pelatihan](#dataset-dan-pelatihan)
- [Hasil](#hasil)
- [Konsistensi lintas platform](#konsistensi-lintas-platform)
- [Cara menjalankan](#cara-menjalankan)
- [Catatan dan keterbatasan](#catatan-dan-keterbatasan)

## Deskripsi

Sistem mengklasifikasikan foto daun singkong ke 5 kelas: **CBB** (Bacterial Blight), **CBSD** (Brown Streak Disease), **CGM** (Green Mite), **CMD** (Mosaic Disease), dan **Healthy**. Model dilatih dengan transfer learning MobileNetV2, dikonversi ke ONNX, lalu dikompresi ke FP16 dan Int8. Satu set model yang sama dipakai oleh dua platform:

- **Web:** Streamlit (dapat diakses dari laptop maupun HP, termasuk kamera)
- **Desktop:** customtkinter (Windows, termasuk kamera lewat OpenCV)

Keduanya memakai modul inferensi yang sama (`common/inference.py`), sehingga hasil prediksi konsisten lintas platform.

**Teknologi:** Python 3.12, PyTorch (training), ONNX dan ONNX Runtime (inferensi), Streamlit, customtkinter, OpenCV, Pillow, NumPy, pandas.

## Fitur

- Upload foto atau ambil foto langsung dari kamera.
- Pilihan varian model (FP32 / FP16 / Int8) dan perbandingan ketiganya pada foto yang sama.
- Peta fokus area daun (explainability) dan peringatan bila foto kurang meyakinkan.
- Informasi penyakit, halaman evaluasi model, dan riwayat deteksi.

## Struktur repositori

```
cassava-disease-detection/
├── common/            # inferensi (ONNX Runtime), info penyakit, cek kualitas foto; dipakai web + desktop
├── desktop_app/       # aplikasi desktop (customtkinter)
├── evaluation/        # confusion matrix, history training, benchmark_final.csv, classification_report.csv
├── models/            # cassava_fp32_single.onnx, cassava_fp16.onnx, cassava_int8.onnx
├── notebooks/         # notebook Colab: training, kuantisasi, benchmark
├── web_app/           # aplikasi web (Streamlit) + requirements.txt untuk web
├── .gitignore         # mengecualikan riwayat_data/ dan file sementara
├── README.md
└── requirements.txt   # dependensi aplikasi desktop
```

Folder `riwayat_data/` dibuat otomatis saat aplikasi dijalankan (riwayat deteksi lokal) dan tidak disertakan di repositori.

## Dataset dan pelatihan

- Dataset: [Cassava Leaf Disease Classification](https://www.kaggle.com/competitions/cassava-leaf-disease-classification) (Kaggle), 21.397 gambar, 5 kelas, tidak seimbang (CMD dominan).
- Preprocessing: resize 224x224 (bilinear), normalisasi ImageNet.
- Split stratified 70/15/15 (train/val/test), `random_state=42`.
- Model: MobileNetV2 pretrained ImageNet, fine-tuning 2 fase (classifier saja, lalu seluruh layer).
- Penanganan imbalance dan overfitting: class weight (akar), label smoothing, augmentasi, OneCycle LR, pemilihan checkpoint berdasarkan val macro-F1.
- Kuantisasi Int8: static quantization (QDQ, per-channel), kalibrasi 200 gambar seimbang per kelas, conv pertama dan classifier akhir dibiarkan FP32. Konfigurasi dipilih di validation set.

## Hasil

Evaluasi pada test set (3.210 gambar).

| Varian | Ukuran (MB) | Accuracy | Macro-F1 | Latensi (ms) | RAM (MB) | Sama dgn FP32 (%) |
|---|---|---|---|---|---|---|
| FP32 | 8.89 | 0.8277 | 0.7192 | 8.83 | 101.9 | 100 |
| FP16 | 4.48 | 0.8280 | 0.7199 | 12.49 | 119.3 | 99.94 |
| Int8 | 2.62 | 0.8252 | 0.7155 | 7.04 | 82.8 | 97.20 |

Latensi dan RAM diukur di CPU Google Colab, rata-rata 200 run setelah 30 kali warm-up.

Metrik per kelas (FP32, test set):

| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| CBB | 0.505 | 0.626 | 0.559 |
| CBSD | 0.818 | 0.631 | 0.713 |
| CGM | 0.661 | 0.799 | 0.723 |
| CMD | 0.957 | 0.898 | 0.927 |
| Healthy | 0.615 | 0.747 | 0.674 |

Temuan utama:
- Int8 berukuran 3,4x lebih kecil dari FP32 dengan penurunan macro-F1 hanya 0,37 poin, serta paling cepat dan hemat memori.
- FP16 menjaga akurasi, tetapi tidak lebih cepat di CPU karena tidak ada dukungan FP16 native.
- CBB adalah kelas terlemah (F1 0.559) karena datanya paling sedikit (163 gambar di test set) dan sering tertukar dengan Healthy dan CBSD.

Confusion matrix, riwayat training, dan laporan per kelas ada di folder `evaluation/`.

## Konsistensi lintas platform

Lima foto daun (satu per kelas) diuji dengan tiga varian model di aplikasi web (URL publik) dan aplikasi desktop, total 15 pasangan hasil.

| Ukuran | Hasil |
|---|---|
| Kelas prediksi sama | 14 dari 15 pasangan |
| FP32 dan FP16 | identik (selisih confidence 0,0 poin pada 10 dari 10 pasangan) |
| Int8 | selisih confidence 0,5 sampai 2,8 poin (rata-rata 1,7 poin) |

Satu-satunya perbedaan kelas terjadi pada Int8 untuk foto dengan confidence rendah (sekitar 46%, dua kelas hampir seri). Dugaan penyebabnya adalah sensitivitas operasi integer pada model terkuantisasi terhadap CPU dan versi ONNX Runtime (server cloud berbeda dari laptop); dugaan ini belum diuji pada semua foto. Tabel lengkap ada di laporan.

## Cara menjalankan

Butuh Python 3.12. Clone repositori terlebih dahulu:

```bash
git clone https://github.com/120muhammadnurrizky-cell/cassava-disease-detection.git
cd cassava-disease-detection
```

**Web (lokal):**

```bash
pip install -r web_app/requirements.txt
python -m streamlit run web_app/app.py
```

Buka `http://localhost:8501`. Untuk membuka dari HP di jaringan Wi-Fi yang sama, jalankan dengan `--server.address 0.0.0.0` lalu buka `http://<IP-laptop>:8501`. Kamera di HP membutuhkan HTTPS, gunakan demo publik di atas.

**Desktop:**

```bash
pip install -r requirements.txt
python desktop_app/app.py
```

Kedua aplikasi menyediakan pilihan varian model (FP32 / FP16 / Int8) dan fitur perbandingan ketiga varian.

Latih ulang model lewat notebook di `notebooks/` (butuh GPU, misalnya Colab T4).

## Catatan dan keterbatasan

- Aplikasi bersifat pendukung keputusan, bukan diagnosis final.
- Kelas minoritas (terutama CBB) masih menjadi yang terlemah pada model ini.
- Kalibrasi Entropy tidak dijalankan karena keterbatasan RAM Colab gratis.
- Riwayat deteksi pada demo publik bersifat sementara (dapat hilang saat server restart) dan dibagi untuk semua pengunjung.
- Aplikasi desktop diuji di Windows.
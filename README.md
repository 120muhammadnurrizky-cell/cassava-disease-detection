# Cassava Leaf Doctor

Implementasi MobileNetV2 terkuantisasi untuk deteksi penyakit daun singkong pada aplikasi web dan desktop.

Proyek UAS Kecerdasan Buatan (TIN7127), domain Smart Agriculture.

## Deskripsi

Sistem mengklasifikasikan foto daun singkong ke 5 kelas: **CBB** (Bacterial Blight), **CBSD** (Brown Streak Disease), **CGM** (Green Mite), **CMD** (Mosaic Disease), dan **Healthy**. Model dilatih dengan transfer learning MobileNetV2, dikonversi ke ONNX, lalu dikompresi ke FP16 dan Int8. Satu set model yang sama dipakai oleh dua platform:

- **Web:** Streamlit
- **Desktop:** customtkinter

Keduanya memakai modul inferensi yang sama (`common/inference.py`), sehingga hasil prediksi konsisten lintas platform.

## Struktur repositori

```
cassava-disease-detection/
├── common/            # inferensi (ONNX Runtime) dan info penyakit, dipakai web + desktop
├── models/            # cassava_fp32_single.onnx, cassava_fp16.onnx, cassava_int8.onnx
├── web_app/           # aplikasi web (Streamlit)
├── desktop_app/       # aplikasi desktop (customtkinter)
├── notebooks/         # notebook Colab: training, kuantisasi, benchmark
├── evaluation/        # confusion matrix, history training, benchmark_final.csv
├── docs/              # laporan dan screenshot
├── requirements.txt
└── README.md
```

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

Temuan utama:
- Int8 berukuran 3,4x lebih kecil dari FP32 dengan penurunan macro-F1 hanya 0,37 poin, serta paling cepat dan hemat memori.
- FP16 menjaga akurasi, tetapi tidak lebih cepat di CPU karena tidak ada dukungan FP16 native.

Detail per kelas dan confusion matrix ada di folder `evaluation/`.

## Cara menjalankan

Butuh Python 3.12.

```bash
pip install -r requirements.txt
```

Web:

```bash
python -m streamlit run web_app/app.py
```

Buka `http://localhost:8501`.

Desktop:

```bash
python desktop_app/app.py
```

Kedua aplikasi menyediakan pilihan varian model (FP32 / FP16 / Int8) dan fitur perbandingan ketiga varian.

## Catatan

- Aplikasi bersifat pendukung keputusan, bukan diagnosis final.
- Kelas minoritas (terutama CBB) masih menjadi yang terlemah pada model ini.
- Kalibrasi Entropy tidak dijalankan karena keterbatasan RAM Colab gratis.
- Latih ulang model lewat notebook di `notebooks/` (butuh GPU, misalnya Colab T4).

## Anggota kelompok

- Muhammad Nur Rizky (24552010120)
- Nama 2 (NIM)
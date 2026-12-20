# Analisis Tingkat Karat pada Permukaan Paku Besi (HSV + GLCM + KNN)

Aplikasi web berbasis **Streamlit** untuk menganalisis tingkat karat pada citra permukaan paku besi ke dalam 3 kategori: **Tidak Berkarat**, **Berkarat Ringan**, dan **Berkarat Berat**.

## Fitur Utama

* **Pra-pemrosesan & Segmentasi Otomatis:** *Resize* tinggi 800 px, konversi *grayscale*, *Gaussian Blur*, *background correction* (`BG_KERNEL=101`), *Otsu thresholding*, morfologi (*closing* & *opening*), ekstraksi kontur terbesar, dan pemotongan *Region of Interest* (ROI).
* **Ekstraksi 7 Fitur:**
  * **Warna (HSV):** *Hue*, *Saturation*, *Value*
  * **Tekstur (GLCM horizontal, 256 level):** *Contrast*, *Correlation*, *Energy*, *Homogeneity*
* **Klasifikasi KNN:** Prediksi tingkat karat menggunakan model *K-Nearest Neighbors* ($k=3$) dengan konfigurasi default terbaik **`K1`**.
* **Pilihan Konfigurasi:** Mendukung perbandingan parameter `K1`, `K2`, dan `K3` melalui *sidebar*.
* **Ekspor Data:** Unduh hasil ekstraksi fitur dalam format `.csv`.

## Struktur File

```text
├── app.py                   # Antarmuka aplikasi Streamlit
├── pipeline_korosi.py       # Pipeline pra-pemrosesan, ROI, HSV, & GLCM
├── requirements.txt         # Daftar dependensi Python
└── model_knn_final.pkl      # Model KNN terlatih (opsional untuk prediksi)
```

## Cara Menjalankan di Lokal

1. **Install dependensi:**

   ```bash
   pip install -r requirements.txt
   ```
2. **Jalankan aplikasi:**

   ```bash
   streamlit run app.py
   ```

## Catatan

* Pastikan file `model_knn_final.pkl` berada satu folder dengan `app.py` agar fitur prediksi tingkat karat aktif. Jika belum tersedia, aplikasi tetap menampilkan hasil segmentasi dan ekstraksi fitur.
* Dikembangkan oleh **Kelompok 1** - Program Studi Teknik Informatika, Universitas Muhammadiyah Magelang (2026).
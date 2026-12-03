# Analisis Sentimen Ulasan Pengguna Aplikasi Stockbit pada Google Play Store Menggunakan Pendekatan SEMMA dengan Perbandingan Algoritma Klasifikasi

**Final Project Data Mining — Paralel A, Kelompok 2**  
Program Studi Sistem Informasi, Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jawa Timur (2026)

## Anggota Kelompok 2
- **Wahyu Setiawan** (`23082010142`)
- **Lingga Dwi Alfarizi** (`23082010146`)
- **M Ahnaf Zaki** (`23082010147`)

---

## Struktur Proyek

```text
final_project_datmin/
├── FP_DM_A_02_KODEPROGRAM.ipynb       # Notebook utama end-to-end SEMMA (Colab & lokal ready, sudah tereksekusi penuh)
├── app.py                             # Aplikasi dashboard interaktif Streamlit + Inference real-time & batch
├── requirements.txt                   # Daftar dependensi Python (siap Streamlit Community Cloud)
├── README.md                          # Dokumentasi struktur berkas dan panduan menjalankan proyek
├── .streamlit/
│   └── config.toml                    # Konfigurasi tema & server Streamlit
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # Modul pra-pemrosesan & leksikon InSet-Domain (idempotent, dipakai bersama)
│   ├── inference.py                   # Engine prediksi sentimen teks baru & explainability kata pemicu
│   └── train_pipeline.py              # Skrip pipeline SEMMA penuh untuk menghasilkan seluruh artefak & model
├── data/
│   ├── FP-DM-A-02-DATASET.csv         # Dataset mentah hasil scraping Google Play Store (10.000 sampel acak)
│   └── validasi_manual_terlabeli.csv  # 300 sampel ulasan terlabeli manual (gold standard di data uji)
├── lexicon/
│   ├── inset_positive.tsv             # Leksikon InSet positif (Koto & Rahmaningtyas, 2017)
│   ├── inset_negative.tsv             # Leksikon InSet negatif
│   ├── slang.csv                      # Kamus normalisasi bahasa tidak baku (colloquial-indonesian-lexicon)
│   └── stem_cache.json                # Cache hasil stemming Sastrawi agar eksekusi ulang berlangsung instan
├── artifacts/                         # Seluruh luaran metrik, CSV/JSON, grafik PNG, dan model terlatih (.joblib)
│   ├── figures/                       # Grafik resolusi tinggi untuk laporan & Streamlit
│   ├── model_best_raw.joblib          # Model terbaik hasil pemilihan CV (Linear SVC)
│   ├── model_svm_calibrated.joblib    # Model SVM terkalibrasi (probabilitas) untuk Inference
│   ├── model_logreg.joblib            # Model Logistic Regression terbaik
│   ├── model_nb.joblib                # Model Complement Naive Bayes terbaik
│   └── model_word_explainer.joblib    # Model Logistic Regression berbasis kata/bigram untuk explainability
└── docs/
    ├── laporan/                       # Dokumen laporan lengkap (.docx & .md) dan template PDF tautan Streamlit
    └── sheet/                         # Berkas dataset & validasi manual sumber asli
```

---

## Cara Menjalankan Proyek secara Lokal

1. **Instalasi dependensi**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Menjalankan ulang pelatihan & ekspor artefak (opsional, artefak sudah tersedia di `artifacts/`)**:
   ```bash
   python src/train_pipeline.py
   ```
3. **Menjalankan aplikasi Streamlit secara lokal**:
   ```bash
   streamlit run app.py
   ```
4. **Menjalankan Notebook**:
   Buka `FP_DM_A_02_KODEPROGRAM.ipynb` di Jupyter Notebook / VS Code / Google Colab. Seluruh cell dirancang idempotent dan dapat dijalankan berurutan dari atas ke bawah.

---

## Panduan Deploy ke Streamlit Community Cloud

1. Push repositori proyek ini ke GitHub (pastikan folder `src/`, `artifacts/`, `lexicon/`, `data/`, `app.py`, `requirements.txt`, dan `.streamlit/config.toml` ikut ter-commit).
2. Buka [https://share.streamlit.io](https://share.streamlit.io) dan masuk dengan akun GitHub.
3. Klik **New app** → pilih repositori, branch (`main`), dan Main file path: `app.py`.
4. Klik **Deploy!** — karena seluruh artefak dan model sudah diekspor di `artifacts/`, aplikasi akan langsung aktif tanpa perlu melakukan pelatihan ulang di server cloud.
5. Salin tautan aplikasi yang aktif ke berkas PDF tautan aplikasi untuk pengumpulan.

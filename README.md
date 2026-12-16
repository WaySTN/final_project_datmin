# 📈 Analisis Sentimen Ulasan Aplikasi Stockbit (Google Play Store) — SEMMA & Perbandingan Algoritma Klasifikasi

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://stockbit-sentimen-k2.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Framework](https://img.shields.io/badge/Methodology-SEMMA-0F766E)](#-alur-semma)

> **🚀 Dashboard & prediksi sentimen:** **[https://stockbit-sentimen-k2.streamlit.app/](https://stockbit-sentimen-k2.streamlit.app/)**  
> **📦 Repositori GitHub:** **[https://github.com/WaySTN/final_project_datmin](https://github.com/WaySTN/final_project_datmin)**

**Final Project Mata Kuliah Data Mining — Kelas A, Kelompok 2 (FP-DM-A-02)**
Program Studi Sistem Informasi, Fakultas Ilmu Komputer
Universitas Pembangunan Nasional "Veteran" Jawa Timur (2026)

---

## 👥 Anggota Kelompok 2

| No | Nama | NPM |
| :-: | :--- | :---: |
| 1 | **Wahyu Setiawan** | `23082010142` |
| 2 | **Lingga Dwi Alfarizi** | `23082010146` |
| 3 | **M Ahnaf Zaki** | `23082010147` |

---

## 🎯 Ringkasan Proyek

Proyek ini menganalisis sentimen ulasan pengguna aplikasi investasi saham **Stockbit** (`com.stockbit.android`) di Google Play Store Indonesia dengan kerangka **SEMMA (Sample, Explore, Modify, Model, Assess)** dan membandingkan tiga algoritma klasifikasi teks: **Complement Naïve Bayes**, **Linear Support Vector Machine (SVM)**, dan **Logistic Regression**.

- **Dataset**: `10.000` sampel acak (`random_state=42`) dari `10.228` ulasan bertanggal **1 April 2024 – 25 November 2026**, di-scrape pada 25 November 2026 dengan `google-play-scraper`. Rating bintang dan nama pengguna tidak disimpan.
- **Data bersih final**: **`7.267` ulasan unik** — Positif `3.903` (`53,7%`), Negatif `2.682` (`36,9%`), Netral `682` (`9,4%`).
- **Pelabelan**: leksikon **InSet** yang dikalibrasi untuk konteks aplikasi saham (stopword dikeluarkan dari leksikon, kata domain dinetralkan, bobot kata dominan dikoreksi), aturan negasi dan kata kontras, normalisasi kata tidak baku dan salah ketik, serta stemming Sastrawi dengan perlindungan `74` kata sentimen.
- **Kalibrasi leksikon** menaikkan kesesuaian label dengan 300 label manual dari **`57,33%` menjadi `82,00%`** (Cohen's kappa `0,32` → `0,69`).
- **Tanpa data leakage**: duplikat dihapus sebelum split, stratified split 80:20 (`5.813` latih / `1.454` uji) tanpa teks identik di kedua bagian, TF-IDF di dalam `Pipeline`, dan 300 sampel validasi manual diambil dari data uji.

---

## 🏆 Ringkasan Hasil

### 1. Perbandingan model (Stratified 5-Fold CV pada data latih & evaluasi data uji `n = 1.454`)

| Model | CV F1-Macro (latih) | Akurasi | Precision Macro | Recall Macro | **F1-Macro** | F1-Weighted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (kelas mayoritas) | — | `53,71%` | `0,1790` | `0,3333` | `0,2330` | `0,3754` |
| Naive Bayes (Complement) | `0,6623 ± 0,0162` | `83,01%` | `0,7650` | `0,6616` | `0,6724` | `0,8120` |
| **SVM (Linear)** ⭐ *(terpilih via CV)* | **`0,7704 ± 0,0126`** | **`85,49%`** | **`0,7661`** | `0,7672` | `0,7666` | `0,8550` |
| Logistic Regression | `0,7638 ± 0,0156` | **`85,49%`** | `0,7631` | **`0,7737`** | **`0,7680`** | **`0,8564`** |

Linear SVM dan Logistic Regression praktis setara (selisih F1-macro uji `0,0014`, di bawah simpangan baku CV). Linear SVM dipilih karena F1-macro CV tertinggi dan simpangan baku terkecil.

### 2. Validasi terhadap 300 label manual (konsensus 3 anggota, seluruhnya dari data uji)

| Sumber | Akurasi | F1-Macro | Cohen's Kappa |
| :--- | :---: | :---: | :---: |
| InSet mentah (tanpa kalibrasi) | `57,33%` | `0,4451` | `0,3173` |
| Pelabelan leksikon terkalibrasi | `82,00%` | `0,6821` | `0,6887` |
| **Model: SVM (Linear)** | **`82,33%`** | `0,6600` | **`0,6922`** |
| Model: Logistic Regression | `80,00%` | `0,6575` | `0,6557` |
| Model: Naive Bayes (Complement) | `81,33%` | `0,6008` | `0,6681` |

Kelas netral menjadi kelas tersulit, baik bagi leksikon maupun model.

---

## 💼 Sorotan Implikasi Bisnis

Pemetaan `7.267` ulasan bersih ke 7 aspek layanan (kamus kata kunci; satu ulasan boleh masuk lebih dari satu aspek):

| Aspek | Ulasan | % Positif | % Negatif | Net Sentiment |
| :--- | :---: | :---: | :---: | :---: |
| UI/UX, kemudahan & ramah pemula | `1.721` | `89,9%` | `7,7%` | **`+82,2`** |
| Kelengkapan fitur analitik & trading | `1.174` | `71,4%` | `23,9%` | `+47,4` |
| Permintaan fitur baru | `758` | `60,8%` | `27,3%` | `+33,5` |
| Layanan customer service | `630` | `40,5%` | `54,4%` | `−14,0` |
| Transaksi RDN, deposit & withdrawal | `758` | `28,5%` | `65,8%` | `−37,3` |
| Pendaftaran & verifikasi akun | `745` | `16,0%` | `77,2%` | `−61,2` |
| Stabilitas sistem & error | `986` | `9,2%` | `88,6%` | **`−79,4`** |

- **Kekuatan**: UI/UX yang ramah pemula dan kelengkapan fitur analitik.
- **Prioritas perbaikan**: stabilitas sistem saat jam pembukaan pasar (November 2025: `76,7%` ulasan negatif, versi `3.15.9`), verifikasi akun (lonjakan keluhan Januari 2026, versi `3.17.3`), transaksi RDN, dan customer service.
- **April 2026** mencatat volume ulasan tertinggi dengan `77,7%` ulasan positif (versi `3.20.0` dan `3.19.7`).

---

## 🔄 Alur SEMMA

| Tahap | Kegiatan | Cell notebook |
| :--- | :--- | :---: |
| Sample | Scraping Google Play, sampel acak 10.000 ulasan | 1–7 |
| Explore | Struktur data, duplikat, panjang ulasan, tren bulanan, versi, kata dominan | 8–12 |
| Modify | Pembersihan, normalisasi, kalibrasi leksikon, pelabelan, stopword, stemming, split 80:20 | 13–37 |
| Model | Pipeline TF-IDF, GridSearchCV 3 algoritma, eksperimen stemming | 38–40 |
| Assess | Evaluasi data uji, analisis kesalahan, validasi label manual, kata penentu, aspek, tren bulanan | 42–50 |
| Penyajian | Ekspor model & artefak, fungsi prediksi, aplikasi Streamlit | 51–54 |

---

## 🖥️ Fitur Aplikasi Streamlit

1. **🏠 Ringkasan & SEMMA** — KPI proyek, diagram alur SEMMA, funnel penyusutan data, dan distribusi split 80:20.
2. **📊 Eksplorasi Data (EDA)** — Statistik data mentah, distribusi panjang ulasan, tren bulanan, versi aplikasi, unigram & bigram.
3. **🏷️ Pelabelan & Validasi** — Dampak kalibrasi leksikon, distribusi dan tren sentimen, sentimen per versi, serta validasi 300 label manual.
4. **🤖 Perbandingan Model (Assess)** — Metrik CV & uji, confusion matrix 3 model, eksperimen stemming, kata penentu, dan analisis kesalahan.
5. **🔮 Prediksi Sentimen** — Prediksi ulasan baru beserta probabilitas, perbandingan 3 model, pembanding leksikon, tahapan pra-pemrosesan, kata pemicu, dan prediksi massal lewat CSV.
6. **💼 Implikasi Bisnis** — Tiga bulan lonjakan ulasan, peta prioritas 7 aspek layanan, dan matriks rekomendasi.

Aplikasi tidak melatih ulang model. Semua angka dan model dibaca dari folder `artifacts/` hasil notebook, dan fungsi pra-pemrosesan di `FP-DM-A-02-KODEPROGRAM-2.py` merupakan salinan langsung dari notebook, sehingga hasilnya sama dengan laporan.

---

## 📁 Struktur Repositori

Penamaan berkas mengikuti panduan Final Project: `FP-DM-[KELAS]-[NO. KELOMPOK]-[JENIS LUARAN]`. Kode program terdiri dari dua berkas, sehingga diberi nomor urut; README ini berfungsi sebagai berkas READ-ME.

```text
├── README.md                           # READ-ME: penjelasan setiap berkas dan cara menjalankan
├── FP-DM-A-02-REPORT.pdf               # Laporan Bab I–V, daftar pustaka, lampiran
├── FP-DM-A-02-KODEPROGRAM-1.ipynb      # Kode program 1: seluruh proses SEMMA (Cell 1–54)
├── FP-DM-A-02-KODEPROGRAM-2.py         # Kode program 2: aplikasi Streamlit
├── app.py                              # Entry point Streamlit Community Cloud (menjalankan KODEPROGRAM-2.py)
├── FP-DM-A-02-LINKSTREAMLIT.pdf        # Tautan aplikasi Streamlit & repositori GitHub
├── requirements.txt                    # Library aplikasi (scikit-learn harus 1.6.1, sama dengan notebook)
├── .gitignore                          # Pengecualian berkas cache & sementara
├── data/
│   ├── FP-DM-A-02-DATASET.csv          # Dataset mentah hasil scraping (10.000 ulasan)
│   └── validasi_manual.csv             # 300 ulasan data uji berlabel manual (dibaca Cell 45–46)
└── artifacts/                          # Hasil kode program 1 (Cell 12–52), dibaca kode program 2
    ├── figures/alur_semma.png
    ├── models.joblib                   # 3 model terlatih (pipeline TF-IDF + classifier)
    ├── preprocess_resources.joblib     # Leksikon, kamus gaul, stopword, aturan, cache stemming
    ├── meta.json, sample_info.json     # Ringkasan sampel, funnel, distribusi label
    ├── eda_*.csv / eda_summary.json    # Hasil EDA
    ├── cv_results.csv, metrics.csv, per_class_metrics.csv, confusion_matrices.json, feature_experiment.csv
    ├── errors.csv, gold_validation.csv, gold_per_class.csv, lexicon_calibration_effect.csv
    └── top_terms.csv, aspect_by_sentiment.csv, aspect_keywords.json, monthly_sentiment.csv, df_clean.csv
```

---

## ⚙️ Cara Menjalankan

**1. Kode program 1 (notebook)** — buka `FP-DM-A-02-KODEPROGRAM-1.ipynb` di Google Colab dan jalankan dari atas ke bawah. Unggah `data/FP-DM-A-02-DATASET.csv` saat diminta Cell 3b dan `data/validasi_manual.csv` saat diminta Cell 45. Scraping otomatis dilewati jika dataset sudah ada, sehingga hasilnya dapat direproduksi. Cell 54 mengunduh seluruh artefak dalam satu ZIP.

**2. Kode program 2 (Streamlit, lokal)**

```bash
pip install -r requirements.txt
streamlit run FP-DM-A-02-KODEPROGRAM-2.py
```

**Deploy ke Streamlit Community Cloud** — pilih repository `WaySTN/final_project_datmin`, branch `main`, *Main file path* `app.py` (atau `FP-DM-A-02-KODEPROGRAM-2.py`), dan Python **3.13** pada *Advanced settings*. Live app aktif di https://stockbit-sentimen-k2.streamlit.app/.

---

## 📚 Referensi Utama

- Azevedo, A., & Santos, M. F. (2008). KDD, SEMMA and CRISP-DM: A parallel overview. *Proceedings of the IADIS European Conference on Data Mining 2008*, 182–185.
- Koto, F., & Rahmaningtyas, G. Y. (2017). InSet lexicon: Evaluation of a word list for Indonesian sentiment analysis in microblogs. *IALP 2017*, 391–394.
- Salsabila, N. A., Winatmoko, Y. A., Septiandri, A. A., & Jamal, A. (2018). Colloquial Indonesian lexicon. *IALP 2018*, 226–229.
- Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). Tackling the poor assumptions of naive Bayes text classifiers. *ICML 2003*, 616–623.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

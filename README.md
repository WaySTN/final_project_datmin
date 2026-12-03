# 📈 Analisis Sentimen Ulasan Aplikasi Stockbit (Google Play Store) — SEMMA & Perbandingan Algoritma Klasifikasi

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://stockbit-sentimen-k2.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Framework](https://img.shields.io/badge/Methodology-SEMMA-0F766E)](https://stockbit-sentimen-k2.streamlit.app/)

> **🚀 Live Dashboard & Real-Time Inference:** **[https://stockbit-sentimen-k2.streamlit.app/](https://stockbit-sentimen-k2.streamlit.app/)**

**Final Project Mata Kuliah Data Mining — Kelas Paralel A, Kelompok 2**  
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

Proyek ini membangun sistem analisis sentimen ulasan pengguna aplikasi investasi saham **Stockbit** (`com.stockbit.android`) di Google Play Store Indonesia menggunakan pendekatan **SEMMA (Sample, Explore, Modify, Model, Assess)** serta membandingkan tiga algoritma klasifikasi teks: **Complement Naïve Bayes**, **Linear Support Vector Machine (SVM)**, dan **Logistic Regression**.

- **Dataset**: `10.000` sampel acak (`random_state=42`) dari `10.228` ulasan pada rentang **1 April 2024 – 24 November 2026** (di-scrape 25 November 2026 via `google-play-scraper`).
- **Data Bersih Final**: **`7.287` ulasan unik** — Positif `3.962` (`54,37%`), Negatif `2.622` (`35,98%`), Netral `703` (`9,65%`).
- **Pelabelan & Kalibrasi**: Leksikon **InSet** + `131` override domain Stockbit, netralisasi `169` kata non-sentimen, aturan negasi & kontras, proteksi stopword kata sentimen, dan *safe stemming* Sastrawi (`85` kata dilindungi).
- **Anti Data Leakage**: Stratified Split 80:20 (`5.830` latih / `1.457` uji) dengan `0` overlap `text_stem`, TF-IDF di dalam `Pipeline`, serta **300 sampel validasi manual (*gold standard*) terkunci 100% di data uji**.

---

## 🏆 Ringkasan Hasil Evaluasi Model

### 1. Perbandingan Performa (5-Fold Stratified CV & Data Uji `n = 1.457`)

| Model | CV F1-Macro (Train) | Test Accuracy | Test Precision Macro | Test Recall Macro | **Test F1-Macro** | Test F1-Weighted |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Kelas Mayoritas) | — | `54,36%` | `0,1812` | `0,3333` | `0,2348` | `0,3829` |
| Naive Bayes (Complement) | `0,6664 ± 0,0198` | `84,08%` | `0,8364` | `0,6623` | `0,6666` | `0,8166` |
| **SVM (Linear)** ⭐ *(Terpilih via CV)* | **`0,7917 ± 0,0069`** | **`88,33%`** | **`0,8200`** | `0,7991` | **`0,8079`** | **`0,8812`** |
| Logistic Regression | `0,7876 ± 0,0131` | `86,75%` | `0,7884` | **`0,8126`** | `0,7987` | `0,8699` |

### 2. Validasi 300 Gold Standard Manual (Zero Leakage)

| Sumber Prediksi | Accuracy | F1-Macro | Cohen's Kappa ($\kappa$) |
| :--- | :---: | :---: | :---: |
| Pelabelan Leksikon (InSet-Domain) | **`85,00%`** | `0,7086` | `0,7359` *(0 extreme flips)* |
| **Model: SVM (Linear)** | **`84,33%`** | `0,6865` | `0,7217` *(Substantial)* |
| Model: Logistic Regression | `83,00%` | `0,6923` | `0,7037` |
| Model: Naive Bayes (Complement) | `84,00%` | `0,6258` | `0,7102` |

---

## 💼 Sorotan Implikasi Bisnis

Pemetaan `7.287` ulasan bersih ke 7 aspek layanan Stockbit & 3 anomali temporal utama menghasilkan temuan strategis bagi **PT Stockbit Sekuritas Digital**:

- **Kekuatan Utama (Retensi & Growth)**: **UI/UX & Ramah Pemula** (`1.808` ulasan, **88,4% positif**, Net Sentiment `+81,2%`) dan **Fitur Analitik & Trading** (`1.120` ulasan, **77,5% positif**), memuncak pada rilis `v3.20.0` (April 2026: `1.930` ulasan mentah).
- **Prioritas Kritis (P0)**: **Stabilitas Sistem & Error Jam Perdagangan** (`906` ulasan, **89,7% negatif**, Net Sentiment `-81,5%`), ditunjukkan oleh krisis November 2025 (`v3.15.9`, `943` ulasan mentah, keluhan masif *error/reconnecting* pukul 09.00 WIB saat *open market*).
- **Prioritas Tinggi (P1)**: **Onboarding & Verifikasi Akun** (`511` ulasan, **81,2% negatif**, lonjakan Januari 2026 `v3.17.3`), **Transaksi RDN & Withdrawal** (`722` ulasan, **68,4% negatif**), dan **Respons Customer Service** (`586` ulasan, **52,9% negatif**).

---

## 🖥️ Fitur Aplikasi Web Streamlit

Aplikasi dapat diakses langsung di **[https://stockbit-sentimen-k2.streamlit.app/](https://stockbit-sentimen-k2.streamlit.app/)**:

1. **🏠 Ringkasan & SEMMA** — KPI proyek, diagram alur SEMMA, funnel penyusutan data, dan distribusi split 80:20.
2. **📊 Eksplorasi Data (EDA)** — Statistik struktur data, distribusi panjang ulasan, tren bulanan, top versi aplikasi, unigram & bigram interaktif.
3. **🏷️ Pelabelan & Validasi** — Statistik kalibrasi leksikon, tren sentimen bulanan & per versi, serta validasi 300 gold standard manual.
4. **🤖 Perbandingan Model (Assess)** — Metrik CV & uji, confusion matrix interaktif 3 model, eksperimen *stemming vs no-stemming*, error analysis, dan koefisien kata penentu Logistic Regression.
5. **🔮 Prediksi Sentimen (Inference)** — Prediksi sentimen teks ulasan baru **real-time** (beserta probabilitas 3 kelas, perbandingan 3 model + leksikon, tahapan pra-pemrosesan, dan grafik kata pemicu) serta **upload CSV batch** siap unduh.
6. **💼 Implikasi Bisnis** — Studi kasus lonjakan Nov 2025 / Jan 2026 / Apr 2026, peta 7 aspek layanan, dan matriks rekomendasi P0–P2.

---

## 📁 Struktur Repositori

```text
final_project_datmin/
├── app.py                                     # Aplikasi dashboard interaktif Streamlit + Inference
├── FP_DM_A_02_KODEPROGRAM.ipynb               # Notebook utama end-to-end SEMMA (20/20 cell tereksekusi penuh)
├── requirements.txt                           # Dependensi Python (kompatibel Python 3.13 & Streamlit Cloud)
├── README.md                                  # Dokumentasi proyek
├── .gitignore                                 # Pengecualian cache & berkas sementara
├── .streamlit/
│   └── config.toml                            # Konfigurasi tema dan server Streamlit
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                       # Modul pra-pemrosesan & leksikon InSet-Domain (idempotent)
│   ├── inference.py                           # Engine inference teks tunggal/batch & explainability kata pemicu
│   └── train_pipeline.py                      # Skrip reproduksi penuh SEMMA untuk menghasilkan artefak & model
├── data/
│   ├── FP-DM-A-02-DATASET.csv                 # Dataset mentah hasil scraping (10.000 sampel acak)
│   └── validasi_manual_terlabeli.csv          # 300 sampel validasi manual (gold standard di data uji)
├── lexicon/
│   ├── inset_positive.tsv                     # Leksikon InSet positif (Koto & Rahmaningtyas, 2017)
│   ├── inset_negative.tsv                     # Leksikon InSet negatif
│   ├── slang.csv                              # Colloquial Indonesian Lexicon (Salsabila et al., 2018)
│   └── stem_cache.json                        # Cache hasil stemming Sastrawi
├── artifacts/
│   ├── figures/                               # 9 grafik resolusi tinggi untuk laporan & dashboard
│   ├── model_best_raw.joblib                  # Model Linear SVM terbaik
│   ├── model_svm_calibrated.joblib            # Model Linear SVM terkalibrasi (probabilitas)
│   ├── model_logreg.joblib                    # Model Logistic Regression terbaik
│   ├── model_nb.joblib                        # Model Complement Naive Bayes terbaik
│   ├── model_word_explainer.joblib            # Model Logistic Regression kata/bigram untuk explainability
│   └── *.csv / *.json                         # Seluruh tabel metrik, EDA, validasi, error, dan topik bisnis
└── docs/
    ├── scraping/
    │   └── 00_log_scraping_playstore.ipynb    # Arsip log asli scraping Google Play Store (25 Nov 2026)
    └── laporan/
        ├── FP_DM_A_02_LAPORAN_FINAL.docx      # Laporan lengkap Bab I–V, Daftar Pustaka & Lampiran
        └── FP_DM_A_02_TAUTAN_STREAMLIT.docx   # Berkas tautan aplikasi Streamlit & repositori GitHub
```

---

## ⚙️ Cara Menjalankan Secara Lokal

```bash
# 1. Clone repositori
git clone https://github.com/WaySTN/final_project_datmin.git
cd final_project_datmin

# 2. Instalasi dependensi (disarankan Python 3.13)
pip install -r requirements.txt

# 3. Jalankan aplikasi dashboard Streamlit
streamlit run app.py

# 4. (Opsional) Reproduksi ulang seluruh pipeline pelatihan & artefak
python src/train_pipeline.py
```

---

## 📚 Referensi Utama

- Koto, F., & Rahmaningtyas, G. Y. (2017). *InSet lexicon: Evaluation of a word list for Indonesian sentiment analysis in microblogs*. IALP 2017, 391–394.
- Salsabila, N. A., Winatmoko, Y. A., Septiandri, A. A., & Jamal, A. (2018). *Colloquial Indonesian lexicon*. IALP 2018, 226–229.
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
- SAS Institute Inc. (2017). *SAS Enterprise Miner: SEMMA data mining methodology*.

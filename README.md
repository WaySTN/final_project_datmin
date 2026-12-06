# FP-DM-A-02 — Analisis Sentimen Ulasan Stockbit (SEMMA)

Kelompok 2 · Sistem Informasi · UPN "Veteran" Jawa Timur

## Isi berkas

| Berkas | Isi |
| --- | --- |
| `FP-DM-A-02-KODEPROGRAM.ipynb` | Notebook utama: seluruh proses SEMMA (Sample, Explore, Modify, Model, Assess) dan ekspor artefak. Jalankan dari atas ke bawah. |
| `FP-DM-A-02-DATASET.csv` | Dataset mentah hasil scraping Google Play Store (10.000 ulasan, 1 April 2024 – 24 November 2026). |
| `app.py` | Aplikasi Streamlit. Membaca folder `artifacts/` hasil notebook (tidak melatih ulang model). |
| `requirements.txt` | Library untuk menjalankan `app.py` (versi scikit-learn harus sama dengan notebook: 1.6.1). |
| `artifacts/` | Hasil notebook: ringkasan EDA, metrik, confusion matrix, validasi, aspek, `models.joblib`, `preprocess_resources.joblib`. |

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru (boleh public), lalu unggah `app.py`, `requirements.txt`, `README.md`, dan seluruh folder `artifacts/` (beserta isinya).
2. Buka https://share.streamlit.io, masuk dengan akun GitHub, pilih **Create app** → **Deploy a public app from GitHub**.
3. Pilih repository, branch `main`, dan file utama `app.py`.
4. Di **Advanced settings**, pilih Python **3.13** (sama dengan Colab), lalu **Deploy**.
5. Salin tautan aplikasi (`https://….streamlit.app`) ke berkas `FP-DM-A-02-LINKSTREAMLIT.pdf`.

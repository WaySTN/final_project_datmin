"""
Dashboard Interaktif & Inference Analisis Sentimen Ulasan Aplikasi Stockbit
Final Project Data Mining — Paralel A, Kelompok 2
Program Studi Sistem Informasi, UPN "Veteran" Jawa Timur (2026)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.inference import SentimentPredictor
from src.preprocessing import LABELS

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"
LEXICON_DIR = ROOT / "lexicon"
FIG_DIR = ARTIFACT_DIR / "figures"

COLOR_MAP = {"negatif": "#DC2626", "netral": "#64748B", "positif": "#16A34A"}
LABEL_DISPLAY = {"negatif": "Negatif", "netral": "Netral", "positif": "Positif"}

st.set_page_config(
    page_title="Analisis Sentimen Stockbit — SEMMA (Kelompok 2)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom subtle CSS for clean academic + executive look
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #0F766E 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-box h2 { margin: 0 0 0.35rem 0; font-size: 1.55rem; color: #FFFFFF; }
    .hero-box p { margin: 0; font-size: 0.95rem; opacity: 0.92; }
    .pred-card {
        padding: 1.25rem 1.4rem;
        border-radius: 12px;
        border-left: 6px solid #0F766E;
        background: #F8FAFC;
        margin-bottom: 1rem;
    }
    .pred-pos { border-left-color: #16A34A; background: #F0FDF4; }
    .pred-neg { border-left-color: #DC2626; background: #FEF2F2; }
    .pred-net { border-left-color: #64748B; background: #F8FAFC; }
    .small-muted { font-size: 0.85rem; color: #475569; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict:
    def read_json(name: str):
        return json.loads((ARTIFACT_DIR / name).read_text(encoding="utf-8"))

    def read_csv(name: str):
        return pd.read_csv(ARTIFACT_DIR / name)

    return {
        "sample_info": read_json("sample_info.json"),
        "eda_summary": read_json("eda_summary.json"),
        "lexicon_stats": read_json("lexicon_stats.json"),
        "split_summary": read_json("split_summary.json"),
        "model_meta": read_json("model_meta.json"),
        "cms": read_json("confusion_matrices.json"),
        "validation": read_json("label_validation.json"),
        "error_summary": read_json("error_summary.json"),
        "spike_months": read_json("spike_months.json"),
        "funnel": read_csv("funnel.csv"),
        "eda_length": read_csv("eda_length.csv"),
        "eda_monthly": read_csv("eda_monthly.csv"),
        "eda_versions": read_csv("eda_versions.csv"),
        "eda_topwords": read_csv("eda_topwords.csv"),
        "eda_bigrams": read_csv("eda_bigrams.csv"),
        "eda_duplicates": read_csv("eda_duplicates.csv"),
        "label_dist": read_csv("label_distribution.csv"),
        "sent_monthly": read_csv("sentiment_monthly.csv"),
        "sent_versions": read_csv("sentiment_versions.csv"),
        "top_terms_class": read_csv("top_terms_per_class.csv"),
        "cv_results": read_csv("cv_results.csv"),
        "feat_exp": read_csv("feature_experiment.csv"),
        "metrics": read_csv("metrics.csv"),
        "per_class": read_csv("per_class_metrics.csv"),
        "errors": read_csv("errors.csv"),
        "lr_coefs": read_csv("lr_top_features.csv"),
        "topics": read_csv("business_topics.csv"),
    }


@st.cache_resource(show_spinner="Memuat model klasifikasi & preprocessor...")
def load_predictor() -> SentimentPredictor:
    return SentimentPredictor(artifact_dir=ARTIFACT_DIR, lexicon_dir=LEXICON_DIR)


def plot_cm_plotly(matrix: list[list[int]], title: str, y_label: str = "Aktual", x_label: str = "Prediksi"):
    z = np.array(matrix)
    labels_cap = [LABEL_DISPLAY[l] for l in LABELS]
    fig = px.imshow(
        z,
        x=labels_cap,
        y=labels_cap,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="equal",
        title=title,
    )
    fig.update_layout(
        xaxis_title=x_label,
        yaxis_title=y_label,
        coloraxis_showscale=False,
        margin=dict(l=30, r=20, t=45, b=30),
        height=340,
    )
    fig.update_traces(textfont_size=14)
    return fig


def main():
    if not (ARTIFACT_DIR / "model_meta.json").exists():
        st.error(
            "Artefak model belum ditemukan di folder `artifacts/`. "
            "Jalankan `python src/train_pipeline.py` terlebih dahulu."
        )
        st.stop()

    art = load_artifacts()
    meta = art["model_meta"]
    split = art["split_summary"]
    val = art["validation"]
    sinfo = art["sample_info"]

    # Sidebar
    with st.sidebar:
        st.markdown("### 📈 Stockbit Sentiment SEMMA")
        st.caption("Final Project Data Mining — Paralel A, Kelompok 2")
        page = st.radio(
            "Navigasi Halaman",
            [
                "🏠 Ringkasan & SEMMA",
                "📊 Eksplorasi Data (EDA)",
                "🏷️ Pelabelan & Validasi",
                "🤖 Perbandingan Model (Assess)",
                "🔮 Prediksi Sentimen (Inference)",
                "💼 Implikasi Bisnis",
            ],
        )
        st.divider()
        st.markdown("**Anggota Kelompok 2:**")
        for ag in sinfo["anggota"]:
            st.markdown(f"- {ag['nama']} (`{ag['npm']}`)")
        st.caption("Program Studi Sistem Informasi\nUPN \"Veteran\" Jawa Timur (2026)")
        st.divider()
        st.metric("Model Terbaik (CV)", meta["best_model_name"])
        st.metric("Test F1-Macro", f"{meta['best_test_f1_macro']:.4f}")
        st.metric("Test Accuracy", f"{meta['best_test_accuracy']*100:.2f}%")

    # ------------------------------------------------------------------
    # HALAMAN 1: RINGKASAN & SEMMA
    # ------------------------------------------------------------------
    if page == "🏠 Ringkasan & SEMMA":
        st.markdown(
            """
            <div class="hero-box">
                <h2>Analisis Sentimen Ulasan Pengguna Aplikasi Stockbit di Google Play Store</h2>
                <p>Pendekatan Framework SEMMA (Sample, Explore, Modify, Model, Assess) dengan Perbandingan Algoritma Klasifikasi, Evaluasi Gold Standard, Implikasi Bisnis, dan Inference Real-Time.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sampel Mentah", f"{sinfo['n_sampled']:,}", f"Pool: {sinfo['n_pool_in_range']:,}")
        c2.metric("Data Bersih Final", f"{split['n_final']:,}", f"Train {split['n_train']:,} | Test {split['n_test']:,}")
        c3.metric(f"Model Terbaik: {meta['best_model_name']}", f"F1m {meta['best_test_f1_macro']:.4f}", f"Acc {meta['best_test_accuracy']*100:.2f}%")
        c4.metric(
            "Validasi Gold Standard (300)",
            f"Acc {val['model_vs_manual']['accuracy']*100:.1f}%",
            f"Kappa {val['model_vs_manual']['cohen_kappa']:.3f}",
        )

        st.subheader("Alur Penelitian Berbasis Framework SEMMA")
        semma_fig = FIG_DIR / "fig_0_semma_flow.png"
        if semma_fig.exists():
            st.image(str(semma_fig), width="stretch")

        col_l, col_r = st.columns([1.2, 1])
        with col_l:
            st.subheader("Funnel Penyusutan Data (Tahap Sample → Modify)")
            fig_f = go.Figure(
                go.Funnel(
                    y=art["funnel"]["tahap"],
                    x=art["funnel"]["jumlah"],
                    textinfo="value+percent initial",
                    marker=dict(color=["#1E3A8A", "#0F766E", "#0D9488", "#D97706", "#059669"]),
                )
            )
            fig_f.update_layout(height=360, margin=dict(l=10, r=20, t=10, b=10))
            st.plotly_chart(fig_f, width="stretch")

        with col_r:
            st.subheader("Ringkasan Dataset & Split 80:20")
            st.markdown(
                f"""
                - **Aplikasi**: `com.stockbit.android` (Google Play Store Indonesia)
                - **Rentang Tanggal Aktual**: `{sinfo['actual_min_date'][:10]}` s.d. `{sinfo['actual_max_date'][:10]}`
                - **Waktu Scraping**: `{sinfo['scrape_time']}`
                - **Atribut Digunakan**: `reviewId`, `content`, `at`, `appVersion` *(rating & username tidak digunakan)*
                - **Strategi Split**: Stratified 80:20 (`random_state=42`) dengan **0% overlap `text_stem`** dan **300/300 sampel validasi manual terkunci di Data Uji (0% leakage ke Data Latih)**.
                """
            )
            split_tbl = pd.DataFrame(
                {
                    "Kelas": [LABEL_DISPLAY[l] for l in LABELS],
                    "Train (80%)": [split["train_dist"][l] for l in LABELS],
                    "Test (20%)": [split["test_dist"][l] for l in LABELS],
                    "Total": [split["train_dist"][l] + split["test_dist"][l] for l in LABELS],
                }
            )
            split_tbl["Proporsi (%)"] = (split_tbl["Total"] / split["n_final"] * 100).round(2)
            st.dataframe(split_tbl, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # HALAMAN 2: EKSPLORASI DATA (EDA)
    # ------------------------------------------------------------------
    elif page == "📊 Eksplorasi Data (EDA)":
        st.title("📊 Tahap Explore — Exploratory Data Analysis (EDA)")
        eda = art["eda_summary"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Baris Mentah", f"{eda['n_rows']:,}")
        c2.metric("Missing `appVersion`", f"{eda['missing']['appVersion']:,}", f"{eda['missing']['appVersion']/eda['n_rows']*100:.1f}%")
        c3.metric("Duplikat Teks (lower)", f"{eda['n_duplicate_text']:,}", f"{eda['n_duplicate_text']/eda['n_rows']*100:.1f}%")
        c4.metric("Rata-rata Panjang", f"{eda['word_mean']} kata", f"Median {eda['word_median']} | <=5 kata: {eda['pct_le_5_words']}%")

        st.subheader("Tren Volume Ulasan per Bulan & 10 Versi Aplikasi Terbanyak")
        col1, col2 = st.columns([1.4, 1])
        with col1:
            fig_m = px.line(
                art["eda_monthly"],
                x="bulan",
                y="n_ulasan",
                markers=True,
                title="Jumlah Ulasan Mentah per Bulan (Apr 2024 – Nov 2026)",
                labels={"bulan": "Bulan", "n_ulasan": "Jumlah Ulasan"},
            )
            fig_m.update_traces(line_color="#2563EB", line_width=2.5)
            fig_m.add_annotation(x="2025-11", y=943, text="Lonjakan Nov 2025 (943)", showarrow=True, arrowhead=2, ay=-35)
            fig_m.add_annotation(x="2026-04", y=1930, text="Puncak Apr 2026 (1.930)", showarrow=True, arrowhead=2, ay=-25)
            fig_m.update_layout(height=390, xaxis_tickangle=-55)
            st.plotly_chart(fig_m, width="stretch")
        with col2:
            vdf = art["eda_versions"].iloc[::-1]
            fig_v = px.bar(
                vdf,
                x="n_ulasan",
                y="appVersion",
                orientation="h",
                title="10 Versi Aplikasi Terbanyak",
                labels={"n_ulasan": "Jumlah Ulasan", "appVersion": "Versi"},
                color_discrete_sequence=["#0F766E"],
            )
            fig_v.update_layout(height=390)
            st.plotly_chart(fig_v, width="stretch")

        st.subheader("Distribusi Panjang Ulasan & Teks Duplikat Terbanyak")
        col3, col4 = st.columns([1.3, 1])
        with col3:
            cap = st.slider("Batas potong tampilan panjang ulasan (kata)", 20, 96, 60, step=5)
            fig_len = px.histogram(
                art["eda_length"]["n_word"].clip(upper=cap),
                nbins=30,
                title=f"Distribusi Jumlah Kata per Ulasan (dipotong di {cap} kata)",
                labels={"value": "Jumlah Kata", "count": "Jumlah Ulasan"},
                color_discrete_sequence=["#2563EB"],
            )
            fig_len.update_layout(showlegend=False, height=340)
            st.plotly_chart(fig_len, width="stretch")
        with col4:
            st.markdown("**15 Teks Duplikat Terbanyak pada Dataset Mentah**")
            st.dataframe(art["eda_duplicates"], width="stretch", hide_index=True, height=300)

        st.subheader("Kata (Unigram) & Bigram Paling Dominan (Data Mentah)")
        top_n = st.slider("Jumlah kata/bigram teratas yang ditampilkan", 10, 30, 15, step=5)
        col5, col6 = st.columns(2)
        with col5:
            fig_u = px.bar(
                art["eda_topwords"].head(top_n).iloc[::-1],
                x="count",
                y="term",
                orientation="h",
                title=f"Top {top_n} Unigram",
                color_discrete_sequence=["#1D4ED8"],
            )
            fig_u.update_layout(height=420, yaxis_title="", xaxis_title="Frekuensi")
            st.plotly_chart(fig_u, width="stretch")
        with col6:
            fig_b = px.bar(
                art["eda_bigrams"].head(top_n).iloc[::-1],
                x="count",
                y="term",
                orientation="h",
                title=f"Top {top_n} Bigram",
                color_discrete_sequence=["#047857"],
            )
            fig_b.update_layout(height=420, yaxis_title="", xaxis_title="Frekuensi")
            st.plotly_chart(fig_b, width="stretch")

    # ------------------------------------------------------------------
    # HALAMAN 3: PELABELAN & VALIDASI
    # ------------------------------------------------------------------
    elif page == "🏷️ Pelabelan & Validasi":
        st.title("🏷️ Tahap Modify — Pelabelan Leksikon & Validasi Gold Standard")
        lx = art["lexicon_stats"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Kata Unik InSet Awal", f"{lx['inset_unique']:,}", f"Pos {lx['inset_pos']:,} | Neg {lx['inset_neg']:,}")
        c2.metric("Override Domain Stockbit", f"{lx['domain_overrides']}", "Termasuk perbaikan kata kebalik")
        c3.metric("Kata Netral & Stopword Dihapus", f"{lx['neutral_removed'] + lx['stopwords_removed']}", f"Stopword {lx['stopwords_removed']} | Netral {lx['neutral_removed']}")
        c4.metric("Ukuran Leksikon Final", f"{lx['final_size']:,}", f"Kata dilindungi stemming: {split['protected_stem_words']}")

        with st.expander("Ringkasan Perbaikan Leksikon & Aturan Sentimen (Audit Kualitas Data)"):
            st.markdown(
                """
                - **Koreksi Polaritas InSet yang Terbalik**: Kata seperti `bagus`, `lengkap`, `lambat`, `mempermudah` (-3 → +4), `layak` (-4 → +3), dan frasa `luar biasa` (-2 → +5) dikoreksi sesuai konteks ulasan aplikasi investasi.
                - **Netralisasi Kata Domain & Noise**: Kata netral domain saham (`saham`, `aplikasi`, `dana`, `harga`, `beli`, `jual`, `gabung`, `benar`, `biasa`, `jauh`, dll.) dikeluarkan agar tidak memicu bias polaritas.
                - **Aturan Negasi & Kontras Terukur**: Penanganan negasi `window=3`, pemisahan larangan `jangan` agar tidak membalik kata negatif menjadi positif, serta bobot kontras 2× (`tapi/namun/padahal/sayangnya`) yang dibatasi panjang klausa (`6 token`) dan hanya aktif setelah sentimen awal muncul.
                - **Proteksi Stopword & Stemming**: Kata sentimen (`ok/oke`, `tolong`, `kenapa`, negasi, kontras, serta seluruh `DOMAIN_LEXICON`) dilindungi agar tidak hilang saat stopword removal maupun rusak polaritasnya saat stemming Sastrawi.
                """
            )

        col1, col2 = st.columns([1, 1.5])
        with col1:
            ldf = art["label_dist"].copy()
            ldf["Label"] = ldf["label"].map(LABEL_DISPLAY)
            fig_d = px.pie(
                ldf,
                names="Label",
                values="count",
                hole=0.45,
                color="label",
                color_discrete_map=COLOR_MAP,
                title=f"Distribusi Sentimen Final (n = {split['n_final']:,})",
            )
            fig_d.update_traces(textinfo="label+percent+value")
            fig_d.update_layout(height=380)
            st.plotly_chart(fig_d, width="stretch")
        with col2:
            sm = art["sent_monthly"]
            fig_sm = go.Figure()
            for l in LABELS:
                fig_sm.add_trace(
                    go.Scatter(
                        x=sm["bulan"],
                        y=sm[l],
                        mode="lines+markers",
                        name=LABEL_DISPLAY[l],
                        line=dict(color=COLOR_MAP[l], width=2.2),
                    )
                )
            fig_sm.update_layout(
                title="Tren Sentimen Bulanan Ulasan Bersih",
                xaxis_title="Bulan",
                yaxis_title="Jumlah Ulasan",
                xaxis_tickangle=-55,
                height=380,
                legend_title="Sentimen",
            )
            st.plotly_chart(fig_sm, width="stretch")

        st.subheader("Komposisi Sentimen pada 10 Versi Aplikasi Terbanyak")
        sv = art["sent_versions"].melt(id_vars=["appVersion", "total"], value_vars=LABELS, var_name="Sentimen", value_name="Jumlah")
        sv["Label"] = sv["Sentimen"].map(LABEL_DISPLAY)
        fig_sv = px.bar(
            sv,
            x="appVersion",
            y="Jumlah",
            color="Sentimen",
            color_discrete_map=COLOR_MAP,
            barmode="stack",
            title="Distribusi Sentimen Berdasarkan Versi Aplikasi",
        )
        fig_sv.update_layout(height=360, xaxis_title="Versi Aplikasi", yaxis_title="Jumlah Ulasan Bersih")
        st.plotly_chart(fig_sv, width="stretch")

        st.divider()
        st.subheader("Validasi Terhadap 300 Sampel Manual (Gold Standard — 100% di Data Uji, Zero Leakage)")
        st.info(val["annotation_note"])

        vc1, vc2, vc3, vc4 = st.columns(4)
        lv = val["leksikon_vs_manual"]
        mv = val["model_vs_manual"]
        vc1.metric("Leksikon vs Manual — Accuracy", f"{lv['accuracy']*100:.2f}%", f"F1-macro: {lv['f1_macro']:.4f}")
        vc2.metric("Leksikon vs Manual — Cohen's κ", f"{lv['cohen_kappa']:.4f}", "Substantial agreement")
        vc3.metric(f"{mv['model']} vs Manual — Accuracy", f"{mv['accuracy']*100:.2f}%", f"F1-macro: {mv['f1_macro']:.4f}")
        vc4.metric(f"{mv['model']} vs Manual — Cohen's κ", f"{mv['cohen_kappa']:.4f}", "0% data bocor ke train")

        gold_tbl = [{"Sumber Prediksi": "Pelabelan Leksikon (InSet + Domain)", "Accuracy": lv["accuracy"], "F1-Macro": lv["f1_macro"], "Cohen's Kappa": lv["cohen_kappa"]}]
        for mname, mres in val["all_models_vs_manual"].items():
            gold_tbl.append({"Sumber Prediksi": f"Model: {mname}", "Accuracy": mres["accuracy"], "F1-Macro": mres["f1_macro"], "Cohen's Kappa": mres["cohen_kappa"]})
        st.dataframe(pd.DataFrame(gold_tbl), width="stretch", hide_index=True)

        cm1, cm2 = st.columns(2)
        with cm1:
            st.plotly_chart(
                plot_cm_plotly(lv["confusion"], "Confusion Matrix: Leksikon vs Manual (n=300)", "Label Manual", "Label Leksikon"),
                width="stretch",
            )
        with cm2:
            st.plotly_chart(
                plot_cm_plotly(mv["confusion"], f"Confusion Matrix: {mv['model']} vs Manual (n=300)", "Label Manual", f"Prediksi {mv['model']}"),
                width="stretch",
            )

    # ------------------------------------------------------------------
    # HALAMAN 4: PERBANDINGAN MODEL (ASSESS)
    # ------------------------------------------------------------------
    elif page == "🤖 Perbandingan Model (Assess)":
        st.title("🤖 Tahap Model & Assess — Perbandingan Algoritma & Interpretasi")

        st.subheader("1. Tabel Perbandingan Performa Model (5-Fold CV Train & Evaluasi Data Uji)")
        mdf = art["metrics"].merge(art["cv_results"][["model", "best_params", "waktu_detik"]], on="model", how="left")
        st.dataframe(mdf, width="stretch", hide_index=True)

        m_long = art["metrics"].melt(
            id_vars="model",
            value_vars=["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_m = px.bar(
            m_long,
            x="model",
            y="Skor",
            color="Metrik",
            barmode="group",
            text_auto=".3f",
            title=f"Perbandingan Metrik Evaluasi pada Data Uji (n = {split['n_test']:,})",
        )
        fig_m.update_layout(yaxis_range=[0, 1.08], xaxis_title="", height=410)
        st.plotly_chart(fig_m, width="stretch")

        st.subheader("2. Confusion Matrix & Metrik Per Kelas")
        col_cm1, col_cm2, col_cm3 = st.columns(3)
        model_names = ["Naive Bayes (Complement)", "SVM (Linear)", "Logistic Regression"]
        for col_c, mn in zip([col_cm1, col_cm2, col_cm3], model_names):
            with col_c:
                st.plotly_chart(
                    plot_cm_plotly(art["cms"][mn]["matrix"], mn, "Label Leksikon (Aktual)", "Prediksi Model"),
                    width="stretch",
                )

        sel_model = st.selectbox("Lihat detail metrik per kelas untuk model:", model_names, index=model_names.index(meta["best_model_name"]))
        st.dataframe(art["per_class"][art["per_class"]["model"] == sel_model], width="stretch", hide_index=True)

        st.subheader("3. Eksperimen Tambahan: Stemming vs Tanpa Stemming (5-Fold CV Data Latih)")
        fig_fe = px.bar(
            art["feat_exp"],
            x="model",
            y="cv_f1_macro",
            color="fitur",
            barmode="group",
            error_y="std",
            text_auto=".4f",
            title="Perbandingan F1-Macro CV: Fitur `text_stem` vs `text_nostem`",
            color_discrete_map={"text_stem": "#2563EB", "text_nostem": "#0D9488"},
        )
        fig_fe.update_layout(yaxis_range=[0.5, 0.88], xaxis_title="", height=360)
        st.plotly_chart(fig_fe, width="stretch")

        st.subheader("4. Kata & Bigram Paling Berpengaruh (Koefisien Logistic Regression)")
        n_coef = st.slider("Jumlah fitur teratas per kelas", 8, 20, 12, step=2)
        c_neg, c_net, c_pos = st.columns(3)
        for col_f, lab in zip([c_neg, c_net, c_pos], LABELS):
            sub = art["lr_coefs"][art["lr_coefs"]["label"] == lab].head(n_coef).iloc[::-1]
            fig_c = px.bar(
                sub,
                x="coef",
                y="term",
                orientation="h",
                title=f"Penentu Kelas {LABEL_DISPLAY[lab]}",
                color_discrete_sequence=[COLOR_MAP[lab]],
            )
            fig_c.update_layout(height=420, yaxis_title="", xaxis_title="Koefisien")
            col_f.plotly_chart(fig_c, width="stretch")

        st.subheader("5. Analisis Kesalahan Model Terbaik (Error Analysis)")
        es = art["error_summary"]
        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric("Jumlah Salah Prediksi", f"{es['n_errors']} / {es['n_test']}", f"Error rate {es['error_rate_pct']}%")
        ec2.metric("Mengandung Kata Kontras", f"{es['err_pct_kontras']}%", f"vs {es['test_pct_kontras']}% di seluruh test")
        ec3.metric("Skor Leksikon Tipis (|s| <= 2)", f"{es['err_pct_skor_tipis']}%", f"vs {es['test_pct_skor_tipis']}% di seluruh test")
        ec4.metric("Mengandung Negasi", f"{es['err_pct_negasi']}%")

        err_df = art["errors"].copy()
        err_df["pasangan"] = err_df["label"] + " → " + err_df["pred"]
        pairs = ["Semua"] + sorted(err_df["pasangan"].unique().tolist())
        chosen_pair = st.selectbox("Filter pasangan kesalahan (Leksikon → Prediksi):", pairs)
        if chosen_pair != "Semua":
            err_df = err_df[err_df["pasangan"] == chosen_pair]
        st.dataframe(
            err_df[["content", "label", "pred", "lex_score", "ada_kontras", "ada_negasi"]].head(50),
            width="stretch",
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # HALAMAN 5: PREDIKSI SENTIMEN (INFERENCE)
    # ------------------------------------------------------------------
    elif page == "🔮 Prediksi Sentimen (Inference)":
        st.title("🔮 Inference — Prediksi Sentimen Ulasan Baru")
        st.markdown(
            "Masukkan teks ulasan aplikasi Stockbit untuk memprediksi kelas sentimennya (`Positif`, `Netral`, atau `Negatif`) "
            "menggunakan pipeline pra-pemrosesan & model terlatih yang 100% identik dengan tahap pelatihan."
        )

        predictor = load_predictor()

        tab_single, tab_batch = st.tabs(["✍️ Prediksi Teks Tunggal", "📂 Prediksi Massal (Upload CSV)"])

        with tab_single:
            examples = {
                "Positif (UI/Pemula)": "Aplikasi sangat bagus, tampilan user friendly, dan sangat mempermudah pemula belajar saham!",
                "Negatif (Error Open Market)": "Parah banget tiap jam 9 pagi pas open market selalu error dan reconnecting terus, bikin rugi!",
                "Kontras (Bagus tapi Kendala RDN)": "Fitur chart lengkap dan bagus, tapi sayangnya withdraw ke RDN lama banget dan CS tidak balas.",
                "Netral (Pertanyaan)": "Cara ikut RUPS di emiten dan lihat jadwal dividen di Stockbit bagaimana ya?",
                "Koreksi Leksikon (Luar Biasa)": "Stockbit layak dapat bintang 10, luar biasa mantap dan tidak ada bug!",
            }

            st.caption("Pilih contoh cepat atau ketik ulasan Anda sendiri di bawah:")
            btn_cols = st.columns(len(examples))
            if "input_review_text" not in st.session_state:
                st.session_state["input_review_text"] = examples["Positif (UI/Pemula)"]
            for col_b, (ename, etext) in zip(btn_cols, examples.items()):
                if col_b.button(ename, width="stretch"):
                    st.session_state["input_review_text"] = etext

            col_in, col_cfg = st.columns([3, 1])
            with col_in:
                user_text = st.text_area(
                    "Teks Ulasan Pengguna:",
                    key="input_review_text",
                    height=115,
                    placeholder="Contoh: Aplikasi mudah dipahami untuk pemula, tapi kadang lemot saat jam bursa buka...",
                )
            with col_cfg:
                model_choice = st.selectbox(
                    "Model Klasifikasi:",
                    ["SVM (Linear)", "Logistic Regression", "Naive Bayes (Complement)"],
                    index=["SVM (Linear)", "Logistic Regression", "Naive Bayes (Complement)"].index(meta["best_model_name"]),
                )
                run_pred = st.button("🚀 Prediksi Sentimen", type="primary", width="stretch")

            if run_pred or user_text.strip():
                if not user_text.strip():
                    st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
                else:
                    res = predictor.predict(user_text, model_name=model_choice)
                    lab = res["label"]
                    conf = res["confidence"] * 100
                    css_cls = "pred-pos" if lab == "positif" else ("pred-neg" if lab == "negatif" else "pred-net")
                    emoji = "✅" if lab == "positif" else ("❌" if lab == "negatif" else "⚪")

                    st.markdown(
                        f"""
                        <div class="pred-card {css_cls}">
                            <h3 style="margin:0;">{emoji} Hasil Prediksi: {LABEL_DISPLAY[lab].upper()} &nbsp; <span style="font-size:1rem; font-weight:normal;">(Confidence: <b>{conf:.1f}%</b> — Model: {res['model_used']})</span></h3>
                            <p class="small-muted" style="margin-top:0.4rem; margin-bottom:0;">
                                Pembanding Leksikon InSet-Domain: <b>{LABEL_DISPLAY[res['preprocessing']['lex_label']]}</b> (skor = {res['preprocessing']['lex_score']:+d})
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if res["note"]:
                        st.info(res["note"])

                    p_col, e_col = st.columns([1, 1.2])
                    with p_col:
                        prob_df = pd.DataFrame(
                            {
                                "Sentimen": [LABEL_DISPLAY[l] for l in LABELS],
                                "key": LABELS,
                                "Probabilitas": [res["probabilities"][l] * 100 for l in LABELS],
                            }
                        )
                        fig_p = px.bar(
                            prob_df,
                            x="Probabilitas",
                            y="Sentimen",
                            orientation="h",
                            color="key",
                            color_discrete_map=COLOR_MAP,
                            text=prob_df["Probabilitas"].map(lambda v: f"{v:.1f}%"),
                            title="Distribusi Probabilitas Prediksi",
                        )
                        fig_p.update_layout(showlegend=False, xaxis_range=[0, 110], height=260, yaxis_title="")
                        st.plotly_chart(fig_p, width="stretch")

                    with e_col:
                        st.markdown("**Kata/Bigram Pemicu Prediksi (Kontribusi TF-IDF × Koefisien)**")
                        if res["top_contributors"]:
                            cdf = pd.DataFrame(res["top_contributors"]).iloc[::-1]
                            cdf["arah"] = np.where(cdf["contribution"] >= 0, "Mendukung", "Menahan")
                            fig_k = px.bar(
                                cdf,
                                x="contribution",
                                y="term",
                                orientation="h",
                                color="arah",
                                color_discrete_map={"Mendukung": COLOR_MAP[lab], "Menahan": "#94A3B8"},
                                title=f"Kontribusi Fitur Terhadap Kelas {LABEL_DISPLAY[lab]}",
                            )
                            fig_k.update_layout(height=260, yaxis_title="", xaxis_title="Skor Kontribusi")
                            st.plotly_chart(fig_k, width="stretch")
                        else:
                            st.caption("Tidak ada kata dalam teks yang masuk kosakata TF-IDF pelatihan.")

                    st.markdown("**Perbandingan Prediksi Antar-Model**")
                    comp_rows = []
                    for mn, mval in res["all_models"].items():
                        comp_rows.append(
                            {
                                "Model": mn,
                                "Prediksi": LABEL_DISPLAY[mval["label"]],
                                "Confidence": f"{mval['confidence']*100:.1f}%",
                                "P(Negatif)": f"{mval['probabilities']['negatif']*100:.1f}%",
                                "P(Netral)": f"{mval['probabilities']['netral']*100:.1f}%",
                                "P(Positif)": f"{mval['probabilities']['positif']*100:.1f}%",
                            }
                        )
                    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

                    with st.expander("🔍 Detail Tahapan Pra-Pemrosesan Teks (Transparansi Pipeline)"):
                        pr = res["preprocessing"]
                        st.markdown(f"- **1. Teks Asli**: `{pr['raw']}`")
                        st.markdown(f"- **2. Cleaning**: `{pr['clean']}`")
                        st.markdown(f"- **3. Normalisasi Slang & Typo**: `{pr['normalized']}`")
                        st.markdown(f"- **4. Teks Input Model (Stopword Removal + Safe Stemming)**: `{pr['text_stem']}`")
                        hits_str = ", ".join(pr["lex_hits"]) if pr["lex_hits"] else "(tidak ada kata leksikon)"
                        st.markdown(f"- **5. Hits Leksikon (Pembanding)**: `{hits_str}` (total skor `{pr['lex_score']:+d}`)")

        with tab_batch:
            st.markdown("Unggah file `.csv` berisi kolom ulasan (maks. disarankan 1.000 baris agar proses cepat).")
            uploaded = st.file_uploader("Upload file CSV", type=["csv"])
            if uploaded is not None:
                df_up = pd.read_csv(uploaded)
                st.write("Pratinjau data:", df_up.head(5))
                text_col = st.selectbox("Pilih kolom yang berisi teks ulasan:", df_up.columns.tolist())
                batch_model = st.selectbox(
                    "Model untuk prediksi batch:",
                    ["SVM (Linear)", "Logistic Regression", "Naive Bayes (Complement)"],
                    key="batch_model_select",
                )
                if st.button("Jalankan Prediksi Batch", type="primary"):
                    with st.spinner("Memprediksi seluruh ulasan..."):
                        out_df = predictor.predict_batch(df_up[text_col].fillna("").astype(str).tolist(), model_name=batch_model)
                    vc = out_df["prediksi_model"].value_counts().reindex(LABELS, fill_value=0)
                    bc1, bc2, bc3 = st.columns(3)
                    bc1.metric("Positif", int(vc["positif"]), f"{vc['positif']/len(out_df)*100:.1f}%")
                    bc2.metric("Netral", int(vc["netral"]), f"{vc['netral']/len(out_df)*100:.1f}%")
                    bc3.metric("Negatif", int(vc["negatif"]), f"{vc['negatif']/len(out_df)*100:.1f}%")
                    st.dataframe(out_df, width="stretch", hide_index=True)
                    st.download_button(
                        "⬇️ Unduh Hasil Prediksi (CSV)",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_sentimen_stockbit.csv",
                        mime="text/csv",
                    )

    # ------------------------------------------------------------------
    # HALAMAN 6: IMPLIKASI BISNIS
    # ------------------------------------------------------------------
    elif page == "💼 Implikasi Bisnis":
        st.title("💼 Implikasi & Rekomendasi Bisnis untuk PT Stockbit Sekuritas Digital")
        st.markdown(
            "Menjawab **Rumusan Masalah 2**: menerjemahkan pola sentimen, koefisien kata penentu, dan anomali temporal "
            "menjadi prioritas aksi strategis bagi pengembangan layanan aplikasi Stockbit."
        )

        st.subheader("1. Tiga Anomali Temporal Utama (Bukti Dampak Rilis & Insiden)")
        sp_cols = st.columns(3)
        sp_titles = {
            "2025-11": ("🚨 Krisis Stabilitas Open Market", "Dominasi keluhan error/reconnecting saat jam buka bursa (09.00 WIB) pada rilis v3.15.9."),
            "2026-01": ("🪪 Lonjakan Hambatan Verifikasi", "Banyak keluhan verifikasi akun/KTP lama dan pending pada rilis v3.17.3."),
            "2026-04": ("🚀 Lonjakan Apresiasi Positif", "Sentimen didominasi pujian UI/UX & kemudahan pemula pada rilis v3.20.0 & v3.19.7."),
        }
        for col_s, sp in zip(sp_cols, art["spike_months"]):
            title_s, desc_s = sp_titles[sp["bulan"]]
            with col_s:
                st.markdown(f"**{sp['bulan']} — {title_s}**")
                st.metric(
                    f"Ulasan Mentah: {sp['n_raw']:,} (Bersih: {sp['n_clean']:,})",
                    f"{sp['pct_positif']:.1f}% Pos | {sp['pct_negatif']:.1f}% Neg",
                )
                top_v = ", ".join(f"`v{k}` ({v})" for k, v in sp["top_versions"].items())
                st.caption(f"{desc_s}\n\nVersi utama: {top_v}")

        st.subheader("2. Peta Sentimen Berdasarkan 7 Aspek Layanan Stockbit")
        tdf = art["topics"].copy()
        t_melt = tdf.melt(id_vars=["topik", "jumlah_ulasan"], value_vars=["positif", "netral", "negatif"], var_name="Sentimen", value_name="Jumlah")
        fig_t = px.bar(
            t_melt,
            y="topik",
            x="Jumlah",
            color="Sentimen",
            orientation="h",
            color_discrete_map=COLOR_MAP,
            barmode="stack",
            title="Volume & Komposisi Sentimen per Aspek Bisnis (Multi-Label pada Korpus Bersih)",
        )
        fig_t.update_layout(height=420, yaxis={"categoryorder": "total ascending"}, yaxis_title="")
        st.plotly_chart(fig_t, width="stretch")

        st.dataframe(
            tdf[["topik", "jumlah_ulasan", "persen_korpus", "pct_positif", "pct_netral", "pct_negatif", "net_sentiment"]].rename(
                columns={
                    "topik": "Aspek Bisnis",
                    "jumlah_ulasan": "Ulasan",
                    "persen_korpus": "% Korpus",
                    "pct_positif": "% Positif",
                    "pct_netral": "% Netral",
                    "pct_negatif": "% Negatif",
                    "net_sentiment": "Net Sentiment (%)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        st.subheader("3. Matriks Prioritas Rekomendasi Strategis")
        rec_df = pd.DataFrame(
            [
                {
                    "Prioritas": "P0 — Kritis",
                    "Aspek": "Stabilitas Sistem Saat Open Market",
                    "Temuan Kuantitatif": "Aspek dengan persentase keluhan negatif tertinggi; krisis Nov 2025 (v3.15.9) mencatat lonjakan keluhan error/reconnecting/lag jam 09.00 WIB.",
                    "Aksi Bisnis yang Disarankan": "Auto-scaling infrastruktur menjelang jam 08.50–09.30 WIB, load testing pre-release wajib, circuit breaker & notifikasi status server real-time dalam aplikasi.",
                    "KPI Keberhasilan": "Penurunan keluhan error/lag >50% pada 2 rilis berikutnya; uptime >=99,95% pada jam perdagangan BEI.",
                },
                {
                    "Prioritas": "P1 — Tinggi",
                    "Aspek": "Transaksi RDN, Deposit & Withdrawal",
                    "Temuan Kuantitatif": "Keluhan dominan negatif terkait delay dana masuk/pencairan RDN dan ketidaksesuaian sinkronisasi saldo.",
                    "Aksi Bisnis yang Disarankan": "Tampilkan pelacak status transaksi RDN real-time (step-by-step), estimasi SLA pencairan yang transparan, dan peringatan otomatis bila bank RDN mengalami maintenance.",
                    "KPI Keberhasilan": "Penurunan tiket komplain RDN & waktu penyelesaian rekonsiliasi saldo <2 jam kerja.",
                },
                {
                    "Prioritas": "P1 — Tinggi",
                    "Aspek": "Onboarding, Verifikasi KTP & CS",
                    "Temuan Kuantitatif": "Lonjakan keluhan verifikasi pada Jan 2026 (v3.17.3) & keluhan lambatnya balasan CS (hapus akun, reject tanpa alasan jelas).",
                    "Aksi Bisnis yang Disarankan": "Perjelas alasan penolakan verifikasi secara spesifik di UI (OCR quality check sebelum submit), sediakan eskalasi tiket terstruktur & SLA respon live chat <15 menit di jam bursa.",
                    "KPI Keberhasilan": "First-pass verification rate >90%; penurunan rasio keluhan CS negatif di bawah 30%.",
                },
                {
                    "Prioritas": "P2 — Retensi & Growth",
                    "Aspek": "UI/UX Ramah Pemula & Fitur Analitik",
                    "Temuan Kuantitatif": "Keunggulan kompetitif terkuat Stockbit (sentimen sangat positif, memuncak pada v3.20.0 Apr 2026); pengguna meminta mode landscape tablet, akun demo, & pengembangan screener.",
                    "Aksi Bisnis yang Disarankan": "Pertahankan kesederhanaan UX untuk investor ritel Gen Z/Milenial, tambahkan panduan interaktif pemula, dan masukkan mode landscape/custom screener ke roadmap produk.",
                    "KPI Keberhasilan": "Mempertahankan Net Sentiment >+60% pada aspek UI/UX & adopsi fitur edukasi/screener meningkat.",
                },
                {
                    "Prioritas": "P2 — Operasional Data",
                    "Aspek": "Early Warning System Berbasis Model",
                    "Temuan Kuantitatif": f"Model {meta['best_model_name']} mencapai akurasi {meta['best_test_accuracy']*100:.1f}% (dan {val['model_vs_manual']['accuracy']*100:.1f}% pada gold standard manual).",
                    "Aksi Bisnis yang Disarankan": "Integrasikan pipeline inference ke pemantauan harian pasca-rilis versi baru untuk mendeteksi lonjakan sentimen negatif dalam 24 jam pertama (mencegah krisis berulang seperti v3.15.9).",
                    "KPI Keberhasilan": "Deteksi anomali rilis <24 jam pasca-rollout Play Store.",
                },
            ]
        )
        st.dataframe(rec_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()

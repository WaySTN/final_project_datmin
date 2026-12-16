"""
Dashboard Interaktif & Prediksi Sentimen Ulasan Aplikasi Stockbit
Final Project Data Mining — Kelas A, Kelompok 2 (FP-DM-A-02)
Program Studi Sistem Informasi, UPN "Veteran" Jawa Timur (2026)

Semua angka dibaca dari folder artifacts/ yang dihasilkan notebook FP-DM-A-02-KODEPROGRAM-1.ipynb,
dan fungsi pra-pemrosesan di bawah adalah salinan langsung dari notebook, sehingga hasil aplikasi
sama dengan laporan.
"""

import json
import re
import difflib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
FIG = ART / "figures"

LABELS = ["negatif", "netral", "positif"]
LABEL_DISPLAY = {"negatif": "Negatif", "netral": "Netral", "positif": "Positif"}
COLOR_MAP = {"negatif": "#DC2626", "netral": "#64748B", "positif": "#16A34A"}
MODEL_NAMES = ["Naive Bayes (Complement)", "SVM (Linear)", "Logistic Regression"]
ANGGOTA = [("Wahyu Setiawan", "23082010142"), ("Lingga Dwi Alfarizi", "23082010146"), ("M Ahnaf Zaki", "23082010147")]

# Kunci kamus gaul yang ditambahkan SETELAH `slang_values` dihitung di notebook (Cell 20).
LATE_SLANG_KEYS = {"jos", "joss", "joos", "manteup", "god", "gud", "riject", "direject",
                   "ngefreze", "ngefreeze", "dpet", "wd", "membatu", "membntu", "mambantu",
                   "trimakasih", "gass", "gasss", "sladonya", "toop", "keran", "juge", "acun", "apl"}


# =============================================================================
# PRA-PEMROSESAN — salinan fungsi notebook (Cell 17, 18, 20, 27, 29, 32, 34, 35)
# =============================================================================
class Preprocessor:
    def __init__(self, res, stemmer=None):
        self.lexicon = res["lexicon"]
        self.slang = res["slang"]
        self.stopwords = set(res["stopwords"])
        self.sastrawi_stop = set(res["sastrawi_stop"])
        self.negations = set(res["negations"])
        self.neg_targets = set(res["neg_targets"])
        self.contrast = set(res["contrast"])
        self.window = res["window"]
        self.contrast_w = res["contrast_w"]
        self.domain_lexicon = res["domain_lexicon"]
        self.fuzzy_targets = list(res["fuzzy_targets"])
        self.stem_cache = dict(res["stem_cache"])
        self.slang_values = {v for k, v in self.slang.items() if k not in LATE_SLANG_KEYS}
        self.stemmer = stemmer
        self._fuzzy_cache = {}

    @staticmethod
    def clean_text(text):                                     # Cell 17
        t = str(text).lower()
        t = re.sub(r"http\S+|www\.\S+", " ", t)
        t = re.sub(r"@\w+|#\w+", " ", t)
        t = re.sub(r"\b([a-z]+)2(nya)?\b", r"\1 \1", t)
        t = re.sub(r"[^a-z\s]", " ", t)
        t = re.sub(r"(.)\1{2,}", r"\1", t)
        return re.sub(r"\s+", " ", t).strip()

    def _normalize_base(self, w):                             # Cell 18
        if w in self.slang:
            return self.slang[w]
        if w.endswith("nya") and len(w) > 5:
            base = w[:-3]
            if base in self.lexicon or base in self.slang_values or base in self.slang:
                return self.slang.get(base, base)
        return w

    def _normalize_chain(self, w):                            # Cell 20
        out = self._normalize_base(w)
        if out != w and " " not in out and out in self.slang and self.slang[out] != out:
            out = self._normalize_base(out)
        return out

    def _fuzzy_fix(self, w):                                  # Cell 29
        if len(w) < 5 or w in self.lexicon or w in self.slang or w in self.sastrawi_stop:
            return w
        if w not in self._fuzzy_cache:
            m = difflib.get_close_matches(w, self.fuzzy_targets, n=1, cutoff=0.83)
            self._fuzzy_cache[w] = m[0] if m else w
        return self._fuzzy_cache[w]

    def normalize_token(self, w):
        out = self._normalize_chain(w)
        return self._fuzzy_fix(out) if " " not in out else out

    def normalize_slang(self, text):                          # Cell 18 + 27
        out = " ".join(self.normalize_token(w) for w in text.split())
        out = re.sub(r"\s+", " ", out).strip()
        return out.replace("terima kasih", "terimakasih")

    def _negate(self, window, mult):                          # Cell 34
        for k, t in enumerate(window):
            if self.lexicon.get(t, 0) != 0:
                return -self.lexicon[t] * mult, k + 1, t
            if t in self.neg_targets:
                nxt = window[k + 1] if k + 1 < len(window) else None
                if t == "ada" and nxt and self.lexicon.get(nxt, 0) < 0:
                    return -self.lexicon[nxt] * mult, k + 2, f"{t} {nxt}"
                return -3 * mult, k + 1, t
        return None

    def score_tokens(self, tokens):                           # Cell 32
        lex = self.lexicon
        score, hits, i, mult = 0, [], 0, 1
        while i < len(tokens):
            w = tokens[i]
            window = tokens[i + 1: i + 1 + self.window]
            if w in self.contrast:
                mult = self.contrast_w
                if lex.get(w, 0):
                    score += lex[w]; hits.append((w, lex[w]))
            elif w in self.negations:
                r = self._negate(window, mult)
                if r:
                    s, skip, what = r
                    score += s; hits.append((f"{w} {what}", s)); i += skip
                elif lex.get(w, 0):
                    s = lex[w] * mult; score += s; hits.append((w, s))
            elif w == "suka" and any(lex.get(t, 0) < 0 for t in window[:2]):
                pass
            elif lex.get(w, 0):
                s = lex[w] * mult; score += s; hits.append((w, s))
            i += 1
        return score, hits

    def _stem_word(self, w):                                  # Cell 35
        if w not in self.stem_cache:
            self.stem_cache[w] = self.stemmer.stem(w) if self.stemmer else w
        return self.stem_cache[w]

    def _stem_word_safe(self, w):
        s = self._stem_word(w)
        if s == w:
            return s
        if w in self.domain_lexicon:
            return w
        if self.lexicon.get(w, 0) * self.lexicon.get(s, 0) < 0:
            return w
        return s

    def stem_text(self, tokens):
        return " ".join(self._stem_word_safe(t) for t in tokens if t not in self.stopwords and len(t) > 1)

    def run(self, text):
        clean = self.clean_text(text)
        norm = self.normalize_slang(clean)
        tokens = norm.split()
        score, hits = self.score_tokens(tokens)
        return {"raw": text, "clean": clean, "norm": norm, "tokens": tokens,
                "stem": self.stem_text(tokens), "lex_score": score, "lex_hits": hits}


def label_from_score(s):
    return "positif" if s > 0 else ("negatif" if s < 0 else "netral")


def proba_of(model, stem):
    """Probabilitas kelas. LinearSVC tidak memiliki predict_proba -> None."""
    if hasattr(model, "predict_proba"):
        return dict(zip(model.classes_, model.predict_proba([stem])[0]))
    return None


def contributions(model, stem, label, top_k=8):
    """Kontribusi fitur kata (TF-IDF x koefisien) terhadap kelas `label`, untuk model linear."""
    clf = model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []
    X = model.named_steps["tfidf"].transform([stem]).toarray()[0]
    names = model.named_steps["tfidf"].get_feature_names_out()
    coef = clf.coef_[list(clf.classes_).index(label)]
    if hasattr(clf, "feature_log_prob_"):     # ComplementNB: koefisien tidak dapat ditafsirkan sama
        return []
    contrib = X * coef
    idx = [i for i in np.argsort(-np.abs(contrib)) if contrib[i] != 0 and names[i].startswith("word__")][:top_k]
    return [{"term": names[i].replace("word__", ""), "contribution": float(contrib[i])} for i in idx]


def predict(pre, bundle, text, model_name=None):
    """Seperti Cell 52: label dari model terpilih; keyakinan dari probabilitas model (SVM memakai LR)."""
    p = pre.run(text)
    out = {"preprocessing": {**p, "lex_label": label_from_score(p["lex_score"])}}
    models = bundle["models"]
    model_name = model_name or bundle["best"]
    if not p["stem"]:
        out.update({"label": "netral", "model_used": model_name, "probabilities": None, "proba_source": None,
                    "all_models": {}, "contributors": [], "note": "Teks kosong setelah pra-pemrosesan, dianggap netral."})
        return out
    model = models[model_name]
    label = model.predict([p["stem"]])[0]
    proba = proba_of(model, p["stem"])
    source = model_name
    if proba is None:                          # Linear SVM -> probabilitas dari Logistic Regression
        proba, source = proba_of(models["Logistic Regression"], p["stem"]), "Logistic Regression"
    all_models = {}
    for n, m in models.items():
        lab = m.predict([p["stem"]])[0]
        pr = proba_of(m, p["stem"])
        all_models[n] = {"label": lab, "probabilities": pr}
    contrib_model = model if model_name != "Naive Bayes (Complement)" else models["Logistic Regression"]
    out.update({"label": label, "model_used": model_name, "probabilities": proba, "proba_source": source,
                "all_models": all_models, "contributors": contributions(contrib_model, p["stem"], label), "note": ""})
    return out


# =============================================================================
# PEMUATAN ARTEFAK
# =============================================================================
@st.cache_data(show_spinner=False)
def load_artifacts():
    def rj(n): return json.loads((ART / n).read_text(encoding="utf-8"))
    def rc(n, **kw): return pd.read_csv(ART / n, **kw)
    df = rc("df_clean.csv", dtype={"reviewId": str, "appVersion": str}, parse_dates=["at"])
    df["bulan"] = df["at"].dt.to_period("M").astype(str)
    return {
        "meta": rj("meta.json"), "eda": rj("eda_summary.json"), "cms": rj("confusion_matrices.json"),
        "aspect_kw": rj("aspect_keywords.json"), "df": df,
        "eda_length": rc("eda_length.csv"), "eda_monthly": rc("eda_monthly.csv"),
        "eda_versions": rc("eda_versions.csv", dtype={"appVersion": str}),
        "eda_topwords": rc("eda_topwords.csv"), "eda_bigrams": rc("eda_bigrams.csv"),
        "cv": rc("cv_results.csv"), "feat_exp": rc("feature_experiment.csv"), "metrics": rc("metrics.csv"),
        "per_class": rc("per_class_metrics.csv"), "errors": rc("errors.csv", dtype={"reviewId": str}),
        "gold": rc("gold_validation.csv"), "gold_cls": rc("gold_per_class.csv"),
        "calib": rc("lexicon_calibration_effect.csv"), "top_terms": rc("top_terms.csv"),
        "aspects": rc("aspect_by_sentiment.csv"), "monthly_sent": rc("monthly_sentiment.csv"),
    }


@st.cache_resource(show_spinner="Memuat model klasifikasi dan pra-pemrosesan...")
def load_predictor():
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        stemmer = StemmerFactory().create_stemmer()
    except Exception:
        stemmer = None
    return Preprocessor(joblib.load(ART / "preprocess_resources.joblib"), stemmer), joblib.load(ART / "models.joblib")


def idn(x, d=0):
    """Format angka gaya Indonesia: 1.234,5"""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def plot_cm(matrix, title, y_label="Label leksikon (aktual)", x_label="Prediksi model"):
    labels_cap = [LABEL_DISPLAY[l] for l in LABELS]
    fig = px.imshow(np.array(matrix), x=labels_cap, y=labels_cap, text_auto=True,
                    color_continuous_scale="Blues", aspect="equal", title=title)
    fig.update_layout(xaxis_title=x_label, yaxis_title=y_label, coloraxis_showscale=False,
                      margin=dict(l=30, r=20, t=45, b=30), height=340)
    fig.update_traces(textfont_size=14)
    return fig


# =============================================================================
# TAMPILAN
# =============================================================================
st.set_page_config(page_title="Analisis Sentimen Stockbit — SEMMA (Kelompok 2)", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
.hero-box { background: linear-gradient(135deg, #0F172A 0%, #0F766E 100%); color: #FFFFFF;
            padding: 1.5rem 1.8rem; border-radius: 14px; margin-bottom: 1.2rem; }
.hero-box h2 { margin: 0 0 0.35rem 0; font-size: 1.55rem; color: #FFFFFF; }
.hero-box p { margin: 0; font-size: 0.95rem; opacity: 0.92; }
.pred-card { padding: 1.25rem 1.4rem; border-radius: 12px; border-left: 6px solid #0F766E;
             background: #F8FAFC; margin-bottom: 1rem; }
.pred-pos { border-left-color: #16A34A; background: #F0FDF4; }
.pred-neg { border-left-color: #DC2626; background: #FEF2F2; }
.pred-net { border-left-color: #64748B; background: #F8FAFC; }
.small-muted { font-size: 0.85rem; color: #475569; }
</style>
""", unsafe_allow_html=True)


def main():
    if not (ART / "meta.json").exists():
        st.error("Folder `artifacts/` belum lengkap. Jalankan notebook FP-DM-A-02-KODEPROGRAM.ipynb sampai Cell 54, "
                 "lalu unggah folder `artifacts/` ke repository ini.")
        st.stop()

    art = load_artifacts()
    meta, df, metrics = art["meta"], art["df"], art["metrics"]
    best = meta["best_model"]
    best_row = metrics[metrics["model"] == best].iloc[0]
    gold = art["gold"].set_index("sumber")
    gold_model = gold.loc[f"Model: {best}"]
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]

    with st.sidebar:
        st.markdown("### 📈 Stockbit Sentiment SEMMA")
        st.caption("Final Project Data Mining — Kelas A, Kelompok 2")
        page = st.radio("Navigasi Halaman", [
            "🏠 Ringkasan & SEMMA", "📊 Eksplorasi Data (EDA)", "🏷️ Pelabelan & Validasi",
            "🤖 Perbandingan Model (Assess)", "🔮 Prediksi Sentimen", "💼 Implikasi Bisnis"])
        st.divider()
        st.markdown("**Anggota Kelompok 2:**")
        for nama, npm in ANGGOTA:
            st.markdown(f"- {nama} (`{npm}`)")
        st.caption("Program Studi Sistem Informasi\nUPN \"Veteran\" Jawa Timur (2026)")
        st.divider()
        st.metric("Model terbaik (CV)", best)
        st.metric("F1-macro data uji", idn(best_row["f1_macro"], 4))
        st.metric("Akurasi data uji", idn(best_row["accuracy"] * 100, 2) + "%")

    # ------------------------------------------------------------------ 1. RINGKASAN
    if page == "🏠 Ringkasan & SEMMA":
        st.markdown("""
        <div class="hero-box">
          <h2>Analisis Sentimen Ulasan Pengguna Aplikasi Stockbit di Google Play Store</h2>
          <p>Kerangka SEMMA (Sample, Explore, Modify, Model, Assess) dengan perbandingan Complement Naïve Bayes,
          Linear SVM, dan Logistic Regression, validasi 300 label manual, implikasi bisnis, dan prediksi teks baru.</p>
        </div>""", unsafe_allow_html=True)

        si = meta["sample_info"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sampel mentah", idn(si["n_sampled"]), f"Populasi: {idn(si['n_pool_in_range'])}")
        c2.metric("Data bersih final", idn(len(df)), f"Latih {idn(len(train))} | Uji {idn(len(test))}")
        c3.metric(f"Model terbaik: {best}", f"F1m {idn(best_row['f1_macro'], 4)}",
                  f"Akurasi {idn(best_row['accuracy'] * 100, 2)}%")
        c4.metric("Validasi 300 label manual", f"Akurasi {idn(gold_model['accuracy'] * 100, 1)}%",
                  f"Kappa {idn(gold_model['cohen_kappa'], 3)}")

        st.subheader("Alur Penelitian Berbasis Kerangka SEMMA")
        if (FIG / "alur_semma.png").exists():
            st.image(str(FIG / "alur_semma.png"), width="stretch")
        else:
            st.markdown("**Sample** → **Explore** → **Modify** → **Model** → **Assess** → Penyajian Streamlit")

        col_l, col_r = st.columns([1.2, 1])
        with col_l:
            st.subheader("Penyusutan Data (Sample → Modify)")
            fn = pd.DataFrame(meta["funnel"])
            fig_f = go.Figure(go.Funnel(y=fn["tahap"], x=fn["jumlah"], textinfo="value+percent initial",
                                        marker=dict(color=["#1E3A8A", "#0F766E", "#0D9488", "#D97706", "#059669"])))
            fig_f.update_layout(height=360, margin=dict(l=10, r=20, t=10, b=10))
            st.plotly_chart(fig_f, width="stretch")
        with col_r:
            st.subheader("Ringkasan Dataset & Split 80:20")
            st.markdown(f"""
- **Aplikasi**: `com.stockbit.android` (Google Play Store, bahasa dan negara Indonesia)
- **Rentang ulasan**: `{str(df['at'].min())[:10]}` s.d. `{str(df['at'].max())[:10]}`
- **Waktu scraping**: `{si['scrape_time']}`
- **Atribut digunakan**: `reviewId`, `content`, `at`, `appVersion` *(rating dan nama pengguna tidak digunakan)*
- **Split**: stratified 80:20 (`random_state=42`), tanpa teks identik di data latih dan data uji; 300 sampel validasi manual diambil dari data uji.
""")
            tbl = pd.DataFrame({"Kelas": [LABEL_DISPLAY[l] for l in LABELS],
                                "Latih (80%)": [int((train["label"] == l).sum()) for l in LABELS],
                                "Uji (20%)": [int((test["label"] == l).sum()) for l in LABELS]})
            tbl["Total"] = tbl["Latih (80%)"] + tbl["Uji (20%)"]
            tbl["Proporsi (%)"] = (tbl["Total"] / len(df) * 100).round(1)
            st.dataframe(tbl, width="stretch", hide_index=True)

    # ------------------------------------------------------------------ 2. EDA
    elif page == "📊 Eksplorasi Data (EDA)":
        st.title("📊 Tahap Explore — Exploratory Data Analysis")
        eda, length = art["eda"], art["eda_length"]
        n = eda["n_rows"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total ulasan mentah", idn(n))
        c2.metric("appVersion kosong", idn(eda["missing"]["appVersion"]), f"{idn(eda['missing']['appVersion'] / n * 100, 1)}%")
        c3.metric("Teks duplikat", idn(eda["n_duplicate_text"]), f"{idn(eda['n_duplicate_text'] / n * 100, 1)}%")
        c4.metric("Rata-rata panjang", f"{idn(length['n_word'].mean(), 2)} kata",
                  f"Median {length['n_word'].median():.0f} | ≤5 kata: {idn((length['n_word'] <= 5).mean() * 100, 1)}%")

        st.subheader("Tren Volume Ulasan per Bulan & 10 Versi Aplikasi Terbanyak")
        col1, col2 = st.columns([1.4, 1])
        with col1:
            em = art["eda_monthly"]
            fig_m = px.line(em, x="bulan", y="n_ulasan", markers=True,
                            title="Jumlah ulasan mentah per bulan", labels={"bulan": "Bulan", "n_ulasan": "Jumlah ulasan"})
            fig_m.update_traces(line_color="#2563EB", line_width=2.5)
            for m in ["2025-11", "2026-01", "2026-04"]:
                row = em[em["bulan"] == m]
                if len(row):
                    fig_m.add_annotation(x=m, y=int(row["n_ulasan"].iloc[0]), showarrow=True, arrowhead=2, ay=-35,
                                         text=f"{m} ({idn(int(row['n_ulasan'].iloc[0]))})")
            fig_m.update_layout(height=390, xaxis_tickangle=-55)
            st.plotly_chart(fig_m, width="stretch")
        with col2:
            fig_v = px.bar(art["eda_versions"].iloc[::-1], x="n_ulasan", y="appVersion", orientation="h",
                           title="10 versi aplikasi terbanyak", labels={"n_ulasan": "Jumlah ulasan", "appVersion": "Versi"},
                           color_discrete_sequence=["#0F766E"])
            fig_v.update_layout(height=390)
            st.plotly_chart(fig_v, width="stretch")

        st.subheader("Distribusi Panjang Ulasan")
        cap = st.slider("Batas potong tampilan panjang ulasan (kata)", 20, 96, 60, step=5)
        fig_len = px.histogram(length["n_word"].clip(upper=cap), nbins=30, color_discrete_sequence=["#2563EB"],
                               title=f"Jumlah kata per ulasan (dipotong di {cap} kata)")
        fig_len.update_layout(showlegend=False, height=340, xaxis_title="Jumlah kata", yaxis_title="Jumlah ulasan")
        st.plotly_chart(fig_len, width="stretch")

        st.subheader("Kata (Unigram) & Bigram Paling Dominan (Data Mentah)")
        top_n = st.slider("Jumlah kata/bigram teratas", 10, 30, 15, step=5)
        col5, col6 = st.columns(2)
        for col, key, title, color in [(col5, "eda_topwords", "Unigram", "#1D4ED8"), (col6, "eda_bigrams", "Bigram", "#047857")]:
            fig = px.bar(art[key].head(top_n).iloc[::-1], x="count", y="term", orientation="h",
                         title=f"Top {top_n} {title}", color_discrete_sequence=[color])
            fig.update_layout(height=420, yaxis_title="", xaxis_title="Frekuensi")
            col.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------ 3. PELABELAN
    elif page == "🏷️ Pelabelan & Validasi":
        st.title("🏷️ Tahap Modify — Pelabelan Leksikon & Validasi Label Manual")
        calib = art["calib"].set_index("pelabelan")
        raw, cal = calib.iloc[0], calib.iloc[1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Leksikon InSet awal", "9.071 kata", "Pos 3.609 | Neg 6.609")
        c2.metric("Leksikon akhir", idn(meta["lexicon_final_size"]) + " kata")
        c3.metric("Kata dilindungi dari stemming", idn(meta["n_protected_stemming"]))
        c4.metric("Kesesuaian dgn label manual", f"{idn(cal['accuracy'] * 100, 1)}%",
                  f"dari {idn(raw['accuracy'] * 100, 1)}% (InSet mentah)")

        with st.expander("Ringkasan kalibrasi leksikon dan aturan pelabelan"):
            st.markdown("""
- **Stopword dan kata negasi dikeluarkan dari leksikon**, karena kata fungsi seperti `yang` (−5) dan `saya` (−3) tidak membawa sentimen.
- **Kata domain saham dinetralkan**, misalnya `aplikasi` (−4), `transaksi` (+4), `dana` (+4), `harga` (+3).
- **Bobot kata dominan dikoreksi**, misalnya `bagus` (−2 → +4), `membantu` (0 → +4), `lengkap` (−1 → +3), `lambat` (+1 → −3).
- **Aturan**: negasi dalam jendela 3 kata (`tidak bagus` → negatif), negasi pada proses (`tidak bisa`, `belum masuk` → −3),
  `tidak ada` + kata negatif → positif, bobot 2× setelah kata kontras (`tapi`, `namun`, `padahal`, `sayangnya`),
  dan `suka` + kata negatif dibaca "sering".
- **Normalisasi**: kamus gaul + koreksi hasil audit + koreksi salah ketik (fuzzy matching); kata sentimen dilindungi saat stemming (`lemot` tidak menjadi `lot`).
""")

        col1, col2 = st.columns([1, 1.5])
        with col1:
            ld = df["label"].value_counts().reindex(LABELS).rename_axis("label").reset_index(name="count")
            ld["Label"] = ld["label"].map(LABEL_DISPLAY)
            fig_d = px.pie(ld, names="Label", values="count", hole=0.45, color="label", color_discrete_map=COLOR_MAP,
                           title=f"Distribusi sentimen final (n = {idn(len(df))})")
            fig_d.update_traces(textinfo="label+percent+value")
            fig_d.update_layout(height=380)
            st.plotly_chart(fig_d, width="stretch")
        with col2:
            sm = art["monthly_sent"]
            fig_sm = go.Figure()
            for l in LABELS:
                fig_sm.add_trace(go.Scatter(x=sm["bulan"], y=sm[l], mode="lines+markers", name=LABEL_DISPLAY[l],
                                            line=dict(color=COLOR_MAP[l], width=2.2)))
            fig_sm.update_layout(title="Tren sentimen bulanan (ulasan bersih)", xaxis_title="Bulan",
                                 yaxis_title="Jumlah ulasan", xaxis_tickangle=-55, height=380, legend_title="Sentimen")
            st.plotly_chart(fig_sm, width="stretch")

        st.subheader("Komposisi Sentimen pada 10 Versi Aplikasi Terbanyak")
        top_ver = df["appVersion"].value_counts().head(10).index
        sv = (df[df["appVersion"].isin(top_ver)].groupby(["appVersion", "label"]).size()
              .rename("Jumlah").reset_index())
        fig_sv = px.bar(sv, x="appVersion", y="Jumlah", color="label", color_discrete_map=COLOR_MAP, barmode="stack",
                        category_orders={"appVersion": list(top_ver), "label": LABELS},
                        title="Distribusi sentimen berdasarkan versi aplikasi")
        fig_sv.update_layout(height=360, xaxis_title="Versi aplikasi", yaxis_title="Jumlah ulasan bersih", legend_title="Sentimen")
        st.plotly_chart(fig_sv, width="stretch")

        st.divider()
        st.subheader("Validasi terhadap 300 Label Manual (seluruhnya dari data uji)")
        st.info("Label manual ditentukan secara konsensus oleh tiga anggota kelompok tanpa melihat label leksikon. "
                "Sampel ini tidak pernah dipakai untuk melatih model.")
        gl = gold.loc["Pelabelan leksikon (kalibrasi)"]
        vc1, vc2, vc3, vc4 = st.columns(4)
        vc1.metric("Leksikon vs manual — akurasi", f"{idn(gl['accuracy'] * 100, 2)}%", f"F1-macro {idn(gl['f1_macro'], 4)}")
        vc2.metric("Leksikon vs manual — kappa", idn(gl["cohen_kappa"], 4), "Substantial (Landis & Koch)")
        vc3.metric(f"{best} vs manual — akurasi", f"{idn(gold_model['accuracy'] * 100, 2)}%", f"F1-macro {idn(gold_model['f1_macro'], 4)}")
        vc4.metric(f"{best} vs manual — kappa", idn(gold_model["cohen_kappa"], 4))

        cc1, cc2 = st.columns([1.2, 1])
        with cc1:
            st.markdown("**Kesesuaian dengan label manual**")
            st.dataframe(art["gold"].round(4), width="stretch", hide_index=True)
            st.markdown("**Dampak kalibrasi leksikon**")
            st.dataframe(art["calib"].round(4), width="stretch", hide_index=True)
        with cc2:
            gc = art["gold_cls"]
            fig_g = px.bar(gc, x="sumber", y="f1", color="label", barmode="group", color_discrete_map=COLOR_MAP,
                           category_orders={"label": LABELS}, title="F1 per kelas terhadap label manual")
            fig_g.update_layout(height=380, xaxis_title="", yaxis_range=[0, 1], legend_title="Kelas")
            st.plotly_chart(fig_g, width="stretch")

    # ------------------------------------------------------------------ 4. MODEL
    elif page == "🤖 Perbandingan Model (Assess)":
        st.title("🤖 Tahap Model & Assess — Perbandingan Algoritma")

        st.subheader("1. Hasil Tuning (5-Fold CV Data Latih) & Evaluasi Data Uji")
        mdf = metrics.merge(art["cv"][["model", "cv_f1_macro_std", "best_params", "waktu_detik"]], on="model", how="left")
        st.dataframe(mdf.round(4), width="stretch", hide_index=True)
        m_long = metrics.melt(id_vars="model", value_vars=["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"],
                              var_name="Metrik", value_name="Skor")
        fig_m = px.bar(m_long, x="model", y="Skor", color="Metrik", barmode="group", text_auto=".3f",
                       title=f"Metrik evaluasi pada data uji (n = {idn(len(test))})")
        fig_m.update_layout(yaxis_range=[0, 1.08], xaxis_title="", height=410)
        st.plotly_chart(fig_m, width="stretch")

        st.subheader("2. Confusion Matrix & Metrik per Kelas")
        cols = st.columns(3)
        for col, mn in zip(cols, MODEL_NAMES):
            col.plotly_chart(plot_cm(art["cms"][mn]["matrix"], mn), width="stretch")
        sel = st.selectbox("Detail metrik per kelas untuk model:", MODEL_NAMES, index=MODEL_NAMES.index(best))
        st.dataframe(art["per_class"][art["per_class"]["model"] == sel].round(4), width="stretch", hide_index=True)

        st.subheader("3. Eksperimen: Stemming vs Tanpa Stemming (5-Fold CV Data Latih)")
        fig_fe = px.bar(art["feat_exp"], x="model", y="cv_f1_macro", color="fitur", barmode="group", error_y="std",
                        text_auto=".4f", color_discrete_map={"text_stem": "#2563EB", "text_nostem": "#0D9488"},
                        title="F1-macro CV: text_stem vs text_nostem")
        fig_fe.update_layout(yaxis_range=[0.5, 0.88], xaxis_title="", height=360)
        st.plotly_chart(fig_fe, width="stretch")

        st.subheader("4. Kata & Bigram Paling Berpengaruh (Koefisien Logistic Regression)")
        n_coef = st.slider("Jumlah fitur teratas per kelas", 6, 12, 12, step=2)
        cols = st.columns(3)
        for col, lab in zip(cols, LABELS):
            sub = art["top_terms"][art["top_terms"]["label"] == lab].sort_values("rank").head(n_coef).iloc[::-1]
            fig_c = px.bar(sub, x="coef", y="term", orientation="h", title=f"Penentu kelas {LABEL_DISPLAY[lab]}",
                           color_discrete_sequence=[COLOR_MAP[lab]])
            fig_c.update_layout(height=420, yaxis_title="", xaxis_title="Koefisien")
            col.plotly_chart(fig_c, width="stretch")

        st.subheader("5. Analisis Kesalahan Model Terbaik")
        pre, _ = load_predictor()
        err = art["errors"].copy()
        has_contrast = lambda s: bool(set(str(s).split()) & pre.contrast)
        ec1, ec2, ec3 = st.columns(3)
        ec1.metric("Salah prediksi", f"{idn(len(err))} / {idn(len(test))}", f"{idn(len(err) / len(test) * 100, 1)}%")
        ec2.metric("Mengandung kata kontras", f"{idn(err['text_norm'].map(has_contrast).mean() * 100, 1)}%",
                   f"vs {idn(test['text_norm'].map(has_contrast).mean() * 100, 1)}% di seluruh data uji")
        ec3.metric("Skor leksikon tipis (|s| ≤ 2)", f"{idn((err['lex_score'].abs() <= 2).mean() * 100, 1)}%",
                   f"vs {idn((test['lex_score'].abs() <= 2).mean() * 100, 1)}% di seluruh data uji")
        err["pasangan"] = err["label"] + " → " + err["pred"]
        pairs = ["Semua"] + err["pasangan"].value_counts().index.tolist()
        chosen = st.selectbox("Filter pasangan kesalahan (label leksikon → prediksi):", pairs)
        if chosen != "Semua":
            err = err[err["pasangan"] == chosen]
        st.dataframe(err[["content", "label", "pred", "lex_score"]].head(50), width="stretch", hide_index=True)

    # ------------------------------------------------------------------ 5. PREDIKSI
    elif page == "🔮 Prediksi Sentimen":
        st.title("🔮 Prediksi Sentimen Ulasan Baru")
        st.markdown("Masukkan teks ulasan aplikasi Stockbit. Teks diproses dengan tahapan pra-pemrosesan yang sama "
                    "dengan data latih, lalu diklasifikasikan oleh model terlatih.")
        pre, bundle = load_predictor()
        tab_single, tab_batch = st.tabs(["✍️ Satu ulasan", "📂 Banyak ulasan (CSV)"])

        with tab_single:
            examples = {
                "Positif (UI/pemula)": "Aplikasi sangat bagus, user friendly, dan mempermudah pemula belajar saham!",
                "Negatif (error open market)": "Parah banget tiap jam 9 pagi pas open market selalu error dan reconnecting terus, bikin rugi!",
                "Kontras (bagus tapi RDN)": "Fitur chart lengkap dan bagus, tapi sayangnya withdraw ke RDN lama banget dan CS tidak balas.",
                "Netral (pertanyaan)": "Cara ikut RUPS di emiten dan lihat jadwal dividen di Stockbit bagaimana ya?",
                "Negasi (tidak ada bug)": "Stockbit layak dapat bintang 10, luar biasa mantap dan tidak ada bug!",
            }
            st.caption("Pilih contoh atau ketik ulasan sendiri:")
            if "input_review_text" not in st.session_state:
                st.session_state["input_review_text"] = examples["Positif (UI/pemula)"]
            for col_b, (ename, etext) in zip(st.columns(len(examples)), examples.items()):
                if col_b.button(ename, width="stretch"):
                    st.session_state["input_review_text"] = etext

            col_in, col_cfg = st.columns([3, 1])
            with col_in:
                user_text = st.text_area("Teks ulasan:", key="input_review_text", height=115)
            with col_cfg:
                model_choice = st.selectbox("Model klasifikasi:", MODEL_NAMES, index=MODEL_NAMES.index(best))
                st.button("🚀 Prediksi", type="primary", width="stretch")

            if user_text.strip():
                res = predict(pre, bundle, user_text, model_choice)
                lab, pr = res["label"], res["preprocessing"]
                css = {"positif": "pred-pos", "negatif": "pred-neg"}.get(lab, "pred-net")
                emoji = {"positif": "✅", "negatif": "❌"}.get(lab, "⚪")
                conf = "" if not res["probabilities"] else \
                    f"Keyakinan: <b>{res['probabilities'][lab] * 100:.1f}%</b> ({res['proba_source']}) — "
                st.markdown(f"""
                <div class="pred-card {css}">
                  <h3 style="margin:0;">{emoji} Hasil prediksi: {LABEL_DISPLAY[lab].upper()}
                  <span style="font-size:1rem; font-weight:normal;">({conf}Model: {res['model_used']})</span></h3>
                  <p class="small-muted" style="margin-top:0.4rem; margin-bottom:0;">
                  Pembanding leksikon: <b>{LABEL_DISPLAY[pr['lex_label']]}</b> (skor = {pr['lex_score']:+d})</p>
                </div>""", unsafe_allow_html=True)
                if res["note"]:
                    st.info(res["note"])
                if res["model_used"] == "SVM (Linear)":
                    st.caption("Linear SVM tidak menghasilkan probabilitas, sehingga keyakinan diambil dari Logistic Regression.")

                if res["probabilities"]:
                    p_col, e_col = st.columns([1, 1.2])
                    with p_col:
                        prob_df = pd.DataFrame({"Sentimen": [LABEL_DISPLAY[l] for l in LABELS], "key": LABELS,
                                                "Probabilitas": [res["probabilities"][l] * 100 for l in LABELS]})
                        fig_p = px.bar(prob_df, x="Probabilitas", y="Sentimen", orientation="h", color="key",
                                       color_discrete_map=COLOR_MAP, title=f"Probabilitas ({res['proba_source']})",
                                       text=prob_df["Probabilitas"].map(lambda v: f"{v:.1f}%"))
                        fig_p.update_layout(showlegend=False, xaxis_range=[0, 110], height=260, yaxis_title="")
                        st.plotly_chart(fig_p, width="stretch")
                    with e_col:
                        st.markdown("**Kata/bigram pemicu prediksi (TF-IDF × koefisien)**")
                        if res["contributors"]:
                            cdf = pd.DataFrame(res["contributors"]).iloc[::-1]
                            cdf["arah"] = np.where(cdf["contribution"] >= 0, "Mendukung", "Menahan")
                            fig_k = px.bar(cdf, x="contribution", y="term", orientation="h", color="arah",
                                           color_discrete_map={"Mendukung": COLOR_MAP[lab], "Menahan": "#94A3B8"},
                                           title=f"Kontribusi terhadap kelas {LABEL_DISPLAY[lab]}")
                            fig_k.update_layout(height=260, yaxis_title="", xaxis_title="Skor kontribusi")
                            st.plotly_chart(fig_k, width="stretch")
                        else:
                            st.caption("Tidak ada kata dalam teks yang termasuk kosakata TF-IDF pelatihan.")

                    st.markdown("**Perbandingan prediksi antar-model**")
                    rows = []
                    for mn, mv in res["all_models"].items():
                        p = mv["probabilities"]
                        rows.append({"Model": mn, "Prediksi": LABEL_DISPLAY[mv["label"]],
                                     **{f"P({LABEL_DISPLAY[l]})": (f"{p[l] * 100:.1f}%" if p else "–") for l in LABELS}})
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

                with st.expander("🔍 Tahapan pra-pemrosesan teks"):
                    st.markdown(f"- **1. Teks asli**: `{pr['raw']}`")
                    st.markdown(f"- **2. Pembersihan**: `{pr['clean']}`")
                    st.markdown(f"- **3. Normalisasi kata tidak baku dan salah ketik**: `{pr['norm']}`")
                    st.markdown(f"- **4. Input model (stopword removal + stemming)**: `{pr['stem']}`")
                    hits = ", ".join(f"{w} ({s:+d})" for w, s in pr["lex_hits"]) or "(tidak ada kata leksikon)"
                    st.markdown(f"- **5. Kata leksikon (pembanding)**: `{hits}` → total skor `{pr['lex_score']:+d}`")

        with tab_batch:
            st.markdown("Unggah file `.csv` berisi kolom ulasan (disarankan maksimal 1.000 baris agar cepat).")
            up = st.file_uploader("Upload file CSV", type=["csv"])
            if up is not None:
                df_up = pd.read_csv(up)
                st.write("Pratinjau data:", df_up.head(5))
                text_col = st.selectbox("Kolom teks ulasan:", df_up.columns.tolist())
                batch_model = st.selectbox("Model:", MODEL_NAMES, index=MODEL_NAMES.index(best), key="batch_model")
                if st.button("Jalankan prediksi", type="primary"):
                    with st.spinner("Memprediksi seluruh ulasan..."):
                        texts = df_up[text_col].fillna("").astype(str).tolist()[:2000]
                        res = [predict(pre, bundle, t, batch_model) for t in texts]
                        out = pd.DataFrame({"teks": texts, "prediksi_model": [r["label"] for r in res],
                                            "label_leksikon": [r["preprocessing"]["lex_label"] for r in res],
                                            "skor_leksikon": [r["preprocessing"]["lex_score"] for r in res]})
                    vc = out["prediksi_model"].value_counts().reindex(LABELS, fill_value=0)
                    bc = st.columns(3)
                    for c, l in zip(bc, ["positif", "netral", "negatif"]):
                        c.metric(LABEL_DISPLAY[l], int(vc[l]), f"{vc[l] / len(out) * 100:.1f}%")
                    st.dataframe(out, width="stretch", hide_index=True)
                    st.download_button("⬇️ Unduh hasil prediksi (CSV)", out.to_csv(index=False).encode("utf-8"),
                                       "hasil_prediksi_sentimen_stockbit.csv", "text/csv")

    # ------------------------------------------------------------------ 6. BISNIS
    elif page == "💼 Implikasi Bisnis":
        st.title("💼 Implikasi & Rekomendasi Bisnis untuk PT Stockbit Sekuritas Digital")
        st.markdown("Menjawab **rumusan masalah kedua**: aspek layanan yang paling diapresiasi dan dikeluhkan pengguna, "
                    "serta implikasinya bagi pengembangan aplikasi.")

        st.subheader("1. Tiga Bulan Lonjakan Ulasan")
        em = art["eda_monthly"].set_index("bulan")["n_ulasan"]
        spikes = {"2025-11": ("🚨 Keluhan stabilitas saat open market",
                              "Keluhan error dan aplikasi melambat saat pasar dibuka pukul 09.00 WIB."),
                  "2026-01": ("🪪 Keluhan verifikasi akun",
                              "Keluhan verifikasi akun yang tertunda berhari-hari."),
                  "2026-04": ("🚀 Lonjakan ulasan positif",
                              "Didominasi pujian singkat tentang kemudahan bagi pemula; keluhan lag saat open market masih muncul.")}
        for col, (m, (title, desc)) in zip(st.columns(3), spikes.items()):
            sub = df[df["bulan"] == m]
            dist = sub["label"].value_counts(normalize=True).reindex(LABELS, fill_value=0) * 100
            vers = ", ".join(f"`v{k}` ({v})" for k, v in sub["appVersion"].value_counts().head(2).items())
            with col:
                st.markdown(f"**{m} — {title}**")
                st.metric(f"Ulasan mentah: {idn(int(em.get(m, 0)))} (bersih: {idn(len(sub))})",
                          f"{idn(dist['positif'], 1)}% Pos | {idn(dist['negatif'], 1)}% Neg")
                st.caption(f"{desc}\n\nVersi dominan: {vers}")

        st.subheader("2. Peta Sentimen pada 7 Aspek Layanan")
        a = art["aspects"].copy()
        c1, c2 = st.columns([1, 1])
        with c1:
            a["kategori"] = np.where(a["net_sentiment"] >= 0, "Kekuatan", "Prioritas perbaikan")
            fig_sc = px.scatter(a, x="net_sentiment", y="n_ulasan", size="n_ulasan", color="kategori", text="aspek",
                                color_discrete_map={"Kekuatan": "#2563EB", "Prioritas perbaikan": "#DC2626"},
                                title="Peta prioritas: volume ulasan vs net sentiment", size_max=45)
            fig_sc.add_vline(x=0, line_color="#94A3B8")
            fig_sc.update_traces(textposition="top center", textfont_size=10)
            fig_sc.update_layout(height=460, xaxis_range=[-100, 100], legend_title="",
                                 xaxis_title="Net sentiment (% positif − % negatif)", yaxis_title="Jumlah ulasan")
            st.plotly_chart(fig_sc, width="stretch")
        with c2:
            t_melt = a.melt(id_vars=["aspek"], value_vars=["% negatif", "% netral", "% positif"],
                            var_name="Sentimen", value_name="Persen")
            t_melt["Sentimen"] = t_melt["Sentimen"].str.replace("% ", "", regex=False)
            fig_t = px.bar(t_melt, y="aspek", x="Persen", color="Sentimen", orientation="h", color_discrete_map=COLOR_MAP,
                           barmode="stack", category_orders={"Sentimen": LABELS,
                                                             "aspek": a.sort_values("net_sentiment")["aspek"].tolist()},
                           title="Komposisi sentimen per aspek (%)")
            fig_t.update_layout(height=460, yaxis_title="", xaxis_title="%")
            st.plotly_chart(fig_t, width="stretch")

        st.dataframe(a.drop(columns="kategori").rename(columns={"aspek": "Aspek", "n_ulasan": "Ulasan",
                     "net_sentiment": "Net sentiment"}).round(1), width="stretch", hide_index=True)
        with st.expander("Kamus kata kunci aspek (satu ulasan boleh masuk lebih dari satu aspek)"):
            st.json(art["aspect_kw"])

        st.subheader("3. Prioritas Rekomendasi")
        g = a.set_index("aspek")
        def asp(name, col): return idn(g.loc[name, col], 1)
        rec = pd.DataFrame([
            {"Prioritas": "1 — Kritis", "Aspek": "Stabilitas sistem & error",
             "Bukti": f"{asp('Stabilitas Sistem & Error', '% negatif')}% negatif; puncak keluhan Nov 2025 (v3.15.9)",
             "Rekomendasi": "Tambah kapasitas server menjelang pembukaan pasar, wajibkan uji beban sebelum rilis besar, "
                            "dan tampilkan pemberitahuan gangguan di dalam aplikasi.",
             "Indikator pemantauan (usulan)": "% ulasan negatif aspek stabilitas per bulan"},
            {"Prioritas": "2 — Tinggi", "Aspek": "Pendaftaran & verifikasi akun",
             "Bukti": f"{asp('Onboarding, Registrasi & Verifikasi Akun', '% negatif')}% negatif; lonjakan Jan 2026 (v3.17.3)",
             "Rekomendasi": "Tampilkan estimasi waktu dan status verifikasi, alasan penolakan yang spesifik, "
                            "serta pemeriksaan kualitas foto dokumen sebelum dikirim.",
             "Indikator pemantauan (usulan)": "Net sentiment aspek verifikasi per bulan"},
            {"Prioritas": "3 — Tinggi", "Aspek": "Transaksi RDN, deposit & withdrawal",
             "Bukti": f"{asp('Transaksi RDN, Deposit & Withdrawal', '% negatif')}% negatif",
             "Rekomendasi": "Sediakan pelacak status deposit dan penarikan dana serta penjelasan jadwal penyelesaian transaksi.",
             "Indikator pemantauan (usulan)": "% ulasan negatif aspek transaksi dana"},
            {"Prioritas": "4 — Sedang", "Aspek": "Customer service",
             "Bukti": f"{asp('Layanan Customer Service', '% negatif')}% negatif",
             "Rekomendasi": "Prioritaskan tiket yang menyangkut dana dan transaksi gagal, terutama pada jam perdagangan.",
             "Indikator pemantauan (usulan)": "Net sentiment aspek customer service"},
            {"Prioritas": "5 — Pertahankan", "Aspek": "UI/UX & fitur analitik",
             "Bukti": f"Net sentiment +{asp('UI/UX, Kemudahan & Ramah Pemula', 'net_sentiment')} dan "
                      f"+{asp('Kelengkapan Fitur Analitik & Trading', 'net_sentiment')}",
             "Rekomendasi": "Pertahankan kesederhanaan navigasi bagi pemula dan tindak lanjuti permintaan fitur yang paling sering muncul.",
             "Indikator pemantauan (usulan)": "Net sentiment aspek UI/UX tetap tinggi"},
            {"Prioritas": "Pendukung", "Aspek": "Pemantauan otomatis",
             "Bukti": f"{best}: akurasi {idn(best_row['accuracy'] * 100, 2)}% (data uji), "
                      f"{idn(gold_model['accuracy'] * 100, 2)}% (label manual)",
             "Rekomendasi": "Pantau sentimen ulasan secara otomatis setelah setiap rilis versi baru untuk mendeteksi lonjakan keluhan lebih awal.",
             "Indikator pemantauan (usulan)": "Perubahan % ulasan negatif per versi"},
        ])
        st.dataframe(rec, width="stretch", hide_index=True)


main()

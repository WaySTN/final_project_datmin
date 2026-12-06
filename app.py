# FP-DM-A-02 — Analisis Sentimen Ulasan Stockbit (Google Play Store) dengan SEMMA
# Aplikasi Streamlit: menampilkan hasil EDA, pelabelan, pemodelan, implikasi bisnis,
# dan prediksi sentimen teks baru. Semua angka dibaca dari folder artifacts/ hasil notebook
# FP-DM-A-02-KODEPROGRAM.ipynb, sehingga sama dengan laporan.

import json
import re
import difflib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import altair as alt
import streamlit as st

ART = Path(__file__).parent / "artifacts"
LABELS = ["negatif", "netral", "positif"]
COLORS = {"negatif": "#B5462F", "netral": "#9AA0A6", "positif": "#2F5F8A"}
COLOR_SCALE = alt.Scale(domain=LABELS, range=[COLORS[l] for l in LABELS])

# Kunci kamus gaul yang ditambahkan SETELAH `slang_values` dihitung di notebook (Cell 20).
# Dikecualikan agar pemotongan akhiran "-nya" berperilaku sama persis dengan notebook.
LATE_SLANG_KEYS = {"jos", "joss", "joos", "manteup", "god", "gud", "riject", "direject",
                   "ngefreze", "ngefreeze", "dpet", "wd", "membatu", "membntu", "mambantu",
                   "trimakasih", "gass", "gasss", "sladonya", "toop", "keran", "juge", "acun", "apl"}


# ============================================================================
# PRA-PEMROSESAN — salinan fungsi notebook (Cell 17, 18, 20, 27, 29, 32, 34, 35)
# ============================================================================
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

    # Cell 17
    @staticmethod
    def clean_text(text):
        t = str(text).lower()
        t = re.sub(r"http\S+|www\.\S+", " ", t)
        t = re.sub(r"@\w+|#\w+", " ", t)
        t = re.sub(r"\b([a-z]+)2(nya)?\b", r"\1 \1", t)
        t = re.sub(r"[^a-z\s]", " ", t)
        t = re.sub(r"(.)\1{2,}", r"\1", t)
        return re.sub(r"\s+", " ", t).strip()

    # Cell 18
    def _normalize_base(self, w):
        if w in self.slang:
            return self.slang[w]
        if w.endswith("nya") and len(w) > 5:
            base = w[:-3]
            if base in self.lexicon or base in self.slang_values or base in self.slang:
                return self.slang.get(base, base)
        return w

    # Cell 20 (normalisasi berantai)
    def _normalize_chain(self, w):
        out = self._normalize_base(w)
        if out != w and " " not in out and out in self.slang and self.slang[out] != out:
            out = self._normalize_base(out)
        return out

    # Cell 29 (koreksi typo fuzzy)
    def _fuzzy_fix(self, w):
        if len(w) < 5 or w in self.lexicon or w in self.slang or w in self.sastrawi_stop:
            return w
        if w not in self._fuzzy_cache:
            m = difflib.get_close_matches(w, self.fuzzy_targets, n=1, cutoff=0.83)
            self._fuzzy_cache[w] = m[0] if m else w
        return self._fuzzy_cache[w]

    def normalize_token(self, w):
        out = self._normalize_chain(w)
        return self._fuzzy_fix(out) if " " not in out else out

    # Cell 18 + Cell 27
    def normalize_slang(self, text):
        out = " ".join(self.normalize_token(w) for w in text.split())
        out = re.sub(r"\s+", " ", out).strip()
        return out.replace("terima kasih", "terimakasih")

    # Cell 34
    def _negate(self, window, mult):
        for k, t in enumerate(window):
            if self.lexicon.get(t, 0) != 0:
                return -self.lexicon[t] * mult, k + 1, t
            if t in self.neg_targets:
                nxt = window[k + 1] if k + 1 < len(window) else None
                if t == "ada" and nxt and self.lexicon.get(nxt, 0) < 0:
                    return -self.lexicon[nxt] * mult, k + 2, f"{t} {nxt}"
                return -3 * mult, k + 1, t
        return None

    # Cell 32
    def score_tokens(self, tokens):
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

    # Cell 35
    def _stem_word(self, w):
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
        stem = self.stem_text(tokens)
        score, hits = self.score_tokens(tokens)
        return {"clean": clean, "norm": norm, "tokens": tokens, "stem": stem, "lex_score": score, "lex_hits": hits}


def label_from_score(s):
    return "positif" if s > 0 else ("negatif" if s < 0 else "netral")


def predict(pre, bundle, text, top_k=5):
    """Prediksi seperti Cell 52: label dari model terbaik, keyakinan dari Logistic Regression."""
    p = pre.run(text)
    out = {**p, "lex_label": label_from_score(p["lex_score"])}
    if not p["stem"]:
        out.update({"pred": "netral", "proba": None, "all_preds": {}, "triggers": [],
                    "note": "Teks kosong setelah pra-pemrosesan."})
        return out
    models = bundle["models"]
    best = models[bundle["best"]]
    lr = models["Logistic Regression"]
    pred = best.predict([p["stem"]])[0]
    proba = dict(zip(lr.classes_, lr.predict_proba([p["stem"]])[0]))
    all_preds = {name: m.predict([p["stem"]])[0] for name, m in models.items()}
    X = lr.named_steps["tfidf"].transform([p["stem"]]).toarray()[0]
    names = lr.named_steps["tfidf"].get_feature_names_out()
    k = list(lr.classes_).index(pred)
    contrib = X * lr.named_steps["clf"].coef_[k]
    trig = [(names[i].replace("word__", ""), float(contrib[i])) for i in np.argsort(contrib)[::-1]
            if contrib[i] > 0 and names[i].startswith("word__")][:top_k]
    out.update({"pred": pred, "proba": proba, "all_preds": all_preds, "triggers": trig, "note": ""})
    return out


# ============================================================================
# PEMUATAN ARTEFAK
# ============================================================================
@st.cache_data
def load_csv(name, **kw):
    return pd.read_csv(ART / name, **kw)


@st.cache_data
def load_json(name):
    return json.load(open(ART / name, encoding="utf-8"))


@st.cache_resource
def load_models():
    return joblib.load(ART / "models.joblib")


@st.cache_resource
def load_preprocessor():
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        stemmer = StemmerFactory().create_stemmer()
    except Exception:
        stemmer = None
    return Preprocessor(joblib.load(ART / "preprocess_resources.joblib"), stemmer)


def fmt(x, d=4):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def label_bar(df, x, y, title="", sort="-x", height=320):
    return (alt.Chart(df).mark_bar().encode(
        x=alt.X(x), y=alt.Y(y, sort=sort, title=None),
        tooltip=list(df.columns)).properties(title=title, height=height))


# ============================================================================
# HALAMAN
# ============================================================================
def page_ringkasan():
    st.title("Analisis Sentimen Ulasan Aplikasi Stockbit")
    st.caption("Google Play Store · kerangka SEMMA · perbandingan Complement Naïve Bayes, Linear SVM, dan Logistic Regression")
    meta, metrics = load_json("meta.json"), load_csv("metrics.csv")
    best = meta["best_model"]
    row = metrics[metrics["model"] == best].iloc[0]
    dist = meta["label_distribution"]
    total = sum(dist.values())

    c = st.columns(4)
    c[0].metric("Sampel ulasan", f"{meta['sample_info']['n_sampled']:,}".replace(",", "."))
    c[1].metric("Ulasan bersih", f"{total:,}".replace(",", "."))
    c[2].metric(f"Akurasi data uji ({best})", f"{row['accuracy']*100:.2f}%".replace(".", ","))
    c[3].metric("F1-macro data uji", fmt(row["f1_macro"]))

    st.subheader("Alur SEMMA")
    st.markdown(
        "1. **Sample** — scraping Google Play (com.stockbit.android), sampel acak 10.000 ulasan (seed 42)\n"
        "2. **Explore** — struktur data, duplikat, panjang ulasan, tren bulanan, versi, kata dominan\n"
        "3. **Modify** — pembersihan, normalisasi, pelabelan leksikon InSet terkalibrasi, stopword, stemming, split 80:20\n"
        "4. **Model** — pipeline TF-IDF + GridSearchCV (Stratified 5-fold, F1-macro)\n"
        "5. **Assess** — evaluasi data uji, validasi 300 label manual, kata penentu, aspek layanan")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Penyusutan data (Modify)")
        st.dataframe(pd.DataFrame(meta["funnel"]), hide_index=True, use_container_width=True)
    with c2:
        st.subheader("Distribusi label akhir")
        d = pd.DataFrame({"label": list(dist.keys()), "jumlah": list(dist.values())})
        d["persen"] = (d["jumlah"] / total * 100).round(1)
        st.altair_chart(alt.Chart(d).mark_bar().encode(
            x=alt.X("label", sort=LABELS, title=None), y="jumlah",
            color=alt.Color("label", scale=COLOR_SCALE, legend=None),
            tooltip=["label", "jumlah", "persen"]).properties(height=260), use_container_width=True)


def page_eda():
    st.title("Exploratory Data Analysis (data mentah)")
    s = load_json("eda_summary.json")
    c = st.columns(4)
    c[0].metric("Jumlah ulasan", f"{s['n_rows']:,}".replace(",", "."))
    c[1].metric("Teks duplikat", f"{s['n_duplicate_text']:,}".replace(",", "."))
    c[2].metric("appVersion kosong", f"{s['missing']['appVersion']:,}".replace(",", "."))
    c[3].metric("Rentang tanggal", f"{str(s['date_min'])[:10]} s.d. {str(s['date_max'])[:10]}")

    st.subheader("Panjang ulasan (jumlah kata)")
    length = load_csv("eda_length.csv")
    length["n_word_clip"] = length["n_word"].clip(upper=60)
    st.altair_chart(alt.Chart(length).mark_bar(color="#2F5F8A").encode(
        x=alt.X("n_word_clip:Q", bin=alt.Bin(maxbins=30), title="Jumlah kata (dipotong di 60)"),
        y=alt.Y("count()", title="Jumlah ulasan")).properties(height=260), use_container_width=True)
    st.caption(f"Median {length['n_word'].median():.0f} kata · {(length['n_word'] <= 2).mean()*100:.1f}% ulasan ≤ 2 kata")

    st.subheader("Jumlah ulasan per bulan")
    monthly = load_csv("eda_monthly.csv")
    st.altair_chart(alt.Chart(monthly).mark_line(point=True, color="#2F5F8A").encode(
        x=alt.X("bulan:O", title=None), y=alt.Y("n_ulasan:Q", title="Jumlah ulasan"),
        tooltip=["bulan", "n_ulasan"]).properties(height=280), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Versi aplikasi")
        v = load_csv("eda_versions.csv", dtype={"appVersion": str})
        st.altair_chart(label_bar(v, "n_ulasan:Q", "appVersion:N"), use_container_width=True)
    with c2:
        st.subheader("15 kata teratas")
        st.altair_chart(label_bar(load_csv("eda_topwords.csv").head(15), "count:Q", "term:N"), use_container_width=True)
    with c3:
        st.subheader("15 bigram teratas")
        st.altair_chart(label_bar(load_csv("eda_bigrams.csv").head(15), "count:Q", "term:N"), use_container_width=True)


def page_label():
    st.title("Pelabelan dan Validasi Label")
    st.markdown("Label ditentukan dengan leksikon **InSet yang dikalibrasi** untuk konteks aplikasi saham, "
                "ditambah aturan negasi dan kata kontras, lalu dicek terhadap **300 label manual** dari data uji.")

    st.subheader("Dampak kalibrasi leksikon")
    cal = load_csv("lexicon_calibration_effect.csv")
    st.dataframe(cal.style.format({c: "{:.4f}" for c in cal.columns if c != "pelabelan"}),
                 hide_index=True, use_container_width=True)

    st.subheader("Kesesuaian dengan 300 label manual")
    g = load_csv("gold_validation.csv")
    st.dataframe(g.style.format({c: "{:.4f}" for c in g.columns if c != "sumber"}),
                 hide_index=True, use_container_width=True)

    st.subheader("F1 per kelas terhadap label manual")
    gc = load_csv("gold_per_class.csv")
    st.altair_chart(alt.Chart(gc).mark_bar().encode(
        x=alt.X("label:N", sort=LABELS, title=None), y=alt.Y("f1:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("label:N", scale=COLOR_SCALE, legend=None), column=alt.Column("sumber:N", title=None),
        tooltip=["sumber", "label", alt.Tooltip("f1:Q", format=".4f"), "support"]).properties(width=150, height=220))
    st.caption("Kelas netral menjadi kelas tersulit, baik bagi leksikon maupun model.")


def page_model():
    st.title("Perbandingan Model")
    cv = load_csv("cv_results.csv")
    metrics = load_csv("metrics.csv")
    st.subheader("Hasil tuning (Stratified 5-Fold CV pada data latih)")
    st.dataframe(cv[["model", "cv_f1_macro_mean", "cv_f1_macro_std", "best_params", "waktu_detik"]]
                 .style.format({"cv_f1_macro_mean": "{:.4f}", "cv_f1_macro_std": "{:.4f}"}),
                 hide_index=True, use_container_width=True)

    st.subheader("Evaluasi pada data uji")
    st.dataframe(metrics.style.format({c: "{:.4f}" for c in metrics.columns if c != "model"}),
                 hide_index=True, use_container_width=True)
    long = metrics.melt(id_vars="model", value_vars=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
                        var_name="metrik", value_name="nilai")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("metrik:N", title=None), y=alt.Y("nilai:Q", scale=alt.Scale(domain=[0, 1])),
        color="model:N", xOffset="model:N", tooltip=["model", "metrik", alt.Tooltip("nilai:Q", format=".4f")]
    ).properties(height=320), use_container_width=True)

    st.subheader("Metrik per kelas")
    pc = load_csv("per_class_metrics.csv")
    pc = pc[pc["model"] != "Baseline (kelas mayoritas)"]
    st.dataframe(pc.style.format({"precision": "{:.4f}", "recall": "{:.4f}", "f1": "{:.4f}"}),
                 hide_index=True, use_container_width=True)

    st.subheader("Confusion matrix")
    cms = load_json("confusion_matrices.json")
    names = [n for n in cms if n != "Baseline (kelas mayoritas)"]
    cols = st.columns(len(names))
    for col, name in zip(cols, names):
        m = np.array(cms[name]["matrix"])
        d = pd.DataFrame([(LABELS[i], LABELS[j], int(m[i, j])) for i in range(3) for j in range(3)],
                         columns=["aktual", "prediksi", "n"])
        base = alt.Chart(d).encode(x=alt.X("prediksi:N", sort=LABELS), y=alt.Y("aktual:N", sort=LABELS))
        chart = base.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(scheme="blues"), legend=None)) + \
            base.mark_text(fontSize=14).encode(text="n:Q", color=alt.condition(alt.datum.n > m.max() / 2,
                                                                                  alt.value("white"), alt.value("black")))
        col.markdown(f"**{name}**")
        col.altair_chart(chart.properties(height=230), use_container_width=True)

    st.subheader("Eksperimen: stemming vs tanpa stemming")
    fe = load_csv("feature_experiment.csv")
    st.dataframe(fe.style.format({"cv_f1_macro": "{:.4f}", "std": "{:.4f}"}), hide_index=True, use_container_width=True)

    with st.expander("Contoh ulasan yang salah diklasifikasikan model terbaik"):
        err = load_csv("errors.csv")
        st.write(f"{len(err)} ulasan salah diklasifikasikan.")
        st.dataframe(err[["content", "label", "pred", "lex_score"]].sample(min(30, len(err)), random_state=42),
                     hide_index=True, use_container_width=True)


def page_bisnis():
    st.title("Implikasi Bisnis")
    st.subheader("Sentimen per aspek layanan")
    a = load_csv("aspect_by_sentiment.csv")
    a["kategori"] = np.where(a["net_sentiment"] >= 0, "Kekuatan", "Prioritas perbaikan")
    st.altair_chart(alt.Chart(a).mark_circle(opacity=0.85).encode(
        x=alt.X("net_sentiment:Q", scale=alt.Scale(domain=[-100, 100]), title="Net sentiment (% positif − % negatif)"),
        y=alt.Y("n_ulasan:Q", title="Jumlah ulasan"),
        size=alt.Size("n_ulasan:Q", legend=None, scale=alt.Scale(range=[200, 2000])),
        color=alt.Color("kategori:N", scale=alt.Scale(domain=["Kekuatan", "Prioritas perbaikan"],
                                                       range=["#2F5F8A", "#B5462F"])),
        tooltip=["aspek", "n_ulasan", alt.Tooltip("net_sentiment:Q", format=".1f")]
    ).properties(height=380) + alt.Chart(a).mark_text(dx=12, align="left", fontSize=11).encode(
        x="net_sentiment:Q", y="n_ulasan:Q", text="aspek:N"), use_container_width=True)

    long = a.melt(id_vars="aspek", value_vars=["% negatif", "% netral", "% positif"], var_name="label", value_name="persen")
    long["label"] = long["label"].str.replace("% ", "", regex=False)
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        y=alt.Y("aspek:N", sort=a.sort_values("net_sentiment")["aspek"].tolist(), title=None),
        x=alt.X("persen:Q", stack="normalize", title="Komposisi sentimen"),
        color=alt.Color("label:N", scale=COLOR_SCALE), tooltip=["aspek", "label", alt.Tooltip("persen:Q", format=".1f")]
    ).properties(height=300), use_container_width=True)
    st.dataframe(a.drop(columns="kategori").round(1), hide_index=True, use_container_width=True)
    with st.expander("Kamus kata kunci aspek"):
        st.json(load_json("aspect_keywords.json"))

    st.subheader("Proporsi sentimen per bulan")
    ms = load_csv("monthly_sentiment.csv")
    long = ms.melt(id_vars="bulan", value_vars=LABELS, var_name="label", value_name="n")
    long["persen"] = long["n"] / long.groupby("bulan")["n"].transform("sum") * 100
    st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("bulan:O", title=None), y=alt.Y("persen:Q", title="%"),
        color=alt.Color("label:N", scale=COLOR_SCALE),
        tooltip=["bulan", "label", "n", alt.Tooltip("persen:Q", format=".1f")]).properties(height=320),
        use_container_width=True)

    st.subheader("Kata penentu sentimen (koefisien Logistic Regression)")
    tt = load_csv("top_terms.csv")
    cols = st.columns(3)
    for col, lab in zip(cols, LABELS):
        t = tt[tt["label"] == lab]
        col.markdown(f"**{lab.capitalize()}**")
        col.altair_chart(alt.Chart(t).mark_bar(color=COLORS[lab]).encode(
            x=alt.X("coef:Q", title="koefisien"), y=alt.Y("term:N", sort="-x", title=None),
            tooltip=["term", alt.Tooltip("coef:Q", format=".3f")]).properties(height=300), use_container_width=True)


def page_prediksi():
    st.title("Prediksi Sentimen Teks Baru")
    bundle, pre = load_models(), load_preprocessor()
    st.caption(f"Model: **{bundle['best']}** · keyakinan diambil dari probabilitas Logistic Regression "
               "(Linear SVM tidak menghasilkan probabilitas).")

    tab1, tab2 = st.tabs(["Satu ulasan", "Banyak ulasan (CSV)"])
    with tab1:
        text = st.text_area("Tulis ulasan", "Aplikasinya bagus dan mudah buat pemula, tapi sering error pas open market.")
        if st.button("Prediksi", type="primary") and text.strip():
            r = predict(pre, bundle, text)
            c = st.columns(3)
            c[0].metric("Prediksi model", r["pred"].upper())
            c[1].metric("Keyakinan (LR)", "-" if r["proba"] is None else f"{r['proba'][r['pred']]*100:.1f}%")
            c[2].metric("Label leksikon", f"{r['lex_label']} ({r['lex_score']:+d})")
            if r["note"]:
                st.info(r["note"])
            if r["proba"]:
                p = pd.DataFrame({"label": list(r["proba"].keys()), "probabilitas": list(r["proba"].values())})
                st.altair_chart(alt.Chart(p).mark_bar().encode(
                    x=alt.X("probabilitas:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("label:N", sort=LABELS, title=None),
                    color=alt.Color("label:N", scale=COLOR_SCALE, legend=None)).properties(height=130),
                    use_container_width=True)
                st.markdown("**Prediksi ketiga model:** " + " · ".join(f"{k}: `{v}`" for k, v in r["all_preds"].items()))
            if r["triggers"]:
                st.markdown("**Kata pemicu prediksi:** " + ", ".join(f"`{w}` ({v:.2f})" for w, v in r["triggers"]))
            with st.expander("Tahapan pra-pemrosesan"):
                st.write({"1. pembersihan": r["clean"], "2. normalisasi": r["norm"], "3. token": r["tokens"],
                          "4. stopword + stemming": r["stem"],
                          "5. kata leksikon": [f"{w} ({s:+d})" for w, s in r["lex_hits"]]})
    with tab2:
        st.write("Unggah CSV yang memiliki kolom **content**.")
        f = st.file_uploader("File CSV", type="csv")
        if f is not None:
            data = pd.read_csv(f)
            if "content" not in data.columns:
                st.error("Kolom 'content' tidak ditemukan.")
            else:
                data = data.head(2000)
                res = [predict(pre, bundle, t) for t in data["content"].fillna("").astype(str)]
                data["prediksi"] = [r["pred"] for r in res]
                data["label_leksikon"] = [r["lex_label"] for r in res]
                st.dataframe(data, use_container_width=True)
                st.altair_chart(alt.Chart(data).mark_bar().encode(
                    x=alt.X("prediksi:N", sort=LABELS), y="count()",
                    color=alt.Color("prediksi:N", scale=COLOR_SCALE, legend=None)).properties(height=250),
                    use_container_width=True)
                st.download_button("Unduh hasil", data.to_csv(index=False).encode("utf-8"),
                                   "hasil_prediksi.csv", "text/csv")


# ============================================================================
st.set_page_config(page_title="Sentimen Ulasan Stockbit — FP-DM-A-02", layout="wide")
PAGES = {"Ringkasan": page_ringkasan, "EDA": page_eda, "Pelabelan & Validasi": page_label,
         "Perbandingan Model": page_model, "Implikasi Bisnis": page_bisnis, "Prediksi Sentimen": page_prediksi}
with st.sidebar:
    st.markdown("### FP-DM-A-02")
    st.caption("Analisis Sentimen Ulasan Stockbit\nKelompok 2 — Sistem Informasi UPN \"Veteran\" Jawa Timur")
    page = st.radio("Halaman", list(PAGES))
PAGES[page]()

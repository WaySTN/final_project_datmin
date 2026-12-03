"""
Pipeline End-to-End SEMMA — FP Data Mining Paralel A, Kelompok 2
Topik: Analisis Sentimen Ulasan Pengguna Aplikasi Stockbit pada Google Play Store
       Menggunakan Pendekatan SEMMA dengan Perbandingan Algoritma Klasifikasi

Menjalankan seluruh tahap Sample -> Explore -> Modify -> Model -> Assess -> Implikasi Bisnis
-> Export Artefak & Model Inference secara deterministik (SEED=42) dan bebas data leakage.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import CONTRAST, LABELS, NEGATIONS, SentimentPreprocessor

warnings.filterwarnings("ignore")

SEED = 42
DATA_DIR = ROOT / "data"
LEXICON_DIR = ROOT / "lexicon"
ARTIFACT_DIR = ROOT / "artifacts"
FIG_DIR = ARTIFACT_DIR / "figures"

DATASET_PATH = DATA_DIR / "FP-DM-A-02-DATASET.csv"
MANUAL_VAL_PATH = DATA_DIR / "validasi_manual_terlabeli.csv"


def save_json(obj, name: str) -> None:
    (ARTIFACT_DIR / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _stem_worker(words: list[str]) -> dict[str, str]:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    st = StemmerFactory().create_stemmer()
    return {w: st.stem(w) for w in words}


def fleiss_kappa(ratings: np.ndarray, categories: list[str]) -> float:
    n_rater = ratings.shape[1]
    counts = np.array([[np.sum(row == c) for c in categories] for row in ratings])
    p_j = counts.sum(axis=0) / counts.sum()
    p_i = ((counts ** 2).sum(axis=1) - n_rater) / (n_rater * (n_rater - 1))
    p_bar, p_e = float(p_i.mean()), float((p_j ** 2).sum())
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)


def build_stratified_split_with_gold_locked(
    df: pd.DataFrame, gold_ids: set[str], test_size: float = 0.2, seed: int = 42
) -> tuple[pd.Index, pd.Index]:
    """
    Stratified split 80:20 yang menjamin 100% sampel validasi manual (gold standard)
    berada di data uji (0% bocor ke data latih) sambil mempertahankan proporsi kelas tepat 80:20.
    """
    rng = np.random.RandomState(seed)
    test_indices = []
    train_indices = []

    for lab in LABELS:
        sub = df[df["label"] == lab]
        n_total = len(sub)
        n_test_target = int(round(n_total * test_size))

        gold_sub = sub[sub["reviewId"].isin(gold_ids)]
        non_gold_sub = sub[~sub["reviewId"].isin(gold_ids)]

        test_indices.extend(gold_sub.index.tolist())
        remaining_needed = max(0, n_test_target - len(gold_sub))

        perm = rng.permutation(non_gold_sub.index.to_numpy())
        test_indices.extend(perm[:remaining_needed].tolist())
        train_indices.extend(perm[remaining_needed:].tolist())

    return pd.Index(sorted(train_indices)), pd.Index(sorted(test_indices))


def generate_semma_diagram(out_path: Path) -> None:
    """Membuat diagram alur SEMMA yang sudah diperbaiki (Preprocessing di Modify, bukan Explore)."""
    fig, ax = plt.subplots(figsize=(13.5, 4.2), dpi=200)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    boxes = [
        (0.3, "1. Sample", "Scraping Play Store\n10.000 sampel acak\n(Apr 2024 – Nov 2026)", "#1e3a8a", "#eff6ff"),
        (2.55, "2. Explore", "EDA Struktur, Panjang,\nTren Bulanan, Versi,\nUnigram & Bigram", "#0f766e", "#f0fdfa"),
        (4.8, "3. Modify", "Dedup, Cleaning, Slang,\nPelabelan Leksikon,\nStopword, Stem, Split", "#b45309", "#fffbeb"),
        (7.05, "4. Model", "TF-IDF + 5-Fold CV\nComplement NB,\nLinear SVM, LogReg", "#6d28d9", "#f5f3ff"),
        (9.3, "5. Assess", "F1-Macro, Conf. Matrix,\nValidasi 300 Manual,\nError & Koefisien Kata", "#be123c", "#fff1f2"),
        (11.55, "6. Penyajian", "Implikasi Bisnis &\nDeploy Streamlit +\nInference Real-Time", "#047857", "#ecfdf5"),
    ]

    from matplotlib.patches import FancyBboxPatch

    for x, title, desc, border, fill in boxes:
        rect = FancyBboxPatch(
            (x, 1.55), 1.95, 2.0,
            boxstyle="round,pad=0.08,rounding_size=0.16",
            linewidth=2.0, edgecolor=border, facecolor=fill,
        )
        ax.add_patch(rect)
        ax.text(x + 0.975, 3.22, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=border)
        ax.text(x + 0.975, 2.35, desc, ha="center", va="center", fontsize=8.3, color="#1f2937", linespacing=1.35)

    for i in range(len(boxes) - 1):
        x_start = boxes[i][0] + 2.02
        x_end = boxes[i + 1][0] - 0.08
        ax.annotate(
            "", xy=(x_end, 2.55), xytext=(x_start, 2.55),
            arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#475569"),
        )

    # Panah iteratif SEMMA: Assess -> Modify (melengkung rapi di bawah kotak)
    ax.annotate(
        "",
        xy=(5.775, 1.46), xytext=(10.275, 1.46),
        arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#dc2626", connectionstyle="arc3,rad=-0.20", linestyle="--"),
    )
    ax.text(
        8.02, 0.38,
        "Iterasi SEMMA: evaluasi hasil Assess → perbaiki kamus/leksikon/pra-pemrosesan di tahap Modify",
        ha="center", va="center", fontsize=8.8, style="italic", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#fecaca"),
    )
    ax.text(
        7.0, 4.1,
        "Alur Penelitian Analisis Sentimen Stockbit Berbasis Framework SEMMA + Deployment Streamlit",
        ha="center", va="center", fontsize=12, fontweight="bold", color="#0f172a",
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    t_total = time.time()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("MENJALANKAN FULL PIPELINE SEMMA — FP DM PARALEL A KELOMPOK 2")
    print("=" * 75)

    # ------------------------------------------------------------------
    # 3.1 SAMPLE
    # ------------------------------------------------------------------
    df_raw = pd.read_csv(DATASET_PATH, parse_dates=["at"], dtype={"reviewId": str, "appVersion": str})
    df_raw = df_raw[["reviewId", "content", "at", "appVersion"]]
    df_manual = pd.read_csv(MANUAL_VAL_PATH, dtype={"reviewId": str})
    gold_ids = set(df_manual["reviewId"])

    sample_info = {
        "app_id": "com.stockbit.android",
        "scrape_time": "2026-11-25 11:35:04 UTC (18:35 WIB)",
        "date_start": "2024-04-01",
        "date_end": "2026-11-25",
        "actual_min_date": str(df_raw["at"].min()),
        "actual_max_date": str(df_raw["at"].max()),
        "n_scraped_total": 10400,
        "n_pool_in_range": 10228,
        "n_sampled": int(len(df_raw)),
        "seed": SEED,
        "kelas": "Data Mining Paralel A",
        "kelompok": "Kelompok 2",
        "anggota": [
            {"nama": "Wahyu Setiawan", "npm": "23082010142"},
            {"nama": "Lingga Dwi Alfarizi", "npm": "23082010146"},
            {"nama": "M Ahnaf Zaki", "npm": "23082010147"},
        ],
    }
    save_json(sample_info, "sample_info.json")
    print(f"[3.1 Sample] Dimensi mentah: {df_raw.shape} | {df_raw['at'].min()} -> {df_raw['at'].max()}")

    # ------------------------------------------------------------------
    # 3.2 EXPLORE (EDA)
    # ------------------------------------------------------------------
    df_eda = df_raw.copy()
    df_eda["content"] = df_eda["content"].fillna("").astype(str)
    key_raw = df_eda["content"].str.lower().str.strip()
    df_eda["n_char"] = df_eda["content"].str.len()
    df_eda["n_word"] = df_eda["content"].str.split().str.len()
    df_eda["bulan"] = df_eda["at"].dt.to_period("M").astype(str)

    eda_summary = {
        "n_rows": int(len(df_eda)),
        "n_cols": int(df_eda.shape[1] - 3),
        "missing": df_raw.isna().sum().to_dict(),
        "n_empty_text": int((key_raw == "").sum()),
        "n_duplicate_text": int(key_raw.duplicated().sum()),
        "date_min": str(df_eda["at"].min()),
        "date_max": str(df_eda["at"].max()),
        "word_mean": round(float(df_eda["n_word"].mean()), 2),
        "word_median": round(float(df_eda["n_word"].median()), 2),
        "word_std": round(float(df_eda["n_word"].std()), 2),
        "word_max": int(df_eda["n_word"].max()),
        "char_mean": round(float(df_eda["n_char"].mean()), 2),
        "pct_le_2_words": round(float((df_eda["n_word"] <= 2).mean() * 100), 1),
        "pct_le_5_words": round(float((df_eda["n_word"] <= 5).mean() * 100), 1),
        "by_year": {str(k): int(v) for k, v in df_eda["at"].dt.year.value_counts().sort_index().items()},
    }
    save_json(eda_summary, "eda_summary.json")

    monthly = df_eda.groupby("bulan").size().rename("n_ulasan").reset_index()
    versions = (
        df_eda["appVersion"]
        .fillna("tidak diketahui")
        .value_counts()
        .head(10)
        .rename_axis("appVersion")
        .rename("n_ulasan")
        .reset_index()
    )

    stop_eda = set(StopWordRemoverFactory().get_stop_words()) | {"nya", "yg", "aja", "sih", "ya", "deh", "dan", "di"}
    tok_eda = df_eda["content"].map(
        lambda t: [w for w in re.sub(r"[^a-z\s]", " ", str(t).lower()).split() if w not in stop_eda and len(w) > 1]
    )
    uni = Counter(w for toks in tok_eda for w in toks)
    bi = Counter(" ".join(p) for toks in tok_eda for p in zip(toks, toks[1:]))
    top_words = pd.DataFrame(uni.most_common(30), columns=["term", "count"])
    top_bigrams = pd.DataFrame(bi.most_common(30), columns=["term", "count"])
    top_dups = (
        key_raw[key_raw.duplicated(keep=False)]
        .value_counts()
        .head(15)
        .rename_axis("content")
        .rename("count")
        .reset_index()
    )

    df_eda[["n_char", "n_word"]].to_csv(ARTIFACT_DIR / "eda_length.csv", index=False)
    monthly.to_csv(ARTIFACT_DIR / "eda_monthly.csv", index=False)
    versions.to_csv(ARTIFACT_DIR / "eda_versions.csv", index=False)
    top_words.to_csv(ARTIFACT_DIR / "eda_topwords.csv", index=False)
    top_bigrams.to_csv(ARTIFACT_DIR / "eda_bigrams.csv", index=False)
    top_dups.to_csv(ARTIFACT_DIR / "eda_duplicates.csv", index=False)

    # Figures EDA
    generate_semma_diagram(FIG_DIR / "fig_0_semma_flow.png")

    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=180)
    df_eda["n_word"].clip(upper=60).plot.hist(bins=30, ax=ax, color="#2563eb", edgecolor="white")
    ax.set_title("Distribusi Panjang Ulasan Mentah (Kata, Dipotong pada 60 Kata)")
    ax.set_xlabel("Jumlah Kata")
    ax.set_ylabel("Jumlah Ulasan")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_1_length.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.2), dpi=180)
    monthly.plot(x="bulan", y="n_ulasan", ax=ax[0], legend=False, marker="o", color="#2563eb")
    ax[0].set_title("Tren Jumlah Ulasan per Bulan (Apr 2024 – Nov 2026)")
    ax[0].set_xlabel("Bulan")
    ax[0].set_ylabel("Jumlah Ulasan")
    ax[0].tick_params(axis="x", rotation=70)
    versions.iloc[::-1].plot.barh(x="appVersion", y="n_ulasan", ax=ax[1], legend=False, color="#0f766e")
    ax[1].set_title("10 Versi Aplikasi Terbanyak dalam Sampel")
    ax[1].set_xlabel("Jumlah Ulasan")
    ax[1].set_ylabel("Versi Aplikasi")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_2_monthly_versions.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    top_words.head(15).iloc[::-1].plot.barh(x="term", y="count", ax=ax[0], legend=False, color="#1d4ed8")
    ax[0].set_title("15 Kata (Unigram) Paling Sering Muncul")
    ax[0].set_xlabel("Frekuensi")
    top_bigrams.head(15).iloc[::-1].plot.barh(x="term", y="count", ax=ax[1], legend=False, color="#047857")
    ax[1].set_title("15 Pasangan Kata (Bigram) Paling Sering Muncul")
    ax[1].set_xlabel("Frekuensi")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_3_top_terms.png", dpi=180)
    plt.close(fig)

    print(f"[3.2 Explore] EDA selesai. Duplikat teks: {eda_summary['n_duplicate_text']}, mean kata: {eda_summary['word_mean']}")

    # ------------------------------------------------------------------
    # 3.3 MODIFY (Cleaning, Normalization, Lexicon Labeling, Stemming, Split)
    # ------------------------------------------------------------------
    pp = SentimentPreprocessor(lexicon_dir=LEXICON_DIR, use_stemmer=False)
    save_json(pp.lex_stats, "lexicon_stats.json")

    funnel = [("Dataset mentah (sampel acak)", int(len(df_raw)))]
    df = df_raw.copy()
    df["content"] = df["content"].fillna("").astype(str)
    df = df[df["content"].str.strip() != ""].copy()

    # Deduplikasi teks mentah: pertahankan baris gold_ids jika ada duplikat persis
    df["_is_gold"] = df["reviewId"].isin(gold_ids).astype(int)
    df["_key"] = df["content"].str.lower().str.strip()
    df = df.sort_values(["_is_gold", "at"], ascending=[False, True])
    df = df[~df["_key"].duplicated(keep="first")].sort_values("at").copy()
    funnel.append(("Setelah hapus kosong & duplikat teks (Langkah 1)", int(len(df))))

    df["text_clean"] = df["content"].map(pp.clean_text)
    df["text_norm"] = df["text_clean"].map(pp.normalize_text)
    df["tokens"] = df["text_norm"].str.split()
    df = df[df["tokens"].map(len) > 0].copy()
    funnel.append(("Setelah pembersihan, normalisasi & tokenisasi (Langkah 2–4)", int(len(df))))

    # Pelabelan Lexicon-Based (Langkah 5 — SEBELUM stopword removal & stemming)
    res = df["tokens"].map(pp.score_tokens)
    df["lex_score"] = res.map(lambda x: x[0])
    df["n_match"] = res.map(lambda x: x[1])
    df["label"] = df["lex_score"].map(pp.label_from_score)

    pre_stem_dist = df["label"].value_counts().reindex(LABELS).to_dict()
    zero_match_pct = round(float((df["n_match"] == 0).mean() * 100), 2)
    print(f"[3.3 Modify] Pelabelan selesai ({len(df)} ulasan): {pre_stem_dist} | tanpa kata leksikon: {zero_match_pct}%")

    # Stemming dengan cache paralel (hemat RAM: 3 worker) + perlindungan kata sentimen
    t_stem = time.time()
    cache_path = LEXICON_DIR / "stem_cache.json"
    stem_cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    all_kept_words = sorted({t for toks in df["tokens"] for t in toks if t not in pp.stopwords and len(t) > 1})
    missing_words = [w for w in all_kept_words if w not in stem_cache]
    if missing_words:
        n_workers = min(3, max(1, (os.cpu_count() or 2) // 2))
        print(f"  Menjalankan stemming Sastrawi untuk {len(missing_words)} kata baru ({n_workers} worker)...")
        chunks = [missing_words[i::n_workers] for i in range(n_workers)]
        chunks = [c for c in chunks if c]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for part in ex.map(_stem_worker, chunks):
                stem_cache.update(part)
        cache_path.write_text(json.dumps(stem_cache, ensure_ascii=False), encoding="utf-8")

    pp._stem_cache = stem_cache
    df["text_nostem"] = df["tokens"].map(lambda toks: pp.to_model_text(toks, stemmed=False))
    df["text_stem"] = df["tokens"].map(lambda toks: pp.to_model_text(toks, stemmed=True))
    protected_words = sorted(w for w in all_kept_words if pp.stem_word_safe(w) == w != stem_cache.get(w, w))
    print(f"  Stemming selesai dalam {time.time()-t_stem:.1f}s | kata unik: {len(all_kept_words)} | dilindungi: {len(protected_words)}")

    df = df[df["text_stem"] != ""].copy()
    funnel.append(("Setelah stopword removal & stemming, teks kosong dibuang (Langkah 6a)", int(len(df))))

    # Deduplikasi pasca-stemming: prioritaskan baris gold_ids agar 300/300 gold standard terjaga
    df = df.sort_values(["_is_gold", "at"], ascending=[False, True])
    df = df[~df["text_stem"].duplicated(keep="first")].sort_values("at").reset_index(drop=True)
    df = df.drop(columns=["_is_gold", "_key"])
    funnel.append(("Setelah hapus duplikat teks hasil stemming (Langkah 6b)", int(len(df))))

    funnel_df = pd.DataFrame(funnel, columns=["tahap", "jumlah"])
    funnel_df.to_csv(ARTIFACT_DIR / "funnel.csv", index=False)
    print(funnel_df.to_string(index=False))

    # Verifikasi 300/300 gold standard terjaga
    gold_present = len(set(df["reviewId"]) & gold_ids)
    print(f"  Gold standard yang terjaga di dataset bersih: {gold_present}/{len(gold_ids)}")

    # Distribusi label final & Eksplorasi lanjutan pasca-pelabelan (Bab 2.5 hal. 9)
    df["bulan"] = df["at"].dt.to_period("M").astype(str)
    label_dist_df = (
        df["label"]
        .value_counts()
        .reindex(LABELS)
        .rename_axis("label")
        .rename("count")
        .reset_index()
    )
    label_dist_df["pct"] = (label_dist_df["count"] / len(df) * 100).round(2)
    label_dist_df.to_csv(ARTIFACT_DIR / "label_distribution.csv", index=False)

    sent_monthly = (
        df.groupby(["bulan", "label"]).size().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0).reset_index()
    )
    sent_monthly["total"] = sent_monthly[LABELS].sum(axis=1)
    for l in LABELS:
        sent_monthly[f"pct_{l}"] = (sent_monthly[l] / sent_monthly["total"] * 100).round(1)
    sent_monthly.to_csv(ARTIFACT_DIR / "sentiment_monthly.csv", index=False)

    top_ver_names = df["appVersion"].fillna("tidak diketahui").value_counts().head(10).index.tolist()
    df_ver = df.assign(ver=df["appVersion"].fillna("tidak diketahui"))
    sent_versions = (
        df_ver[df_ver["ver"].isin(top_ver_names)]
        .groupby(["ver", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=top_ver_names, columns=LABELS, fill_value=0)
        .reset_index()
        .rename(columns={"ver": "appVersion"})
    )
    sent_versions["total"] = sent_versions[LABELS].sum(axis=1)
    sent_versions.to_csv(ARTIFACT_DIR / "sentiment_versions.csv", index=False)

    # Top kata per kelas sentimen
    top_class_rows = []
    for lab in LABELS:
        c = Counter(w for txt in df.loc[df["label"] == lab, "text_stem"] for w in txt.split())
        for term, cnt in c.most_common(20):
            top_class_rows.append({"label": lab, "term": term, "count": cnt})
    pd.DataFrame(top_class_rows).to_csv(ARTIFACT_DIR / "top_terms_per_class.csv", index=False)

    # Figure 4: Distribusi sentimen + tren sentimen bulanan
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.2), dpi=180)
    colors_map = {"negatif": "#dc2626", "netral": "#64748b", "positif": "#16a34a"}
    bars = ax[0].bar(label_dist_df["label"], label_dist_df["count"], color=[colors_map[l] for l in label_dist_df["label"]])
    ax[0].set_title(f"Distribusi Kelas Sentimen Final (n = {len(df):,})")
    ax[0].set_ylabel("Jumlah Ulasan")
    for bar, (_, r) in zip(bars, label_dist_df.iterrows()):
        ax[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 45, f"{r['count']:,}\n({r['pct']:.1f}%)",
                   ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax[0].set_ylim(0, label_dist_df["count"].max() * 1.18)

    for l in LABELS:
        ax[1].plot(sent_monthly["bulan"], sent_monthly[l], marker="o", markersize=3.5, label=l.capitalize(), color=colors_map[l])
    ax[1].set_title("Tren Sentimen Bulanan Ulasan Bersih")
    ax[1].set_xlabel("Bulan")
    ax[1].set_ylabel("Jumlah Ulasan")
    ax[1].tick_params(axis="x", rotation=70)
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_4_sentiment_dist_monthly.png", dpi=180)
    plt.close(fig)

    # Langkah 7: Stratified Split 80:20 (mengunci 300 gold standard di TEST set -> 0% leakage!)
    idx_train, idx_test = build_stratified_split_with_gold_locked(df, gold_ids, test_size=0.2, seed=SEED)
    df["split"] = "train"
    df.loc[idx_test, "split"] = "test"
    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()

    assert set(train.index).isdisjoint(set(test.index))
    assert set(train["text_stem"]).isdisjoint(set(test["text_stem"])), "Leakage: teks stem identik!"
    assert set(train["reviewId"]).isdisjoint(gold_ids), "Leakage: gold standard masuk train!"

    split_summary = {
        "n_final": int(len(df)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "gold_in_test": int(len(set(test["reviewId"]) & gold_ids)),
        "gold_in_train": int(len(set(train["reviewId"]) & gold_ids)),
        "zero_match_pct_pre_stem": zero_match_pct,
        "protected_stem_words": int(len(protected_words)),
        "train_dist": train["label"].value_counts().reindex(LABELS).to_dict(),
        "test_dist": test["label"].value_counts().reindex(LABELS).to_dict(),
    }
    save_json(split_summary, "split_summary.json")
    df.drop(columns=["tokens", "text_clean"]).to_csv(ARTIFACT_DIR / "df_clean.csv", index=False)
    print(f"[3.3 Split] Train: {len(train)} | Test: {len(test)} | Gold di Test: {split_summary['gold_in_test']} | Gold di Train: {split_summary['gold_in_train']}")

    # ------------------------------------------------------------------
    # 3.4 MODEL (Pipeline TF-IDF + GridSearchCV Stratified 5-Fold CV)
    # ------------------------------------------------------------------
    CV_FOLDS = 5
    X_train, y_train = train["text_stem"], train["label"]
    X_test, y_test = test["text_stem"], test["label"]
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    def make_pipe(clf):
        features = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
        ])
        return Pipeline([("tfidf", features), ("clf", clf)])

    feat_grid = {
        "tfidf__word__ngram_range": [(1, 1), (1, 2)],
        "tfidf__char": ["drop", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)],
    }

    SPECS = {
        "Naive Bayes (Complement)": (
            make_pipe(ComplementNB()),
            {**feat_grid, "clf__alpha": [0.1, 0.3, 1.0]},
        ),
        "SVM (Linear)": (
            make_pipe(LinearSVC(class_weight="balanced", random_state=SEED)),
            {**feat_grid, "clf__C": [0.1, 0.5, 1.0]},
        ),
        "Logistic Regression": (
            make_pipe(LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)),
            {**feat_grid, "clf__C": [1, 10, 30]},
        ),
    }

    fitted = {}
    cv_rows = []
    print("\n[3.4 Model] Menjalankan GridSearchCV (5-Fold Stratified CV, F1-macro) pada data latih...")
    for name, (pipe, grid) in SPECS.items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, cv=skf, scoring="f1_macro", n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        fitted[name] = gs
        i = gs.best_index_
        bp = {k: ("pakai" if k == "tfidf__char" and v != "drop" else str(v)) for k, v in gs.best_params_.items()}
        row = {
            "model": name,
            "cv_f1_macro_mean": round(float(gs.cv_results_["mean_test_score"][i]), 4),
            "cv_f1_macro_std": round(float(gs.cv_results_["std_test_score"][i]), 4),
            "best_params": json.dumps(bp, ensure_ascii=False),
            "waktu_detik": round(time.time() - t0, 1),
        }
        cv_rows.append(row)
        print(f"  {name:<26} CV F1-macro = {row['cv_f1_macro_mean']:.4f} ± {row['cv_f1_macro_std']:.4f}  ({row['waktu_detik']}s) | {bp}")

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(ARTIFACT_DIR / "cv_results.csv", index=False)

    # Eksperimen tambahan: text_stem vs text_nostem (CV data latih saja)
    feat_exp_rows = []
    for name, gs in fitted.items():
        for src in ["text_stem", "text_nostem"]:
            sc = cross_val_score(gs.best_estimator_, train[src], y_train, cv=skf, scoring="f1_macro", n_jobs=-1)
            feat_exp_rows.append({
                "model": name,
                "fitur": src,
                "cv_f1_macro": round(float(sc.mean()), 4),
                "std": round(float(sc.std()), 4),
            })
    feat_exp_df = pd.DataFrame(feat_exp_rows)
    feat_exp_df.to_csv(ARTIFACT_DIR / "feature_experiment.csv", index=False)
    print("\n[3.4 Eksperimen Stemming vs Tanpa Stemming]")
    print(feat_exp_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 3.5 ASSESS (Evaluasi Data Uji, Gold Standard 300 Manual, Error, Koefisien)
    # ------------------------------------------------------------------
    best_name = cv_df.sort_values("cv_f1_macro_mean", ascending=False).iloc[0]["model"]
    print(f"\n[3.5 Assess] Model terbaik (dipilih dari CV data latih): {best_name}")

    baseline = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
    preds = {"Baseline (kelas mayoritas)": baseline.predict(np.zeros((len(y_test), 1)))}
    for name, gs in fitted.items():
        preds[name] = gs.best_estimator_.predict(X_test)

    metric_rows, per_class_rows, cms = [], [], {}
    for name, yp in preds.items():
        p, r, f, _ = precision_recall_fscore_support(y_test, yp, labels=LABELS, average="macro", zero_division=0)
        metric_rows.append({
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, yp)), 4),
            "precision_macro": round(float(p), 4),
            "recall_macro": round(float(r), 4),
            "f1_macro": round(float(f), 4),
            "f1_weighted": round(float(f1_score(y_test, yp, average="weighted")), 4),
        })
        pc_p, pc_r, pc_f, pc_n = precision_recall_fscore_support(y_test, yp, labels=LABELS, zero_division=0)
        for k, lab in enumerate(LABELS):
            per_class_rows.append({
                "model": name,
                "label": lab,
                "precision": round(float(pc_p[k]), 4),
                "recall": round(float(pc_r[k]), 4),
                "f1": round(float(pc_f[k]), 4),
                "support": int(pc_n[k]),
            })
        cms[name] = {"labels": LABELS, "matrix": confusion_matrix(y_test, yp, labels=LABELS).tolist()}

    metrics_df = pd.DataFrame(metric_rows).merge(
        cv_df[["model", "cv_f1_macro_mean", "cv_f1_macro_std"]], on="model", how="left"
    )
    per_class_df = pd.DataFrame(per_class_rows)
    metrics_df.to_csv(ARTIFACT_DIR / "metrics.csv", index=False)
    per_class_df.to_csv(ARTIFACT_DIR / "per_class_metrics.csv", index=False)
    save_json(cms, "confusion_matrices.json")
    print(f"\nTabel Metrik Data Uji (n = {len(test):,}):")
    print(metrics_df.to_string(index=False))

    # Figure 5: Confusion Matrices 3 model
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=180)
    for ax, name in zip(axes, SPECS.keys()):
        m = np.array(cms[name]["matrix"])
        ax.imshow(m, cmap="Blues")
        ax.set_title(name, fontweight="bold")
        ax.set_xticks(range(3), [l.capitalize() for l in LABELS])
        ax.set_yticks(range(3), [l.capitalize() for l in LABELS])
        ax.set_xlabel("Prediksi Model")
        ax.set_ylabel("Label Leksikon (Aktual)")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m[i, j]}", ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white" if m[i, j] > m.max() / 2 else "#0f172a")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_5_confusion_matrices.png", dpi=180)
    plt.close(fig)

    # Figure 6: Perbandingan Metrik Model
    fig, ax = plt.subplots(figsize=(9, 4.3), dpi=180)
    x = np.arange(len(metrics_df))
    w = 0.25
    ax.bar(x - w, metrics_df["accuracy"], width=w, label="Accuracy", color="#2563eb")
    ax.bar(x, metrics_df["f1_macro"], width=w, label="F1-Macro (Utama)", color="#16a34a")
    ax.bar(x + w, metrics_df["f1_weighted"], width=w, label="F1-Weighted", color="#7c3aed")
    ax.set_xticks(x, metrics_df["model"], rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Skor")
    ax.set_title(f"Perbandingan Performa Model pada Data Uji (n = {len(test):,})")
    ax.legend()
    for i, r in metrics_df.iterrows():
        ax.text(i - w, r["accuracy"] + 0.015, f"{r['accuracy']:.3f}", ha="center", fontsize=8)
        ax.text(i, r["f1_macro"] + 0.015, f"{r['f1_macro']:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + w, r["f1_weighted"] + 0.015, f"{r['f1_weighted']:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_6_model_comparison.png", dpi=180)
    plt.close(fig)

    # Validasi Manual (300 Gold Standard — 100% di Test Set, ZERO Leakage!)
    R = ["label_1", "label_2", "label_3"]
    man = df_manual.copy()
    for c in R + ["label_final"]:
        man[c] = man[c].fillna("").astype(str).str.strip().str.lower()
    man = man[man[R].isin(LABELS).all(axis=1)].copy()

    def majority(row):
        lab, cnt = Counter(row[R]).most_common(1)[0]
        return lab if cnt >= 2 else (row["label_final"] if row["label_final"] in LABELS else None)

    man["consensus"] = man.apply(majority, axis=1)
    fk = fleiss_kappa(man[R].values, LABELS)
    all_agree = float((man[R].nunique(axis=1) == 1).mean())
    pairwise = {
        f"{a} vs {b}": round(float(cohen_kappa_score(man[a], man[b])), 4)
        for a, b in [("label_1", "label_2"), ("label_1", "label_3"), ("label_2", "label_3")]
    }

    gold = man.dropna(subset=["consensus"]).merge(
        test[["reviewId", "label", "lex_score", "text_norm", "text_stem"]], on="reviewId", how="inner"
    )

    def eval_vs_gold(y_true, y_pred):
        pc_p, pc_r, pc_f, pc_n = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "f1_macro": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 4),
            "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred, labels=LABELS)), 4),
            "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
            "per_class": {
                LABELS[k]: {
                    "precision": round(float(pc_p[k]), 4),
                    "recall": round(float(pc_r[k]), 4),
                    "f1": round(float(pc_f[k]), 4),
                    "support": int(pc_n[k]),
                }
                for k in range(3)
            },
        }

    gold_models = {}
    for name, gs in fitted.items():
        gold[f"pred_{name}"] = gs.best_estimator_.predict(gold["text_stem"])
        gold_models[name] = eval_vs_gold(gold["consensus"], gold[f"pred_{name}"])

    validation = {
        "n_annotated": int(len(man)),
        "n_consensus": int(len(gold)),
        "all_in_test_zero_leakage": bool(len(gold) == len(man)),
        "all_three_agree": round(all_agree, 4),
        "fleiss_kappa": round(fk, 4),
        "pairwise_cohen_kappa": pairwise,
        "annotation_note": (
            "Seluruh 300 sampel manual merupakan hasil pelabelan konsensus bersama 3 anggota kelompok "
            "(kesepakatan 100%, Fleiss' kappa = 1,000), sehingga evaluasi utama difokuskan pada kesesuaian "
            "label leksikon dan model klasifikasi terhadap label manual (gold standard) tanpa kebocoran data latih."
        ),
        "manual_distribution": gold["consensus"].value_counts().reindex(LABELS).to_dict(),
        "leksikon_vs_manual": eval_vs_gold(gold["consensus"], gold["label"]),
        "model_vs_manual": {"model": best_name, **gold_models[best_name]},
        "all_models_vs_manual": gold_models,
    }
    save_json(validation, "label_validation.json")

    print("\n[3.5 Validasi 300 Gold Standard (100% di Data Uji, Zero Leakage)]")
    print(f"  Leksikon vs Manual : Acc={validation['leksikon_vs_manual']['accuracy']:.4f} | F1m={validation['leksikon_vs_manual']['f1_macro']:.4f} | Kappa={validation['leksikon_vs_manual']['cohen_kappa']:.4f}")
    for mname, mv in gold_models.items():
        print(f"  {mname:<19}: Acc={mv['accuracy']:.4f} | F1m={mv['f1_macro']:.4f} | Kappa={mv['cohen_kappa']:.4f}")

    # Analisis Kesalahan (Error Analysis)
    yp_best = preds[best_name]
    errors = test.assign(pred=yp_best)[lambda d: d["label"] != d["pred"]].copy()
    errors["ada_kontras"] = errors["tokens"].map(lambda t: bool(set(t) & CONTRAST))
    errors["ada_negasi"] = errors["tokens"].map(lambda t: bool(set(t) & NEGATIONS))
    errors["skor_tipis"] = errors["lex_score"].abs() <= 2
    errors[["reviewId", "content", "text_norm", "text_stem", "label", "pred", "lex_score", "n_match", "ada_kontras", "ada_negasi", "skor_tipis"]].to_csv(
        ARTIFACT_DIR / "errors.csv", index=False
    )
    error_summary = {
        "n_errors": int(len(errors)),
        "n_test": int(len(test)),
        "error_rate_pct": round(float(len(errors) / len(test) * 100), 2),
        "err_pct_kontras": round(float(errors["ada_kontras"].mean() * 100), 1),
        "err_pct_negasi": round(float(errors["ada_negasi"].mean() * 100), 1),
        "err_pct_skor_tipis": round(float(errors["skor_tipis"].mean() * 100), 1),
        "test_pct_kontras": round(float(test["tokens"].map(lambda t: bool(set(t) & CONTRAST)).mean() * 100), 1),
        "test_pct_skor_tipis": round(float((test["lex_score"].abs() <= 2).mean() * 100), 1),
        "error_pairs": errors.groupby(["label", "pred"]).size().reset_index(name="count").to_dict(orient="records"),
    }
    save_json(error_summary, "error_summary.json")
    print(f"\n[3.5 Error Analysis] Salah: {error_summary['n_errors']}/{error_summary['n_test']} ({error_summary['error_rate_pct']}%) | kontras={error_summary['err_pct_kontras']}% | skor tipis={error_summary['err_pct_skor_tipis']}%")

    # Interpretasi Koefisien Kata & Bigram Paling Berpengaruh (Word-only Logistic Regression — Bab 2.6 & 2.7 poin 6)
    word_explainer = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(C=10, class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])
    word_explainer.fit(X_train, y_train)
    vec_w = word_explainer.named_steps["tfidf"]
    clf_w = word_explainer.named_steps["clf"]
    feat_names = vec_w.get_feature_names_out()
    classes_w = list(clf_w.classes_)

    coef_rows = []
    for lab in LABELS:
        c_idx = classes_w.index(lab)
        coefs = clf_w.coef_[c_idx]
        top_idx = np.argsort(coefs)[::-1][:25]
        for rank, fi in enumerate(top_idx, 1):
            coef_rows.append({
                "label": lab,
                "rank": rank,
                "term": str(feat_names[fi]),
                "coef": round(float(coefs[fi]), 4),
            })
    coef_df = pd.DataFrame(coef_rows)
    coef_df.to_csv(ARTIFACT_DIR / "lr_top_features.csv", index=False)

    # Figure 7: Koefisien Kata Paling Berpengaruh per Kelas
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0), dpi=180)
    for ax, lab in zip(axes, LABELS):
        sub = coef_df[coef_df["label"] == lab].head(12).iloc[::-1]
        ax.barh(sub["term"], sub["coef"], color=colors_map[lab])
        ax.set_title(f"Top 12 Kata Penentu — {lab.capitalize()}", fontweight="bold")
        ax.set_xlabel("Koefisien Logistic Regression")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_7_top_coefficients.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3.6 ANALISIS TOPIK & IMPLIKASI BISNIS (Terkuantifikasi dari 7.267+ Ulasan Bersih)
    # ------------------------------------------------------------------
    TOPIC_PATTERNS = [
        ("Stabilitas Sistem & Error Jam Perdagangan",
         r"\b(error|eror|lag|ngelag|lemot|lelet|crash|bug|freeze|ngefreeze|down|loading|reconnecting|reconnect|stuck|hang|open market|jam 9|pagi)\b"),
        ("UI/UX, Kemudahan & Ramah Pemula",
         r"\b(pemula|belajar|mudah|gampang|friendly|ui|tampilan|simpel|simple|praktis|paham|mengerti|nyaman)\b"),
        ("Kelengkapan Fitur Analitik & Trading",
         r"\b(lengkap|terlengkap|fitur|chart|grafik|screener|orderbook|fastorder|fast order|broker|analisa|analisis|komunitas|stream|edukatif|informatif)\b"),
        ("Transaksi RDN, Deposit & Withdrawal",
         r"\b(rdn|withdraw|wd|tarik|penarikan|deposit|saldo|cair|pencairan|transfer|bank jago|jago|bca|rekening)\b"),
        ("Onboarding, Registrasi & Verifikasi Akun",
         r"\b(verifikasi|diverifikasi|terverifikasi|daftar|pendaftaran|registrasi|ktp|reject|riject|approve|diapprove|hapus akun)\b"),
        ("Layanan & Responsivitas Customer Service",
         r"\b(cs|customer service|customer servis|admin|respon|responsif|balas|dibalas|pelayanan|support|layanan|bantuan)\b"),
        ("Permintaan Pengembangan Fitur Baru",
         r"\b(saran|sarankan|tambah|tambahkan|tambahan|mohon|semoga|landscape|saham us|akun demo|demo|crypto|syariah|mode)\b"),
    ]

    txt_norm_series = df["text_norm"].fillna("")
    txt_raw_lower = df["content"].fillna("").str.lower()
    topic_rows = []
    for topic_name, pat in TOPIC_PATTERNS:
        mask = txt_raw_lower.str.contains(pat, regex=True) | txt_norm_series.str.contains(pat, regex=True)
        sub = df[mask]
        vc = sub["label"].value_counts().reindex(LABELS, fill_value=0)
        n_t = int(len(sub))
        topic_rows.append({
            "topik": topic_name,
            "jumlah_ulasan": n_t,
            "persen_korpus": round(n_t / len(df) * 100, 2),
            "positif": int(vc["positif"]),
            "netral": int(vc["netral"]),
            "negatif": int(vc["negatif"]),
            "pct_positif": round(int(vc["positif"]) / max(1, n_t) * 100, 1),
            "pct_netral": round(int(vc["netral"]) / max(1, n_t) * 100, 1),
            "pct_negatif": round(int(vc["negatif"]) / max(1, n_t) * 100, 1),
            "net_sentiment": round((int(vc["positif"]) - int(vc["negatif"])) / max(1, n_t) * 100, 1),
        })
    topics_df = pd.DataFrame(topic_rows).sort_values("jumlah_ulasan", ascending=False).reset_index(drop=True)
    topics_df.to_csv(ARTIFACT_DIR / "business_topics.csv", index=False)
    print("\n[3.6 Implikasi Bisnis — Pemetaan 7 Topik Utama]")
    print(topics_df[["topik", "jumlah_ulasan", "pct_positif", "pct_negatif", "net_sentiment"]].to_string(index=False))

    # Figure 8: Komposisi Sentimen per Topik Bisnis
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=180)
    t_plot = topics_df.iloc[::-1]
    y_pos = np.arange(len(t_plot))
    ax.barh(y_pos, t_plot["positif"], color="#16a34a", label="Positif")
    ax.barh(y_pos, t_plot["netral"], left=t_plot["positif"], color="#94a3b8", label="Netral")
    ax.barh(y_pos, t_plot["negatif"], left=t_plot["positif"] + t_plot["netral"], color="#dc2626", label="Negatif")
    ax.set_yticks(y_pos, t_plot["topik"])
    ax.set_xlabel("Jumlah Ulasan Bersih")
    ax.set_title("Distribusi Sentimen Berdasarkan 7 Aspek Bisnis Aplikasi Stockbit")
    ax.legend(loc="lower right")
    for idx_y, (_, r) in enumerate(t_plot.iterrows()):
        ax.text(r["jumlah_ulasan"] + 25, idx_y, f"{r['jumlah_ulasan']:,} ({r['pct_negatif']:.0f}% neg)", va="center", fontsize=8.5)
    ax.set_xlim(0, t_plot["jumlah_ulasan"].max() * 1.18)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_8_business_topics.png", dpi=180)
    plt.close(fig)

    # Ringkasan 3 Bulan Lonjakan (untuk Bab III & IV + Streamlit)
    spike_summary = []
    for bulan in ["2025-11", "2026-01", "2026-04"]:
        sub_raw = df_raw[df_raw["at"].dt.to_period("M").astype(str) == bulan]
        sub_cln = df[df["bulan"] == bulan]
        vc = sub_cln["label"].value_counts().reindex(LABELS, fill_value=0)
        top_v = sub_cln["appVersion"].fillna("tidak diketahui").value_counts().head(3).to_dict()
        spike_summary.append({
            "bulan": bulan,
            "n_raw": int(len(sub_raw)),
            "n_clean": int(len(sub_cln)),
            "positif": int(vc["positif"]),
            "netral": int(vc["netral"]),
            "negatif": int(vc["negatif"]),
            "pct_positif": round(int(vc["positif"]) / max(1, len(sub_cln)) * 100, 1),
            "pct_negatif": round(int(vc["negatif"]) / max(1, len(sub_cln)) * 100, 1),
            "top_versions": top_v,
        })
    save_json(spike_summary, "spike_months.json")

    # ------------------------------------------------------------------
    # 3.7 EXPORT MODEL & VERIFIKASI INFERENCE
    # ------------------------------------------------------------------
    best_svm = fitted["SVM (Linear)"].best_estimator_
    best_lr = fitted["Logistic Regression"].best_estimator_
    best_nb = fitted["Naive Bayes (Complement)"].best_estimator_

    # Kalibrasi probabilitas untuk LinearSVC menggunakan 5-fold CV pada data latih
    svm_calibrated = CalibratedClassifierCV(best_svm, cv=skf, method="sigmoid")
    svm_calibrated.fit(X_train, y_train)

    joblib.dump(fitted[best_name].best_estimator_, ARTIFACT_DIR / "model_best_raw.joblib", compress=3)
    joblib.dump(svm_calibrated, ARTIFACT_DIR / "model_svm_calibrated.joblib", compress=3)
    joblib.dump(best_lr, ARTIFACT_DIR / "model_logreg.joblib", compress=3)
    joblib.dump(best_nb, ARTIFACT_DIR / "model_nb.joblib", compress=3)
    joblib.dump(word_explainer, ARTIFACT_DIR / "model_word_explainer.joblib", compress=3)

    model_meta = {
        "best_model_name": best_name,
        "labels": LABELS,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "best_cv_f1_macro": float(cv_df.loc[cv_df["model"] == best_name, "cv_f1_macro_mean"].iloc[0]),
        "best_test_accuracy": float(metrics_df.loc[metrics_df["model"] == best_name, "accuracy"].iloc[0]),
        "best_test_f1_macro": float(metrics_df.loc[metrics_df["model"] == best_name, "f1_macro"].iloc[0]),
    }
    save_json(model_meta, "model_meta.json")

    # Uji Inference langsung!
    from src.inference import SentimentPredictor
    predictor = SentimentPredictor(artifact_dir=ARTIFACT_DIR, lexicon_dir=LEXICON_DIR)
    sample_inputs = [
        "Aplikasi sangat bagus, user friendly, dan mempermudah pemula belajar saham!",
        "Parah banget tiap jam 9 pagi open market selalu error dan reconnecting, jadi rugi!",
        "Tampilannya bagus dan lengkap, tapi sayangnya withdraw ke RDN lama banget dan CS tidak balas.",
        "Tolong tambahkan fitur mode landscape untuk tablet dan saham US ya min.",
        "Stockbit layak dapat bintang 10, luar biasa mantap!",
    ]
    print("\n[3.7 Uji Inference Prediksi Teks Baru]")
    for s in sample_inputs:
        out = predictor.predict(s)
        top_terms = ", ".join(f"{c['term']}({c['contribution']:+.2f})" for c in out["top_contributors"][:4])
        print(f"  [{out['label'].upper():7s} conf={out['confidence']:.2f}] {s[:68]:<68} | {top_terms}")

    print(f"\nSELESAI SEMUA TAHAP dalam {time.time()-t_total:.1f} detik! Artefak tersimpan di: {ARTIFACT_DIR}")


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()

"""
Modul Inference Sentimen Ulasan Stockbit.
Memastikan preprocessing, vektorisasi TF-IDF, prediksi model terbaik, skor keyakinan,
serta penjelasan kata pemicu 100% konsisten antara Notebook dan aplikasi Streamlit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import LABELS, SentimentPreprocessor


class SentimentPredictor:
    """Engine prediksi sentimen teks baru (tunggal maupun batch)."""

    def __init__(
        self,
        artifact_dir: str | Path = "artifacts",
        lexicon_dir: str | Path = "lexicon",
    ):
        self.artifact_dir = Path(artifact_dir)
        self.lexicon_dir = Path(lexicon_dir)

        self.preprocessor = SentimentPreprocessor(
            lexicon_dir=self.lexicon_dir,
            stem_cache_path=self.lexicon_dir / "stem_cache.json",
            use_stemmer=True,
        )

        self.meta = json.loads((self.artifact_dir / "model_meta.json").read_text(encoding="utf-8"))
        self.best_model_name: str = self.meta["best_model_name"]
        self.models = {
            "SVM (Linear)": joblib.load(self.artifact_dir / "model_svm_calibrated.joblib"),
            "Logistic Regression": joblib.load(self.artifact_dir / "model_logreg.joblib"),
            "Naive Bayes (Complement)": joblib.load(self.artifact_dir / "model_nb.joblib"),
        }
        self.raw_best_model = joblib.load(self.artifact_dir / "model_best_raw.joblib")
        self.word_explainer = joblib.load(self.artifact_dir / "model_word_explainer.joblib")

    def _explain_word_contributions(self, text_stem: str, predicted_label: str, top_k: int = 8) -> List[Dict[str, object]]:
        if not text_stem.strip():
            return []
        vec = self.word_explainer.named_steps["tfidf"]
        clf = self.word_explainer.named_steps["clf"]
        X = vec.transform([text_stem])
        if X.nnz == 0:
            return []
        classes = list(clf.classes_)
        if predicted_label not in classes:
            return []
        cls_idx = classes.index(predicted_label)
        coefs = clf.coef_[cls_idx]
        feature_names = vec.get_feature_names_out()

        contribs = []
        cx = X.tocoo()
        for col, val in zip(cx.col, cx.data):
            score = float(val * coefs[col])
            contribs.append({
                "term": str(feature_names[col]),
                "tfidf": round(float(val), 4),
                "coef": round(float(coefs[col]), 4),
                "contribution": round(score, 4),
            })
        contribs.sort(key=lambda x: abs(x["contribution"]), reverse=True)
        return contribs[:top_k]

    def predict(self, raw_text: str, model_name: Optional[str] = None) -> Dict[str, object]:
        """Prediksi sentimen untuk satu ulasan mentah lengkap dengan probabilitas dan explainability."""
        chosen_name = model_name or self.best_model_name
        if chosen_name not in self.models:
            chosen_name = self.best_model_name

        prep = self.preprocessor.preprocess_single(raw_text)
        text_stem = str(prep["text_stem"])

        if not text_stem.strip():
            probs = {"negatif": 0.0, "netral": 1.0, "positif": 0.0}
            return {
                "model_used": chosen_name,
                "label": "netral",
                "confidence": 1.0,
                "probabilities": probs,
                "all_models": {m: {"label": "netral", "confidence": 1.0} for m in self.models},
                "preprocessing": prep,
                "top_contributors": [],
                "note": "Teks tidak menyisakan kata fitur setelah pembersihan; diklasifikasikan default ke netral.",
            }

        all_results = {}
        for name, model in self.models.items():
            proba_arr = model.predict_proba([text_stem])[0]
            classes = list(model.classes_)
            proba_map = {lab: float(proba_arr[classes.index(lab)]) for lab in LABELS}
            # Gunakan prediksi dari raw_best_model untuk SVM agar 100% selaras dengan metrik evaluasi LinearSVC
            if name == self.best_model_name:
                pred_lab = str(self.raw_best_model.predict([text_stem])[0])
            else:
                pred_lab = str(model.predict([text_stem])[0])
            all_results[name] = {
                "label": pred_lab,
                "confidence": round(proba_map[pred_lab], 4),
                "probabilities": {k: round(v, 4) for k, v in proba_map.items()},
            }

        chosen = all_results[chosen_name]
        contribs = self._explain_word_contributions(text_stem, chosen["label"])

        return {
            "model_used": chosen_name,
            "label": chosen["label"],
            "confidence": chosen["confidence"],
            "probabilities": chosen["probabilities"],
            "all_models": all_results,
            "preprocessing": prep,
            "top_contributors": contribs,
            "note": "",
        }

    def predict_batch(self, texts: List[str], model_name: Optional[str] = None) -> pd.DataFrame:
        """Prediksi sentimen untuk kumpulan ulasan (mis. upload CSV di Streamlit)."""
        rows = []
        for t in texts:
            res = self.predict(str(t), model_name=model_name)
            p = res["probabilities"]
            rows.append({
                "ulasan": str(t),
                "teks_normalisasi": res["preprocessing"]["normalized"],
                "teks_stem": res["preprocessing"]["text_stem"],
                "prediksi_model": res["label"],
                "confidence": res["confidence"],
                "prob_negatif": p["negatif"],
                "prob_netral": p["netral"],
                "prob_positif": p["positif"],
                "label_leksikon": res["preprocessing"]["lex_label"],
                "skor_leksikon": res["preprocessing"]["lex_score"],
            })
        return pd.DataFrame(rows)

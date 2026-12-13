"""Shared preprocessing, feature extraction, model loading, and explainability
for JanchPadtaal AI.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from src.config import MODEL_BUNDLE_PATH, MODEL_METRICS_PATH


STYLOMETRY_FEATURE_NAMES = [
    "log_char_len",
    "log_word_count",
    "exclamation_pct",
    "question_pct",
    "uppercase_ratio",
    "all_caps_word_ratio",
    "digit_ratio",
    "quote_pct",
    "avg_word_len",
]

_REUTERS_PREFIX_RE = re.compile(r"^[^-\n]{0,90}\(Reuters\)\s*[-–—]?\s*", re.IGNORECASE)
_REUTERS_TAG_RE = re.compile(r"\(Reuters\)", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_news_text(text: str, title: str = "") -> str:
    """Normalize news text and strip wire-service dateline leakage and URLs."""
    clean_title = title.strip() if isinstance(title, str) else ""
    clean_body = text.strip() if isinstance(text, str) else ""
    if clean_body:
        clean_body = _REUTERS_PREFIX_RE.sub("", clean_body)

    parts = [p for p in (clean_title, clean_body) if p]
    combined = ". ".join(parts)
    if not combined:
        return ""

    combined = (
        combined.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    combined = _REUTERS_TAG_RE.sub(" ", combined)
    combined = _URL_RE.sub(" ", combined)
    combined = _WHITESPACE_RE.sub(" ", combined).strip()
    return combined


def extract_stylometry_metrics(text: str) -> dict[str, float]:
    """Compute interpretable stylometric statistics for a single document."""
    n = max(len(text), 1)
    words = text.split()
    nw = max(len(words), 1)
    excl = text.count("!")
    quest = text.count("?")
    upper_chars = sum(1 for c in text if c.isupper())
    all_caps_words = sum(1 for w in words if len(w) >= 2 and w.isupper())
    digits = sum(1 for c in text if c.isdigit())
    quotes = text.count('"') + text.count("'")
    avg_wlen = sum(len(w) for w in words) / nw
    return {
        "char_count": float(len(text)),
        "word_count": float(len(words)),
        "exclamation_count": float(excl),
        "question_count": float(quest),
        "exclamation_pct": float(excl / n * 100.0),
        "question_pct": float(quest / n * 100.0),
        "uppercase_ratio": float(upper_chars / n),
        "all_caps_word_ratio": float(all_caps_words / nw),
        "digit_ratio": float(digits / n),
        "quote_pct": float(quotes / n * 100.0),
        "avg_word_len": float(avg_wlen),
        "reading_time_min": float(max(len(words) / 200.0, 0.1)),
    }


def _stylometry_matrix(texts: list[str] | Any) -> np.ndarray:
    rows = []
    for s in texts:
        s = s if isinstance(s, str) else ""
        m = extract_stylometry_metrics(s)
        rows.append([
            np.log1p(m["char_count"]),
            np.log1p(m["word_count"]),
            m["exclamation_pct"],
            m["question_pct"],
            m["uppercase_ratio"],
            m["all_caps_word_ratio"],
            m["digit_ratio"],
            m["quote_pct"],
            m["avg_word_len"],
        ])
    return np.asarray(rows, dtype=np.float32)


class NewsFeatureExtractor(BaseEstimator, TransformerMixin):
    """Combines word 1-2 n-gram TF-IDF, lead character 3-4 n-gram TF-IDF,
    and bounded stylometric features into a single sparse matrix.
    """

    def __init__(
        self,
        word_max_features: int = 65000,
        char_max_features: int = 20000,
        lead_chars: int = 320,
    ):
        self.word_max_features = word_max_features
        self.char_max_features = char_max_features
        self.lead_chars = lead_chars
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=word_max_features,
            min_df=3,
            max_df=0.9,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            max_features=char_max_features,
            min_df=5,
            sublinear_tf=True,
        )
        self.stylometry_scaler = MinMaxScaler(feature_range=(0.0, 0.25))

    def fit(self, X, y=None):
        texts = [x if isinstance(x, str) else "" for x in X]
        leads = [t[: self.lead_chars] for t in texts]
        self.word_vectorizer.fit(texts)
        self.char_vectorizer.fit(leads)
        self.stylometry_scaler.fit(_stylometry_matrix(texts))
        return self

    def transform(self, X):
        texts = [x if isinstance(x, str) else "" for x in X]
        leads = [t[: self.lead_chars] for t in texts]
        xw = self.word_vectorizer.transform(texts)
        xc = self.char_vectorizer.transform(leads)
        xs = csr_matrix(
            np.clip(self.stylometry_scaler.transform(_stylometry_matrix(texts)), 0.0, 1.0)
        )
        return hstack([xw, xc, xs]).tocsr()

    def get_word_feature_names(self) -> np.ndarray:
        return self.word_vectorizer.get_feature_names_out()


@dataclass
class PredictionResult:
    verdict: str
    prob_real: float
    prob_fake: float
    confidence: float
    cleaned_text: str
    stylometry: dict[str, float]
    model_breakdown: dict[str, float]
    top_real_terms: list[tuple[str, float]]
    top_fake_terms: list[tuple[str, float]]


def load_model_artifacts(
    bundle_path: Path | str = MODEL_BUNDLE_PATH,
    metrics_path: Path | str = MODEL_METRICS_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the trained model bundle and evaluation metrics JSON."""
    bundle = joblib.load(Path(bundle_path))
    metrics: dict[str, Any] = {}
    m_path = Path(metrics_path)
    if m_path.exists():
        with m_path.open("r", encoding="utf-8") as fh:
            metrics = json.load(fh)
    return bundle, metrics


def predict_article(
    bundle: dict[str, Any],
    text: str,
    title: str = "",
    top_k: int = 8,
) -> PredictionResult:
    """Run full prediction, multi-model consensus, and term-level explanation."""
    cleaned = clean_news_text(text=text, title=title)
    extractor: NewsFeatureExtractor = bundle["extractor"]
    primary_model = bundle["model"]
    individual_models: dict[str, Any] = bundle.get("individual_models", {})
    explainer_lr = bundle.get("explainer_model")

    X = extractor.transform([cleaned])
    probs = primary_model.predict_proba(X)[0]
    prob_fake = float(probs[0])
    prob_real = float(probs[1])

    if 0.42 <= prob_real <= 0.58:
        verdict = "UNCERTAIN"
    elif prob_real > 0.58:
        verdict = "REAL"
    else:
        verdict = "FAKE"

    confidence = max(prob_real, prob_fake)

    breakdown: dict[str, float] = {}
    for name, clf in individual_models.items():
        try:
            breakdown[name] = float(clf.predict_proba(X)[0][1])
        except Exception:
            continue

    top_real_terms: list[tuple[str, float]] = []
    top_fake_terms: list[tuple[str, float]] = []
    if explainer_lr is not None and hasattr(explainer_lr, "coef_"):
        word_names = extractor.get_word_feature_names()
        n_words = len(word_names)
        xw = X[0, :n_words]
        coefs = explainer_lr.coef_[0][:n_words]
        nz_idx = xw.nonzero()[1]
        if len(nz_idx) > 0:
            contributions = xw.data * coefs[nz_idx]
            scored = [(str(word_names[idx]), float(score)) for idx, score in zip(nz_idx, contributions)]
            real_sorted = sorted([item for item in scored if item[1] > 0], key=lambda x: x[1], reverse=True)
            fake_sorted = sorted([item for item in scored if item[1] < 0], key=lambda x: x[1])
            top_real_terms = real_sorted[:top_k]
            top_fake_terms = [(term, abs(val)) for term, val in fake_sorted[:top_k]]

    stylometry = extract_stylometry_metrics(cleaned)
    return PredictionResult(
        verdict=verdict,
        prob_real=prob_real,
        prob_fake=prob_fake,
        confidence=confidence,
        cleaned_text=cleaned,
        stylometry=stylometry,
        model_breakdown=breakdown,
        top_real_terms=top_real_terms,
        top_fake_terms=top_fake_terms,
    )

"""Training, benchmarking, and artifact export pipeline for JanchPadtaal AI."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from src.config import (
    FAKE_CSV_PATH,
    LABEL_DIST_PLOT_PATH,
    LEGACY_LR_MODEL_PATH,
    LEGACY_VECTORIZER_PATH,
    MODEL_BUNDLE_PATH,
    MODEL_METRICS_PATH,
    MODELS_DIR,
    TRUE_CSV_PATH,
)
from src.features import NewsFeatureExtractor, clean_news_text


def load_and_clean_dataset(
    fake_path: Path | str = FAKE_CSV_PATH,
    true_path: Path | str = TRUE_CSV_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Load Fake and True CSV datasets, strip dateline leakage, and deduplicate."""
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    raw_fake_count = int(len(fake_df))
    raw_true_count = int(len(true_df))

    fake_df["label"] = 0
    true_df["label"] = 1
    combined = pd.concat([fake_df, true_df], ignore_index=True)

    combined["clean_text"] = [
        clean_news_text(text=t, title=ttl)
        for t, ttl in zip(combined["text"].fillna(""), combined["title"].fillna(""))
    ]
    combined = combined[combined["clean_text"].str.len() >= 30]
    combined = combined.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

    stats = {
        "raw_fake_rows": raw_fake_count,
        "raw_true_rows": raw_true_count,
        "raw_total_rows": raw_fake_count + raw_true_count,
        "cleaned_total_rows": int(len(combined)),
        "cleaned_fake_rows": int((combined["label"] == 0).sum()),
        "cleaned_true_rows": int((combined["label"] == 1).sum()),
        "duplicates_or_empty_removed": (raw_fake_count + raw_true_count) - int(len(combined)),
    }
    return combined, stats


def _evaluate_binary(name: str, probs: np.ndarray, y_true: pd.Series, train_seconds: float) -> dict:
    preds = (probs >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "precision": round(float(precision_score(y_true, preds)), 6),
        "recall": round(float(recall_score(y_true, preds)), 6),
        "f1": round(float(f1_score(y_true, preds)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 6),
        "log_loss": round(float(log_loss(y_true, probs)), 6),
        "train_seconds": round(float(train_seconds), 2),
    }


def train_and_evaluate(save_plot: bool = False) -> dict:
    """Train candidate models, select the best model, and export all artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df, dataset_stats = load_and_clean_dataset()
    print(
        f"Dataset loaded: {dataset_stats['raw_total_rows']:,} raw -> "
        f"{dataset_stats['cleaned_total_rows']:,} cleaned "
        f"(REAL={dataset_stats['cleaned_true_rows']:,}, FAKE={dataset_stats['cleaned_fake_rows']:,})"
    )

    if save_plot:
        LABEL_DIST_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        counts = df["label"].map({1: "REAL", 0: "FAKE"}).value_counts()
        plt.figure(figsize=(6, 4))
        counts.plot(kind="bar", color=["#10B981", "#EF4444"])
        plt.title("Cleaned News Label Distribution")
        plt.xlabel("Label")
        plt.ylabel("Article Count")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(LABEL_DIST_PLOT_PATH, dpi=150)
        plt.close()

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    t_vec = time.time()
    extractor = NewsFeatureExtractor(word_max_features=65000, char_max_features=20000, lead_chars=320)
    X_train = extractor.fit_transform(X_train_txt)
    X_test = extractor.transform(X_test_txt)
    vec_seconds = time.time() - t_vec
    print(f"Feature matrix: {X_train.shape} built in {vec_seconds:.1f}s")

    candidates = {
        "Logistic Regression": LogisticRegression(C=3.0, max_iter=1000, random_state=42),
        "Calibrated LinearSVC": CalibratedClassifierCV(
            LinearSVC(C=0.8, max_iter=5000, random_state=42), cv=3
        ),
        "SGD Classifier": SGDClassifier(
            loss="log_loss", alpha=1e-5, max_iter=1000, random_state=42
        ),
        "Complement Naive Bayes": ComplementNB(alpha=0.2),
    }

    benchmarks: list[dict] = []
    fitted_models: dict[str, object] = {}
    test_probs: dict[str, np.ndarray] = {}

    for name, clf in candidates.items():
        ts = time.time()
        clf.fit(X_train, y_train)
        dt = time.time() - ts
        probs = clf.predict_proba(X_test)[:, 1]
        row = _evaluate_binary(name, probs, y_test, dt)
        benchmarks.append(row)
        fitted_models[name] = clf
        test_probs[name] = probs
        print(
            f"  {name:24s} | Acc={row['accuracy']:.4f} | F1={row['f1']:.4f} | "
            f"AUC={row['roc_auc']:.4f} | Loss={row['log_loss']:.4f} ({dt:.1f}s)"
        )

    ensemble = VotingClassifier(
        estimators=[
            ("svc", CalibratedClassifierCV(LinearSVC(C=0.8, max_iter=5000, random_state=42), cv=3)),
            ("lr", LogisticRegression(C=3.0, max_iter=1000, random_state=42)),
            ("sgd", SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=1000, random_state=42)),
        ],
        voting="soft",
        weights=[3, 2, 1],
    )
    ts = time.time()
    ensemble.fit(X_train, y_train)
    dt_ens = time.time() - ts
    probs_ens = ensemble.predict_proba(X_test)[:, 1]
    row_ens = _evaluate_binary("Soft-Voting Ensemble", probs_ens, y_test, dt_ens)
    benchmarks.append(row_ens)
    fitted_models["Soft-Voting Ensemble"] = ensemble
    test_probs["Soft-Voting Ensemble"] = probs_ens
    print(
        f"  {'Soft-Voting Ensemble':24s} | Acc={row_ens['accuracy']:.4f} | F1={row_ens['f1']:.4f} | "
        f"AUC={row_ens['roc_auc']:.4f} | Loss={row_ens['log_loss']:.4f} ({dt_ens:.1f}s)"
    )

    best_row = max(benchmarks, key=lambda r: (r["roc_auc"], r["f1"], -r["log_loss"]))
    best_name = best_row["model"]
    best_model = fitted_models[best_name]
    best_probs = test_probs[best_name]
    best_preds = (best_probs >= 0.5).astype(int)

    print(f"\nSelected Best Model: {best_name} (Acc={best_row['accuracy']:.4%}, AUC={best_row['roc_auc']:.4f})")
    print(classification_report(y_test, best_preds, target_names=["FAKE", "REAL"], digits=4))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        CalibratedClassifierCV(LinearSVC(C=0.8, max_iter=5000, random_state=42), cv=3),
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )

    cm = confusion_matrix(y_test, best_preds).tolist()
    fpr, tpr, _ = roc_curve(y_test, best_probs)
    idx = np.linspace(0, len(fpr) - 1, min(80, len(fpr)), dtype=int)
    roc_points = {
        "fpr": [round(float(fpr[i]), 5) for i in idx],
        "tpr": [round(float(tpr[i]), 5) for i in idx],
    }

    bundle = {
        "extractor": extractor,
        "model": best_model,
        "best_model_name": best_name,
        "explainer_model": fitted_models["Logistic Regression"],
        "individual_models": {
            "Calibrated LinearSVC": fitted_models["Calibrated LinearSVC"],
            "Logistic Regression": fitted_models["Logistic Regression"],
            "SGD Classifier": fitted_models["SGD Classifier"],
            "Complement Naive Bayes": fitted_models["Complement Naive Bayes"],
        },
        "feature_count": int(X_train.shape[1]),
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)

    legacy_vec = extractor.word_vectorizer
    legacy_lr = LogisticRegression(C=3.0, max_iter=1000, random_state=42)
    legacy_lr.fit(legacy_vec.transform(X_train_txt), y_train.map({0: "FAKE", 1: "REAL"}))
    with LEGACY_VECTORIZER_PATH.open("wb") as f_vec:
        pickle.dump(legacy_vec, f_vec)
    with LEGACY_LR_MODEL_PATH.open("wb") as f_lr:
        pickle.dump(legacy_lr, f_lr)

    metrics_payload = {
        "best_model": best_name,
        "best_metrics": best_row,
        "cv_f1_mean": round(float(cv_scores.mean()), 6),
        "cv_f1_std": round(float(cv_scores.std()), 6),
        "dataset_stats": dataset_stats,
        "feature_count": int(X_train.shape[1]),
        "train_samples": int(len(X_train_txt)),
        "test_samples": int(len(X_test_txt)),
        "confusion_matrix": cm,
        "roc_curve": roc_points,
        "benchmarks": sorted(benchmarks, key=lambda r: (r["roc_auc"], r["f1"]), reverse=True),
    }
    with MODEL_METRICS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    print(f"Saved model artifacts into {MODELS_DIR}")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark JanchPadtaal Fake News models.")
    parser.add_argument("--plot", action="store_true", help="Save assets/label_distribution.png")
    args = parser.parse_args()
    train_and_evaluate(save_plot=args.plot)


if __name__ == "__main__":
    main()

"""Centralized path configuration for JanchPadtaal AI."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
FAKE_CSV_PATH = RAW_DATA_DIR / "Fake.csv"
TRUE_CSV_PATH = RAW_DATA_DIR / "True.csv"
LEGACY_USERS_CSV_PATH = PROJECT_ROOT / "users.csv"
DB_PATH = DATA_DIR / "users.db"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_BUNDLE_PATH = MODELS_DIR / "model_bundle.joblib"
MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"
LEGACY_LR_MODEL_PATH = MODELS_DIR / "LRmodel.pkl"
LEGACY_VECTORIZER_PATH = MODELS_DIR / "vectorization.pkl"

ASSETS_DIR = PROJECT_ROOT / "assets"
HERO_BG_PATH = ASSETS_DIR / "breakingnews.jpg"
LABEL_DIST_PLOT_PATH = ASSETS_DIR / "label_distribution.png"

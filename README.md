# JanchPadtaal AI — Fake News Detection Studio

An end-to-end machine learning and Streamlit web application for automated news credibility verification, batch CSV scanning, and linguistic forensics.

## Key Highlights

- **Anti-Leakage Data Pipeline**: Deduplicates `44,898` raw articles (`data/raw/Fake.csv` + `data/raw/True.csv`) into `39,094` unique articles and strips wire-service dateline tags like `(Reuters)` and embedded URLs so the classifier learns genuine journalistic patterns rather than source artifacts.
- **Hybrid Feature Engineering (`85,009` features)**:
  - **Word 1–2 n-gram TF-IDF** (`65,000` terms)
  - **Lead Character 3–4 n-gram TF-IDF** (`20,000` subword features from the headline/lead)
  - **Stylometric Forensics** (`9` bounded features: length, exclamation/question density, uppercase ratio, ALL-CAPS word ratio, digit ratio, quote density, average word length)
- **Model Selection & Consensus**: Benchmarks `Calibrated LinearSVC`, `Soft-Voting Ensemble`, `SGD Classifier`, `Logistic Regression`, and `Complement Naive Bayes`.
  - **Best Model**: `Calibrated LinearSVC` — **99.71% test accuracy**, **0.9973 F1**, **0.9999 ROC-AUC**, **0.0097 log-loss**, **0.9967 ± 0.0006 5-fold CV F1**.
- **Interactive Streamlit Studio (`app.py`)**:
  - Paste text or fetch any live article URL (`newspaper3k`)
  - Interactive Plotly credibility gauge, multi-model consensus bars, token-level explainability ("why it predicted REAL vs FAKE"), and stylometric diagnostics
  - Batch CSV scanner with downloadable scored results
  - Model Benchmarks, Confusion Matrix, and ROC Curve visualizations
  - **SQLite Authentication Store** (`data/users.db`) using salted `PBKDF2-HMAC-SHA256` (`src/auth.py`) + 1-click Guest Demo access

## Project Structure

```text
├── app.py                      # Streamlit web studio entrypoint
├── train.py                    # CLI entrypoint for model training & benchmarking
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore
├── .streamlit/
│   └── config.toml             # Dark editorial Streamlit theme
├── src/
│   ├── __init__.py
│   ├── config.py               # Centralized paths & environment constants
│   ├── auth.py                 # SQLite user store + PBKDF2-HMAC-SHA256 auth
│   ├── features.py             # Cleaning, stylometry & NewsFeatureExtractor
│   ├── training.py             # Dataset loading, benchmarking, CV & export
│   └── ui.py                   # Streamlit views & Plotly visualizations
├── data/
│   ├── raw/
│   │   ├── Fake.csv            # Raw fake news corpus
│   │   └── True.csv            # Raw real news corpus
│   └── users.db                # SQLite authentication database
├── models/
│   ├── model_bundle.joblib     # Trained primary model, individual models & extractor
│   ├── model_metrics.json      # Benchmark metrics, CV scores, ROC & confusion matrix
│   ├── LRmodel.pkl             # Refreshed legacy Logistic Regression pickle
│   └── vectorization.pkl       # Refreshed legacy TF-IDF vectorizer pickle
├── assets/
│   ├── breakingnews.jpg        # Hero banner background image
│   └── label_distribution.png  # Cleaned class distribution chart
└── tests/
    ├── __init__.py
    └── test_pipeline.py        # Unit & integration tests
```

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Retrain and benchmark models**:
   ```bash
   python train.py --plot
   ```

3. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

4. **Run automated tests**:
   ```bash
   python -m unittest discover -s tests -v
   ```

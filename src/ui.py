"""JanchPadtaal AI — Fake News Detection & Credibility Studio (Streamlit UI)."""

from __future__ import annotations

import base64
import html
from datetime import datetime
from pathlib import Path
from typing import Any

import newspaper
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from newspaper import Article

from src.auth import get_user_info, init_db, migrate_csv_users, register_user, verify_user
from src.config import (
    DB_PATH,
    HERO_BG_PATH,
    LEGACY_USERS_CSV_PATH,
    MODEL_BUNDLE_PATH,
    MODEL_METRICS_PATH,
)
from src.features import PredictionResult, load_model_artifacts, predict_article


SAMPLE_ARTICLES = {
    "real_econ": {
        "title": "Federal Reserve signals measured path on interest rates amid steady inflation",
        "body": (
            "Central bank officials indicated on Wednesday that economic growth remains resilient "
            "and policymakers will carefully evaluate incoming labor market and consumer price data "
            "before making further adjustments to benchmark interest rates. Economists noted that "
            "treasury yields stabilized following the statement, while manufacturing surveys pointed to "
            "moderate expansion across major industrial sectors."
        ),
    },
    "real_sci": {
        "title": "Webb telescope detects fresh chemical signatures in distant exoplanet atmosphere",
        "body": (
            "Astronomers analyzing spectroscopic observations from the James Webb Space Telescope "
            "reported new measurements of water vapor and carbon dioxide in the upper atmosphere of "
            "a temperate exoplanet. The peer-reviewed study, published this week, outlines how "
            "infrared instruments isolate faint planetary light during transit events."
        ),
    },
    "fake_viral": {
        "title": "SHOCKING!! Secret leaked memo EXPOSES global elites banning cash next Tuesday!!",
        "body": (
            "BREAKING NEWS!! Mainstream media REFUSES to report this BOMBSHELL whistleblower leak! "
            "Anonymous insiders claim secret government bunkers are already stocked while banks "
            "prepare to freeze every citizen's account overnight!! Share this URGENT warning with "
            "everyone you know before they DELETE it from the internet!!"
        ),
    },
}


@st.cache_resource(show_spinner="Loading JanchPadtaal AI engine...")
def get_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    init_db(DB_PATH)
    if LEGACY_USERS_CSV_PATH.exists():
        migrate_csv_users(LEGACY_USERS_CSV_PATH, DB_PATH)
    return load_model_artifacts(MODEL_BUNDLE_PATH, MODEL_METRICS_PATH)


def _encode_image_b64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def inject_custom_css() -> None:
    bg_b64 = _encode_image_b64(HERO_BG_PATH)
    hero_bg = (
        f'linear-gradient(135deg, rgba(11, 17, 32, 0.90), rgba(15, 23, 42, 0.84)), '
        f'url("data:image/jpeg;base64,{bg_b64}")'
        if bg_b64
        else "linear-gradient(135deg, #0F172A 0%, #1E1B4B 55%, #0F172A 100%)"
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&family=JetBrains+Mono:wght@400;600&display=swap');

        :root {{
            --bg-canvas: #0B1120;
            --bg-card: rgba(17, 24, 39, 0.78);
            --border-subtle: rgba(148, 163, 184, 0.18);
            --text-primary: #F8FAFC;
            --text-muted: #94A3B8;
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-primary);
        }}

        [data-testid="stAppViewContainer"] {{
            background:
                radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.10), transparent 36%),
                radial-gradient(circle at 88% 18%, rgba(99, 102, 241, 0.12), transparent 38%),
                linear-gradient(180deg, #080D1A 0%, #0B1120 55%, #090E1A 100%);
        }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0D1426 0%, #090E1B 100%);
            border-right: 1px solid var(--border-subtle);
        }}

        h1, h2, h3 {{
            font-family: 'Space Grotesk', sans-serif !important;
            letter-spacing: -0.02em;
        }}

        .hero-banner {{
            background: {hero_bg};
            background-size: cover;
            background-position: center;
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 20px;
            padding: 1.9rem 2.2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
        }}

        .hero-pill {{
            display: inline-block;
            padding: 0.26rem 0.75rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            background: rgba(56, 189, 248, 0.16);
            color: #7DD3FC;
            border: 1px solid rgba(56, 189, 248, 0.35);
            margin-bottom: 0.65rem;
        }}

        .hero-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2.2rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            background: linear-gradient(90deg, #F8FAFC 0%, #BAE6FD 55%, #C7D2FE 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .hero-subtitle {{
            color: #CBD5E1;
            font-size: 1.0rem;
            margin: 0;
            max-width: 780px;
            line-height: 1.5;
        }}

        .glass-card {{
            background: var(--bg-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.25);
        }}

        .kpi-card {{
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            text-align: left;
        }}

        .kpi-label {{
            color: var(--text-muted);
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }}

        .kpi-value {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
        }}

        .kpi-sub {{
            font-size: 0.8rem;
            color: #7DD3FC;
            margin-top: 0.15rem;
        }}

        .verdict-banner {{
            border-radius: 16px;
            padding: 1.35rem 1.6rem;
            margin: 0.75rem 0 1.15rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
        }}

        .verdict-real {{
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(6, 78, 59, 0.35));
            border: 1px solid rgba(16, 185, 129, 0.55);
        }}

        .verdict-fake {{
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.22), rgba(127, 29, 29, 0.35));
            border: 1px solid rgba(239, 68, 68, 0.58);
        }}

        .verdict-uncertain {{
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.20), rgba(120, 53, 15, 0.35));
            border: 1px solid rgba(245, 158, 11, 0.55);
        }}

        .verdict-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.6rem;
            font-weight: 700;
            margin: 0;
        }}

        .verdict-meta {{
            color: #E2E8F0;
            font-size: 0.92rem;
            margin-top: 0.2rem;
        }}

        .verdict-score-badge {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.35rem;
            font-weight: 600;
            padding: 0.45rem 1rem;
            border-radius: 12px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(255, 255, 255, 0.16);
        }}

        .term-pill-real {{
            display: inline-block;
            background: rgba(16, 185, 129, 0.16);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 999px;
            padding: 0.22rem 0.65rem;
            font-size: 0.82rem;
            font-family: 'JetBrains Mono', monospace;
            margin: 0.18rem 0.22rem 0.18rem 0;
        }}

        .term-pill-fake {{
            display: inline-block;
            background: rgba(239, 68, 68, 0.16);
            color: #FCA5A5;
            border: 1px solid rgba(239, 68, 68, 0.35);
            border-radius: 999px;
            padding: 0.22rem 0.65rem;
            font-size: 0.82rem;
            font-family: 'JetBrains Mono', monospace;
            margin: 0.18rem 0.22rem 0.18rem 0;
        }}

        .stButton > button {{
            border-radius: 10px !important;
            font-weight: 600 !important;
            transition: all 0.18s ease !important;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
        }}

        .stTabs [data-baseweb="tab"] {{
            background-color: rgba(17, 24, 39, 0.65);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 0.5rem 1rem;
        }}

        .stTabs [aria-selected="true"] {{
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(99, 102, 241, 0.22)) !important;
            border-color: rgba(56, 189, 248, 0.55) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    defaults = {
        "logged_in": False,
        "user": "",
        "is_guest": False,
        "nav_page": "Credibility Analyzer",
        "article_title": "",
        "article_body": "",
        "last_result": None,
        "last_source": "",
        "history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def fetch_article_details(url: str) -> dict[str, Any]:
    """Download and parse article metadata + body from a live news URL."""
    try:
        config = newspaper.Config()
        config.browser_user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/125.0.0.0 Safari/537.36"
        )
        config.request_timeout = 12
        article = Article(url.strip(), config=config)
        article.download()
        article.parse()
        return {
            "ok": True,
            "title": (article.title or "").strip(),
            "text": (article.text or "").strip(),
            "authors": article.authors or [],
            "publish_date": str(article.publish_date.date()) if article.publish_date else "",
            "top_image": article.top_image or "",
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _load_sample(sample_key: str) -> None:
    sample = SAMPLE_ARTICLES[sample_key]
    st.session_state.article_title = sample["title"]
    st.session_state.article_body = sample["body"]


def _clear_inputs() -> None:
    st.session_state.article_title = ""
    st.session_state.article_body = ""
    st.session_state.last_result = None


def render_hero(best_model_name: str, metrics: dict[str, Any]) -> None:
    best_acc = metrics.get("best_metrics", {}).get("accuracy", 0.0) * 100
    best_auc = metrics.get("best_metrics", {}).get("roc_auc", 0.0)
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-pill">AI Fact-Verification &amp; Linguistic Forensics</div>
            <div class="hero-title">JanchPadtaal AI — News Credibility Studio</div>
            <p class="hero-subtitle">
                Multi-signal fake news detection combining <strong>Word 1–2 n-grams</strong>,
                <strong>Lead Character Forensics</strong>, and <strong>Stylometric Analysis</strong>
                powered by <strong>{html.escape(best_model_name)}</strong>
                ({best_acc:.2f}% test accuracy &middot; {best_auc:.4f} ROC-AUC, dateline-leakage free).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_auth_gate(metrics: dict[str, Any]) -> None:
    render_hero(metrics.get("best_model", "Calibrated LinearSVC"), metrics)

    left, right = st.columns([1.25, 1.0], gap="large")
    with left:
        st.markdown(
            """
            <div class="glass-card">
                <h3 style="margin-top:0;">Why JanchPadtaal AI?</h3>
                <p style="color:#CBD5E1; line-height:1.6;">
                    Most naive fake news classifiers memorize wire-service tags like <code>(Reuters)</code>
                    and fail on real-world news. JanchPadtaal strips dateline leakage, deduplicates
                    39,094 training articles, and scores credibility across multiple calibrated ML models
                    with token-level explainability.
                </p>
                <ul style="color:#CBD5E1; line-height:1.8; margin-bottom:0;">
                    <li><strong>Credibility Analyzer:</strong> Paste text or fetch any live news URL</li>
                    <li><strong>Explainable Verdicts:</strong> See exact words &amp; stylometry driving each prediction</li>
                    <li><strong>Batch CSV Scanner:</strong> Audit hundreds of articles in seconds</li>
                    <li><strong>Model Insights:</strong> Interactive benchmarks, ROC curve &amp; confusion matrix</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        best_m = metrics.get("best_metrics", {})
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""<div class="kpi-card"><div class="kpi-label">Test Accuracy</div>
                <div class="kpi-value">{best_m.get('accuracy', 0)*100:.2f}%</div>
                <div class="kpi-sub">7,819 held-out articles</div></div>""",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""<div class="kpi-card"><div class="kpi-label">ROC-AUC Score</div>
                <div class="kpi-value">{best_m.get('roc_auc', 0):.4f}</div>
                <div class="kpi-sub">5-Fold CV F1: {metrics.get('cv_f1_mean', 0):.4f}</div></div>""",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""<div class="kpi-card"><div class="kpi-label">Feature Space</div>
                <div class="kpi-value">{metrics.get('feature_count', 0):,}</div>
                <div class="kpi-sub">Word + Char + Stylometry</div></div>""",
                unsafe_allow_html=True,
            )

    with right:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        tab_login, tab_signup = st.tabs(["🔐 Sign In", "📝 Create Account"])

        with tab_login:
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="Enter your username")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
                if submitted:
                    if verify_user(username, password, DB_PATH):
                        st.session_state.logged_in = True
                        st.session_state.user = username.strip()
                        st.session_state.is_guest = False
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

            st.markdown("<div style='text-align:center; color:#94A3B8; margin:0.5rem 0;'>or</div>", unsafe_allow_html=True)
            if st.button("⚡ Continue as Guest (Instant Demo)", width="stretch"):
                st.session_state.logged_in = True
                st.session_state.user = "Guest Reviewer"
                st.session_state.is_guest = True
                st.rerun()

        with tab_signup:
            with st.form("signup_form"):
                new_user = st.text_input("Choose Username", placeholder="e.g. ayush_tiwary")
                new_pass = st.text_input("Create Password", type="password", placeholder="Minimum 6 characters")
                confirm_pass = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                signup_btn = st.form_submit_button("Create Account", type="primary", width="stretch")
                if signup_btn:
                    if new_pass != confirm_pass:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = register_user(new_user, new_pass, DB_PATH)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)
        st.markdown("</div>", unsafe_allow_html=True)


def render_gauge_chart(prob_real: float) -> go.Figure:
    score = prob_real * 100.0
    if score >= 58:
        bar_color = "#10B981"
    elif score <= 42:
        bar_color = "#EF4444"
    else:
        bar_color = "#F59E0B"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 38, "color": "#F8FAFC", "family": "Space Grotesk"}},
            title={"text": "Credibility Score (P(REAL))", "font": {"size": 15, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748B", "tickfont": {"color": "#94A3B8"}},
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": "rgba(15, 23, 42, 0.6)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.2)",
                "steps": [
                    {"range": [0, 42], "color": "rgba(239, 68, 68, 0.16)"},
                    {"range": [42, 58], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [58, 100], "color": "rgba(16, 185, 129, 0.16)"},
                ],
                "threshold": {"line": {"color": "#F8FAFC", "width": 2}, "thickness": 0.75, "value": 50},
            },
        )
    )
    fig.update_layout(
        height=265,
        margin=dict(l=24, r=24, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F8FAFC"},
    )
    return fig


def render_consensus_chart(breakdown: dict[str, float]) -> go.Figure:
    names = list(breakdown.keys())
    vals = [breakdown[k] * 100.0 for k in names]
    colors = ["#10B981" if v >= 50 else "#EF4444" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}% REAL" if v >= 50 else f"{100 - v:.1f}% FAKE" for v in vals],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#F8FAFC", size=12),
        )
    )
    fig.add_vline(x=50, line_dash="dash", line_color="rgba(148, 163, 184, 0.6)")
    fig.update_layout(
        height=230,
        margin=dict(l=10, r=15, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 100], title="P(REAL) %", gridcolor="rgba(148,163,184,0.12)", color="#94A3B8"),
        yaxis=dict(autorange="reversed", color="#E2E8F0"),
    )
    return fig


def render_explainability_chart(res: PredictionResult) -> go.Figure | None:
    items: list[tuple[str, float, str]] = []
    for term, score in res.top_real_terms[:6]:
        items.append((term, score, "REAL signal"))
    for term, score in res.top_fake_terms[:6]:
        items.append((term, -score, "FAKE signal"))

    if not items:
        return None

    items.sort(key=lambda x: x[1])
    labels = [x[0] for x in items]
    scores = [x[1] for x in items]
    colors = ["#EF4444" if s < 0 else "#10B981" for s in scores]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color=colors,
        )
    )
    fig.add_vline(x=0, line_color="rgba(248, 250, 252, 0.4)")
    fig.update_layout(
        height=310,
        margin=dict(l=10, r=15, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="← Pushes FAKE  |  Pushes REAL →", gridcolor="rgba(148,163,184,0.12)", color="#94A3B8"),
        yaxis=dict(color="#E2E8F0"),
    )
    return fig


def render_prediction_dashboard(res: PredictionResult, best_model_name: str) -> None:
    if res.verdict == "REAL":
        banner_cls = "verdict-real"
        icon = "✅"
        label = "LIKELY CREDIBLE / REAL NEWS"
        score_text = f"{res.prob_real * 100:.1f}% REAL"
    elif res.verdict == "FAKE":
        banner_cls = "verdict-fake"
        icon = "🚨"
        label = "LIKELY MISINFORMATION / FAKE NEWS"
        score_text = f"{res.prob_fake * 100:.1f}% FAKE"
    else:
        banner_cls = "verdict-uncertain"
        icon = "⚠️"
        label = "BORDERLINE / UNCERTAIN — VERIFY SOURCES"
        score_text = f"{res.prob_real * 100:.1f}% REAL"

    st.markdown(
        f"""
        <div class="verdict-banner {banner_cls}">
            <div>
                <div class="verdict-title">{icon} {label}</div>
                <div class="verdict-meta">
                    Primary Engine: <strong>{html.escape(best_model_name)}</strong>
                    &middot; Confidence: <strong>{res.confidence * 100:.2f}%</strong>
                    &middot; Analyzed {int(res.stylometry['word_count']):,} words
                </div>
            </div>
            <div class="verdict-score-badge">{score_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.0, 1.15], gap="large")
    with col_left:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.plotly_chart(render_gauge_chart(res.prob_real), width="stretch")
        st.markdown("#### Multi-Model Consensus")
        if res.model_breakdown:
            st.plotly_chart(render_consensus_chart(res.model_breakdown), width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### Key Linguistic Drivers (Token Explainability)")
        exp_fig = render_explainability_chart(res)
        if exp_fig is not None:
            st.plotly_chart(exp_fig, width="stretch")
        else:
            st.info("Not enough matched vocabulary terms to display token breakdown.")

        real_pills = "".join(
            f'<span class="term-pill-real">+{html.escape(t)}</span>'
            for t, _ in res.top_real_terms[:6]
        ) or '<span style="color:#94A3B8;">None detected</span>'
        fake_pills = "".join(
            f'<span class="term-pill-fake">-{html.escape(t)}</span>'
            for t, _ in res.top_fake_terms[:6]
        ) or '<span style="color:#94A3B8;">None detected</span>'

        st.markdown(
            f"<div style='margin-top:0.4rem;'><strong>Credibility terms:</strong><br/>{real_pills}</div>"
            f"<div style='margin-top:0.55rem;'><strong>Sensational / risk terms:</strong><br/>{fake_pills}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    sty = res.stylometry
    d1, d2, d3, d4, d5 = st.columns(5)
    diag = [
        ("Word Count", f"{int(sty['word_count']):,}", f"~{sty['reading_time_min']:.1f} min read"),
        ("Exclamations", f"{int(sty['exclamation_count'])}", f"{sty['exclamation_pct']:.2f}% of chars"),
        ("ALL-CAPS Words", f"{sty['all_caps_word_ratio'] * 100:.1f}%", "Emphasis / shouting"),
        ("Uppercase Ratio", f"{sty['uppercase_ratio'] * 100:.1f}%", "Capitalization density"),
        ("Avg Word Length", f"{sty['avg_word_len']:.1f}", f"{int(sty['question_count'])} question marks"),
    ]
    for col, (lbl, val, sub) in zip([d1, d2, d3, d4, d5], diag):
        with col:
            st.markdown(
                f"""<div class="kpi-card"><div class="kpi-label">{lbl}</div>
                <div class="kpi-value" style="font-size:1.35rem;">{val}</div>
                <div class="kpi-sub">{sub}</div></div>""",
                unsafe_allow_html=True,
            )


def _record_history(source: str, title: str, text: str, res: PredictionResult) -> None:
    preview = (title.strip() or text.strip()).replace("\n", " ")[:90]
    entry = {
        "Timestamp": datetime.now().strftime("%H:%M:%S"),
        "Source": source,
        "Headline / Snippet": preview,
        "Verdict": res.verdict,
        "P(REAL)": round(res.prob_real * 100, 2),
        "P(FAKE)": round(res.prob_fake * 100, 2),
        "Words": int(res.stylometry["word_count"]),
    }
    st.session_state.history.insert(0, entry)
    st.session_state.history = st.session_state.history[:25]


def page_analyzer(bundle: dict[str, Any], metrics: dict[str, Any]) -> None:
    best_model_name = bundle.get("best_model_name", "Calibrated LinearSVC")
    render_hero(best_model_name, metrics)

    tab_text, tab_url = st.tabs(["📝 Analyze Article Text", "🌐 Analyze Live News URL"])

    with tab_text:
        s1, s2, s3, s4 = st.columns([1, 1, 1, 0.7])
        s1.button("📰 Sample: Real Economy", on_click=_load_sample, args=("real_econ",), width="stretch")
        s2.button("🔬 Sample: Real Science", on_click=_load_sample, args=("real_sci",), width="stretch")
        s3.button("🚨 Sample: Fake Clickbait", on_click=_load_sample, args=("fake_viral",), width="stretch")
        s4.button("🧹 Clear", on_click=_clear_inputs, width="stretch")

        title_input = st.text_input(
            "Headline / Title (optional)",
            key="article_title",
            placeholder="Paste the article headline here...",
        )
        body_input = st.text_area(
            "Article Body",
            key="article_body",
            height=210,
            placeholder="Paste the full news article text here for credibility analysis...",
        )

        if st.button("🔍 Analyze Credibility", type="primary", width="stretch"):
            combined = f"{title_input} {body_input}".strip()
            if len(combined) < 20:
                st.warning("Please enter at least 20 characters of news text or a headline + article body.")
            else:
                with st.spinner("Running multi-model forensic analysis..."):
                    res = predict_article(bundle, text=body_input, title=title_input)
                st.session_state.last_result = res
                st.session_state.last_source = "Pasted Text"
                _record_history("Text", title_input, body_input, res)

    with tab_url:
        url_input = st.text_input(
            "News Article URL",
            placeholder="https://www.bbc.com/news/...",
        )
        if st.button("🌐 Fetch & Verify Article", type="primary", width="stretch"):
            if not url_input.strip().startswith(("http://", "https://")):
                st.warning("Please enter a valid URL starting with http:// or https://")
            else:
                with st.spinner("Downloading and parsing article content..."):
                    fetched = fetch_article_details(url_input)
                if not fetched["ok"]:
                    st.error(f"Could not fetch article: {fetched['error']}")
                elif len(fetched["text"]) < 30:
                    st.warning("The page loaded, but no readable article body could be extracted (paywall or JS-only site).")
                else:
                    with st.expander("📄 Extracted Article Preview", expanded=True):
                        if fetched["title"]:
                            st.markdown(f"**Headline:** {fetched['title']}")
                        meta_bits = []
                        if fetched["authors"]:
                            meta_bits.append("Authors: " + ", ".join(fetched["authors"][:3]))
                        if fetched["publish_date"]:
                            meta_bits.append("Published: " + fetched["publish_date"])
                        if meta_bits:
                            st.caption(" · ".join(meta_bits))
                        st.write(fetched["text"][:900] + ("..." if len(fetched["text"]) > 900 else ""))

                    res = predict_article(bundle, text=fetched["text"], title=fetched["title"])
                    st.session_state.last_result = res
                    st.session_state.last_source = url_input.strip()
                    _record_history("URL", fetched["title"], fetched["text"], res)

    if st.session_state.last_result is not None:
        st.markdown("---")
        render_prediction_dashboard(st.session_state.last_result, best_model_name)

    if st.session_state.history:
        st.markdown("### 🕒 Recent Session Analyses")
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Export Session History (CSV)",
            data=hist_df.to_csv(index=False).encode("utf-8"),
            file_name="janchpadtaal_history.csv",
            mime="text/csv",
        )


def page_batch_scanner(bundle: dict[str, Any]) -> None:
    st.markdown("## 📂 Batch CSV Credibility Scanner")
    st.caption(
        "Upload a CSV containing news articles to score them in bulk using the trained "
        f"**{bundle.get('best_model_name', 'Calibrated LinearSVC')}** pipeline."
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        st.info("Upload any `.csv` file with a text column (and optional headline/title column).")
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Failed to read CSV: {exc}")
        return

    if df.empty:
        st.warning("The uploaded CSV is empty.")
        return

    st.write(f"Loaded **{len(df):,}** rows and **{len(df.columns)}** columns.")
    cols = list(df.columns)
    default_text_idx = cols.index("text") if "text" in cols else 0
    text_col = st.selectbox("Select Article Body Column", cols, index=default_text_idx)
    title_options = ["(None)"] + cols
    default_title_idx = title_options.index("title") if "title" in title_options else 0
    title_col = st.selectbox("Select Headline Column (optional)", title_options, index=default_title_idx)
    max_rows = st.slider("Max rows to score", min_value=10, max_value=min(2000, len(df)), value=min(250, len(df)))

    if st.button("🚀 Run Batch Credibility Scan", type="primary"):
        sub = df.head(max_rows).copy()
        texts = sub[text_col].fillna("").astype(str).tolist()
        titles = (
            sub[title_col].fillna("").astype(str).tolist()
            if title_col != "(None)"
            else [""] * len(sub)
        )

        with st.spinner(f"Scoring {len(sub):,} articles..."):
            results = [predict_article(bundle, text=txt, title=ttl) for txt, ttl in zip(texts, titles)]

        sub["verdict"] = [r.verdict for r in results]
        sub["prob_real_pct"] = [round(r.prob_real * 100, 2) for r in results]
        sub["prob_fake_pct"] = [round(r.prob_fake * 100, 2) for r in results]

        k1, k2, k3 = st.columns(3)
        real_n = int((sub["verdict"] == "REAL").sum())
        fake_n = int((sub["verdict"] == "FAKE").sum())
        unc_n = int((sub["verdict"] == "UNCERTAIN").sum())
        k1.metric("Likely REAL", f"{real_n:,}")
        k2.metric("Likely FAKE", f"{fake_n:,}")
        k3.metric("Uncertain", f"{unc_n:,}")

        vc = sub["verdict"].value_counts().reset_index()
        vc.columns = ["Verdict", "Count"]
        fig = px.pie(
            vc,
            names="Verdict",
            values="Count",
            hole=0.52,
            color="Verdict",
            color_discrete_map={"REAL": "#10B981", "FAKE": "#EF4444", "UNCERTAIN": "#F59E0B"},
        )
        fig.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(sub, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download Scored Results (CSV)",
            data=sub.to_csv(index=False).encode("utf-8"),
            file_name="janchpadtaal_batch_results.csv",
            mime="text/csv",
        )


def page_insights(metrics: dict[str, Any]) -> None:
    st.markdown("## 📊 Model Benchmarks & Dataset Insights")
    if not metrics:
        st.warning("`models/model_metrics.json` not found. Run `python train.py` to generate training metrics.")
        return

    best = metrics["best_metrics"]
    ds = metrics["dataset_stats"]

    k1, k2, k3, k4 = st.columns(4)
    cards = [
        ("Best Model", metrics["best_model"], f"Log-loss: {best['log_loss']:.4f}"),
        ("Test Accuracy", f"{best['accuracy'] * 100:.2f}%", f"F1: {best['f1']:.4f} | ROC-AUC: {best['roc_auc']:.4f}"),
        ("5-Fold CV F1", f"{metrics['cv_f1_mean']:.4f}", f"Std Dev: ±{metrics['cv_f1_std']:.4f}"),
        ("Cleaned Articles", f"{ds['cleaned_total_rows']:,}", f"{ds['duplicates_or_empty_removed']:,} duplicates removed"),
    ]
    for col, (lbl, val, sub) in zip([k1, k2, k3, k4], cards):
        with col:
            st.markdown(
                f"""<div class="kpi-card"><div class="kpi-label">{lbl}</div>
                <div class="kpi-value" style="font-size:1.35rem;">{val}</div>
                <div class="kpi-sub">{sub}</div></div>""",
                unsafe_allow_html=True,
            )

    st.markdown("### 🏆 Model Benchmark Comparison")
    bench_df = pd.DataFrame(metrics["benchmarks"])
    long_df = bench_df.melt(
        id_vars="model",
        value_vars=["accuracy", "f1", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    fig_bench = px.bar(
        long_df,
        x="model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=["#38BDF8", "#10B981", "#818CF8"],
    )
    fig_bench.update_layout(
        height=350,
        yaxis=dict(range=[0.93, 1.002], gridcolor="rgba(148,163,184,0.12)", color="#94A3B8"),
        xaxis=dict(title="", color="#E2E8F0"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC"),
    )
    st.plotly_chart(fig_bench, width="stretch")
    st.dataframe(bench_df, width="stretch", hide_index=True)

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.markdown("### 🎯 Test Set Confusion Matrix")
        cm = metrics["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted FAKE", "Predicted REAL"],
                y=["Actual FAKE", "Actual REAL"],
                text=[[str(cell) for cell in row] for row in cm],
                texttemplate="%{text}",
                textfont={"size": 18, "color": "#F8FAFC"},
                colorscale=[[0, "#0F172A"], [1, "#0EA5E9"]],
                showscale=False,
            )
        )
        fig_cm.update_layout(
            height=330,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_cm, width="stretch")

    with c_right:
        st.markdown("### 📈 ROC Curve")
        roc = metrics["roc_curve"]
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"ROC (AUC = {best['roc_auc']:.4f})",
                line=dict(color="#10B981", width=3),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.14)",
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color="#64748B", dash="dash"),
            )
        )
        fig_roc.update_layout(
            height=330,
            xaxis=dict(title="False Positive Rate", gridcolor="rgba(148,163,184,0.12)", color="#94A3B8"),
            yaxis=dict(title="True Positive Rate", gridcolor="rgba(148,163,184,0.12)", color="#94A3B8"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_roc, width="stretch")


def page_about(metrics: dict[str, Any]) -> None:
    st.markdown("## 📖 About JanchPadtaal AI")
    st.markdown(
        """
        <div class="glass-card">
            <h3 style="margin-top:0;">System Architecture &amp; Methodology</h3>
            <p style="color:#CBD5E1; line-height:1.7;">
                <strong>JanchPadtaal AI</strong> is an end-to-end machine learning web platform built for
                automated news credibility scoring and forensic text inspection.
            </p>
            <ol style="color:#CBD5E1; line-height:1.8;">
                <li><strong>Anti-Leakage Data Cleaning:</strong> Strips wire-service dateline prefixes
                (such as <code>(Reuters)</code>), removes embedded URLs, and deduplicates 44,898 raw rows
                into 39,094 unique articles so the model learns journalistic substance instead of source tags.</li>
                <li><strong>Hybrid Feature Engineering (85,009 features):</strong> Combines Word 1–2 n-gram TF-IDF
                (65,000 terms), Lead Character 3–4 n-gram TF-IDF (20,000 subword patterns), and 9 bounded
                stylometric indicators (punctuation density, capitalization, word length, and quote usage).</li>
                <li><strong>Model Selection &amp; Calibration:</strong> Benchmarks 5 classifiers and selects
                <strong>Calibrated LinearSVC</strong> (99.71% held-out accuracy, 0.9999 ROC-AUC, 0.0097 log-loss)
                while displaying live consensus across all individual models.</li>
                <li><strong>SQLite Authentication Store:</strong> User accounts and salted
                <code>PBKDF2-HMAC-SHA256</code> credentials (120,000 iterations) are stored in
                <code>data/users.db</code> with automatic legacy hash upgrades.</li>
            </ol>
            <p style="color:#94A3B8; margin-bottom:0;">
                <strong>Developer:</strong> Ayush Kumar Tiwary &middot;
                <strong>Stack:</strong> Python, Scikit-learn, SQLite, Streamlit, Plotly, Newspaper3k
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="JanchPadtaal AI | News Credibility Studio",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    inject_custom_css()
    bundle, metrics = get_artifacts()

    if not st.session_state.logged_in:
        render_auth_gate(metrics)
        return

    with st.sidebar:
        st.markdown("### 🛡️ JanchPadtaal AI")
        role_tag = "Guest Demo" if st.session_state.is_guest else "SQLite Verified User"
        user_meta = None if st.session_state.is_guest else get_user_info(st.session_state.user, DB_PATH)
        last_login = (
            f"<div style='font-size:0.72rem; color:#94A3B8; margin-top:0.2rem;'>Last login: {user_meta['last_login_at']}</div>"
            if user_meta and user_meta.get("last_login_at")
            else ""
        )
        st.markdown(
            f"""
            <div class="glass-card" style="padding:0.85rem 1rem; margin-bottom:1rem;">
                <div style="font-size:0.75rem; color:#94A3B8; text-transform:uppercase;">{role_tag}</div>
                <div style="font-weight:700; font-size:1.05rem; color:#F8FAFC;">👤 {html.escape(st.session_state.user)}</div>
                {last_login}
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            [
                "Credibility Analyzer",
                "Batch CSV Scanner",
                "Model & Dataset Insights",
                "About & Architecture",
            ],
            key="nav_page",
        )

        best_m = metrics.get("best_metrics", {})
        st.markdown("---")
        st.caption(
            f"**Active Model:** {bundle.get('best_model_name', 'Calibrated LinearSVC')}\n\n"
            f"**Accuracy:** {best_m.get('accuracy', 0)*100:.2f}% | **AUC:** {best_m.get('roc_auc', 0):.4f}"
        )
        if st.button("🔓 Sign Out", width="stretch"):
            st.session_state.logged_in = False
            st.session_state.user = ""
            st.session_state.is_guest = False
            st.session_state.last_result = None
            st.rerun()

    if page == "Credibility Analyzer":
        page_analyzer(bundle, metrics)
    elif page == "Batch CSV Scanner":
        page_batch_scanner(bundle)
    elif page == "Model & Dataset Insights":
        page_insights(metrics)
    elif page == "About & Architecture":
        page_about(metrics)

"""
╔══════════════════════════════════════════════════════════════════════════╗
║   ChurnSight — E-Commerce Churn Prediction & Retention System          ║
║   FYP Dashboard — Streamlit + Plotly + SHAP                            ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import retention_rules as rr  # rule-based retention recommender (Objective 3)
import business_tools as bt   # profit planner, segment SHAP, batch scoring, bootstrap CIs
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import os
import warnings
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnSight | Churn Prediction Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS — "retention desk" design
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700&display=swap');

/* ChurnSight "retention desk": ink control rail, mist page, teal = kept, rose = leaving */
:root {
    --ink:            #172033;
    --ink-2:          #222d45;
    --bg-dark:        #eef1f6;   /* page (name kept for older rules) */
    --bg-card:        #ffffff;
    --bg-card2:       #f6f8fb;
    --accent-blue:    #0f8b8d;   /* primary = retention teal */
    --accent-purple:  #4c5c96;
    --accent-green:   #0f8b8d;
    --accent-red:     #d64550;
    --accent-amber:   #c98a12;
    --text-primary:   #1d2638;
    --text-secondary: #5b6578;
    --border:         #dfe4ec;
    --radius:         12px;
    --shadow:         none;
}

html, body, .stApp { font-family: 'DM Sans', 'Segoe UI', system-ui, sans-serif; font-size: 16px; }
.stApp { background: var(--bg-dark) !important; }
[data-testid="stHeader"], [data-testid="stToolbar"], footer, [data-testid="stDecoration"] { display: none !important; }
.block-container { padding-top: 1.6rem !important; max-width: 1380px; }
html, body, [class*="css"], p, label, span, li { color: var(--text-primary) !important; }
p, li { font-size: 15.5px; line-height: 1.6; }
h1, h2, h3, h4 { font-family: 'Sora','Segoe UI',sans-serif !important; letter-spacing: -0.01em; }
[data-testid="stWidgetLabel"] p { font-size: 15px !important; font-weight: 600 !important; }
[data-testid="stCaptionContainer"] p { font-size: 14px !important; color: var(--text-secondary) !important; }

/* ── Control rail (sidebar) ── */
[data-testid="stSidebar"] { background: var(--ink) !important; border-right: none !important; }
[data-testid="stSidebar"] * { color: #dfe5f0 !important; }
[data-testid="stSidebar"] h3 { font-size: 16px !important; color: #ffffff !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12) !important; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #ffffff !important; }
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] { color: #7fd3d4 !important; font-weight: 700; }
[data-testid="stSidebarCollapseButton"] svg, [data-testid="stSidebarCollapsedControl"] svg { color: #9aa6bd !important; }
.rail-brand { display:flex; align-items:center; gap:12px; padding: 8px 2px 18px; }
.rail-mark { width:38px; height:38px; border-radius:11px; background: var(--accent-blue); position:relative; flex:none; }
.rail-mark::before { content:""; position:absolute; left:9px; top:9px; width:20px; height:20px; border-radius:50%;
                     border:3px solid #fff; border-right-color: transparent; transform: rotate(-30deg); }
.rail-mark::after { content:""; position:absolute; right:7px; top:8px; width:7px; height:7px; border-radius:50%; background:#ffd1d5; }
.rail-name { font-family:'Sora','Segoe UI Semibold','Segoe UI',sans-serif; font-size:21px; font-weight:700; color:#fff !important; line-height:1.1; }
.rail-tag { font-size:13px; color:#9aa6bd !important; }
.rail-note { font-size:13.5px; line-height:1.55; color:#9aa6bd !important; margin-top: 8px; }
.rail-note b { color:#dfe5f0 !important; }

/* ── Top bar ── */
.topbar { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin-bottom: 14px; }
.topbar-title { font-family:'Sora','Segoe UI Semibold','Segoe UI',sans-serif; font-size: 26px; font-weight: 700; color: var(--ink) !important; letter-spacing:-0.02em; }
.topbar-sub { font-size: 15px; color: var(--text-secondary) !important; margin-top: 2px; }
.chips { display:flex; gap:8px; flex-wrap:wrap; }
.chip { background:#fff; border:1px solid var(--border); border-radius:999px; padding:6px 14px; font-size:14px; color: var(--text-secondary) !important; }
.chip b { color: var(--ink) !important; }

/* ── Navigation (tabs as a pill bar) ── */
.stTabs [role="tablist"] { gap: 4px !important; background: #fff; border: 1px solid var(--border) !important; border-radius: 999px;
                           padding: 5px; width: fit-content; max-width: 100%; overflow-x: auto; }
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before { display: none !important; }
.stTabs [role="tab"] { border-radius: 999px !important; padding: 9px 18px !important; border: none !important; margin: 0 !important; }
.stTabs [role="tab"] p { font-size: 15px !important; font-weight: 600 !important; color: var(--text-secondary) !important; }
.stTabs [role="tab"][aria-selected="true"] { background: var(--ink) !important; }
.stTabs [role="tab"][aria-selected="true"] p { color: #ffffff !important; }
.stTabs [role="tab"]:hover p { color: var(--ink) !important; }
.stTabs [role="tab"][aria-selected="true"]:hover p { color: #ffffff !important; }
.stTabs .react-aria-SelectionIndicator { display: none !important; }
.stTabs [role="tablist"] + div, .stTabs [role="tabpanel"] { padding-top: 10px; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: #fff; border: 1px solid var(--border); border-radius: 999px;
                                     padding: 5px; width: fit-content; max-width: 100%; overflow-x: auto; }
.stTabs [data-baseweb="tab"] { height: auto; border-radius: 999px; padding: 9px 18px; background: transparent; border: none; }
.stTabs [data-baseweb="tab"] p { font-size: 15px !important; font-weight: 600 !important; color: var(--text-secondary) !important; }
.stTabs [aria-selected="true"] { background: var(--ink) !important; }
.stTabs [aria-selected="true"] p { color: #ffffff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 22px; }

/* ── Page headings inside tabs ── */
.hero-header { padding: 4px 0 2px; }
.hero-title { font-family:'Sora','Segoe UI Semibold','Segoe UI',sans-serif; font-size: 1.75rem; font-weight: 700; color: var(--ink) !important; letter-spacing:-0.02em; }
.hero-subtitle { font-size: 16px; color: var(--text-secondary) !important; margin-top: 4px; max-width: 70ch; }
.fancy-divider { height: 0; margin: 14px 0 18px; }
.section-header { font-family:'Sora','Segoe UI Semibold','Segoe UI',sans-serif; font-size: 18px; font-weight: 600; color: var(--ink) !important;
                  margin: 30px 0 12px; padding-bottom: 8px; border-bottom: 1px solid var(--border); }

/* ── Overview banner: the one bold element ── */
.banner { background: var(--ink); border-radius: 20px; padding: 30px 34px; margin-bottom: 18px; }
.banner-line { font-family:'Sora','Segoe UI Semibold','Segoe UI',sans-serif; font-size: 30px; line-height: 1.25; font-weight: 600; color:#fff !important;
               letter-spacing:-0.02em; max-width: 30ch; }
.banner-sub { font-size: 15.5px; color:#aab4c8 !important; margin-top: 10px; max-width: 62ch; }
.strip { display:flex; height: 18px; border-radius: 999px; overflow:hidden; margin-top: 24px; background:#2b3650; }
.strip div { height:100%; }
.strip-key { display:flex; gap: 26px; flex-wrap: wrap; margin-top: 12px; }
.strip-key span { font-size: 14.5px; color:#cfd7e6 !important; }
.strip-key i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:7px; }
.strip-key b { color:#fff !important; font-family:'Sora','Segoe UI Semibold','Segoe UI',sans-serif; }

/* ── KPI tiles ── */
.kpi-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius);
            padding: 18px 20px; text-align: left; height: 100%; }
.kpi-label { font-size: 14px; font-weight: 600; color: var(--text-secondary) !important; margin-bottom: 6px; }
.kpi-value { font-family:'Sora','Segoe UI Semibold','Segoe UI',sans-serif; font-size: 2rem; font-weight: 700; line-height: 1.15; letter-spacing:-0.02em; }
.kpi-delta { font-size: 13.5px; color: var(--text-secondary) !important; margin-top: 6px; }
.kpi-blue { color: var(--ink); } .kpi-green { color: var(--accent-green); }
.kpi-red { color: var(--accent-red); } .kpi-amber { color: var(--accent-amber); }

/* ── Badges and panels ── */
.risk-badge { display:inline-block; padding: 5px 14px; border-radius: 999px; font-size: 14px; font-weight: 700; }
.risk-high   { background:#fbe9eb; color:#b8323d !important; }
.risk-medium { background:#fbf1dc; color:#9a6a0b !important; }
.risk-low    { background:#e3f3f3; color:#0b6f71 !important; }
.customer-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius); padding: 20px 24px; }
.insight-box { background:#f1f3fa; border:1px solid #d9def0; border-radius: var(--radius); padding: 16px 20px; margin-top: 12px; }
.insight-title { font-size: 14.5px; font-weight: 700; color: #4c5c96 !important; margin-bottom: 6px; }
.prescription-box { background:#e9f5f5; border:1px solid #bfe1e1; border-radius: var(--radius); padding: 16px 20px; margin-top: 12px; }
.prescription-title { font-size: 14.5px; font-weight: 700; color: #0b6f71 !important; margin-bottom: 6px; }
.feat-pill { display:inline-block; background: var(--bg-card2); border:1px solid var(--border); border-radius: 6px;
             padding: 3px 10px; font-size: 14px; font-weight: 600; color: var(--ink) !important; margin: 2px; }
.info-chip { display:inline-block; background:#e3f3f3; border-radius:999px; padding:2px 10px; font-size:13px;
             color:#0b6f71 !important; font-weight:600; margin-left:6px; vertical-align: middle; }

/* ── Widgets ── */
[data-testid="stDataFrame"] { border-radius: var(--radius); overflow: hidden; border: 1px solid var(--border); }
[data-testid="stExpander"] { background: var(--bg-card); border-radius: var(--radius); border-color: var(--border) !important; }
[data-testid="stExpander"] summary p { font-size: 15.5px !important; font-weight: 600 !important; }
.stButton button { border-radius: 999px !important; font-weight: 600 !important; }
.stButton button[kind="primary"] { background: var(--accent-blue) !important; border-color: var(--accent-blue) !important; }
.stButton button[kind="primary"] p { color: #ffffff !important; }
[data-testid="stDownloadButton"] button { border-radius: 999px !important; }
[data-tag] { background: #e3f3f3 !important; border: 1px solid #bfe1e1 !important; }
[data-tag] span, [data-tag] button { color: #0b6f71 !important; font-size: 14px !important; }
.stProgress > div > div > div { background: var(--accent-blue) !important; }
.email-meta { display:flex; gap:22px; flex-wrap:wrap; background:#fff; border:1px solid var(--border);
              border-radius: var(--radius); padding: 12px 16px; margin-bottom: 12px; }
.email-meta span { font-size: 14.5px; color: var(--text-secondary) !important; }
.email-meta b { color: var(--ink) !important; }
.stTextArea textarea, .stTextInput input { font-size: 15px !important; background:#fff !important; }
*:focus-visible { outline: 2px solid var(--accent-blue) !important; outline-offset: 2px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & HELPERS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "xgboost_churn_model.joblib")
RF_MODEL_PATH = os.path.join(BASE_DIR, "rf_model.joblib")
LGBM_MODEL_PATH = os.path.join(BASE_DIR, "lightgbm_model.joblib")
DEPLOYED_PATH = os.path.join(BASE_DIR, "lightgbm_default_model.joblib")   # deployed model
DEPLOYED_NAME = "LightGBM"
USD_TO_MYR = 4.08   # default conversion for the dataset's money values (editable in the Profit Planner)
ROBUSTNESS_CSV = os.path.join(BASE_DIR, "robustness_check.csv")   # written by the notebook
BOOTSTRAP_CSV = os.path.join(BASE_DIR, "bootstrap_ci.csv")         # written by the notebook
IMPUTER_PATH = os.path.join(BASE_DIR, "median_imputer.joblib")
TEST_CSV = os.path.join(BASE_DIR, "test_clean.csv")
TRAIN_CSV = os.path.join(BASE_DIR, "train_balanced.csv")
RESULTS_CSV = os.path.join(BASE_DIR, "model_results.csv")    # written by the notebook
SHAP_SUMMARY_CSV = os.path.join(BASE_DIR, "shap_summary.csv")  # written by the notebook
HIGH_RISK_CUTOFF = 0.70

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#374151", size=13),
    margin=dict(l=20, r=20, t=40, b=20),
)


def risk_tier(prob: float, threshold: float) -> tuple[str, str, str]:
    """Return (label, css_class, emoji) for a churn probability."""
    if prob >= max(HIGH_RISK_CUTOFF, threshold):
        return "High Risk", "risk-high", "🔴"
    elif prob >= threshold:
        return "Medium Risk", "risk-medium", "🟡"
    else:
        return "Low Risk", "risk-low", "🟢"


def gauge_fig(prob: float) -> go.Figure:
    """Animated semi-circular gauge for churn probability."""
    pct = round(prob * 100, 1)
    if pct >= 70:
        color = "#d64550"
    elif pct >= 40:
        color = "#c98a12"
    else:
        color = "#0f8b8d"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pct,
        number={"suffix": "%", "font": {"size": 44, "color": color, "family": "Inter"}},
        delta={"reference": 50, "increasing": {"color": "#d64550"}, "decreasing": {"color": "#0f8b8d"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#9ca3af",
                     "tickfont": {"color": "#6b7280", "size": 11}},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40],  "color": "rgba(15,139,141,0.12)"},
                {"range": [40, 70], "color": "rgba(201,138,18,0.12)"},
                {"range": [70, 100],"color": "rgba(214,69,80,0.12)"},
            ],
            "threshold": {
                "line": {"color": "#6b7280", "width": 2},
                "thickness": 0.75, "value": 50,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        height=240,
        margin=dict(l=20, r=20, t=20, b=0),
        font=dict(family="DM Sans"),
    )
    return fig


def plotly_shap_waterfall(shap_values_row, feature_names, feature_values, base_value, top_n=12):
    """Build a Plotly waterfall chart from a single SHAP row."""
    sv = np.array(shap_values_row)
    idx = np.argsort(np.abs(sv))[::-1][:top_n]
    vals = sv[idx]
    names = [f"{feature_names[i]}\n= {feature_values[i]:.2f}" for i in idx]
    colors = ["#d64550" if v > 0 else "#0f8b8d" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals[::-1],
        y=names[::-1],
        orientation="h",
        marker_color=colors[::-1],
        text=[f"{'+' if v > 0 else ''}{v:.3f}" for v in vals[::-1]],
        textposition="outside",
        textfont=dict(size=11, color="#4b5563"),
    ))
    fig.add_vline(x=0, line_color="rgba(31,41,55,0.35)", line_width=1.5)
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"SHAP Explanation — Base: {base_value:.3f}", font=dict(size=13, color="#4b5563"), x=0.5),
        height=400 + top_n * 6,
        xaxis_title="SHAP Value (Impact on Churn Probability)",
        yaxis=dict(tickfont=dict(size=11, color="#4b5563")),
    )
    return fig


def confusion_matrix_fig(tn, fp, fn, tp, model_name="Model"):
    z = [[tn, fp], [fn, tp]]
    text = [[f"TN<br>{tn:,}", f"FP<br>{fp:,}"], [f"FN<br>{fn:,}", f"TP<br>{tp:,}"]]
    fig = go.Figure(go.Heatmap(
        z=z, text=text, texttemplate="%{text}",
        colorscale=[[0, "#e9eef6"], [1, "#8ea3c6"]],
        showscale=False, textfont=dict(size=16, color="#111827"),
        x=["Predicted Retained", "Predicted Churned"],
        y=["Actual Retained", "Actual Churned"],
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT, height=280,
        title=dict(text=model_name, font=dict(size=13, color="#4b5563"), x=0.5),
        xaxis=dict(side="bottom", tickfont=dict(size=11)),
        yaxis=dict(tickfont=dict(size=11)),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# DATA & MODEL LOADING  (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_test_data():
    df = pd.read_csv(TEST_CSV)
    return df

@st.cache_data(show_spinner=False)
def load_train_sample(n=500):
    """Load a small train sample for SHAP background — avoids full 70 MB load."""
    return pd.read_csv(TRAIN_CSV, nrows=n)

@st.cache_data(show_spinner=False)
def load_results():
    """Model metrics exported by the notebook (model_results.csv)."""
    if os.path.exists(RESULTS_CSV):
        return pd.read_csv(RESULTS_CSV, index_col=0)
    return None

@st.cache_data(show_spinner=False)
def load_shap_summary():
    """Feature ranking + effect direction exported by the notebook (shap_summary.csv)."""
    if os.path.exists(SHAP_SUMMARY_CSV):
        return pd.read_csv(SHAP_SUMMARY_CSV, index_col=0)
    return None

@st.cache_resource(show_spinner=False)
def load_models():
    models = {}
    if os.path.exists(DEPLOYED_PATH):
        try:
            models[DEPLOYED_NAME] = joblib.load(DEPLOYED_PATH)   # first = deployed
        except Exception:   # lightgbm not installed
            pass
    if os.path.exists(MODEL_PATH):
        models["Tuned XGBoost"] = joblib.load(MODEL_PATH)
    if os.path.exists(RF_MODEL_PATH):
        models["Tuned Random Forest"] = joblib.load(RF_MODEL_PATH)
    if os.path.exists(LGBM_MODEL_PATH):
        try:
            models["Tuned LightGBM"] = joblib.load(LGBM_MODEL_PATH)
        except Exception:   # lightgbm not installed
            pass
    return models

@st.cache_data(show_spinner=False)
def score_customers(_model, model_name: str) -> np.ndarray:
    """Churn probability for every customer in the test set (cached per model)."""
    df = load_test_data()
    X = df[[c for c in df.columns if c != "target_churn"]]
    return _model.predict_proba(X)[:, 1]

def tree_contribs(model, X: pd.DataFrame) -> np.ndarray | None:
    """Exact Tree SHAP values (log-odds) from the model's own engine, bias column removed."""
    if model is None:
        return None
    if type(model).__name__ == "LGBMClassifier":
        return np.asarray(model.predict(X, pred_contrib=True))[:, :-1]
    if hasattr(model, "get_booster"):
        import xgboost as xgb
        dmat = xgb.DMatrix(X, feature_names=list(X.columns))
        return model.get_booster().predict(dmat, pred_contribs=True)[:, :-1]
    return None


@st.cache_data(show_spinner=False)
def shap_matrix(_explain_model) -> pd.DataFrame | None:
    """
    Exact Tree SHAP values for EVERY customer from the deployed model's native
    engine (LightGBM pred_contrib / XGBoost pred_contribs). Used by the rule
    engine to check which behaviours are actually pushing each customer towards churn.
    """
    df = load_test_data()
    feature_cols = [c for c in df.columns if c != "target_churn"]
    contribs = tree_contribs(_explain_model, df[feature_cols])
    if contribs is None:
        return None
    return pd.DataFrame(contribs, columns=feature_cols, index=df.index)

@st.cache_data(show_spinner=False)
def build_action_list(_model, model_name: str, threshold: float, _explain_model) -> pd.DataFrame:
    df = load_test_data()
    X = df[[c for c in df.columns if c != "target_churn"]]
    probs = score_customers(_model, model_name)
    ctx = rr.build_context(X)
    return rr.recommend_all(X, probs, threshold, shap_matrix(_explain_model), ctx)

def compute_shap_row(model, X_row, feature_cols):
    """
    Computes exact Tree SHAP values directly via XGBoost's native engine
    without requiring the external shap package (avoiding Windows Application Control blocks).
    """
    if type(model).__name__ == "LGBMClassifier":
        # LightGBM's native Tree SHAP (pred_contrib) — last column is the base value
        contribs = model.predict(pd.DataFrame(X_row, columns=feature_cols), pred_contrib=True)[0]
        return contribs[:-1], float(contribs[-1])
    if hasattr(model, "get_booster"):
        import xgboost as xgb
        booster = model.get_booster()
        dmat = xgb.DMatrix(X_row, feature_names=feature_cols)
        contribs = booster.predict(dmat, pred_contribs=True)[0]
        return contribs[:-1], float(contribs[-1])
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_row)
        shap_row = sv[1][0] if isinstance(sv, list) else (sv[0] if sv.ndim == 2 else sv)
        base_val = float(explainer.expected_value) if not isinstance(explainer.expected_value, np.ndarray) else float(explainer.expected_value[1])
        return shap_row, base_val
    except Exception:
        fi = getattr(model, "feature_importances_", np.ones(len(feature_cols)))
        return fi * 0.1, 0.5


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar(models: dict) -> tuple[object, str, float]:
    with st.sidebar:
        st.markdown("""
        <div class='rail-brand'><div class='rail-mark'></div><div><div class='rail-name'>ChurnSight</div><div class='rail-tag'>See who's leaving, and why</div></div></div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### Risk cut-off")

        # The deployed model drives every tab; other models can be explored
        # in the Model Health tab (Live Threshold Explorer).
        selected_name = next(iter(models))   # load_models() puts the deployed model first
        active_model = models[selected_name]
        st.markdown(f'<div style="font-size:14px;color:#4b5563;margin-bottom:8px;">'
                    f'Model in use: <b>{selected_name}</b></div>',
                    unsafe_allow_html=True)

        st.session_state.setdefault("threshold", 0.50)
        threshold = st.slider(
            "Contact customers with a risk of at least",
            min_value=0.05, max_value=0.95, step=0.01, key="threshold",
            help="Lower → catch more churners (higher Recall). Higher → fewer false alarms (higher Precision).",
        )

        # Plain-language effect of the cut-off
        if threshold < 0.40:
            note = "Low cut-off: you contact more customers and catch more leavers, but send more wasted offers."
        elif threshold > 0.60:
            note = "High cut-off: fewer, more certain contacts, but more leavers are missed."
        else:
            note = "Balanced cut-off between catching leavers and avoiding wasted offers."
        st.markdown(f'<div class="rail-note">{note}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="rail-note"><b>Data</b><br>REES46 e-commerce data: 21,605 customers, scored on the newest '
                    'month. The model was trained on the six earlier months.</div>', unsafe_allow_html=True)

    return active_model, selected_name, threshold


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Executive Overview
# ─────────────────────────────────────────────────────────────────────────────
def tab_overview(df: pd.DataFrame, model, threshold: float, model_name: str):
    # Score the full test set
    feature_cols = [c for c in df.columns if c != "target_churn"]
    X = df[feature_cols].copy()
    with st.spinner(f"Scoring {len(df):,} customers…"):
        probs = model.predict_proba(X)[:, 1]
        preds = (probs >= threshold).astype(int)

    n_total = len(df)
    n_predicted_churn = int(preds.sum())
    high_cut = max(HIGH_RISK_CUTOFF, threshold)
    n_high_risk = int((probs >= high_cut).sum())
    n_medium_risk = int(((probs >= threshold) & (probs < high_cut)).sum())
    n_low_risk = int((probs < threshold).sum())
    churn_rate = round(n_predicted_churn / n_total * 100, 1)

    # ── KPI Cards ──
    p_hi, p_md, p_lo = (n_high_risk / n_total * 100, n_medium_risk / n_total * 100, n_low_risk / n_total * 100)
    st.markdown(f'''<div class="banner">
      <div class="banner-line">{n_predicted_churn:,} of {n_total:,} customers are likely to stop buying next month.</div>
      <div class="banner-sub">Each customer is scored from their recent visits, orders and spending. Customers at or above
        the {threshold * 100:.0f}% cut-off count as at risk; move the cut-off in the left panel.</div>
      <div class="strip"><div style="width:{p_hi:.2f}%;background:#d64550"></div>
        <div style="width:{p_md:.2f}%;background:#e3a72f"></div><div style="width:{p_lo:.2f}%;background:#2fb3b4"></div></div>
      <div class="strip-key">
        <span><i style="background:#d64550"></i>Act within 48 hours <b>{n_high_risk:,}</b></span>
        <span><i style="background:#e3a72f"></i>Next weekly campaign <b>{n_medium_risk:,}</b></span>
        <span><i style="background:#2fb3b4"></i>Likely to stay <b>{n_low_risk:,}</b></span></div>
    </div>''', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Customers scored</div>
        <div class="kpi-value kpi-blue">{n_total:,}</div>
        <div class="kpi-delta">Newest month of data</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Predicted churn rate</div>
        <div class="kpi-value kpi-red">{churn_rate}%</div>
        <div class="kpi-delta">At a {threshold*100:.0f}% cut-off</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">High-risk customers</div>
        <div class="kpi-value kpi-amber">{n_high_risk:,}</div>
        <div class="kpi-delta">Risk of {high_cut*100:.0f}% or more</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Likely to stay</div>
        <div class="kpi-value kpi-green">{n_low_risk:,}</div>
        <div class="kpi-delta">Below the cut-off</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts row ──
    col_left, col_right = st.columns([1, 1.6])

    with col_left:
        st.markdown('<div class="section-header">Risk groups</div>', unsafe_allow_html=True)
        donut = go.Figure(go.Pie(
            labels=["Likely to stay", "Next weekly campaign", "Act within 48 hours"],
            values=[n_low_risk, n_medium_risk, n_high_risk],
            hole=0.62,
            marker=dict(colors=["#2fb3b4", "#e3a72f", "#d64550"],
                        line=dict(color="#ffffff", width=3)),
            textfont=dict(size=12, color="white"),
            hovertemplate="%{label}<br><b>%{value:,}</b> customers<br>%{percent}<extra></extra>",
        ))
        donut.add_annotation(
            text=f"<b>{churn_rate}%</b><br><span style='font-size:14px'>at risk</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20, color="#1f2937", family="DM Sans"),
        )
        donut.update_layout(**PLOTLY_LAYOUT, height=280, showlegend=True,
                            legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center",
                                        font=dict(size=11)))
        st.plotly_chart(donut, use_container_width=True, key="ov_donut")

    # ── Churn by activity segments ──
    with col_right:
        st.markdown('<div class="section-header">Average risk by visits in the last 30 days</div>', unsafe_allow_html=True)
        if "session_count_month_lag0" in df.columns:
            df2 = df.copy()
            df2["__prob"] = probs
            df2["__activity"] = pd.cut(
                df2["session_count_month_lag0"],
                bins=[-1, 0, 2, 5, 10, 999],
                labels=["No visits", "1–2", "3–5", "6–10", "More than 10"],
            )
            seg = df2.groupby("__activity", observed=True)["__prob"].mean().reset_index()
            seg.columns = ["Activity Level", "Avg Churn Prob"]
            seg["Avg Churn Prob %"] = (seg["Avg Churn Prob"] * 100).round(1)

            bar_fig = go.Figure(go.Bar(
                x=seg["Activity Level"],
                y=seg["Avg Churn Prob %"],
                marker=dict(
                    color=seg["Avg Churn Prob %"],
                    colorscale=[[0, "#2fb3b4"], [0.25, "#2fb3b4"], [0.6, "#e3a72f"], [1, "#d64550"]],
                    showscale=False,
                    line=dict(width=0),
                ),
                text=seg["Avg Churn Prob %"].apply(lambda v: f"{v}%"),
                textposition="outside",
                textfont=dict(size=12, color="#4b5563"),
            ))
            bar_fig.update_layout(**PLOTLY_LAYOUT, height=300,
                                  xaxis_title="Visits in the last 30 days",
                                  yaxis_title="Average churn risk (%)")
            st.plotly_chart(bar_fig, use_container_width=True, key="ov_activity")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Customer Risk Profiler
# ─────────────────────────────────────────────────────────────────────────────
def tab_profiler(df: pd.DataFrame, model, threshold: float, model_name: str, explain_model=None):
    st.markdown('<div class="hero-header"><div class="hero-title">Customer Risk Profiler</div><div class="hero-subtitle">A customer’s churn risk, the reasons behind it, the recommended action and a ready-to-send email</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    feature_cols = [c for c in df.columns if c != "target_churn"]
    has_target = "target_churn" in df.columns

    # ── Customer selection ──
    # The dropdown and the Random button share one session-state key, so the
    # dropdown keeps working after a random pick.
    def _pick_random():
        st.session_state["profiler_customer"] = int(np.random.choice(df.index))

    col_sel, col_rand = st.columns([3, 1])
    with col_sel:
        idx = st.selectbox(
            "Select Customer ID (row index)",
            options=df.index.tolist(),
            format_func=lambda i: f"Customer #{i:05d}",
            key="profiler_customer",
        )
    with col_rand:
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("🎲 Random Customer", use_container_width=True, on_click=_pick_random)

    row = df.loc[idx, feature_cols]
    X_row = row.values.reshape(1, -1)
    prob = float(model.predict_proba(X_row)[0, 1])
    pred = int(prob >= threshold)
    tier, tier_css, tier_emoji = risk_tier(prob, threshold)
    true_label = int(df.loc[idx, "target_churn"]) if has_target else None

    # ── Customer card ──
    col_gauge, col_info = st.columns([1, 2])

    with col_gauge:
        st.markdown('<div class="section-header">Churn Probability</div>', unsafe_allow_html=True)
        st.plotly_chart(gauge_fig(prob), use_container_width=True, key="pf_gauge")
        st.markdown(
            f'<div style="text-align:center;margin-top:-8px;">'
            f'<span class="risk-badge {tier_css}">{tier_emoji} {tier}</span></div>',
            unsafe_allow_html=True,
        )

    with col_info:
        st.markdown('<div class="section-header">Customer Profile Snapshot</div>', unsafe_allow_html=True)
        snapshot_data = {
            "Avg Purchase Maturity (purchase_number_mean)":
                row.get("purchase_number_mean", "N/A"),
            "30-Day Sessions (session_count_month_lag0)":
                row.get("session_count_month_lag0", "N/A"),
            "30-Day Purchases (purchase_count_month_lag0)":
                row.get("purchase_count_month_lag0", "N/A"),
            "30-Day Revenue (customer_value_month_lag0)":
                row.get("customer_value_month_lag0", "N/A"),
            "Session Recency (session_recency_mean)":
                row.get("session_recency_mean", "N/A"),
            "Purchase Recency (purchase_recency_mean)":
                row.get("purchase_recency_mean", "N/A"),
        }
        for feat, val in snapshot_data.items():
            val_disp = f"{val:.2f}" if isinstance(val, (int, float, np.floating)) else str(val)
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;padding:6px 0;'
                f'border-bottom:1px solid #e5e7eb;">'
                f'<span style="font-size:14.5px;color:#4b5563;">{feat}</span>'
                f'<span class="feat-pill">{val_disp}</span></div>',
                unsafe_allow_html=True,
            )

        # True label badge
        if true_label is not None:
            outcome_colors = {
                (1, 1): ("True Positive ✓", "#0f8b8d", "Correctly identified churner"),
                (0, 0): ("True Negative ✓", "#0f8b8d", "Correctly identified retained"),
                (1, 0): ("False Negative ✗", "#d64550", "Missed churner — increase recall"),
                (0, 1): ("False Positive ✗", "#c98a12", "False alarm — wasted marketing"),
            }
            outcome_key = (pred, true_label)
            label_text, label_color, label_note = outcome_colors.get(
                outcome_key, ("Unknown", "#6b7280", ""))
            st.markdown(
                f'<div style="margin-top:16px;padding:12px 16px;border-radius:10px;'
                f'border:1px solid {label_color}40;background:{label_color}10;">'
                f'<span style="color:{label_color};font-weight:700;font-size:14.5px;">'
                f'📋 Actual Outcome: {"Churned" if true_label else "Retained"} → {label_text}</span>'
                f'<div style="color:#6b7280;font-size:14.5px;margin-top:4px;">{label_note}</div></div>',
                unsafe_allow_html=True,
            )

    # ── SHAP Explanation ──
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Explainable AI — Why is this customer at risk?</div>', unsafe_allow_html=True)

    with st.spinner("Computing SHAP values…"):
        try:
            shap_row, base_val = compute_shap_row(model, X_row, feature_cols)
            shap_fig = plotly_shap_waterfall(
                shap_row, feature_cols, row.values, base_val, top_n=14
            )
            st.plotly_chart(shap_fig, use_container_width=True, key="pf_shap")

            # ── Automated Insight ──
            top_pos_idx = np.argmax(shap_row)
            top_neg_idx = np.argmin(shap_row)
            top_risk_feat = feature_cols[top_pos_idx]
            top_prot_feat = feature_cols[top_neg_idx]

            ic1, ic2 = st.columns(2)
            with ic1:
                st.markdown(f"""
                <div class="insight-box">
                  <div class="insight-title">⚠️ Primary Risk Driver</div>
                  <b style="color:#4c5c96;">{top_risk_feat}</b> = {row[top_risk_feat]:.3f}<br>
                  <span style="font-size:14px;color:#4b5563;">This feature is pushing this customer's churn
                  probability <b style='color:#d64550;'>upward</b> by {shap_row[top_pos_idx]:.3f} logit units.</span>
                </div>""", unsafe_allow_html=True)
            with ic2:
                st.markdown(f"""
                <div class="prescription-box">
                  <div class="prescription-title">🛡️ Top Protective Factor</div>
                  <b style="color:#0f8b8d;">{top_prot_feat}</b> = {row[top_prot_feat]:.3f}<br>
                  <span style="font-size:14px;color:#4b5563;">This feature is counteracting churn risk,
                  <b style='color:#0f8b8d;'>reducing</b> probability by {abs(shap_row[top_neg_idx]):.3f} logit units.</span>
                </div>""", unsafe_allow_html=True)

        except Exception as e:
            st.warning(f"SHAP computation skipped: {e}")

    # ── Recommended retention actions (rule engine) ──
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Recommended Retention Actions</div>', unsafe_allow_html=True)
    shap_all = shap_matrix(explain_model)
    shap_cust = shap_all.loc[idx] if shap_all is not None else None
    ctx = rr.build_context(df[feature_cols])
    recs = rr.recommend_one(row, prob, threshold, shap_cust, ctx)
    if prob < threshold:
        st.markdown(
            f'<div class="prescription-box"><div class="prescription-title">✅ No action needed</div>'
            f'<span style="font-size:14.5px;color:#4b5563;">Churn probability {prob*100:.1f}% is below the '
            f'decision threshold ({threshold:.2f}). Keep monitoring — no retention budget required.</span></div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            f'<p style="color:#6b7280;font-size:14.5px;">Urgency: <b style="color:#1f2937;">'
            f'{rr.urgency(prob, threshold)}</b> · {len(recs)} rule(s) matched, strongest SHAP evidence first.</p>',
            unsafe_allow_html=True)
        for rank, rec in enumerate(recs, 1):
            evidence = (f" · SHAP evidence +{rec['evidence']:.3f}" if rec.get("evidence") is not None else "")
            primary = " (PRIMARY)" if rank == 1 else ""
            st.markdown(f"""
            <div class="insight-box" style="margin-bottom:10px;">
              <div class="insight-title">{rank}. {rec['name']}{primary} <span class="info-chip">{rec['id']}</span></div>
              <div style="font-size:14.5px;color:#1f2937;margin:4px 0;">➡️ <b>{rec['action']}</b></div>
              <div style="font-size:14px;color:#4b5563;">Why: {rec['reason']}{evidence}</div>
              <div style="font-size:14px;color:#6b7280;margin-top:4px;">Channel: {rec['channel']} · Cost: {rec['cost']}</div>
            </div>""", unsafe_allow_html=True)

    # ── Mock email for the primary recommendation (demo only: nothing is sent) ──
    if prob >= threshold and recs:
        render_email_mock(idx, recs[0])


EMAIL_TEMPLATES = {
    "R1": ("An exclusive reward, just for you",
           "Hi there,\n\nIt has been a while since your last visit, and as one of our most valued customers we would "
           "love to welcome you back. We have added an exclusive loyalty reward to your account, ready for your next "
           "order.\n\nA member of our customer team will also call you this week to make sure everything is "
           "right for you.\n\nThank you for shopping with us."),
    "R2": ("Still thinking about these?",
           "Hi there,\n\nWe noticed you have not dropped by recently. The items you were looking at are still "
           "available, and we have picked a few new arrivals we think you will like.\n\nCome and take a look "
           "whenever you are ready."),
    "R7": ("We miss you: here is a last-chance offer",
           "Hi there,\n\nIt has been a few months since we last saw you. To welcome you back, here is a special "
           "offer on your next order, valid for the next 14 days.\n\nWe hope to see you again soon."),
    "R3": ("You left something in your cart",
           "Hi there,\n\nThe items in your cart are still waiting for you. Complete your order in the next 48 "
           "hours and we will cover the shipping.\n\nHappy shopping."),
    "R4": ("A voucher just for you, valid for 7 days",
           "Hi there,\n\nThanks for browsing with us recently. Here is a voucher for your next order. It expires in "
           "7 days, so do not miss out.\n\nHappy shopping."),
    "R5": ("Picked for you, plus bonus points",
           "Hi there,\n\nWe have put together recommendations based on what you like, and added bonus loyalty "
           "points to your account for your next visit.\n\nSee you soon."),
    "R6": ("A bundle made for you",
           "Hi there,\n\nBased on your past orders, we have prepared a bundle offer with items that go well "
           "together, at a better price than buying them separately.\n\nTake a look before it ends."),
    "R0": ("How are we doing?",
           "Hi there,\n\nWe would love to hear how your shopping experience has been. Could you spare one minute "
           "to tell us what we can do better? As a thank-you, we will send you our newsletter with offers picked "
           "for you."),
}


def render_email_mock(idx, rec):
    """Draft a retention email for the primary rule and 'send' it (demonstration only)."""
    st.markdown('<div class="section-header">Send the retention email</div>', unsafe_allow_html=True)
    subj0, body0 = EMAIL_TEMPLATES.get(rec["id"], EMAIL_TEMPLATES["R0"])
    cust = f"Customer #{int(idx):05d}"
    st.markdown(f'<div class="email-meta"><span>To <b>{cust}</b> (email on file)</span>'
                f'<span>Based on <b>{rec["id"]}: {rec["name"]}</b></span>'
                f'<span>Suggested channel <b>{rec["channel"]}</b></span></div>', unsafe_allow_html=True)
    subject = st.text_input("Subject", value=subj0, key=f"mail_subj_{idx}_{rec['id']}")
    body = st.text_area("Message", value=body0, height=210, key=f"mail_body_{idx}_{rec['id']}")
    sent = st.session_state.setdefault("sent_emails", [])
    already = any(e["Customer"] == cust and e["Rule"] == rec["id"] for e in sent)
    c1, c2 = st.columns([1, 3])
    if c1.button("Send email", type="primary", key=f"mail_send_{idx}", disabled=already or not subject.strip()):
        sent.append({"Time": pd.Timestamp.now().strftime("%d %b %Y, %H:%M"), "Customer": cust,
                     "Rule": rec["id"], "Subject": subject.strip()})
        st.rerun()
    if already:
        last = [e for e in sent if e["Customer"] == cust and e["Rule"] == rec["id"]][-1]
        c2.success(f"Email sent to {cust} at {last['Time']}.")
    st.caption("Demonstration only: no real email is sent. In a live system this button would pass the message "
               "to the shop's email or marketing platform.")
    if sent:
        with st.expander(f"Emails sent this session ({len(sent)})"):
            st.dataframe(pd.DataFrame(sent), hide_index=True, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB — Retention Action List (rule-based recommendations for all customers)
# ─────────────────────────────────────────────────────────────────────────────
def tab_actions(df: pd.DataFrame, model, threshold: float, model_name: str, explain_model=None):
    st.markdown('<div class="hero-header"><div class="hero-title">Retention Action List</div><div class="hero-subtitle">Who to contact, why, and what to offer — rule-based recommendations guided by SHAP</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    with st.spinner("Applying retention rules to all customers…"):
        actions = build_action_list(model, model_name, threshold, explain_model)

    if shap_matrix(explain_model) is None:
        st.info("SHAP values are not available for this model — rules are applied without the SHAP check.")

    at_risk = actions[actions["Rule"] != "-"]
    n_urgent = int(at_risk["Urgency"].str.startswith("Urgent").sum())
    n_planned = int(at_risk["Urgency"].str.startswith("Planned").sum())
    top_segment = at_risk["Segment"].mode().iat[0] if len(at_risk) else "-"

    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val, css, note in [
        (c1, "Customers Needing Action", f"{len(at_risk):,}", "kpi-blue", f"Probability ≥ {threshold:.2f}"),
        (c2, "Urgent (48 hours)", f"{n_urgent:,}", "kpi-red", "High-risk tier"),
        (c3, "Planned (weekly)", f"{n_planned:,}", "kpi-amber", "Medium-risk tier"),
        (c4, "Largest Segment", top_segment, "kpi-green", "Most common primary rule"),
    ]:
        size = "" if len(str(val)) < 12 else "font-size:1.1rem;"
        col.markdown(f"""<div class="kpi-card"><div class="kpi-label">{lbl}</div>
        <div class="kpi-value {css}" style="{size}">{val}</div>
        <div class="kpi-delta">{note}</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Customers per segment, split by urgency ──
    st.markdown('<div class="section-header">Customers per Retention Segment</div>', unsafe_allow_html=True)
    if len(at_risk):
        seg = (at_risk.assign(U=at_risk["Urgency"].str.split(" ").str[0])
                      .groupby(["Segment", "U"]).size().unstack(fill_value=0))
        seg = seg.loc[seg.sum(axis=1).sort_values().index]
        seg_fig = go.Figure()
        for u, color in [("Urgent", "#d64550"), ("Planned", "#c98a12")]:
            if u in seg.columns:
                seg_fig.add_trace(go.Bar(y=seg.index, x=seg[u], name=u, orientation="h",
                                         marker_color=color, text=seg[u], textposition="inside"))
        seg_fig.update_layout(**PLOTLY_LAYOUT, barmode="stack", height=320,
                              xaxis_title="Customers", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(seg_fig, use_container_width=True, key="act_segments")

    # ── Filters ──
    st.markdown('<div class="section-header">Action List</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    urg_opts = ["Urgent (within 48 hours)", "Planned (next weekly campaign)"]
    sel_urg = f1.multiselect("Urgency", urg_opts, default=urg_opts, key="act_urg")
    seg_opts = sorted(at_risk["Segment"].unique().tolist())
    sel_seg = f2.multiselect("Segment", seg_opts, default=seg_opts, key="act_seg")
    cost_opts = [c for c in ["Low", "Medium", "High"] if c in at_risk["Cost Level"].unique()]
    sel_cost = f3.multiselect("Cost level", cost_opts, default=cost_opts, key="act_cost")

    view = at_risk[at_risk["Urgency"].isin(sel_urg) & at_risk["Segment"].isin(sel_seg)
                   & at_risk["Cost Level"].isin(sel_cost)].sort_values("Churn Probability", ascending=False)
    view = view.assign(**{"Customer ID": [f"#{i:05d}" for i in view.index]})
    cols = ["Customer ID", "Churn Probability", "Urgency", "Segment", "Reason",
            "Recommended Action", "Channel", "Cost Level", "Rules Matched"]
    if "Top SHAP Risk Drivers" in view.columns:
        cols.append("Top SHAP Risk Drivers")
    view = view[cols]

    st.caption(f"Showing {len(view):,} of {len(at_risk):,} at-risk customers, highest risk first. "
               "👆 Click a row to preview the customer; they are then pre-selected in the Customer Risk Profiler tab.")
    event = st.dataframe(
        view, use_container_width=True, hide_index=True, height=420,
        on_select="rerun", selection_mode="single-row", key="act_table",
        column_config={
            "Churn Probability": st.column_config.ProgressColumn(
                "Churn Probability", format="%.2f", min_value=0.0, max_value=1.0),
            "Reason": st.column_config.TextColumn(width="large"),
            "Recommended Action": st.column_config.TextColumn(width="large"),
        },
    )

    # ── Selected row → preview + hand over to the Profiler ──
    sel_rows = event.selection.rows if event is not None else []
    if sel_rows:
        cid = int(view.index[sel_rows[0]])
        # Only push the choice to the Profiler when the selection changes, so the
        # Profiler's own dropdown keeps working while the row stays selected.
        if st.session_state.get("_act_last_sel") != cid:
            st.session_state["_act_last_sel"] = cid
            st.session_state["profiler_customer"] = cid
        r = actions.loc[cid]
        drivers = r.get("Top SHAP Risk Drivers", "-")
        st.markdown(f"""
        <div class="insight-box" style="margin-top:8px;">
          <div class="insight-title">Customer #{cid:05d} · {r['Churn Probability']*100:.1f}% churn risk · {r['Urgency']}</div>
          <div style="font-size:14.5px;color:#1f2937;margin:4px 0;">➡️ <b>{r['Recommended Action']}</b></div>
          <div style="font-size:14px;color:#4b5563;">Segment: {r['Segment']} · Why: {r['Reason']}</div>
          <div style="font-size:14px;color:#4b5563;">Top SHAP risk drivers: {drivers}</div>
          <div style="font-size:14px;color:#6b7280;margin-top:4px;">Channel: {r['Channel']} · Cost: {r['Cost Level']}
          · Open the <b>🔎 Customer Risk Profiler</b> tab for the full explanation — this customer is already selected there.</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.session_state.pop("_act_last_sel", None)
    st.download_button(
        "⬇️ Download action list (CSV)", view.to_csv(index=False).encode("utf-8"),
        file_name=f"retention_action_list_threshold_{threshold:.2f}.csv",
        mime="text/csv", key="act_download",
    )

    # ── What drives each segment / risk tier ──
    shap_all = shap_matrix(explain_model)
    if shap_all is not None:
        st.markdown('<div class="section-header">What Drives Each Group?</div>', unsafe_allow_html=True)
        group_by = st.radio("Group customers by", ["Retention segment", "Risk tier"],
                            horizontal=True, key="act_group_by")
        if group_by == "Retention segment":
            groups = actions["Segment"]
        else:
            tier_map = {"Urgent": "High risk", "Planned": "Medium risk", "Monitor": "Low risk"}
            groups = actions["Urgency"].str.split(" ").str[0].map(tier_map)
        table = bt.segment_shap_table(shap_all, groups, top_n=8)
        heat = table.drop(columns="Customers")
        heat_fig = go.Figure(go.Heatmap(
            z=heat.values, x=[rr.label(c) for c in heat.columns],
            y=[f"{g} ({n:,})" for g, n in zip(heat.index, table["Customers"])],
            colorscale=[[0, "#0f8b8d"], [0.5, "#f8fafc"], [1, "#d64550"]], zmid=0,
            text=np.round(heat.values, 2), texttemplate="%{text}",
            hovertemplate="%{y}<br>%{x}<br>Average SHAP: %{z:.3f}<extra></extra>",
            colorbar=dict(title="Avg SHAP"),
        ))
        heat_fig.update_layout(**PLOTLY_LAYOUT, height=90 + 45 * len(heat), xaxis=dict(tickangle=-25))
        st.plotly_chart(heat_fig, use_container_width=True, key="act_heat")
        st.caption("Each cell is the average SHAP value of that feature for the group's customers. "
                   "Red = pushes the group towards churn; green = protects it. Numbers in brackets = customers in the group.")

    # ── Knowledge base ──
    with st.expander("📚 Rule knowledge base — how recommendations are made"):
        st.markdown(
            "Each customer predicted to churn is checked against the IF-THEN rules below. "
            "A rule only fires if its IF-condition is true **and** the SHAP values of its driver "
            "features show that this behaviour is pushing the customer towards churn. When several "
            "rules fire, the one with the strongest SHAP evidence becomes the primary action. "
            "Customers at risk that match no rule get the general retention action.")
        kb = pd.DataFrame([{
            "Rule": r["id"], "Segment": r["name"], "IF": r["if_text"],
            "THEN (action)": r["action"], "Channel": r["channel"], "Cost": r["cost"],
            "SHAP drivers checked": ", ".join(rr.label(f) for f in r["drivers"]),
        } for r in rr.RULES] + [{
            "Rule": rr.FALLBACK["id"], "Segment": rr.FALLBACK["name"],
            "IF": "At risk and no other rule fires", "THEN (action)": rr.FALLBACK["action"],
            "Channel": rr.FALLBACK["channel"], "Cost": rr.FALLBACK["cost"], "SHAP drivers checked": "-",
        }])
        st.dataframe(kb, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB — Campaign Profit Planner (profit-based threshold choice)
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers for the redesigned Profit Planner and Model Health tabs
# ─────────────────────────────────────────────────────────────────────────────
STEP_CSS = """
<style>
.step-strip { display:flex; gap:12px; margin: 6px 0 18px; flex-wrap: wrap; }
.step-chip { flex:1; min-width: 200px; background: var(--bg-card); border:1px solid var(--border);
             border-radius: 12px; padding: 12px 16px; }
.step-chip .num { display:inline-block; width:26px; height:26px; line-height:26px; text-align:center;
                  border-radius:50%; background: var(--accent-blue); color:#fff !important;
                  font-weight:700; font-size:14px; margin-right:8px; }
.step-chip .ttl { font-weight:700; font-size:15px; }
.step-chip .sub { display:block; color: var(--text-secondary) !important; font-size:14.5px; margin-top:6px; line-height:1.45; }
.step-head { font-size:19px; font-weight:700; margin: 26px 0 4px; color: var(--text-primary) !important; }
.step-head .num { display:inline-block; width:30px; height:30px; line-height:30px; text-align:center;
                  border-radius:50%; background: var(--accent-blue); color:#fff !important;
                  font-weight:700; font-size:15px; margin-right:10px; }
.step-note { color: var(--text-secondary) !important; font-size:15px; margin: 0 0 12px 40px; }
.answer-box { background: #e9f5f5; border:1px solid #bfe1e1; border-radius: 14px;
              padding: 18px 22px; font-size:17px; line-height:1.6; margin-bottom: 14px; color: var(--text-primary) !important; }
.answer-box b { color: var(--accent-green) !important; }
.plain-note { color: var(--text-secondary) !important; font-size:14px; line-height:1.55; }
.mini-kpi { background: var(--bg-card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; height:100%; }
.mini-kpi .lbl { font-size:14.5px; font-weight:600; color: var(--text-secondary) !important; }
.mini-kpi .val { font-size:26px; font-weight:800; margin-top:4px; }
.mini-kpi .hint { font-size:14px; color: var(--text-secondary) !important; margin-top:4px; line-height:1.4; }
/* readable dropdowns and view switcher */
[data-baseweb="select"] > div { background: var(--bg-card2) !important; border-color: #cfd8e3 !important; }
[data-baseweb="select"] div, [data-baseweb="select"] input { color: var(--text-primary) !important; }
[data-baseweb="popover"] li, [data-baseweb="menu"] li { color: #0f172a !important; }
.react-aria-ComboBox [role="group"] { background: var(--bg-card2) !important; border: 1px solid #cfd8e3 !important; border-radius: 8px; }
.react-aria-ComboBox input { color: var(--text-primary) !important; -webkit-text-fill-color: var(--text-primary) !important; font-size: 15px !important; }
.react-aria-ComboBox button svg { color: var(--text-secondary) !important; }
[data-testid="stButtonGroup"] button { color: var(--text-primary) !important; background: var(--bg-card2) !important;
                                       border-color: #cfd8e3 !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind*="Active"] {
    background: var(--accent-blue) !important; color: #fff !important; border-color: var(--accent-blue) !important; }
[data-testid="stButtonGroup"] button p { color: var(--text-primary) !important; font-size: 15px; }
[data-testid="stButtonGroup"] button[aria-checked="true"] p, [data-testid="stButtonGroup"] button[aria-checked="true"] span { color: #ffffff !important; }
</style>
"""

PRESETS = {
    "Custom (enter my own numbers)": None,
    "Email voucher: RM 5 per customer, 10% stay": (5.0, 10, 100.0),
    "Discount code: RM 10 per customer, 20% stay": (10.0, 20, 100.0),
    "VIP phone call: RM 40 per customer, 40% stay": (40.0, 40, 300.0),
}


def mini_kpi(col, label, value, hint="", color="var(--text-primary)"):
    col.markdown(f'<div class="mini-kpi"><div class="lbl">{label}</div>'
                 f'<div class="val" style="color:{color} !important;">{value}</div>'
                 f'<div class="hint">{hint}</div></div>', unsafe_allow_html=True)


def step_head(n, title, note=""):
    st.markdown(f'<div class="step-head"><span class="num">{n}</span>{title}</div>'
                + (f'<div class="step-note">{note}</div>' if note else ''), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB — Profit Planner (guided, three steps)
# ─────────────────────────────────────────────────────────────────────────────
def tab_planner(df: pd.DataFrame, model, threshold: float, model_name: str):
    st.markdown(STEP_CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero-header"><div class="hero-title">Campaign Profit Planner</div>'
                '<div class="hero-subtitle">Find out how many at-risk customers to contact so that a retention '
                'campaign makes the most money</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    if "target_churn" not in df.columns:
        st.info("The planner needs the known outcomes of the test month (target_churn).")
        return

    st.markdown("""<div class="step-strip">
      <div class="step-chip"><span class="num">1</span><span class="ttl">Describe your offer</span>
        <span class="sub">What it costs, how often it works, and what a kept customer is worth.</span></div>
      <div class="step-chip"><span class="num">2</span><span class="ttl">Read the recommendation</span>
        <span class="sub">How many customers to contact, what it will cost and the expected profit.</span></div>
      <div class="step-chip"><span class="num">3</span><span class="ttl">Apply it</span>
        <span class="sub">One click uses the recommended cut-off in every tab, including the Action List.</span></div>
    </div>""", unsafe_allow_html=True)

    # ── Step 1: inputs ──
    st.session_state.setdefault("plan_cost", 10.0)
    st.session_state.setdefault("plan_success", 20)
    st.session_state.setdefault("plan_value", 100.0)

    def _preset():
        p = PRESETS.get(st.session_state["plan_preset"])
        if p:
            st.session_state["plan_cost"], st.session_state["plan_success"], st.session_state["plan_value"] = p

    step_head(1, "Describe your retention offer",
              "Not sure? Pick an example campaign first, then adjust the numbers.")
    st.selectbox("Example campaign", list(PRESETS), key="plan_preset", on_change=_preset)
    c1, c2, c3 = st.columns(3)
    cost = c1.number_input("Cost of one offer (RM)", min_value=0.0, step=1.0, key="plan_cost",
                           help="Everything you spend on one customer: voucher value, SMS or email cost and staff time.")
    c1.caption("Voucher value + SMS/email + staff time for one customer.")
    success_pct = c2.slider("Success rate (%)", 0, 100, step=5, key="plan_success",
                            help="Of the contacted customers who were really about to leave, the share who stay because of the offer.")
    c2.caption(f"If you reach 10 customers who were about to leave, **{success_pct / 10:g}** of them stay.")
    value_each = c3.number_input("Value of one kept customer (RM)", min_value=0.0, step=10.0, key="plan_value",
                                 help="The profit the business keeps when a customer who was about to leave stays.")
    c3.caption("Profit you keep from a customer who stays.")
    success = success_pct / 100

    with st.expander("Advanced: use each customer's own value from the data"):
        use_own_value = st.checkbox("Use each customer's 3-month average customer value instead of one fixed amount",
                                    value=False, key="plan_own_value")
        rate = st.number_input("Conversion rate: 1 dataset money unit = ? RM", min_value=0.0,
                               value=USD_TO_MYR, step=0.01, key="plan_rate",
                               help="The dataset's money values are assumed to be in US dollars.")
    values = (df["customer_value_month_ma3"].clip(lower=0).values * rate if use_own_value
              else np.full(len(df), value_each))

    probs = score_customers(model, model_name)
    y_true = df["target_churn"].values
    curve = bt.profit_curve(probs, y_true, values, cost, success)
    best = curve.loc[curve["Net Profit"].idxmax()]
    current = bt.profit_at(probs, y_true, values, cost, success, threshold)
    best_t = float(best["Threshold"])

    # ── Step 2: the answer ──
    step_head(2, "The recommendation")
    if best["Net Profit"] <= 0:
        st.markdown("""<div class="insight-box" style="border-color:#d64550;">
          <div class="insight-title" style="color:#d64550 !important;">Not worth running</div>
          <div style="font-size:15px;">With these numbers every option loses money: the offer costs more than the
          customers it is expected to keep. Make the offer cheaper, raise its success rate, or target only
          high-value customers.</div></div>""", unsafe_allow_html=True)
        return

    n_contact = int(best["Customers Contacted"])
    share = n_contact / len(df) * 100
    st.markdown(f"""<div class="answer-box">
      Contact the <b>{n_contact:,} customers</b> whose churn risk is <b>{best_t * 100:.0f}% or higher</b>
      ({share:.0f}% of your {len(df):,} customers). This is expected to make a profit of
      <b>RM {best['Net Profit']:,.0f}</b>.</div>""", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    mini_kpi(k1, "Customers to contact", f"{n_contact:,}", f"Churn risk of {best_t * 100:.0f}% or more")
    mini_kpi(k2, "Campaign cost", f"RM {best['Campaign Cost']:,.0f}", f"{n_contact:,} × RM {cost:,.2f}", "var(--accent-red)")
    mini_kpi(k3, "Customers kept", f"{best['Expected Customers Saved']:,.0f}",
             f"Worth RM {best['Retained Value']:,.0f}", "var(--accent-blue)")
    mini_kpi(k4, "Expected profit", f"RM {best['Net Profit']:,.0f}", "Money kept minus campaign cost", "var(--accent-green)")

    st.write("")
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("**Recommended vs your current setting**")
        same = abs(best_t - threshold) < 0.005
        comp = pd.DataFrame({
            "": ["Contact customers with risk of", "Customers contacted", "Customers kept",
                 "Campaign cost", "Expected profit"],
            f"Current ({threshold * 100:.0f}%)": [f"{threshold * 100:.0f}% or more", f"{current['Customers Contacted']:,}",
                                                  f"{current['Expected Customers Saved']:,.0f}",
                                                  f"RM {current['Campaign Cost']:,.0f}", f"RM {current['Net Profit']:,.0f}"],
            f"Recommended ({best_t * 100:.0f}%)": [f"{best_t * 100:.0f}% or more", f"{n_contact:,}",
                                                    f"{best['Expected Customers Saved']:,.0f}",
                                                    f"RM {best['Campaign Cost']:,.0f}", f"RM {best['Net Profit']:,.0f}"],
        })
        st.dataframe(comp, hide_index=True, use_container_width=True)
        gain = best["Net Profit"] - current["Net Profit"]
        st.markdown(f'<div class="plain-note">' + (
            "Your current setting is already the most profitable one." if same else
            f"Switching to the recommended setting earns about <b>RM {gain:,.0f} more</b>.") + '</div>',
            unsafe_allow_html=True)
    with right:
        st.markdown("**Where the profit comes from**")
        wf = go.Figure(go.Waterfall(
            orientation="v", measure=["relative", "relative", "total"],
            x=["Money kept", "Campaign cost", "Profit"],
            y=[best["Retained Value"], -best["Campaign Cost"], 0],
            text=[f"+RM {best['Retained Value']:,.0f}", f"−RM {best['Campaign Cost']:,.0f}", f"RM {best['Net Profit']:,.0f}"],
            textposition="outside", textfont=dict(size=13),
            increasing=dict(marker=dict(color="#172033")), decreasing=dict(marker=dict(color="#d64550")),
            totals=dict(marker=dict(color="#0f8b8d")), connector=dict(line=dict(color="#6b7280", width=1)),
        ))
        wf.update_layout(**PLOTLY_LAYOUT, height=290, showlegend=False, yaxis_title="RM",
                         yaxis=dict(range=[0, best["Retained Value"] * 1.2]))
        st.plotly_chart(wf, use_container_width=True, key="plan_waterfall")

    # ── Step 3: apply ──
    step_head(3, "Apply the recommendation",
              "This changes the decision threshold in the sidebar, so the Overview, Action List and Customer "
              "Profiler all use the recommended cut-off.")
    def _apply():
        st.session_state["threshold"] = best_t
    if same:
        st.success(f"Already applied: every tab uses {best_t * 100:.0f}% as the cut-off.")
    else:
        st.button(f"Use {best_t * 100:.0f}% as the cut-off in every tab", on_click=_apply,
                  type="primary", key="plan_apply")

    # ── Extra detail, hidden by default ──
    with st.expander("See the profit at every possible cut-off"):
        pf = go.Figure()
        pf.add_trace(go.Scatter(x=curve["Threshold"] * 100, y=curve["Net Profit"], mode="lines",
                                line=dict(color="#172033", width=3),
                                hovertemplate="Contact if risk ≥ %{x:.0f}%<br>Profit RM %{y:,.0f}<extra></extra>"))
        pf.add_hline(y=0, line_color="#6b7280", line_width=1)
        pf.add_vline(x=best_t * 100, line_color="#0f8b8d", line_dash="dash",
                     annotation_text=f"Recommended {best_t * 100:.0f}%", annotation_font_color="#0f8b8d")
        if not same:
            pf.add_vline(x=threshold * 100, line_color="#c98a12", line_dash="dot",
                         annotation_text=f"Current {threshold * 100:.0f}%", annotation_font_color="#c98a12",
                         annotation_position="bottom right")
        pf.update_layout(**PLOTLY_LAYOUT, height=320, showlegend=False,
                         xaxis_title="Contact customers with a churn risk of at least … (%)", yaxis_title="Profit (RM)")
        st.plotly_chart(pf, use_container_width=True, key="plan_curve")
        st.caption("A low cut-off contacts many customers, so money is wasted on customers who would have stayed. "
                   "A high cut-off contacts few, so many churners are missed. The best point is in between.")
    with st.expander("How is this calculated?"):
        wasted = n_contact - int(best["Churners Reached"])
        st.markdown(f"""
- The planner replays the **test month**, where it is known which customers really left.
- Every contacted customer costs **RM {cost:,.2f}**.
- Of the {n_contact:,} customers contacted, **{int(best['Churners Reached']):,}** were really about to leave;
  the other {wasted:,} would have stayed anyway, so their offer is wasted.
- The offer keeps **{success_pct}%** of those who were about to leave: {best['Expected Customers Saved']:,.0f} customers,
  worth RM {best['Retained Value']:,.0f}.
- **Profit = money kept − campaign cost.** The planner tries every cut-off from 5% to 95% and picks the highest profit.

These are estimates based on past data, not guarantees.""")


# ─────────────────────────────────────────────────────────────────────────────
# TAB — Model Health (one view at a time)
# ─────────────────────────────────────────────────────────────────────────────
def _roc_points(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    return fpr, tpr


def tab_model_health(df: pd.DataFrame, models: dict, threshold: float):
    st.markdown(STEP_CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero-header"><div class="hero-title">Model Health</div>'
                '<div class="hero-subtitle">How well does the churn model work, and how does it compare with the '
                'alternatives?</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    results = load_results()
    if results is None:
        st.warning("model_results.csv not found. Run the notebook (Step 13) to generate it.")
        return
    results = results.sort_values("ROC-AUC", ascending=False)
    robust = pd.read_csv(ROBUSTNESS_CSV, index_col=0) if os.path.exists(ROBUSTNESS_CSV) else None
    boot = pd.read_csv(BOOTSTRAP_CSV, index_col=0) if os.path.exists(BOOTSTRAP_CSV) else None
    has_y = "target_churn" in df.columns
    y_true = df["target_churn"].values if has_y else None

    view = st.segmented_control("View", ["Inspect one model", "Compare all models", "What drives the predictions"],
                                default="Inspect one model", key="mh_view", label_visibility="collapsed") \
        or "Inspect one model"

    # ── View 1: one model ──
    if view == "Inspect one model":
        names = list(results.index)
        label = {n: (f"{n}  (deployed)" if n == DEPLOYED_NAME else n) for n in names}
        name = st.selectbox("Choose a model", names, index=names.index(DEPLOYED_NAME) if DEPLOYED_NAME in names else 0,
                            format_func=lambda n: label[n], key="mh_model")
        r = results.loc[name]
        live = has_y and name in models
        if live:
            from sklearn.metrics import confusion_matrix as _cm, roc_auc_score as _auc
            probs = score_customers(models[name], name)
            tn, fp, fn, tp = _cm(y_true, (probs >= threshold).astype(int)).ravel()
            t_used, auc = threshold, _auc(y_true, probs)
        else:
            tn, fp, fn, tp = int(r["TN"]), int(r["FP"]), int(r["FN"]), int(r["TP"])
            t_used, auc, probs = 0.50, float(r["ROC-AUC"]), None
        n = tn + fp + fn + tp
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        acc = (tp + tn) / n
        st.caption(f"Results on the test month ({n:,} customers) at a cut-off of {t_used * 100:.0f}%."
                   + ("" if live else " This model is not loaded in the dashboard, so the cut-off is fixed at 50%."))

        k = st.columns(5)
        mini_kpi(k[0], "ROC-AUC", f"{auc:.3f}", "How well it ranks risky customers (1.0 = perfect)", "var(--accent-amber)")
        mini_kpi(k[1], "Precision", f"{prec * 100:.1f}%", "Flagged customers who really left", "var(--accent-blue)")
        mini_kpi(k[2], "Recall", f"{rec * 100:.1f}%", "Leavers the model caught", "var(--accent-green)")
        mini_kpi(k[3], "F1-score", f"{f1 * 100:.1f}%", "Balance of precision and recall")
        mini_kpi(k[4], "Accuracy", f"{acc * 100:.1f}%", "All correct predictions")

        st.write("")
        a, b = st.columns([1, 1.15])
        with a:
            st.markdown("**Predictions vs what really happened**")
            st.plotly_chart(confusion_matrix_fig(tn, fp, fn, tp, ""), use_container_width=True, key="mh_cm")
            st.markdown(f'<div class="plain-note">Of the <b>{tp + fp:,}</b> customers flagged as at risk, '
                        f'<b>{tp:,}</b> really left. The model missed <b>{fn:,}</b> leavers and raised '
                        f'<b>{fp:,}</b> false alarms.</div>', unsafe_allow_html=True)
        with b:
            if live:
                chart = st.selectbox("Chart", ["Risk scores of leavers vs stayers", "ROC curve"], key="mh_chart")
                fig = go.Figure()
                if chart == "ROC curve":
                    fpr, tpr = _roc_points(y_true, probs)
                    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color="#172033", width=3),
                                             name=f"{name} (AUC {auc:.3f})"))
                    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#6b7280", dash="dash"),
                                             name="Random guess"))
                    fig.update_layout(**PLOTLY_LAYOUT, height=330, xaxis_title="False alarm rate",
                                      yaxis_title="Leavers caught (recall)",
                                      legend=dict(orientation="h", y=-0.25, font=dict(color="#374151", size=12)))
                    note = "The further the curve bends towards the top-left corner, the better the model."
                else:
                    fig.add_trace(go.Histogram(x=probs[y_true == 0] * 100, name="Really stayed",
                                               marker_color="rgba(15,139,141,0.6)", xbins=dict(size=2.5)))
                    fig.add_trace(go.Histogram(x=probs[y_true == 1] * 100, name="Really left",
                                               marker_color="rgba(214,69,80,0.6)", xbins=dict(size=2.5)))
                    fig.add_vline(x=threshold * 100, line_color="#c98a12", line_width=1.5,
                                  annotation_text=f"Cut-off {threshold * 100:.0f}%", annotation_font_color="#c98a12")
                    fig.update_layout(**PLOTLY_LAYOUT, barmode="overlay", height=330,
                                      xaxis_title="Predicted churn risk (%)", yaxis_title="Customers",
                                      legend=dict(orientation="h", y=-0.25, font=dict(color="#374151", size=12)))
                    note = ("A good model gives leavers (red) high scores and stayers (green) low scores. "
                            "Move the cut-off in the sidebar to see the trade-off.")
                st.plotly_chart(fig, use_container_width=True, key="mh_chart_fig")
                st.markdown(f'<div class="plain-note">{note}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="mini-kpi"><div class="lbl">Chart not available</div><div class="hint">'
                            'Risk-score charts are shown for the models loaded in the dashboard: '
                            + ", ".join(models) + '.</div></div>', unsafe_allow_html=True)

        st.markdown("**Is this result reliable?**")
        rows = []
        if robust is not None and name in robust.index:
            rr_ = robust.loc[name]
            rows.append(["Tested on a second month", f"ROC-AUC {rr_.iloc[1]:.3f} (rank {int(rr_.iloc[3])} of {len(robust)})",
                         "A similar score on another month means the result is not a one-off."])
        if boot is not None and name in boot.index:
            bb = boot.loc[name]
            rows.append(["95% confidence interval", f"{bb['95% CI low']:.3f} to {bb['95% CI high']:.3f}",
                         "The likely range of the true ROC-AUC."])
            if name != DEPLOYED_NAME:
                sig = str(bb["Significant?"]).lower() == "yes"
                rows.append([f"Different from {DEPLOYED_NAME}?",
                             ("Yes, " if sig else "No, ") + f"by {bb.iloc[3]:+.4f}",
                             "Yes means the gap is real, not chance." if sig else "The gap could be due to chance."])
        if rows:
            st.dataframe(pd.DataFrame(rows, columns=["Check", "Result", "What it means"]),
                         hide_index=True, use_container_width=True)

    # ── View 2: compare models ──
    elif view == "Compare all models":
        what = st.selectbox("Comparison", ["Ranking table", "Metrics chart", "ROC curves",
                                           "Robustness: two test months", "Statistical significance"], key="mh_compare")
        bdf = results.reset_index().rename(columns={results.index.name or "index": "Model"})
        if what == "Ranking table":
            cols = [c for c in ["Rank", "Model", "Group", "ROC-AUC", "Precision", "Recall", "F1-Score", "Accuracy"] if c in bdf]
            st.dataframe(bdf[cols].style.apply(lambda row: ["font-weight:700; background-color:rgba(15,139,141,.15)"
                                                            if row["Model"] == DEPLOYED_NAME else "" for _ in row], axis=1)
                         .format({c: "{:.3f}" for c in ["ROC-AUC", "Precision", "Recall", "F1-Score", "Accuracy"] if c in bdf}),
                         hide_index=True, use_container_width=True)
            st.caption("Ranked by ROC-AUC. Precision, recall, F1 and accuracy are at a 50% cut-off. The highlighted row "
                       "is the deployed model. About 63% of test customers churned, so predicting 'churn' for everyone "
                       "would already give 63% accuracy.")
        elif what == "Metrics chart":
            metric = st.selectbox("Metric", ["ROC-AUC", "Precision", "Recall", "F1-Score", "Accuracy"], key="mh_metric")
            s = bdf.sort_values(metric)
            fig = go.Figure(go.Bar(x=s[metric], y=s["Model"], orientation="h",
                                   marker_color=["#0f8b8d" if m == DEPLOYED_NAME else "#172033" for m in s["Model"]],
                                   text=s[metric].map(lambda v: f"{v:.3f}"), textposition="outside"))
            lo = max(0.0, float(s[metric].min()) - 0.05)
            fig.update_layout(**PLOTLY_LAYOUT, height=60 + 42 * len(s), xaxis=dict(range=[lo, 1.0], title=metric))
            st.plotly_chart(fig, use_container_width=True, key="mh_metric_fig")
            st.caption("Green = deployed model.")
        elif what == "ROC curves":
            if not has_y:
                st.info("Needs the known outcomes of the test month.")
            else:
                fig = go.Figure()
                palette = ["#0f8b8d", "#172033", "#c98a12", "#4c5c96"]
                from sklearn.metrics import roc_auc_score as _auc
                for i, (nm, m) in enumerate(models.items()):
                    p = score_customers(m, nm)
                    fpr, tpr = _roc_points(y_true, p)
                    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nm} (AUC {_auc(y_true, p):.3f})",
                                             line=dict(color=palette[i % 4], width=3 if nm == DEPLOYED_NAME else 2)))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                                         line=dict(color="#6b7280", dash="dash")))
                fig.update_layout(**PLOTLY_LAYOUT, height=420, xaxis_title="False alarm rate",
                                  yaxis_title="Leavers caught (recall)", legend=dict(orientation="h", y=-0.2, font=dict(color="#374151", size=12)))
                st.plotly_chart(fig, use_container_width=True, key="mh_roc_all")
                st.caption("Models loaded in the dashboard. The curves almost overlap: the ensembles rank customers "
                           "about equally well.")
        elif what == "Robustness: two test months":
            if robust is None:
                st.info("robustness_check.csv not found.")
            else:
                rb = robust.sort_values(robust.columns[0])
                fig = go.Figure()
                fig.add_trace(go.Bar(y=rb.index, x=rb.iloc[:, 0], orientation="h", name="Test month 1 (newest)",
                                     marker_color="#6b7280"))
                fig.add_trace(go.Bar(y=rb.index, x=rb.iloc[:, 1], orientation="h", name="Test month 2",
                                     marker_color="#172033"))
                fig.update_layout(**PLOTLY_LAYOUT, barmode="group", height=80 + 50 * len(rb),
                                  xaxis=dict(range=[0.75, 0.93], title="ROC-AUC"), legend=dict(orientation="h", y=-0.12, font=dict(color="#374151", size=12)))
                st.plotly_chart(fig, use_container_width=True, key="mh_robust")
                st.caption("Each model was trained again on older months and tested on a second month. LightGBM ranked "
                           "first both times, so the result is not a one-month accident.")
        else:
            if boot is None:
                st.info("bootstrap_ci.csv not found.")
            else:
                ci = boot.sort_values("ROC-AUC")
                fig = go.Figure(go.Scatter(
                    x=ci["ROC-AUC"], y=ci.index, mode="markers",
                    marker=dict(size=11, color=["#0f8b8d" if m == DEPLOYED_NAME else "#172033" for m in ci.index]),
                    error_x=dict(type="data", symmetric=False, array=ci["95% CI high"] - ci["ROC-AUC"],
                                 arrayminus=ci["ROC-AUC"] - ci["95% CI low"], color="#4b5563"),
                    hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
                fig.update_layout(**PLOTLY_LAYOUT, height=60 + 42 * len(ci), xaxis_title="ROC-AUC with 95% confidence interval")
                st.plotly_chart(fig, use_container_width=True, key="mh_ci")
                tbl = boot[["ROC-AUC", boot.columns[3], "Significant?"]].rename(
                    columns={boot.columns[3]: f"Difference vs {DEPLOYED_NAME}", "Significant?": "Real difference?"})
                st.dataframe(tbl, use_container_width=True)
                st.caption("Paired bootstrap: the test customers were resampled 1,000 times and every model was scored on "
                           "the same resamples. 'Real difference? yes' means the gap to LightGBM is unlikely to be chance.")

    # ── View 3: SHAP ──
    else:
        which = st.selectbox("Chart", ["Most important factors", "Direction of each factor"], key="mh_shap")
        path = os.path.join(BASE_DIR, "shap_bar_plot.png" if which == "Most important factors" else "shap_dot_plot.png")
        c1, c2 = st.columns([1.3, 1])
        if os.path.exists(path):
            c1.image(path, use_container_width=True)
        c2.markdown("**How to read it**")
        c2.markdown('<div class="plain-note">' + (
            "Longer bars mean the factor changes the predicted risk more, on average, across customers."
            if which == "Most important factors" else
            "Each dot is a customer. Red = high value, blue = low value. Dots to the right raise the churn risk; "
            "dots to the left lower it.") + '</div>', unsafe_allow_html=True)
        summary = load_shap_summary()
        if summary is not None:
            c2.markdown("**Top three factors**")
            for i, (feat, r) in enumerate(summary.head(3).iterrows(), 1):
                corr = float(r["direction_corr"])
                effect = ("higher values raise the risk" if corr > 0.1 else
                          "higher values lower the risk" if corr < -0.1 else "the effect is mixed")
                c2.markdown(f'<div class="plain-note">{i}. <b>{feat}</b>: {effect}.</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB — Batch Scoring (upload new customers)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_imputer():
    if os.path.exists(IMPUTER_PATH):
        try:
            return joblib.load(IMPUTER_PATH)
        except Exception:
            return None
    return None


def tab_batch(df: pd.DataFrame, model, threshold: float, explain_model=None):
    st.markdown('<div class="hero-header"><div class="hero-title">Batch Scoring</div><div class="hero-subtitle">Upload a customer file and get churn risk, reasons and recommended actions</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    feature_cols = [c for c in df.columns if c != "target_churn"]
    st.markdown(f'<p style="color:#4b5563;font-size:14.5px;">The file must be a CSV with the model\'s '
                f'<b>{len(feature_cols)} feature columns</b> (extra columns are ignored). Add a '
                f'<code>customer_id</code> column to keep your own IDs. Blank values are filled with the '
                f'training medians.</p>', unsafe_allow_html=True)

    template = df[feature_cols].head(20).copy()
    template.insert(0, "customer_id", [f"DEMO-{i:03d}" for i in range(1, len(template) + 1)])
    st.download_button("⬇️ Download template / demo file (20 customers)",
                       template.to_csv(index=False).encode("utf-8"),
                       file_name="churn_scoring_template.csv", mime="text/csv", key="batch_template")

    up = st.file_uploader("Upload customer CSV", type=["csv"], key="batch_upload")
    if up is None:
        return
    try:
        raw = pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not read the file as CSV: {e}")
        return

    X, ids, missing, n_bad = bt.validate_upload(raw, feature_cols)
    if missing:
        st.error(f"The file is missing {len(missing)} required column(s): " + ", ".join(missing[:15])
                 + (" …" if len(missing) > 15 else ""))
        return
    if len(X) == 0:
        st.warning("The file has no rows.")
        return
    if n_bad:
        st.warning(f"{n_bad:,} cell(s) were not numbers and were treated as blank.")
    n_blank = int(X.isna().sum().sum())
    X = bt.impute(X, load_imputer(), df[feature_cols].median())
    if n_blank:
        st.caption(f"{n_blank:,} blank value(s) filled with training medians.")

    probs = model.predict_proba(X)[:, 1]
    contribs = tree_contribs(explain_model, X)
    shap_up = (pd.DataFrame(contribs, columns=feature_cols, index=X.index)
               if contribs is not None else None)
    ctx = rr.build_context(df[feature_cols])          # cut-offs from the reference customer base
    res = rr.recommend_all(X, probs, threshold, shap_up, ctx)
    res.insert(0, "Customer", ids.values)

    at_risk = int((probs >= threshold).sum())
    urgent = int(res["Urgency"].str.startswith("Urgent").sum())
    b1, b2, b3 = st.columns(3)
    for col, lbl, val, css in [(b1, "Customers Scored", f"{len(res):,}", "kpi-blue"),
                               (b2, "Predicted to Churn", f"{at_risk:,}", "kpi-red"),
                               (b3, "Urgent (48 hours)", f"{urgent:,}", "kpi-amber")]:
        col.markdown(f"""<div class="kpi-card"><div class="kpi-label">{lbl}</div>
        <div class="kpi-value {css}">{val}</div></div>""", unsafe_allow_html=True)

    out = res.sort_values("Churn Probability", ascending=False)
    st.dataframe(out, use_container_width=True, hide_index=True, height=420, column_config={
        "Churn Probability": st.column_config.ProgressColumn(
            "Churn Probability", format="%.2f", min_value=0.0, max_value=1.0),
        "Reason": st.column_config.TextColumn(width="large"),
        "Recommended Action": st.column_config.TextColumn(width="large"),
    })
    st.download_button("⬇️ Download scored customers (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"scored_customers_threshold_{threshold:.2f}.csv",
                       mime="text/csv", key="batch_download")


# ─────────────────────────────────────────────────────────────────────────────
# TAB — Help (plain-English guide for non-technical users)
# ─────────────────────────────────────────────────────────────────────────────
def tab_help():
    st.markdown('<div class="hero-header"><div class="hero-title">How to Use This Dashboard</div><div class="hero-subtitle">A plain-English guide for marketing and business users</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
### What this system does
It looks at each customer's recent behaviour (visits, orders, spending) and estimates the **chance that they will
stop buying next month** ("churn"). It then explains **why**, and suggests **what to do** to keep them.

### Suggested workflow
1. **📊 Executive Overview** — how many customers are at risk right now.
2. **💰 Profit Planner** — answer three questions about your offer (cost, how many churners it keeps, value of a
   kept customer). It tells you how many customers to contact; click **Use … as the threshold everywhere** to apply it.
3. **🎯 Retention Action List** — the list of customers to contact, with the reason and the recommended action.
   Filter it and download it as a CSV for your campaign tool. Click a row to preview a customer.
4. **🔎 Customer Risk Profiler** — the full explanation for one customer.
5. **📤 Batch Scoring** — upload a new customer file to score it the same way.

### Key terms
| Term | Meaning |
|---|---|
| **Churn probability** | The model's estimate (0–100%) that the customer will make no purchase next month. |
| **Decision threshold** | The cut-off above which a customer is treated as "at risk". Lower = contact more customers and catch more churners, but more wasted offers. Higher = fewer, more certain contacts. |
| **Risk tier** | High (≥ 70% or above the threshold if higher) → act within 48 hours. Medium (above threshold) → next weekly campaign. Low → no action. |
| **SHAP value** | How much one piece of behaviour pushed this customer's risk up (red) or down (green). |
| **Retention rule** | An IF-THEN rule written by a human, e.g. *IF no visits last month AND visited before THEN send a re-engagement email*. A rule only fires when SHAP confirms that this behaviour is really raising the customer's risk. |
| **Precision** | Of the customers flagged as at risk, the share who really churned. |
| **Recall** | Of the customers who really churned, the share the model flagged. |
| **ROC-AUC** | Overall ranking quality, from 0.5 (guessing) to 1.0 (perfect). This model scores about 0.88. |

### What the model learned
* **Recent visits matter most.** No visits in the last month is the strongest warning sign.
* **Recent orders protect.** Any order last month strongly lowers the risk.
* **New buyers rarely churn straight away**; established customers carry more risk when their activity drops.
* Spending amounts matter much less than visit and order frequency.

### Limitations
* The model learns from past behaviour; it cannot see outside events (a competitor's sale, delivery problems).
* The profit planner shows how the model reacts to assumptions — not guaranteed results. The email button in the Customer Profiler is a demonstration and does not send real emails.
* The model was tested on one platform's data (REES46); it should be re-trained before use on another shop.
""")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Model Health & Benchmarks
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # Load resources
    with st.spinner("Loading models and data…"):
        models = load_models()
        df = load_test_data()

    if not models:
        st.error("⚠️  No model files found. Run the notebook (Step 16b / Step 19) to create "
                 "`lightgbm_default_model.joblib` in the project directory.")
        st.info(f"Looking in: `{BASE_DIR}`")
        st.stop()

    active_model, model_name, threshold = render_sidebar(models)

    # ── Top bar ──
    st.markdown(f"""
    <div class="topbar">
      <div><div class="topbar-title">Customer retention dashboard</div>
           <div class="topbar-sub">Predict who will stop buying next month, see why, and decide who to contact.</div></div>
      <div class="chips"><span class="chip">Customers <b>{len(df):,}</b></span>
           <span class="chip">Model <b>{model_name}</b></span>
           <span class="chip">Cut-off <b>{threshold * 100:.0f}%</b></span></div>
    </div>""", unsafe_allow_html=True)

    explain_model = active_model   # the deployed model also provides the SHAP values for the rules

    tabs = st.tabs([
        "Overview",
        "Profit Planner",
        "Action List",
        "Customer Profiler",
        "Batch Scoring",
        "Model Health",
        "Help",
    ])

    with tabs[0]:
        tab_overview(df, active_model, threshold, model_name)
    with tabs[1]:
        tab_planner(df, active_model, threshold, model_name)
    with tabs[2]:
        tab_actions(df, active_model, threshold, model_name, explain_model)
    with tabs[3]:
        tab_profiler(df, active_model, threshold, model_name, explain_model)
    with tabs[4]:
        tab_batch(df, active_model, threshold, explain_model)
    with tabs[5]:
        tab_model_health(df, models, threshold)
    with tabs[6]:
        tab_help()


if __name__ == "__main__":
    main()

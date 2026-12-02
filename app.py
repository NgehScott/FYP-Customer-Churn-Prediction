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
# GLOBAL CSS — Dark glass-morphism theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Root variables ── */
:root {
    --bg-dark:        #0a0e1a;
    --bg-card:        #111827;
    --bg-card2:       #1a2235;
    --accent-blue:    #3b82f6;
    --accent-purple:  #8b5cf6;
    --accent-green:   #10b981;
    --accent-red:     #ef4444;
    --accent-amber:   #f59e0b;
    --text-primary:   #f1f5f9;
    --text-secondary: #94a3b8;
    --border:         rgba(255,255,255,0.08);
    --radius:         14px;
    --shadow:         0 8px 32px rgba(0,0,0,0.5);
}

/* ── App background ── */
.stApp { background: var(--bg-dark) !important; font-family: 'Inter', sans-serif; }
[data-testid="stAppViewContainer"] { background: var(--bg-dark); }
[data-testid="stHeader"] { background: transparent; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1424 0%, #111827 100%) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 { color: var(--text-primary) !important; }

/* ── All text ── */
html, body, [class*="css"], p, label, span { color: var(--text-primary) !important; }

/* ── KPI Metric cards ── */
.kpi-card {
    background: linear-gradient(135deg, var(--bg-card) 0%, var(--bg-card2) 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 22px 26px;
    text-align: center;
    transition: transform .2s, box-shadow .2s;
    box-shadow: var(--shadow);
}
.kpi-card:hover { transform: translateY(-3px); box-shadow: 0 16px 40px rgba(0,0,0,0.6); }
.kpi-label { font-size: 11px; font-weight: 600; letter-spacing: 1.5px; text-transform: uppercase; color: var(--text-secondary) !important; margin-bottom: 8px; }
.kpi-value { font-size: 2.4rem; font-weight: 800; line-height: 1; }
.kpi-delta { font-size: 12px; color: var(--text-secondary) !important; margin-top: 6px; }
.kpi-blue   { color: var(--accent-blue);   }
.kpi-green  { color: var(--accent-green);  }
.kpi-red    { color: var(--accent-red);    }
.kpi-amber  { color: var(--accent-amber);  }

/* ── Section headers ── */
.section-header {
    font-size: 18px; font-weight: 700; color: var(--text-primary) !important;
    border-left: 4px solid var(--accent-blue);
    padding-left: 12px; margin: 28px 0 16px;
}

/* ── Risk badge ── */
.risk-badge {
    display: inline-block;
    padding: 6px 18px; border-radius: 999px;
    font-size: 13px; font-weight: 700; letter-spacing: .5px;
    text-transform: uppercase;
}
.risk-high   { background: rgba(239,68,68,.18);  color: #ef4444 !important; border: 1px solid rgba(239,68,68,.4);  }
.risk-medium { background: rgba(245,158,11,.18); color: #f59e0b !important; border: 1px solid rgba(245,158,11,.4); }
.risk-low    { background: rgba(16,185,129,.18); color: #10b981 !important; border: 1px solid rgba(16,185,129,.4); }

/* ── Customer card ── */
.customer-card {
    background: linear-gradient(135deg, #1e2d4a 0%, #162236 100%);
    border: 1px solid rgba(59,130,246,.25);
    border-radius: var(--radius); padding: 20px 24px;
    box-shadow: 0 4px 24px rgba(59,130,246,.1);
}

/* ── Insight box ── */
.insight-box {
    background: rgba(139,92,246,.08);
    border: 1px solid rgba(139,92,246,.3);
    border-radius: var(--radius); padding: 16px 20px; margin-top: 12px;
}
.insight-title { font-size: 12px; font-weight: 700; color: #8b5cf6 !important;
                 letter-spacing: 1px; text-transform: uppercase; margin-bottom: 6px; }

/* ── Prescription box ── */
.prescription-box {
    background: rgba(16,185,129,.08);
    border: 1px solid rgba(16,185,129,.3);
    border-radius: var(--radius); padding: 16px 20px; margin-top: 12px;
}
.prescription-title { font-size: 12px; font-weight: 700; color: #10b981 !important;
                      letter-spacing: 1px; text-transform: uppercase; margin-bottom: 6px; }

/* ── Feature value pill ── */
.feat-pill {
    display: inline-block; background: rgba(59,130,246,.12);
    border: 1px solid rgba(59,130,246,.25); border-radius: 6px;
    padding: 3px 10px; font-size: 12px; font-weight: 600;
    color: #93c5fd !important; margin: 2px;
}

/* ── Divider ── */
.fancy-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,.12), transparent);
    margin: 24px 0;
}

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px; background: transparent; border-bottom: 1px solid var(--border);
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    background: transparent; border: 1px solid var(--border);
    border-radius: 10px 10px 0 0; color: var(--text-secondary) !important;
    font-weight: 500; font-size: 14px; padding: 10px 20px;
    transition: all .2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(180deg, rgba(59,130,246,.2) 0%, transparent 100%) !important;
    border-color: var(--accent-blue) !important; color: var(--accent-blue) !important;
}

/* ── Slider ── */
[data-testid="stSlider"] > div > div { background: var(--bg-card2) !important; }

/* ── Selectbox ── */
.stSelectbox > div > div {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important; border-radius: 8px !important;
}

/* ── Number input ── */
.stNumberInput > div > div > input {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important; border-radius: 8px !important;
    color: var(--text-primary) !important;
}

/* ── DataFrame ── */
[data-testid="stDataFrame"] { border-radius: var(--radius); overflow: hidden; }

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--accent-blue) !important; }

/* ── Progress bar ── */
.stProgress > div > div > div { background: linear-gradient(90deg, #3b82f6, #8b5cf6) !important; }

/* ── Tooltip icon ── */
.info-chip {
    display: inline-block; background: rgba(59,130,246,.15);
    border-radius: 999px; padding: 2px 10px;
    font-size: 11px; color: #93c5fd !important;
    font-weight: 600; margin-left: 6px; vertical-align: middle;
}

/* ── Hero header ── */
.hero-header {
    text-align: center; padding: 32px 0 8px;
}
.hero-title {
    font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 50%, #34d399 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; line-height: 1.2; margin-bottom: 8px;
}
.hero-subtitle {
    font-size: 15px; color: var(--text-secondary) !important; font-weight: 400;
}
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
    font=dict(family="Inter", color="#94a3b8"),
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
        color = "#ef4444"
    elif pct >= 40:
        color = "#f59e0b"
    else:
        color = "#10b981"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pct,
        number={"suffix": "%", "font": {"size": 44, "color": color, "family": "Inter"}},
        delta={"reference": 50, "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#10b981"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#334155",
                     "tickfont": {"color": "#64748b", "size": 11}},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40],  "color": "rgba(16,185,129,0.12)"},
                {"range": [40, 70], "color": "rgba(245,158,11,0.12)"},
                {"range": [70, 100],"color": "rgba(239,68,68,0.12)"},
            ],
            "threshold": {
                "line": {"color": "#64748b", "width": 2},
                "thickness": 0.75, "value": 50,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        height=240,
        margin=dict(l=20, r=20, t=20, b=0),
        font=dict(family="Inter"),
    )
    return fig


def plotly_shap_waterfall(shap_values_row, feature_names, feature_values, base_value, top_n=12):
    """Build a Plotly waterfall chart from a single SHAP row."""
    sv = np.array(shap_values_row)
    idx = np.argsort(np.abs(sv))[::-1][:top_n]
    vals = sv[idx]
    names = [f"{feature_names[i]}\n= {feature_values[i]:.2f}" for i in idx]
    colors = ["#ef4444" if v > 0 else "#10b981" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals[::-1],
        y=names[::-1],
        orientation="h",
        marker_color=colors[::-1],
        text=[f"{'+' if v > 0 else ''}{v:.3f}" for v in vals[::-1]],
        textposition="outside",
        textfont=dict(size=11, color="#94a3b8"),
    ))
    fig.add_vline(x=0, line_color="rgba(255,255,255,0.2)", line_width=1.5)
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"SHAP Explanation — Base: {base_value:.3f}", font=dict(size=13, color="#94a3b8"), x=0.5),
        height=400 + top_n * 6,
        xaxis_title="SHAP Value (Impact on Churn Probability)",
        yaxis=dict(tickfont=dict(size=11, color="#94a3b8")),
    )
    return fig


def confusion_matrix_fig(tn, fp, fn, tp, model_name="Model"):
    z = [[tn, fp], [fn, tp]]
    text = [[f"TN<br>{tn:,}", f"FP<br>{fp:,}"], [f"FN<br>{fn:,}", f"TP<br>{tp:,}"]]
    fig = go.Figure(go.Heatmap(
        z=z, text=text, texttemplate="%{text}",
        colorscale=[[0, "#0a1628"], [0.5, "#1e3a5f"], [1, "#3b82f6"]],
        showscale=False, textfont=dict(size=14, color="white"),
        x=["Predicted Retained", "Predicted Churned"],
        y=["Actual Retained", "Actual Churned"],
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT, height=280,
        title=dict(text=model_name, font=dict(size=13, color="#94a3b8"), x=0.5),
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
        <div style='text-align:center; padding:16px 0 24px;'>
          <div style='font-size:2.2rem;'>🛒</div>
          <div style='font-size:15px; font-weight:700; color:#f1f5f9; margin-top:4px;'>ChurnSight</div>
          <div style='font-size:11px; color:#64748b; letter-spacing:.5px;'>See who's leaving, and why</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### ⚙️ Settings")

        # The deployed model drives every tab; other models can be explored
        # in the Model Health tab (Live Threshold Explorer).
        selected_name = next(iter(models))   # load_models() puts the deployed model first
        active_model = models[selected_name]
        st.markdown(f'<div style="font-size:12px;color:#94a3b8;margin-bottom:8px;">'
                    f'Deployed model: <b style="color:#f1f5f9;">{selected_name}</b></div>',
                    unsafe_allow_html=True)

        st.session_state.setdefault("threshold", 0.50)
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.05, max_value=0.95, step=0.01, key="threshold",
            help="Lower → catch more churners (higher Recall). Higher → fewer false alarms (higher Precision).",
        )

        # Dynamic threshold impact note
        if threshold < 0.40:
            st.markdown('<span style="color:#f59e0b;font-size:12px;">⚠️ Prioritising Recall — more alerts sent</span>', unsafe_allow_html=True)
        elif threshold > 0.60:
            st.markdown('<span style="color:#10b981;font-size:12px;">✅ Prioritising Precision — fewer false alerts</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span style="color:#3b82f6;font-size:12px;">⚖️ Balanced Precision / Recall</span>', unsafe_allow_html=True)

        st.markdown("---")
        st.caption("REES46 Dataset · 21,605 customers · 112,610 monthly snapshots · "
                   "temporal hold-out (newest snapshot) · SMOTE on training set only")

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
    st.markdown('<div class="hero-header"><div class="hero-title">Executive Overview</div><div class="hero-subtitle">Portfolio-level churn intelligence across all monitored customers</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Monitored Customers</div>
        <div class="kpi-value kpi-blue">{n_total:,}</div>
        <div class="kpi-delta">Newest snapshot (untouched test set)</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Predicted Churn Rate</div>
        <div class="kpi-value kpi-red">{churn_rate}%</div>
        <div class="kpi-delta">Threshold: {threshold:.2f}</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">High-Risk Customers</div>
        <div class="kpi-value kpi-amber">{n_high_risk:,}</div>
        <div class="kpi-delta">Prob ≥ {high_cut*100:.0f}% — Urgent action</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Safe Customers</div>
        <div class="kpi-value kpi-green">{n_low_risk:,}</div>
        <div class="kpi-delta">Prob < threshold — Retained</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts row ──
    col_left, col_right = st.columns([1, 1.6])

    with col_left:
        st.markdown('<div class="section-header">Risk Distribution</div>', unsafe_allow_html=True)
        donut = go.Figure(go.Pie(
            labels=["🟢 Low Risk", "🟡 Medium Risk", "🔴 High Risk"],
            values=[n_low_risk, n_medium_risk, n_high_risk],
            hole=0.62,
            marker=dict(colors=["#10b981", "#f59e0b", "#ef4444"],
                        line=dict(color="#0a0e1a", width=3)),
            textfont=dict(size=12, color="white"),
            hovertemplate="%{label}<br><b>%{value:,}</b> customers<br>%{percent}<extra></extra>",
        ))
        donut.add_annotation(
            text=f"<b>{churn_rate}%</b><br><span style='font-size:11px'>Churn Rate</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20, color="#f1f5f9", family="Inter"),
        )
        donut.update_layout(**PLOTLY_LAYOUT, height=280, showlegend=True,
                            legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center",
                                        font=dict(size=11)))
        st.plotly_chart(donut, use_container_width=True, key="ov_donut")

    # ── Churn by activity segments ──
    with col_right:
        st.markdown('<div class="section-header">Churn Risk by Recent Activity Level</div>', unsafe_allow_html=True)
        if "session_count_month_lag0" in df.columns:
            df2 = df.copy()
            df2["__prob"] = probs
            df2["__activity"] = pd.cut(
                df2["session_count_month_lag0"],
                bins=[-1, 0, 2, 5, 10, 999],
                labels=["0 sessions", "1-2 sessions", "3-5 sessions", "6-10 sessions", "10+ sessions"],
            )
            seg = df2.groupby("__activity", observed=True)["__prob"].mean().reset_index()
            seg.columns = ["Activity Level", "Avg Churn Prob"]
            seg["Avg Churn Prob %"] = (seg["Avg Churn Prob"] * 100).round(1)

            bar_fig = go.Figure(go.Bar(
                x=seg["Activity Level"],
                y=seg["Avg Churn Prob %"],
                marker=dict(
                    color=seg["Avg Churn Prob %"],
                    colorscale=[[0, "#10b981"], [0.5, "#f59e0b"], [1, "#ef4444"]],
                    showscale=False,
                    line=dict(width=0),
                ),
                text=seg["Avg Churn Prob %"].apply(lambda v: f"{v}%"),
                textposition="outside",
                textfont=dict(size=12, color="#94a3b8"),
            ))
            bar_fig.update_layout(**PLOTLY_LAYOUT, height=300,
                                  xaxis_title="30-Day Session Count Segment",
                                  yaxis_title="Avg Churn Probability (%)")
            st.plotly_chart(bar_fig, use_container_width=True, key="ov_activity")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Customer Risk Profiler
# ─────────────────────────────────────────────────────────────────────────────
def tab_profiler(df: pd.DataFrame, model, threshold: float, model_name: str, explain_model=None):
    st.markdown('<div class="hero-header"><div class="hero-title">Customer Risk Profiler</div><div class="hero-subtitle">Individual churn diagnosis, SHAP explanation, recommended actions and what-if simulator</div></div>', unsafe_allow_html=True)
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
                f'border-bottom:1px solid rgba(255,255,255,0.05);">'
                f'<span style="font-size:13px;color:#94a3b8;">{feat}</span>'
                f'<span class="feat-pill">{val_disp}</span></div>',
                unsafe_allow_html=True,
            )

        # True label badge
        if true_label is not None:
            outcome_colors = {
                (1, 1): ("True Positive ✓", "#10b981", "Correctly identified churner"),
                (0, 0): ("True Negative ✓", "#10b981", "Correctly identified retained"),
                (1, 0): ("False Negative ✗", "#ef4444", "Missed churner — increase recall"),
                (0, 1): ("False Positive ✗", "#f59e0b", "False alarm — wasted marketing"),
            }
            outcome_key = (pred, true_label)
            label_text, label_color, label_note = outcome_colors.get(
                outcome_key, ("Unknown", "#64748b", ""))
            st.markdown(
                f'<div style="margin-top:16px;padding:12px 16px;border-radius:10px;'
                f'border:1px solid {label_color}40;background:{label_color}10;">'
                f'<span style="color:{label_color};font-weight:700;font-size:13px;">'
                f'📋 Actual Outcome: {"Churned" if true_label else "Retained"} → {label_text}</span>'
                f'<div style="color:#64748b;font-size:11px;margin-top:4px;">{label_note}</div></div>',
                unsafe_allow_html=True,
            )

    # ── SHAP Explanation ──
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">🔍 Explainable AI — Why is this customer at risk?</div>', unsafe_allow_html=True)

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
                  <b style="color:#a78bfa;">{top_risk_feat}</b> = {row[top_risk_feat]:.3f}<br>
                  <span style="font-size:12px;color:#94a3b8;">This feature is pushing this customer's churn
                  probability <b style='color:#ef4444;'>upward</b> by {shap_row[top_pos_idx]:.3f} logit units.</span>
                </div>""", unsafe_allow_html=True)
            with ic2:
                st.markdown(f"""
                <div class="prescription-box">
                  <div class="prescription-title">🛡️ Top Protective Factor</div>
                  <b style="color:#34d399;">{top_prot_feat}</b> = {row[top_prot_feat]:.3f}<br>
                  <span style="font-size:12px;color:#94a3b8;">This feature is counteracting churn risk,
                  <b style='color:#10b981;'>reducing</b> probability by {abs(shap_row[top_neg_idx]):.3f} logit units.</span>
                </div>""", unsafe_allow_html=True)

        except Exception as e:
            st.warning(f"SHAP computation skipped: {e}")

    # ── Recommended retention actions (rule engine) ──
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">💡 Recommended Retention Actions</div>', unsafe_allow_html=True)
    shap_all = shap_matrix(explain_model)
    shap_cust = shap_all.loc[idx] if shap_all is not None else None
    ctx = rr.build_context(df[feature_cols])
    recs = rr.recommend_one(row, prob, threshold, shap_cust, ctx)
    if prob < threshold:
        st.markdown(
            f'<div class="prescription-box"><div class="prescription-title">✅ No action needed</div>'
            f'<span style="font-size:13px;color:#94a3b8;">Churn probability {prob*100:.1f}% is below the '
            f'decision threshold ({threshold:.2f}). Keep monitoring — no retention budget required.</span></div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            f'<p style="color:#64748b;font-size:13px;">Urgency: <b style="color:#f1f5f9;">'
            f'{rr.urgency(prob, threshold)}</b> · {len(recs)} rule(s) matched, strongest SHAP evidence first.</p>',
            unsafe_allow_html=True)
        for rank, rec in enumerate(recs, 1):
            evidence = (f" · SHAP evidence +{rec['evidence']:.3f}" if rec.get("evidence") is not None else "")
            primary = " (PRIMARY)" if rank == 1 else ""
            st.markdown(f"""
            <div class="insight-box" style="margin-bottom:10px;">
              <div class="insight-title">{rank}. {rec['name']}{primary} <span class="info-chip">{rec['id']}</span></div>
              <div style="font-size:13px;color:#f1f5f9;margin:4px 0;">➡️ <b>{rec['action']}</b></div>
              <div style="font-size:12px;color:#94a3b8;">Why: {rec['reason']}{evidence}</div>
              <div style="font-size:12px;color:#64748b;margin-top:4px;">Channel: {rec['channel']} · Cost: {rec['cost']}</div>
            </div>""", unsafe_allow_html=True)

    # ── What-If Simulator (simplified) ──
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">🎮 What-If Simulator</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b;font-size:13px;">See how the model\'s risk changes if the customer\'s '
                'recent activity changes — for example, after the recommended action works.</p>',
                unsafe_allow_html=True)

    cur_visits = float(row["session_count_month_lag0"])
    cur_orders = float(row["purchase_count_month_lag0"])

    # Behaviour change each rule's action aims for
    preset = None
    top_rule = recs[0]["id"] if (prob >= threshold and recs) else None
    if top_rule in ("R1", "R2", "R7"):
        target = max(2.0, round(float(row["session_count_month_lag1"]) or float(row["session_count_month_ma3"])))
        preset = (target, cur_orders, f"customer returns with {target:.0f} visit(s) last month")
    elif top_rule in ("R3", "R4"):
        preset = (cur_visits, max(1.0, cur_orders), "customer places 1 order")
    elif top_rule == "R5":
        target = max(cur_visits, round(float(row["session_count_month_ma3"])))
        preset = (target, cur_orders, f"visits recover to the 3-month average ({target:.0f})")
    elif top_rule == "R6":
        target = max(cur_orders, round(float(row["purchase_count_month_ma3"])))
        preset = (cur_visits, target, f"orders recover to the 3-month average ({target:.0f})")

    options = (["Recommended action works"] if preset else []) + ["Custom"]
    scenario = st.radio("Scenario", options, horizontal=True, key=f"sim_mode_{idx}")
    if scenario == "Recommended action works":
        new_visits, new_orders, desc = preset
        st.caption(f"Simulating: **{recs[0]['name']}** → {desc}.")
    else:
        w1, w2 = st.columns(2)
        new_visits = w1.number_input("Visits last month", min_value=0.0, value=cur_visits,
                                     step=1.0, key=f"sim_visits_{idx}")
        new_orders = w2.number_input("Orders last month", min_value=0.0, value=cur_orders,
                                     step=1.0, key=f"sim_orders_{idx}")

    # Apply the change and keep the 3-month averages consistent (approximation)
    sim_row = row.copy()
    for feat, ma, new in [("session_count_month_lag0", "session_count_month_ma3", new_visits),
                          ("purchase_count_month_lag0", "purchase_count_month_ma3", new_orders)]:
        delta = new - float(row[feat])
        sim_row[feat] = new
        sim_row[ma] = max(0.0, float(row[ma]) + delta / 3)

    X_sim = sim_row.values.reshape(1, -1)
    sim_prob = float(model.predict_proba(X_sim)[0, 1])
    sim_tier, sim_css, sim_emoji = risk_tier(sim_prob, threshold)
    delta_prob = sim_prob - prob
    delta_color = "#ef4444" if delta_prob > 0 else "#10b981"
    delta_sign  = "+" if delta_prob > 0 else ""

    sc1, sc2, sc3 = st.columns([1, 1, 2])
    with sc1:
        st.markdown(f"""<div class="kpi-card">
        <div class="kpi-label">Original Risk</div>
        <div class="kpi-value kpi-red">{prob*100:.1f}%</div>
        </div>""", unsafe_allow_html=True)
    with sc2:
        st.markdown(f"""<div class="kpi-card">
        <div class="kpi-label">Simulated Risk</div>
        <div class="kpi-value" style="color:{delta_color};">{sim_prob*100:.1f}%</div>
        </div>""", unsafe_allow_html=True)
    with sc3:
        rescued = sim_tier != tier and "High" in tier and "High" not in sim_tier
        rescued_text = "🎉 Customer Rescued! Risk tier improved." if rescued else ""
        st.markdown(f"""<div class="kpi-card" style="text-align:left;">
        <div class="kpi-label">Intervention Impact</div>
        <div style="font-size:1.6rem;font-weight:800;color:{delta_color};">
            {delta_sign}{delta_prob*100:.1f}%
        </div>
        <div style="margin-top:8px;">
            <span class="risk-badge {sim_css}">{sim_emoji} {sim_tier}</span>
        </div>
        <div style="font-size:13px;color:#10b981;margin-top:8px;">{rescued_text}</div>
        </div>""", unsafe_allow_html=True)
    st.caption("This shows how the model reacts to the change — not proof that a campaign will "
               "produce it. The 3-month averages are adjusted approximately to stay consistent.")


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
        for u, color in [("Urgent", "#ef4444"), ("Planned", "#f59e0b")]:
            if u in seg.columns:
                seg_fig.add_trace(go.Bar(y=seg.index, x=seg[u], name=u, orientation="h",
                                         marker_color=color, text=seg[u], textposition="inside"))
        seg_fig.update_layout(**PLOTLY_LAYOUT, barmode="stack", height=320,
                              xaxis_title="Customers", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(seg_fig, use_container_width=True, key="act_segments")

    # ── Filters ──
    st.markdown('<div class="section-header">🎯 Action List</div>', unsafe_allow_html=True)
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
          <div style="font-size:13px;color:#f1f5f9;margin:4px 0;">➡️ <b>{r['Recommended Action']}</b></div>
          <div style="font-size:12px;color:#94a3b8;">Segment: {r['Segment']} · Why: {r['Reason']}</div>
          <div style="font-size:12px;color:#94a3b8;">Top SHAP risk drivers: {drivers}</div>
          <div style="font-size:12px;color:#64748b;margin-top:4px;">Channel: {r['Channel']} · Cost: {r['Cost Level']}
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
        st.markdown('<div class="section-header">🧭 What Drives Each Group?</div>', unsafe_allow_html=True)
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
            colorscale=[[0, "#10b981"], [0.5, "#1e293b"], [1, "#ef4444"]], zmid=0,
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
def tab_planner(df: pd.DataFrame, model, threshold: float, model_name: str):
    st.markdown('<div class="hero-header"><div class="hero-title">Campaign Profit Planner</div><div class="hero-subtitle">How many customers should we contact to make the most money?</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    if "target_churn" not in df.columns:
        st.info("The planner needs the known outcomes of the test month (target_churn).")
        return

    st.markdown('<p style="color:#94a3b8;font-size:14px;">Answer three questions about your retention offer. '
                'The planner tries every possible cut-off and tells you how many customers to contact.</p>',
                unsafe_allow_html=True)

    # ── Three simple questions ──
    q1, q2, q3 = st.columns(3)
    cost = q1.number_input("1️⃣ How much does one offer cost? (RM)", min_value=0.0, value=10.0, step=1.0,
                           help="Voucher, discount, SMS/email and staff time for one customer.")
    stay_out_of_10 = q2.slider("2️⃣ Out of 10 churners you contact, how many will stay?", 0, 10, 2,
                               help="Your expected success rate. 2 out of 10 = 20%.")
    value_each = q3.number_input("3️⃣ How much is one kept customer worth? (RM)", min_value=0.0, value=100.0, step=10.0,
                                 help="Profit you keep when a customer who was about to leave stays.")
    success = stay_out_of_10 / 10

    with st.expander("⚙️ Advanced options"):
        use_own_value = st.checkbox("Use each customer's own value from the data instead of one fixed amount",
                                    value=False, key="plan_own_value",
                                    help="Uses each customer's 3-month average customer value (customer_value_month_ma3).")
        rate = st.number_input("Conversion rate: 1 dataset money unit = ? RM", min_value=0.0,
                               value=USD_TO_MYR, step=0.01, key="plan_rate",
                               help="The dataset's money values are assumed to be in US dollars. "
                                    "Update this to the current USD → MYR rate, or set 1.0 to keep the dataset's own units.")
        st.caption("Only used when each customer's own value is selected.")
    values = (df["customer_value_month_ma3"].clip(lower=0).values * rate if use_own_value
              else np.full(len(df), value_each))

    probs = score_customers(model, model_name)
    y_true = df["target_churn"].values
    curve = bt.profit_curve(probs, y_true, values, cost, success)
    best = curve.loc[curve["Net Profit"].idxmax()]
    current = bt.profit_at(probs, y_true, values, cost, success, threshold)

    # ── The answer ──
    best_t = float(best["Threshold"])
    if best["Net Profit"] <= 0:
        st.markdown(f"""<div class="insight-box" style="border-color:#ef4444;">
          <div class="insight-title" style="color:#ef4444 !important;">❌ Not worth running</div>
          <div style="font-size:15px;color:#f1f5f9;">With these numbers, every option loses money — the offer costs more than
          the customers it is expected to keep. Make the offer cheaper, or increase its success rate.</div>
        </div>""", unsafe_allow_html=True)
        return

    gain_vs_now = best["Net Profit"] - current["Net Profit"]
    compare = ("This is the threshold you are already using." if abs(best_t - threshold) < 0.005 else
               f"That is <b>RM {gain_vs_now:,.0f} more</b> than your current threshold ({threshold:.2f}).")
    st.markdown(f"""<div class="prescription-box">
      <div class="prescription-title">✅ Recommendation</div>
      <div style="font-size:16px;color:#f1f5f9;line-height:1.6;">
        Contact the <b>{int(best['Customers Contacted']):,} customers</b> whose churn risk is above
        <b>{best_t*100:.0f}%</b>.<br>Expected profit: <b>RM {best['Net Profit']:,.0f}</b>. {compare}
      </div>
    </div>""", unsafe_allow_html=True)

    def _apply():
        st.session_state["threshold"] = best_t
    st.button(f"Use {best_t:.2f} as the threshold everywhere", on_click=_apply,
              disabled=abs(best_t - threshold) < 0.005, key="plan_apply")

    # ── Simple breakdown ──
    st.markdown('<div class="section-header">How the profit is worked out</div>', unsafe_allow_html=True)
    wasted = int(best["Customers Contacted"] - best["Churners Reached"])
    breakdown = pd.DataFrame({
        "Step": ["Customers contacted",
                 "…of whom would really have left",
                 "Money spent on offers",
                 "Customers kept by the offer",
                 "Money kept",
                 "Profit"],
        "Number": [f"{int(best['Customers Contacted']):,}",
                   f"{int(best['Churners Reached']):,}  (the other {wasted:,} would have stayed anyway)",
                   f"− RM {best['Campaign Cost']:,.0f}  ({int(best['Customers Contacted']):,} × RM {cost:,.2f})",
                   f"{best['Expected Customers Saved']:,.0f}  ({stay_out_of_10} out of every 10 who would have left)",
                   f"+ RM {best['Retained Value']:,.0f}",
                   f"= RM {best['Net Profit']:,.0f}"],
    })
    st.dataframe(breakdown, hide_index=True, use_container_width=True)

    # ── Profit curve ──
    st.markdown('<div class="section-header">Profit at every threshold</div>', unsafe_allow_html=True)
    pf = go.Figure()
    pf.add_trace(go.Scatter(x=curve["Threshold"], y=curve["Net Profit"], mode="lines",
                            line=dict(color="#3b82f6", width=3),
                            hovertemplate="Contact if risk ≥ %{x:.2f}<br>Profit RM %{y:,.0f}<extra></extra>"))
    pf.add_hline(y=0, line_color="#64748b", line_width=1)
    pf.add_vline(x=best_t, line_color="#10b981", line_dash="dash",
                 annotation_text=f"Best {best_t:.2f}", annotation_font_color="#10b981")
    pf.add_vline(x=threshold, line_color="#f59e0b", line_dash="dot",
                 annotation_text=f"Current {threshold:.2f}", annotation_font_color="#f59e0b",
                 annotation_position="bottom right")
    pf.update_layout(**PLOTLY_LAYOUT, height=320, showlegend=False,
                     xaxis_title="Threshold (left = contact more customers, right = contact fewer)",
                     yaxis_title="Profit (RM)")
    st.plotly_chart(pf, use_container_width=True, key="plan_curve")
    st.caption("Too far left: offers are wasted on customers who would have stayed. Too far right: churners are "
               "missed. The best point is in between. Figures replay the test month, where the real outcomes are "
               "known; they are estimates, not guarantees.")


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
    st.markdown(f'<p style="color:#94a3b8;font-size:13px;">The file must be a CSV with the model\'s '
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
* The what-if simulator and the profit planner show how the model reacts to assumptions — not guaranteed results.
* The model was tested on one platform's data (REES46); it should be re-trained before use on another shop.
""")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Model Health & Benchmarks
# ─────────────────────────────────────────────────────────────────────────────
def tab_model_health(df: pd.DataFrame, models: dict, threshold: float):
    st.markdown('<div class="hero-header"><div class="hero-title">Model Health & Diagnostics</div><div class="hero-subtitle">Live threshold explorer, benchmarking results, confusion matrices and SHAP global insights</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ── Live threshold explorer (uses the real churn labels — evaluation only) ──
    st.markdown('<div class="section-header">🔬 Live Threshold Explorer — Actual vs Predicted</div>', unsafe_allow_html=True)
    st.caption("Uses the known outcomes of the test month, so it is an evaluation view. "
               "Change the Decision Threshold in the sidebar to see the precision / recall trade-off.")
    names = list(models.keys())
    exp_name = st.selectbox("Model to inspect", names,
                            index=0,
                            key="mh_model")
    if "target_churn" in df.columns:
        from sklearn.metrics import confusion_matrix as _cm, roc_auc_score as _auc
        y_true = df["target_churn"].values
        probs = score_customers(models[exp_name], exp_name)
        preds = (probs >= threshold).astype(int)
        tn, fp, fn, tp = _cm(y_true, preds).ravel()
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0

        e1, e2 = st.columns([1, 1.3])
        with e1:
            st.plotly_chart(confusion_matrix_fig(tn, fp, fn, tp, f"{exp_name} @ {threshold:.2f}"),
                            use_container_width=True, key="mh_live_cm")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Precision", f"{prec*100:.1f}%")
            m2.metric("Recall", f"{rec*100:.1f}%")
            m3.metric("F1", f"{f1*100:.1f}%")
            m4.metric("ROC-AUC", f"{_auc(y_true, probs):.3f}")
        with e2:
            hist_fig = go.Figure()
            hist_fig.add_trace(go.Histogram(x=probs[y_true == 0], name="Actually retained",
                                            marker_color="rgba(16,185,129,0.6)", xbins=dict(size=0.025)))
            hist_fig.add_trace(go.Histogram(x=probs[y_true == 1], name="Actually churned",
                                            marker_color="rgba(239,68,68,0.6)", xbins=dict(size=0.025)))
            hist_fig.add_vline(x=threshold, line_color="#f59e0b", line_width=1.5,
                               annotation_text=f"Threshold {threshold:.2f}",
                               annotation_font_color="#f59e0b", annotation_font_size=11)
            hist_fig.update_layout(**PLOTLY_LAYOUT, barmode="overlay", height=340,
                                   xaxis_title="Predicted churn probability", yaxis_title="Customers",
                                   legend=dict(orientation="h", y=-0.2, font=dict(size=11)))
            st.plotly_chart(hist_fig, use_container_width=True, key="mh_live_hist")

    # ── Benchmark table ──
    st.markdown('<div class="section-header">Model Performance Comparison (Test Set)</div>', unsafe_allow_html=True)
    results = load_results()
    if results is None:
        st.warning("model_results.csv not found — run the notebook (Step 13) to generate it.")
        return
    results = results.sort_values("ROC-AUC", ascending=False)
    bdf = results.reset_index().rename(columns={results.index.name or "index": "Model"})
    table_cols = [c for c in ["Rank", "Model", "Group", "ROC-AUC", "F1-Score", "Precision",
                              "Recall", "Accuracy"] if c in bdf.columns]
    st.dataframe(bdf[table_cols], use_container_width=True, hide_index=True)
    st.caption("Ranked by ROC-AUC, which does not depend on the decision threshold. "
               "Precision, Recall, F1 and Accuracy are at threshold 0.50. "
               "The test set is ~63% churn, so predicting 'churn' for everyone already gives ~63% accuracy.")

    metric_colors = [("Precision", "#3b82f6"), ("Recall", "#10b981"),
                     ("F1-Score", "#a78bfa"), ("ROC-AUC", "#f59e0b")]
    metric_colors = [(m, c) for m, c in metric_colors if m in bdf.columns]
    y_min = max(0.0, float(bdf[[m for m, _ in metric_colors]].min().min()) - 0.1)

    fig_bm = go.Figure()
    for metric, color in metric_colors:
        fig_bm.add_trace(go.Bar(
            x=bdf["Model"], y=bdf[metric], name=metric,
            marker_color=color, text=bdf[metric].round(3), textposition="outside",
            textfont=dict(size=11),
        ))
    fig_bm.update_layout(
        **PLOTLY_LAYOUT, barmode="group", height=340,
        yaxis=dict(range=[y_min, 1.0], gridcolor="rgba(255,255,255,0.05)"),
        xaxis=dict(tickangle=-20),
        legend=dict(orientation="h", y=-0.2, font=dict(size=12)),
    )
    st.plotly_chart(fig_bm, use_container_width=True, key="mh_bench")

    # ── Confusion matrices ──
    st.markdown('<div class="section-header">Confusion Matrices</div>', unsafe_allow_html=True)
    per_row = 4
    for start in range(0, len(bdf), per_row):
        row_cols = st.columns(per_row)
        for j, (_, r) in enumerate(bdf.iloc[start:start + per_row].iterrows()):
            row_cols[j].plotly_chart(
                confusion_matrix_fig(int(r["TN"]), int(r["FP"]), int(r["FN"]), int(r["TP"]), r["Model"]),
                use_container_width=True, key=f"mh_cm_{start + j}")

    # ── ROC curves + robustness check (from the notebook) ──
    roc_path = os.path.join(BASE_DIR, "roc_curves.png")
    has_robust = os.path.exists(ROBUSTNESS_CSV)
    if os.path.exists(roc_path) or has_robust:
        st.markdown('<div class="section-header">ROC Curves & Robustness Check</div>', unsafe_allow_html=True)
        rc1, rc2 = st.columns([1.2, 1])
        if os.path.exists(roc_path):
            rc1.image(roc_path, caption="ROC curves — all models (newest snapshot)", use_container_width=True)
        if has_robust:
            rc2.markdown("**ROC-AUC on two temporal hold-outs**")
            rc2.dataframe(pd.read_csv(ROBUSTNESS_CSV, index_col=0), use_container_width=True)
            rc2.caption("Each model re-trained on snapshots 2–6 and tested on snapshot 1. "
                        "A similar ranking on both hold-outs means the result is not a one-month accident.")

    if os.path.exists(BOOTSTRAP_CSV):
        st.markdown('<div class="section-header">📏 Is the Difference Real? — Bootstrap 95% Confidence Intervals</div>', unsafe_allow_html=True)
        ci = pd.read_csv(BOOTSTRAP_CSV, index_col=0)
        ci_fig = go.Figure()
        ci_fig.add_trace(go.Scatter(
            x=ci["ROC-AUC"], y=ci.index, mode="markers",
            marker=dict(size=10, color=["#f59e0b" if m == DEPLOYED_NAME else "#3b82f6" for m in ci.index]),
            error_x=dict(type="data", symmetric=False,
                         array=ci["95% CI high"] - ci["ROC-AUC"],
                         arrayminus=ci["ROC-AUC"] - ci["95% CI low"], color="#94a3b8"),
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        ))
        ci_fig.update_layout(**PLOTLY_LAYOUT, height=60 + 38 * len(ci),
                             xaxis_title="ROC-AUC with 95% confidence interval",
                             yaxis=dict(autorange="reversed"))
        st.plotly_chart(ci_fig, use_container_width=True, key="mh_ci")
        st.dataframe(ci, use_container_width=True)
        st.caption("Paired bootstrap (1,000 resamples of the test customers, same resamples for every model). "
                   f"'Significant?' = yes when the 95% CI of the difference vs the reference model ({ci.columns[3].replace('Diff vs ', '')}) does not include 0.")

    # ── SHAP global plots ──
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">🌐 SHAP Global Feature Importance</div>', unsafe_allow_html=True)

    shap_col1, shap_col2 = st.columns(2)
    def _first_existing(*names):
        for n in names:
            p = os.path.join(BASE_DIR, n)
            if os.path.exists(p):
                return p
        return ""
    shap_bar_path = _first_existing("shap_bar_plot.png", "shap_bar_plot.jpg")
    shap_dot_path = _first_existing("shap_dot_plot.png", "shap_dot_plot.jpg")
    if shap_bar_path:
        shap_col1.image(shap_bar_path, caption="Mean |SHAP| — Global Feature Importance", use_container_width=True)
    if shap_dot_path:
        shap_col2.image(shap_dot_path, caption="SHAP Beeswarm — Feature Impact Direction", use_container_width=True)

    # ── Key findings ──
    st.markdown('<div class="section-header">📋 Key SHAP Findings</div>', unsafe_allow_html=True)
    summary = load_shap_summary()
    if summary is None:
        st.info("shap_summary.csv not found — run the notebook (Step 16) to generate the findings.")
        return
    findings = []
    for medal, (feat, r) in zip(["🥇", "🥈", "🥉"], summary.head(3).iterrows()):
        corr = float(r["direction_corr"])
        if corr > 0.1:
            effect = "Higher values <b>raise</b> churn risk."
        elif corr < -0.1:
            effect = "Higher values <b>protect</b> against churn; low values raise the risk."
        else:
            effect = "Mixed / non-linear effect — see the dot plot."
        findings.append((medal, feat, f"Mean |SHAP| = {r['mean_abs_shap']:.3f}. {effect}"))
    for rank, feat, desc in findings:
        st.markdown(f"""
        <div style="display:flex;gap:16px;padding:14px 18px;margin-bottom:10px;
                    background:rgba(255,255,255,0.03);border-radius:12px;
                    border:1px solid rgba(255,255,255,0.07);">
          <div style="font-size:1.6rem;flex-shrink:0;">{rank}</div>
          <div>
            <div style="font-size:14px;font-weight:700;color:#a78bfa;">{feat}</div>
            <div style="font-size:12px;color:#94a3b8;margin-top:4px;">{desc}</div>
          </div>
        </div>""", unsafe_allow_html=True)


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

    # ── Page header ──
    st.markdown("""
    <div style="display:flex;align-items:center;gap:16px;padding:8px 0 4px;">
      <span style="font-size:2rem;">🛒</span>
      <div>
        <div style="font-size:22px;font-weight:800;color:#f1f5f9;">
          ChurnSight
        </div>
        <div style="font-size:13px;color:#64748b;">
          E-Commerce Churn Prediction &amp; Retention System · LightGBM · SHAP Explainability · Rule-Based Retention
        </div>
      </div>
    </div>
    <div class="fancy-divider"></div>
    """, unsafe_allow_html=True)

    explain_model = active_model   # the deployed model also provides the SHAP values for the rules

    tabs = st.tabs([
        "📊  Overview",
        "💰  Profit Planner",
        "🎯  Action List",
        "🔎  Customer Profiler",
        "📤  Batch Scoring",
        "🏥  Model Health",
        "❓  Help",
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

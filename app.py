"""
╔══════════════════════════════════════════════════════════════════════════╗
║   E-Commerce Churn Intelligence & Retention System                      ║
║   FYP Dashboard — Streamlit + Plotly + SHAP                            ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import retention_rules as rr  # rule-based retention recommender (Objective 3)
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
    page_title="Churn Intelligence | FYP",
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
    if os.path.exists(MODEL_PATH):
        models["Tuned XGBoost"] = joblib.load(MODEL_PATH)
    if os.path.exists(RF_MODEL_PATH):
        models["Random Forest"] = joblib.load(RF_MODEL_PATH)
    return models

@st.cache_data(show_spinner=False)
def score_customers(_model, model_name: str) -> np.ndarray:
    """Churn probability for every customer in the test set (cached per model)."""
    df = load_test_data()
    X = df[[c for c in df.columns if c != "target_churn"]]
    return _model.predict_proba(X)[:, 1]

@st.cache_data(show_spinner=False)
def shap_matrix(_xgb_model) -> pd.DataFrame | None:
    """
    Exact Tree SHAP values for EVERY customer using XGBoost's native engine
    (pred_contribs). Used by the rule engine to check which behaviours are
    actually pushing each customer towards churn.
    """
    if _xgb_model is None or not hasattr(_xgb_model, "get_booster"):
        return None
    import xgboost as xgb
    df = load_test_data()
    feature_cols = [c for c in df.columns if c != "target_churn"]
    dmat = xgb.DMatrix(df[feature_cols], feature_names=feature_cols)
    contribs = _xgb_model.get_booster().predict(dmat, pred_contribs=True)
    return pd.DataFrame(contribs[:, :-1], columns=feature_cols, index=df.index)

@st.cache_data(show_spinner=False)
def build_action_list(_model, model_name: str, threshold: float, _xgb_model) -> pd.DataFrame:
    df = load_test_data()
    X = df[[c for c in df.columns if c != "target_churn"]]
    probs = score_customers(_model, model_name)
    ctx = rr.build_context(X)
    return rr.recommend_all(X, probs, threshold, shap_matrix(_xgb_model), ctx)

def compute_shap_row(model, X_row, feature_cols):
    """
    Computes exact Tree SHAP values directly via XGBoost's native engine
    without requiring the external shap package (avoiding Windows Application Control blocks).
    """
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
          <div style='font-size:15px; font-weight:700; color:#f1f5f9; margin-top:4px;'>Churn Intelligence</div>
          <div style='font-size:11px; color:#64748b; letter-spacing:.5px;'>E-Commerce FYP Dashboard</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### ⚙️ Model Settings")

        model_names = list(models.keys()) if models else ["No model found"]
        selected_name = st.selectbox("Active Model", model_names)
        active_model = models.get(selected_name) if models else None

        threshold = st.slider(
            "Decision Threshold",
            min_value=0.20, max_value=0.80, value=0.50, step=0.01,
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
        st.markdown("### 📊 Model Benchmarks")
        results = load_results()
        if results is not None:
            cols = [c for c in ["Precision", "Recall", "F1-Score", "ROC-AUC"] if c in results.columns]
            st.dataframe(results[cols].round(3), use_container_width=True)
        else:
            st.caption("Run the notebook to generate model_results.csv")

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
    y_true = df["target_churn"].values if "target_churn" in df.columns else None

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
    col_left, col_mid, col_right = st.columns([1.1, 1.3, 1.6])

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

    with col_mid:
        st.markdown('<div class="section-header">Probability Histogram</div>', unsafe_allow_html=True)
        hist_fig = go.Figure()
        hist_fig.add_trace(go.Histogram(
            x=probs[preds == 0], name="Retained",
            marker_color="rgba(16,185,129,0.6)", xbins=dict(size=0.025),
        ))
        hist_fig.add_trace(go.Histogram(
            x=probs[preds == 1], name="Churned",
            marker_color="rgba(239,68,68,0.6)", xbins=dict(size=0.025),
        ))
        hist_fig.add_vline(x=threshold, line_color="#f59e0b", line_width=1.5,
                           annotation_text=f"Threshold {threshold:.2f}",
                           annotation_font_color="#f59e0b", annotation_font_size=11)
        hist_fig.update_layout(
            **PLOTLY_LAYOUT, barmode="overlay", height=280,
            xaxis_title="Churn Probability",
            yaxis_title="Customers",
            legend=dict(orientation="h", y=-0.25, font=dict(size=11)),
        )
        st.plotly_chart(hist_fig, use_container_width=True, key="ov_hist")

    with col_right:
        st.markdown('<div class="section-header">Actual vs Predicted Churn</div>', unsafe_allow_html=True)
        if y_true is not None:
            # Confusion matrix bar
            from sklearn.metrics import confusion_matrix
            tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
            cm_fig = confusion_matrix_fig(tn, fp, fn, tp, model_name)
            st.plotly_chart(cm_fig, use_container_width=True, key="ov_cm")

            prec = round(tp / (tp + fp) * 100, 1) if (tp + fp) else 0
            rec  = round(tp / (tp + fn) * 100, 1) if (tp + fn) else 0
            f1   = round(2*prec*rec / (prec+rec), 1) if (prec+rec) else 0
            m1, m2, m3 = st.columns(3)
            m1.metric("Precision", f"{prec}%")
            m2.metric("Recall",    f"{rec}%")
            m3.metric("F1-Score",  f"{f1}%")

    # ── Churn by activity segments ──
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
        bar_fig.update_layout(**PLOTLY_LAYOUT, height=280,
                              xaxis_title="30-Day Session Count Segment",
                              yaxis_title="Avg Churn Probability (%)")
        st.plotly_chart(bar_fig, use_container_width=True, key="ov_activity")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Customer Risk Profiler
# ─────────────────────────────────────────────────────────────────────────────
def tab_profiler(df: pd.DataFrame, model, threshold: float, model_name: str, xgb_model=None):
    st.markdown('<div class="hero-header"><div class="hero-title">Customer Risk Profiler</div><div class="hero-subtitle">Individual churn diagnosis, SHAP explanation, recommended actions and what-if simulator</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    feature_cols = [c for c in df.columns if c != "target_churn"]
    has_target = "target_churn" in df.columns

    # ── Customer selection ──
    col_sel, col_rand = st.columns([3, 1])
    with col_sel:
        idx = st.selectbox(
            "Select Customer ID (row index)",
            options=df.index.tolist(),
            format_func=lambda i: f"Customer #{i:05d}",
        )
    with col_rand:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🎲 Random Customer", use_container_width=True):
            idx = int(np.random.choice(df.index))
            st.session_state["selected_idx"] = idx
            st.rerun()

    if "selected_idx" in st.session_state:
        idx = st.session_state["selected_idx"]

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
    shap_all = shap_matrix(xgb_model)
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

    # ── What-If Simulator ──
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">🎮 What-If Intervention Simulator</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b;font-size:13px;">Simulate a marketing campaign by adjusting key features below. The churn risk will update in real time.</p>', unsafe_allow_html=True)

    sim_row = row.copy()
    key_features = [
        ("session_count_month_lag0", "30-Day Sessions", 0.0, 20.0),
        ("purchase_count_month_lag0", "30-Day Purchases", 0.0, 10.0),
        ("customer_value_month_lag0", "30-Day Revenue", 0.0, 500.0),
        ("session_count_month_lag1", "60-Day Sessions (lag-1)", 0.0, 20.0),
        ("purchase_recency_mean", "Purchase Recency (days)", 0.0, 365.0),
    ]

    sim_cols = st.columns(len(key_features))
    for col, (feat, label, fmin, fmax) in zip(sim_cols, key_features):
        if feat in sim_row.index:
            curr_val = float(sim_row[feat])
            new_val = col.number_input(
                label, min_value=fmin, max_value=fmax,
                value=round(max(fmin, min(fmax, curr_val)), 2),
                step=0.5, key=f"sim_{feat}_{idx}",
            )
            sim_row[feat] = new_val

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


# ─────────────────────────────────────────────────────────────────────────────
# TAB — Retention Action List (rule-based recommendations for all customers)
# ─────────────────────────────────────────────────────────────────────────────
def tab_actions(df: pd.DataFrame, model, threshold: float, model_name: str, xgb_model=None):
    st.markdown('<div class="hero-header"><div class="hero-title">Retention Action List</div><div class="hero-subtitle">Who to contact, why, and what to offer — rule-based recommendations guided by SHAP</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    with st.spinner("Applying retention rules to all customers…"):
        actions = build_action_list(model, model_name, threshold, xgb_model)

    if xgb_model is None:
        st.info("Tuned XGBoost model not found — rules are applied without the SHAP check.")
    elif model_name != "Tuned XGBoost":
        st.caption(f"Churn probabilities from {model_name}; SHAP evidence for the rules from Tuned XGBoost.")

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
               "Look up any Customer ID in the Customer Risk Profiler tab for the full explanation.")
    st.dataframe(
        view, use_container_width=True, hide_index=True, height=420,
        column_config={
            "Churn Probability": st.column_config.ProgressColumn(
                "Churn Probability", format="%.2f", min_value=0.0, max_value=1.0),
            "Reason": st.column_config.TextColumn(width="large"),
            "Recommended Action": st.column_config.TextColumn(width="large"),
        },
    )
    st.download_button(
        "⬇️ Download action list (CSV)", view.to_csv(index=False).encode("utf-8"),
        file_name=f"retention_action_list_threshold_{threshold:.2f}.csv",
        mime="text/csv", key="act_download",
    )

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
# TAB 3 — Model Health & Benchmarks
# ─────────────────────────────────────────────────────────────────────────────
def tab_model_health():
    st.markdown('<div class="hero-header"><div class="hero-title">Model Health & Diagnostics</div><div class="hero-subtitle">Benchmarking results, confusion matrices, and SHAP global insights</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="fancy-divider"></div>', unsafe_allow_html=True)

    # ── Benchmark table ──
    st.markdown('<div class="section-header">Model Performance Comparison (Test Set)</div>', unsafe_allow_html=True)
    results = load_results()
    if results is None:
        st.warning("model_results.csv not found — run the notebook (Step 13) to generate it.")
        return
    bdf = results.reset_index().rename(columns={results.index.name or "index": "Model"})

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
        legend=dict(orientation="h", y=-0.2, font=dict(size=12)),
    )
    st.plotly_chart(fig_bm, use_container_width=True, key="mh_bench")

    # ── Confusion matrices ──
    st.markdown('<div class="section-header">Confusion Matrices</div>', unsafe_allow_html=True)
    mc1, mc2, mc3 = st.columns(3)
    for i, (col, (_, r)) in enumerate(zip([mc1, mc2, mc3], bdf.iterrows())):
        col.plotly_chart(confusion_matrix_fig(int(r["TN"]), int(r["FP"]), int(r["FN"]), int(r["TP"]), r["Model"]),
                         use_container_width=True, key=f"mh_cm_{i}")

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
        st.error("⚠️  No model files found. Please ensure `xgboost_churn_model.joblib` or "
                 "`rf_model.joblib` exists in the project directory.")
        st.info(f"Looking in: `{BASE_DIR}`")
        st.stop()

    active_model, model_name, threshold = render_sidebar(models)

    # ── Page header ──
    st.markdown("""
    <div style="display:flex;align-items:center;gap:16px;padding:8px 0 4px;">
      <span style="font-size:2rem;">🛒</span>
      <div>
        <div style="font-size:22px;font-weight:800;color:#f1f5f9;">
          E-Commerce Churn Intelligence System
        </div>
        <div style="font-size:13px;color:#64748b;">
          REES46 Dataset · XGBoost + Random Forest · SHAP Explainability · FYP Dashboard
        </div>
      </div>
    </div>
    <div class="fancy-divider"></div>
    """, unsafe_allow_html=True)

    xgb_model = models.get("Tuned XGBoost")   # SHAP source for the rule engine

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊  Executive Overview",
        "🎯  Retention Action List",
        "🔎  Customer Risk Profiler",
        "🏥  Model Health & Diagnostics",
    ])

    with tab1:
        tab_overview(df, active_model, threshold, model_name)
    with tab2:
        tab_actions(df, active_model, threshold, model_name, xgb_model)
    with tab3:
        tab_profiler(df, active_model, threshold, model_name, xgb_model)
    with tab4:
        tab_model_health()


if __name__ == "__main__":
    main()

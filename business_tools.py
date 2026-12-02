"""
business_tools.py — calculations behind the dashboard's business features.

Kept separate from app.py (no Streamlit code here) so each function can be
tested on its own and described clearly in the report.

  * profit_curve / profit_at     — profit-based threshold planner
  * segment_shap_table           — average SHAP effect per segment / risk tier
  * validate_upload / impute     — batch scoring of an uploaded customer file
  * bootstrap_auc                — confidence intervals for ROC-AUC
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# 1. Profit-based threshold planner
# ─────────────────────────────────────────────────────────────────────────────
def profit_at(probs: np.ndarray, y_true: np.ndarray, values: np.ndarray,
              cost: float, success_rate: float, threshold: float) -> dict:
    """
    Expected result of contacting every customer with probability >= threshold.

      * Every contacted customer costs `cost` (offer, voucher, staff time).
      * Of the contacted customers who would really have churned, a share
        `success_rate` is kept; each kept customer is worth `values[i]`.
      * Contacting a customer who would have stayed anyway earns nothing.
    """
    contact = probs >= threshold
    reached = contact & (y_true == 1)
    n_contact = int(contact.sum())
    retained_value = float(success_rate * values[reached].sum())
    spend = float(cost * n_contact)
    return {
        "Threshold": round(float(threshold), 2),
        "Customers Contacted": n_contact,
        "Churners Reached": int(reached.sum()),
        "Expected Customers Saved": round(success_rate * reached.sum(), 1),
        "Retained Value": round(retained_value, 2),
        "Campaign Cost": round(spend, 2),
        "Net Profit": round(retained_value - spend, 2),
        "ROI": round((retained_value - spend) / spend, 3) if spend else np.nan,
    }


def profit_curve(probs: np.ndarray, y_true: np.ndarray, values: np.ndarray,
                 cost: float, success_rate: float,
                 thresholds: np.ndarray | None = None) -> pd.DataFrame:
    """profit_at() for a range of thresholds (default 0.05 → 0.95)."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    return pd.DataFrame([profit_at(probs, y_true, values, cost, success_rate, t)
                         for t in thresholds])


# ─────────────────────────────────────────────────────────────────────────────
# 2. What drives each segment / risk tier
# ─────────────────────────────────────────────────────────────────────────────
def segment_shap_table(shap_df: pd.DataFrame, groups: pd.Series, top_n: int = 8) -> pd.DataFrame:
    """
    Mean SHAP value of each feature within each group (rows = groups,
    columns = the top_n features with the largest overall mean |SHAP|).
    Positive = pushes that group's customers towards churn.
    """
    groups = groups.reindex(shap_df.index)
    keep = groups.notna()
    s, g = shap_df[keep], groups[keep]
    top = s.abs().mean().sort_values(ascending=False).head(top_n).index
    table = s[top].groupby(g).mean()
    table.insert(0, "Customers", g.value_counts().reindex(table.index).astype(int))
    return table


# ─────────────────────────────────────────────────────────────────────────────
# 3. Batch scoring of an uploaded file
# ─────────────────────────────────────────────────────────────────────────────
ID_COLUMNS = ("customer_id", "user_id", "Customer ID", "id")


def validate_upload(raw: pd.DataFrame, feature_cols: list[str]):
    """
    Checks an uploaded table. Returns (X, ids, missing_cols, n_non_numeric):
      X             — the model features in training order, as floats (NaN where blank/invalid)
      ids           — the customer identifier column if one exists, else row numbers
      missing_cols  — required feature columns that are absent (empty = OK)
      n_non_numeric — number of cells that could not be read as numbers
    """
    missing = [c for c in feature_cols if c not in raw.columns]
    id_col = next((c for c in ID_COLUMNS if c in raw.columns), None)
    ids = (raw[id_col].astype(str) if id_col else
           pd.Series([f"Row {i + 1}" for i in range(len(raw))], index=raw.index))
    if missing:
        return None, ids, missing, 0
    X = raw[feature_cols].apply(pd.to_numeric, errors="coerce")
    n_bad = int((X.isna() & raw[feature_cols].notna()).sum().sum())
    return X.astype(float).reset_index(drop=True), ids.reset_index(drop=True), [], n_bad


def impute(X: pd.DataFrame, imputer=None, fallback_medians: pd.Series | None = None) -> pd.DataFrame:
    """Fill blanks with the training medians (saved imputer), else with fallback medians."""
    if not X.isna().any().any():
        return X
    if imputer is not None and list(getattr(imputer, "feature_names_in_", [])) == list(X.columns):
        return pd.DataFrame(imputer.transform(X), columns=X.columns, index=X.index)
    return X.fillna(fallback_medians if fallback_medians is not None else X.median())


# ─────────────────────────────────────────────────────────────────────────────
# 4. Bootstrap confidence intervals for ROC-AUC
# ─────────────────────────────────────────────────────────────────────────────
def _fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney rank formula (ties get average ranks)."""
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    # average ranks for ties
    _, first, counts = np.unique(sp, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1
    ranks[order] = np.repeat(avg, counts)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auc(y_true: np.ndarray, probs: dict[str, np.ndarray], reference: str,
                  n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Paired bootstrap: the same resampled customers are used for every model,
    so differences between models are compared fairly.

    Returns, per model: ROC-AUC, 95% CI, difference vs `reference` with its
    95% CI, and the share of resamples in which the model beat the reference.
    """
    y_true = np.asarray(y_true).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    names = list(probs)
    boots = {m: np.empty(n_boot) for m in names}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        for m in names:
            boots[m][b] = _fast_auc(yb, np.asarray(probs[m])[idx])

    rows = []
    for m in names:
        diff = boots[m] - boots[reference]
        rows.append({
            "Model": m,
            "ROC-AUC": round(_fast_auc(y_true, np.asarray(probs[m])), 4),
            "95% CI low": round(np.percentile(boots[m], 2.5), 4),
            "95% CI high": round(np.percentile(boots[m], 97.5), 4),
            f"Diff vs {reference}": round(float(np.mean(diff)), 4),
            "Diff CI low": round(np.percentile(diff, 2.5), 4),
            "Diff CI high": round(np.percentile(diff, 97.5), 4),
            f"% resamples better than {reference}": round(100 * float(np.mean(diff > 0)), 1),
        })
    out = pd.DataFrame(rows).set_index("Model").sort_values("ROC-AUC", ascending=False)
    lo, hi = out["Diff CI low"], out["Diff CI high"]
    out["Significant?"] = np.where(out.index == reference, "reference",
                                   np.where((lo > 0) | (hi < 0), "yes", "no"))
    return out

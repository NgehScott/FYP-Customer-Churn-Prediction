"""
retention_rules.py — SHAP-guided rule-based retention recommender (Objective 3)

How it works
------------
1. KNOWLEDGE BASE: each rule in RULES is an IF-THEN statement written by a
   human, e.g. "IF the customer had no visits last month AND was active
   before, THEN send a re-engagement push / email".
2. SHAP GATE: a rule only fires if the model AGREES that this behaviour is
   pushing the customer towards churn — i.e. the summed SHAP values of the
   rule's driver features are positive for that customer. This stops the
   system recommending actions for behaviours the model says do not matter.
3. RANKING: when several rules fire, they are ranked by the strength of
   their SHAP evidence; the strongest becomes the primary recommendation.
4. TARGETING: only customers predicted to churn (probability >= decision
   threshold) receive an action; urgency depends on the risk tier.

Every function is vectorised with pandas so the whole customer base
(~21,605 rows) is processed in well under a second.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HIGH_RISK_CUTOFF = 0.70

# Plain-English names for the features used in reasons and the UI
FEATURE_LABELS = {
    "session_count_month_lag0":   "visits in the last month",
    "session_count_month_lag1":   "visits in the previous month",
    "session_count_month_ma3":    "3-month average visits",
    "purchase_count_month_lag0":  "orders in the last month",
    "purchase_count_month_lag1":  "orders in the previous month",
    "purchase_count_month_ma3":   "3-month average orders",
    "purchase_revenue_month_lag0": "spend in the last month",
    "purchase_revenue_month_lag1": "spend in the previous month",
    "purchase_revenue_month_ma3": "3-month average spend",
    "customer_value_month_lag0":  "customer value in the last month",
    "cart_count_mean":            "items added to cart per visit",
    "haspurchase_mean":           "share of visits that end in a purchase",
    "purchase_number_mean":       "purchase history depth",
    "inter_session_time_mean":    "average gap between visits",
    "inter_purchase_time_mean":   "average gap between orders",
    "session_count_month_lag2":   "visits 2 months ago",
    "session_count_month_lag3":   "visits 3 months ago",
    "purchase_count_month_lag2":  "orders 2 months ago",
    "purchase_count_month_lag3":  "orders 3 months ago",
    "purchase_revenue_month_lag2": "spend 2 months ago",
    "purchase_revenue_month_lag3": "spend 3 months ago",
    "customer_value_month_lag1":  "customer value in the previous month",
    "customer_value_month_lag2":  "customer value 2 months ago",
    "customer_value_month_lag3":  "customer value 3 months ago",
    "customer_value_month_ma3":   "3-month average customer value",
    "session_count_ratio":        "visits per day",
    "click_count_ratio":          "interactions per day",
    "transaction_count_ratio":    "orders per day",
    "view_count_mean":            "products viewed per visit",
    "length_mean":                "average visit duration",
    "purchase_count_mean":        "orders per visit",
    "purchase_revenue_mean":      "spend per visit",
    "session_recency_mean":       "session recency",
    "purchase_recency_mean":      "purchase recency",
}


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " "))


# ─────────────────────────────────────────────────────────────────────────────
# Context: data-driven cut-offs computed from the current customer base
# ─────────────────────────────────────────────────────────────────────────────
def build_context(df: pd.DataFrame) -> dict:
    """Quantile cut-offs used by the rules (e.g. 'top 25% by spend')."""
    return {
        "high_value_spend": float(df["purchase_revenue_month_ma3"].quantile(0.75)),
        "high_cart_activity": float(df["cart_count_mean"].quantile(0.75)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# KNOWLEDGE BASE — the IF-THEN rules
# Each rule:
#   id / name   : identifier and short segment name
#   drivers     : features whose SHAP values must (summed) push risk UP
#   condition   : vectorised IF-part, returns a boolean Series
#   action      : THEN-part shown to marketing
#   channel     : suggested delivery channel
#   cost        : indicative cost level of the action (Low / Medium / High)
#   reason      : builds the plain-English explanation for one customer row
# Rules are listed from most to least specific; order breaks SHAP ties.
# ─────────────────────────────────────────────────────────────────────────────
RULES = [
    {
        "id": "R1",
        "if_text": "Visits last month = 0 AND 3-month average spend is in the top 25%",
        "name": "Lapsed high-value customer",
        "drivers": ["session_count_month_lag0", "session_count_month_ma3",
                    "purchase_count_month_lag0"],
        "condition": lambda d, c: (d["session_count_month_lag0"] == 0)
                                  & (d["purchase_revenue_month_ma3"] >= c["high_value_spend"]),
        "action": "VIP win-back: personal outreach plus an exclusive loyalty reward",
        "channel": "Email + customer-service call",
        "cost": "High",
        "reason": lambda r, c: (f"No visits last month, but a top-25% spender "
                                f"(3-month average spend {r['purchase_revenue_month_ma3']:,.0f})"),
    },
    {
        "id": "R2",
        "if_text": "Visits last month = 0 AND the customer visited in the previous month or the 3-month average is above 0",
        "name": "Recently gone dormant",
        "drivers": ["session_count_month_lag0", "session_count_month_lag1",
                    "session_count_month_ma3"],
        "condition": lambda d, c: (d["session_count_month_lag0"] == 0)
                                  & ((d["session_count_month_lag1"] > 0)
                                     | (d["session_count_month_ma3"] > 0)),
        "action": "Re-engagement campaign: push notification / email featuring recently viewed products",
        "channel": "Push notification + Email",
        "cost": "Low",
        "reason": lambda r, c: (f"No visits last month after {r['session_count_month_lag1']:.0f} "
                                f"visit(s) the month before"
                                if r["session_count_month_lag1"] > 0 else
                                f"No visits in the last 2 months (3-month average was "
                                f"{r['session_count_month_ma3']:.1f} visits)"),
    },
    {
        "id": "R7",
        "if_text": "Visits last month = 0 AND visits the month before = 0 AND 3-month average visits = 0",
        "name": "Long-term inactive",
        "drivers": ["session_count_month_lag0", "session_count_month_lag1",
                    "session_count_month_ma3"],
        "condition": lambda d, c: (d["session_count_month_lag0"] == 0)
                                  & (d["session_count_month_lag1"] == 0)
                                  & (d["session_count_month_ma3"] == 0),
        "action": "Low-cost reactivation: 'we miss you' email with a last-chance offer; "
                  "remove from paid campaigns if there is no response",
        "channel": "Email",
        "cost": "Low",
        "reason": lambda r, c: "No visits in any of the last 3 months",
    },
    {
        "id": "R3",
        "if_text": "Visits last month > 0 AND orders last month = 0 AND items added to cart per visit is in the top 25%",
        "name": "Cart abandoner",
        "drivers": ["purchase_count_month_lag0", "cart_count_mean", "haspurchase_mean"],
        "condition": lambda d, c: (d["session_count_month_lag0"] > 0)
                                  & (d["purchase_count_month_lag0"] == 0)
                                  & (d["cart_count_mean"] >= c["high_cart_activity"]),
        "action": "Cart-abandonment reminder with a checkout incentive (e.g. free shipping)",
        "channel": "Email + In-app message",
        "cost": "Medium",
        "reason": lambda r, c: (f"Still visiting ({r['session_count_month_lag0']:.0f} visit(s) last month) "
                                f"and adds many items to cart ({r['cart_count_mean']:.1f} per visit), "
                                f"but placed no order last month"),
    },
    {
        "id": "R4",
        "if_text": "Visits last month > 0 AND orders last month = 0",
        "name": "Browsing but not buying",
        "drivers": ["purchase_count_month_lag0", "purchase_count_month_lag1",
                    "purchase_count_month_ma3"],
        "condition": lambda d, c: (d["session_count_month_lag0"] > 0)
                                  & (d["purchase_count_month_lag0"] == 0),
        "action": "Conversion nudge: time-limited voucher that expires in 7 days",
        "channel": "In-app message + Email",
        "cost": "Medium",
        "reason": lambda r, c: (f"Visited {r['session_count_month_lag0']:.0f} time(s) last month "
                                f"but placed no order"),
    },
    {
        "id": "R5",
        "if_text": "Visits last month > 0 AND visits last month < half of the 3-month average",
        "name": "Declining visit frequency",
        "drivers": ["session_count_month_lag0", "session_count_month_lag1",
                    "session_count_month_ma3"],
        "condition": lambda d, c: (d["session_count_month_lag0"] > 0)
                                  & (d["session_count_month_lag0"] < 0.5 * d["session_count_month_ma3"]),
        "action": "Personalised recommendations plus bonus loyalty points to rebuild the visit habit",
        "channel": "Email + App",
        "cost": "Low",
        "reason": lambda r, c: (f"Visits fell to {r['session_count_month_lag0']:.0f} last month "
                                f"vs. a 3-month average of {r['session_count_month_ma3']:.1f}"),
    },
    {
        "id": "R6",
        "if_text": "Orders last month > 0 AND orders last month < half of the 3-month average",
        "name": "Declining order frequency",
        "drivers": ["purchase_count_month_lag0", "purchase_count_month_lag1",
                    "purchase_count_month_ma3"],
        "condition": lambda d, c: (d["purchase_count_month_lag0"] > 0)
                                  & (d["purchase_count_month_lag0"] < 0.5 * d["purchase_count_month_ma3"]),
        "action": "Cross-sell / bundle offer based on previous purchases",
        "channel": "Email",
        "cost": "Medium",
        "reason": lambda r, c: (f"Orders fell to {r['purchase_count_month_lag0']:.0f} last month "
                                f"vs. a 3-month average of {r['purchase_count_month_ma3']:.1f}"),
    },
]

FALLBACK = {
    "id": "R0",
    "name": "General at-risk customer",
    "action": "General retention: satisfaction survey plus personalised newsletter",
    "channel": "Email",
    "cost": "Low",
}

NO_ACTION = {
    "id": "-",
    "name": "Not at risk",
    "action": "No action — keep monitoring",
    "channel": "-",
    "cost": "-",
}

RULE_BY_ID = {r["id"]: r for r in RULES}


def urgency(prob: float, threshold: float) -> str:
    if prob >= max(HIGH_RISK_CUTOFF, threshold):
        return "Urgent (within 48 hours)"
    if prob >= threshold:
        return "Planned (next weekly campaign)"
    return "Monitor"


def top_shap_drivers(shap_row: pd.Series, n: int = 3) -> str:
    """The n features pushing this customer's risk up the most, in plain English."""
    pos = shap_row[shap_row > 0].sort_values(ascending=False).head(n)
    return ", ".join(label(f) for f in pos.index) if len(pos) else "-"


# ─────────────────────────────────────────────────────────────────────────────
# Inference engine
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_rules(df: pd.DataFrame, shap_df: pd.DataFrame | None, ctx: dict):
    """
    Returns two DataFrames (index = customers, columns = rule ids):
      fired    — True where the rule's IF-part holds AND (if SHAP is given)
                 its drivers push risk up
      evidence — summed SHAP of the rule's drivers (NaN without SHAP)
    """
    fired, evidence = {}, {}
    for rule in RULES:
        cond = rule["condition"](df, ctx).fillna(False).astype(bool)
        if shap_df is not None:
            ev = shap_df[[f for f in rule["drivers"] if f in shap_df.columns]].sum(axis=1)
            fired[rule["id"]] = cond & (ev > 0)
            evidence[rule["id"]] = ev
        else:
            fired[rule["id"]] = cond
            evidence[rule["id"]] = pd.Series(np.nan, index=df.index)
    return pd.DataFrame(fired), pd.DataFrame(evidence)


def recommend_all(df: pd.DataFrame, probs: np.ndarray, threshold: float,
                  shap_df: pd.DataFrame | None, ctx: dict) -> pd.DataFrame:
    """One recommendation row per customer (the primary action)."""
    fired, evidence = evaluate_rules(df, shap_df, ctx)

    # Rank: strongest SHAP evidence first; rule order breaks ties / no-SHAP case
    order_bonus = pd.Series({r["id"]: -i * 1e-6 for i, r in enumerate(RULES)})
    score = evidence.fillna(0).add(order_bonus, axis=1).where(fired, -np.inf)
    any_fired = fired.any(axis=1)
    primary_id = score.idxmax(axis=1).where(any_fired, FALLBACK["id"])

    at_risk = probs >= threshold
    primary_id = primary_id.where(at_risk, NO_ACTION["id"])

    def lookup(rid, key):
        if rid in RULE_BY_ID:
            return RULE_BY_ID[rid][key]
        return (FALLBACK if rid == FALLBACK["id"] else NO_ACTION)[key]

    out = pd.DataFrame(index=df.index)
    out["Churn Probability"] = np.round(probs, 4)
    out["Urgency"] = [urgency(p, threshold) for p in probs]
    out["Rule"] = primary_id
    out["Segment"] = [lookup(r, "name") for r in primary_id]
    out["Recommended Action"] = [lookup(r, "action") for r in primary_id]
    out["Channel"] = [lookup(r, "channel") for r in primary_id]
    out["Cost Level"] = [lookup(r, "cost") for r in primary_id]
    out["Rules Matched"] = fired.sum(axis=1).where(at_risk, 0).astype(int)

    reasons = []
    for i, rid in zip(df.index, primary_id):
        if rid in RULE_BY_ID:
            reasons.append(RULE_BY_ID[rid]["reason"](df.loc[i], ctx))
        elif rid == FALLBACK["id"]:
            reasons.append("At risk, but no specific behaviour rule applies")
        else:
            reasons.append("-")
    out["Reason"] = reasons

    if shap_df is not None:
        vals = shap_df.to_numpy()
        names = np.array([label(c) for c in shap_df.columns])
        top_idx = np.argsort(-vals, axis=1)[:, :3]
        drivers = []
        for row_vals, idxs, a in zip(vals, top_idx, at_risk):
            pos = [names[j] for j in idxs if row_vals[j] > 0]
            drivers.append(", ".join(pos) if (a and pos) else "-")
        out["Top SHAP Risk Drivers"] = drivers
    return out


def recommend_one(row: pd.Series, prob: float, threshold: float,
                  shap_row: pd.Series | None, ctx: dict) -> list[dict]:
    """All matched rules for one customer, strongest first (for the profiler)."""
    d = row.to_frame().T.astype(float)
    s = shap_row.to_frame().T if shap_row is not None else None
    fired, evidence = evaluate_rules(d, s, ctx)
    matched = []
    for rule in RULES:
        rid = rule["id"]
        if bool(fired[rid].iloc[0]):
            matched.append({
                "id": rid, "name": rule["name"], "action": rule["action"],
                "channel": rule["channel"], "cost": rule["cost"],
                "reason": rule["reason"](row, ctx),
                "evidence": float(evidence[rid].iloc[0]) if s is not None else None,
                "drivers": [label(f) for f in rule["drivers"]],
            })
    matched.sort(key=lambda m: -(m["evidence"] or 0))
    if not matched and prob >= threshold:
        matched.append({**FALLBACK, "reason": "At risk, but no specific behaviour rule applies",
                        "evidence": None, "drivers": []})
    return matched

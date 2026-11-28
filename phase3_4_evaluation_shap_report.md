# Phase 3 & 4: Model Evaluation & SHAP Explainability Report
**Project:** Final Year Project (FYP) — E-Commerce Customer Churn Prediction  
**Dataset:** REES46 Customer Model (50 Clean Engineered RFM Features)  
**Evaluation Scheme:** Temporal Hold-Out (Newest Monthly Snapshot: 21,605 Customers)  
**Status:** ✅ Fully Evaluated & Verified

---

## 1. Executive Summary & Verification

The pipeline has been executed with strict academic rigour following a leak-free temporal validation protocol:

| Dataset | File | Rows | Columns | Class 0 (Retained) | Class 1 (Churned) | Churn Rate | Methodology Note |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Training Set** | `train_balanced.csv` | **137,128** | 50 | 68,564 | 68,564 | **50.00%** | Balanced using **SMOTE strictly on historical training split** |
| **Test Set** | [`test_clean.csv`](file:///c:/Users/User/Documents/FYP_Churn_Project/test_clean.csv) | **21,605** | 50 | 7,916 | 13,689 | **63.36%** | **Temporal Hold-Out (Newest monthly snapshot)** (Zero leakage) |

> [!IMPORTANT]
> **Zero Data Leakage Confirmed:** All 4 future target variables (`target_actual_profit`, `target_revenue`, `target_customer_value`, `target_customer_value_lag1`) and all 59 latent factor embeddings were eliminated prior to model fitting. Imputation medians and SMOTE synthesizers were fit strictly on historical training data.

---

## 2. Multi-Model Performance Comparison (Phase 3)

Three ensemble architectures were trained on the balanced historical data and evaluated on the untouched 21,605-customer temporal hold-out set:

![Model Comparison](model_comparison.png)

### Performance Table (Class 1 — Churned Customers)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Caught Churners (TP) | Missed Churners (FN) | False Alarms (FP) | Correct Retained (TN) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **🌲 Random Forest** | 0.7960 | 0.8653 | 0.8031 | 0.8330 | **0.8800** 🏆 | 10,993 | 2,696 | 1,711 | 6,205 |
| **⚡ Baseline XGBoost** | 0.7716 | **0.9018** 🏆 | 0.7177 | 0.7993 | 0.8781 | 9,825 | 3,864 | **1,070** 🏆 | **6,846** 🏆 |
| **🔧 Tuned XGBoost** | **0.7987** 🏆 | 0.8690 | **0.8033** 🏆 | **0.8349** 🏆 | 0.8799 | **10,996** 🏆 | **2,693** 🏆 | 1,657 | 6,259 |

---

## 3. Confusion Matrix Breakdown & Business Trade-offs

![Confusion Matrices](confusion_matrices_comparison.png)

### Strategic Evaluation & Trade-off Analysis:

```mermaid
flowchart LR
    A["Marketing Strategy"] --> B{"Budget & Intervention Cost"}
    B -->|High Cost Incentives e.g., Cash / Heavy Discounts| C["Select Baseline XGBoost\nPrecision = 90.18%\nOnly 1,070 False Alarms"]
    B -->|Maximum Revenue Protection e.g., Retention Campaigns| D["Select Tuned XGBoost\nF1 = 83.49%, Recall = 80.33%\nCatches 10,996 Churners"]
```

1. **Why Tuned XGBoost is the Overall Champion (F1: 83.49% | Recall: 80.33%):**  
   Hyperparameter tuning successfully balanced tree depth and learning rate, yielding the highest F1-score across all models. It caught **10,996 actual churners** while maintaining a high **86.90% precision**, missing only 2,693 at-risk customers across the entire 21,605 test cohort.

2. **Why Baseline XGBoost Wins on Precision (90.18%):**  
   With a conservative default structure, Baseline XGBoost produced the lowest false-alarm count (**only 1,070 false positives** vs 1,657 for Tuned XGBoost and 1,711 for Random Forest). When promotional budgets are tight and discounts must not be wasted on loyal customers, Baseline XGBoost offers maximum efficiency.

3. **Random Forest Performance (ROC-AUC: 0.8800):**  
   Random Forest demonstrated exceptional ranking capability with the highest overall ROC-AUC (0.8800) and an F1-score (0.8330) competitive with Tuned XGBoost.

---

## 4. SHAP Explainability Analysis (Phase 4)

Using `shap.TreeExplainer` on the evaluation cohort, we identified the exact global and local drivers of customer churn:

### Global Feature Importance
<p align="center">
  <img src="shap_bar_plot.png" width="48%" alt="SHAP Bar Plot" />
  <img src="shap_dot_plot.png" width="48%" alt="SHAP Dot Plot" />
</p>

### Top 10 Features Driving Churn (Extracted from `shap_summary.csv`):

| Rank | Feature | Mean \|SHAP\| | Direction Correlation | Behavioral Interpretation |
|:---:|:---|:---:|:---:|:---|
| 1 | `session_count_month_lag0` | **0.8564** | **-0.4685** | High visits in recent 30 days strongly protect against churn; zero visits trigger acute churn risk. |
| 2 | `purchase_number_mean` | **0.6426** | **+0.1975** | Historical purchase maturity/lifecycle index. Signals dormancy among saturated buyers. |
| 3 | `session_count_month_ma3` | **0.3717** | **-0.4305** | 3-month rolling visit volume; sustained historical engagement prevents churn. |
| 4 | `purchase_count_month_lag0` | **0.2429** | **-0.6171** | Immediate monthly order volume; active buyers are heavily protected from churn. |
| 5 | `session_count_month_lag1` | **0.2012** | **-0.2790** | Visit frequency 60 days prior; establishes the medium-term engagement trend. |
| 6 | `purchase_count_month_lag1` | **0.1364** | **-0.4888** | Order count 60 days prior; drops in consecutive months compound churn likelihood. |
| 7 | `purchase_count_month_lag2` | **0.0504** | **-0.4554** | Order count 90 days prior; baseline purchasing consistency. |
| 8 | `purchase_revenue_month_lag1` | **0.0463** | **+0.4077** | Revenue spent in lag-1; high spenders who stop buying present high abandonment hazard. |
| 9 | `session_count_month_lag2` | **0.0444** | **-0.1958** | 90-day historical session frequency. |
| 10 | `purchase_count_month_lag3` | **0.0413** | **-0.4574** | 120-day historical order volume. |

---

## 5. Plain-English Business Playbook (Top 3 Churn Drivers)

### 🥇 Driver #1: `session_count_month_lag0` (Recent 30-Day Sessions)
- **Impact:** Mean \|SHAP\| = **0.8564** (Correlation: -0.47)
- **Domain Insight:** Browsing activity is the earliest behavioral pulse. A steep drop to 0 or 1 session in the latest month is the single most predictive early-warning signal of churn.
- **Recommended Action:** Automate a **"Day 14 Re-engagement Trigger"**. When a previously active customer registers zero sessions for two weeks, trigger personalized push notifications or emails featuring items from their recently browsed categories.

### 🥈 Driver #2: `purchase_number_mean` (Customer Lifecycle Maturity)
- **Impact:** Mean \|SHAP\| = **0.6426** (Correlation: +0.20)
- **Domain Insight:** Customers with high lifetime order indices who stop engaging present high churn hazards—they have either exhausted their need, had a poor customer service experience, or switched to a competitor.
- **Recommended Action:** Establish a **"VIP Win-Back Program"**. Historically high-order buyers who begin disengaging should receive high-touch loyalty perks, exclusive early access, or direct feedback surveys.

### 🥉 Driver #3: `session_count_month_ma3` & `purchase_count_month_lag0` (Rolling Trend & Immediate Orders)
- **Impact:** Mean \|SHAP\| = **0.3717** & **0.2429** (Correlation: -0.43 & -0.62)
- **Domain Insight:** A steady 3-month moving average of sessions reflects brand loyalty. When recent 30-day orders drop to zero while the 3-month trend declines, abandonment is imminent.
- **Recommended Action:** Deliver **"Time-Bound Next-Purchase Incentives"** (e.g., free shipping or 10% discount expiring in 7 days) to bridge the gap before the 30-day window expires.

---

## 6. Summary Checklist for FYP Thesis & Viva

| FYP Requirement | Status | Project Evidence |
|:---|:---:|:---|
| **RFM Feature Engineering** | ✅ Met | Recency (`session_recency`, `purchase_recency`), Frequency (`session_count_month_lag*`), Monetary (`purchase_revenue_month_lag*`) |
| **Zero Data Leakage** | ✅ Met | All future target variables dropped; SMOTE fitted strictly on training data |
| **Class Imbalance Handling** | ✅ Met | Balanced training set (137,128 rows after SMOTE from 91,005 historical rows, 50:50); temporal hold-out test set preserved natural distribution |
| **Rigorous Benchmarking** | ✅ Met | Random Forest (F1: 83.3%) vs Baseline XGBoost (Prec: 90.2%) vs Tuned XGBoost (F1: 83.5%) |
| **Explainable AI (XAI)** | ✅ Met | Global SHAP feature importance, beeswarm summary, and customer-level waterfall explanations |
| **Interactive Dashboard** | ✅ Met | Streamlit interactive app (`app.py`) with live scoring, threshold tuning, and What-If simulation |

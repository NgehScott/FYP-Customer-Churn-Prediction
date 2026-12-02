# Phase 1: Data Audit & Methodology Plan
**Project:** FYP — E-Commerce Customer Churn Prediction (REES46 Dataset)  
**Prepared by:** ML Co-Pilot  
**Status:** ✅ Approved & Fully Implemented

---

## 1. Dataset Overview

| Property | Value |
|---|---|
| File | `rees46_customer_model.csv` (~261 MB) |
| Rows | 112,610 monthly snapshots of 21,605 customers (`time_step` 0 = newest, 6 = oldest) |
| Columns | **276 total** |
| Target | `target_event` (binary: 1 = churned, 0 = retained) |

### Column Group Summary (from Data Dictionary)

| Group | Base Feature | # Variants (mean/sum/min/max/std/cv) | Total Cols |
|---|---|---|---|
| Session Timing | `length`, `start_year`, `start_yearday`, `start_month`, `start_monthday`, `start_week`, `start_weekday`, `start_isweekend`, `start_hour` | ×6 | 54 |
| Engagement Frequency | `haspurchase`, `click_count`, `view_count`, `cart_count`, `purchase_count` | ×6 | 30 |
| Timing-to-Action | `time_to_click`, `time_to_view`, `time_to_cart`, `time_to_purchase` | ×6 | 24 |
| Revenue (Monetary) | `view_revenue`, `cart_revenue`, `purchase_revenue` | ×6 | 18 |
| Revenue-Time Interaction | `time_to_click_revenue`, `time_to_view_revenue`, `time_to_cart_revenue`, `time_to_purchase_revenue` | ×6 | 24 |
| Recency | `session_number`, `inter_session_time`, `session_recency`, `purchase_number`, `inter_purchase_time`, `purchase_recency` | ×6 | 36 |
| Ratio Features | `session_count_ratio`, `click_count_ratio`, `transaction_count_ratio` | (single) | 3 |
| Monthly Lags & MA | `session_count_month_lag[0–3]`, `session_count_month_ma3`, `purchase_count_month_lag[0–3]`, `purchase_count_month_ma3`, `purchase_revenue_month_lag[0–3]`, `purchase_revenue_month_ma3` | — | 15 |
| Customer Value Lags | `customer_value_month_lag[0–3]`, `customer_value_month_ma3` | — | 5 |
| **View Latent Factors** | `view_latent_factor[0–40]` | — | **41** |
| **Purchase Latent Factors** | `purchase_latent_factor[0–17]` | — | **18** |
| ID / Admin | `row_id`, `user_id`, `time_step` | — | 3 |
| **Targets** | `target_event`, `target_revenue`, `target_customer_value`, `target_customer_value_lag1`, `target_actual_profit` | — | **5** |

---

## 2. ⚠️ Columns to DROP — Detailed Audit

### 2a. Data Leakage (Future-Derived Targets)

> [!CAUTION]
> These columns contain information from the **future prediction window** — the period we are trying to predict. Including them as features would cause the model to trivially "cheat," producing inflated metrics that collapse on real data.

| Column(s) | Category | Reason to Drop |
|---|---|---|
| `target_event` | **Target Variable** | This IS our `y` label — never a feature |
| `target_actual_profit` | **Data Leakage** | Defined as "Incremental profit in future period." — future data |
| `target_revenue` | **Data Leakage** | Revenue accrued in the future prediction window |
| `target_customer_value` | **Data Leakage** | Customer value computed over the future window |
| `target_customer_value_lag1` | **Data Leakage** | Lagged version of `target_customer_value` — still future-derived |

**Action:** Drop all 5 from `X`. Use only `target_event` as `y`.

---

### 2b. Black-Box / SHAP-Incompatible Features (Latent Factors)

> [!CAUTION]
> Latent factors are dense numerical embeddings produced by a matrix factorisation or similar unsupervised model. They have **no human-readable meaning**. Including them would:
> 1. Undermine SHAP interpretability — a marketing manager cannot act on "view_latent_factor_7 = 0.42".
> 2. Violate the project's "Explainability is King" constraint.
> 3. Constitute a form of information leakage if the latent model was trained on the full dataset timeline.

| Column Range | Count | Reason to Drop |
|---|---|---|
| `view_latent_factor0` → `view_latent_factor40` | 41 | Black-box view-interaction embeddings |
| `purchase_latent_factor0` → `purchase_latent_factor17` | 18 | Black-box purchase embeddings |

**Total dropped:** 59 columns.

---

### 2c. Administrative / Identifier Columns

| Column | Reason to Drop |
|---|---|
| `row_id` | Arbitrary row index — no predictive signal |
| `user_id` | Customer identifier — high-cardinality, no causal signal |
| `time_step` | Snapshot month index — not a customer behaviour feature. **Kept aside (not as a feature) to build the temporal train/test split.** |

> [!IMPORTANT]
> `user_id` and `time_step` are also kept aside in a separate `meta` table: `time_step` defines the temporal split and `user_id` defines the groups for `GroupKFold` during tuning (see Section 5).

---

### 2d. Severe Multicollinearity

> [!WARNING]
> The dataset expands each base feature into **6 statistical aggregates** (mean, sum, min, max, stddev, cv). This creates intense multicollinearity — e.g., `purchase_count_sum` and `purchase_count_mean` are near-perfectly correlated across a homogeneous customer base. XGBoost is robust to multicollinearity (it splits on the most informative), but retaining all aggregates:
> - Bloats dimensionality (adds noise), slowing training
> - Distributes SHAP importance across redundant features, fragmenting interpretability

**Strategy: Retain only the `_mean` aggregates as the primary behavioural signals**, plus the dedicated ratio/lag/MA features which are non-redundant. Drop `_sum`, `_min`, `_max`, `_stddev`, `_cv` variants.

| Aggregate Suffix | Action |
|---|---|
| `_mean` | ✅ **KEEP** (best behavioural estimator per session) |
| `_sum` | ❌ Drop (highly correlated with _mean × session count) |
| `_min` | ❌ Drop (redundant; edge-case signal captured by _mean/_stddev) |
| `_max` | ❌ Drop (redundant) |
| `_stddev` | ❌ Drop (partially captured by _cv) |
| `_cv` | ❌ Drop (coefficient of variation; useful but adds collinearity) |

> [!NOTE]
> This reduces the core feature block from ~180 aggregate columns down to **~30 `_mean` columns**, vastly improving SHAP interpretability.

**Columns retained after multicollinearity reduction** (the `_mean` group, 30 cols):
`length_mean`, `start_year_mean`, `start_yearday_mean`, `start_month_mean`, `start_monthday_mean`, `start_week_mean`, `start_weekday_mean`, `start_isweekend_mean`, `start_hour_mean`, `haspurchase_mean`, `click_count_mean`, `view_count_mean`, `cart_count_mean`, `purchase_count_mean`, `time_to_click_mean`, `time_to_view_mean`, `time_to_cart_mean`, `time_to_purchase_mean`, `view_revenue_mean`, `cart_revenue_mean`, `purchase_revenue_mean`, `time_to_click_revenue_mean`, `time_to_view_revenue_mean`, `time_to_cart_revenue_mean`, `time_to_purchase_revenue_mean`, `session_number_mean`, `inter_session_time_mean`, `session_recency_mean`, `purchase_number_mean`, `inter_purchase_time_mean`, `purchase_recency_mean`

---

### 2e. Calendar-Period Features (added after the first model run)

> [!WARNING]
> The first model run ranked `start_year_mean` among the top-8 SHAP features. Inspecting the data showed why: churn rises from **9% in the oldest snapshot to 63% in the newest**, and the calendar features rise with the snapshot date. The model was partly learning *which month it is* rather than *how the customer behaves*.

| Column | Reason to Drop |
|---|---|
| `start_year_mean`, `start_month_mean`, `start_week_mean`, `start_yearday_mean`, `start_monthday_mean` | Encode the calendar date of the snapshot, not customer behaviour; act as a proxy for the period's churn rate |

`start_hour_mean`, `start_weekday_mean` and `start_isweekend_mean` are **kept**, because they describe a customer's shopping habits (time of day, weekday vs weekend).

**Total dropped:** 5 columns.

---

## 3. ✅ Final Feature Set (Implemented: 49 features)

After all drops, the working feature set is:

| Category | Features | Count |
|---|---|---|
| **R — Recency** | `session_recency_mean`, `purchase_recency_mean`, `inter_session_time_mean`, `inter_purchase_time_mean` | 4 |
| **F — Frequency** | `haspurchase_mean`, `click_count_mean`, `view_count_mean`, `cart_count_mean`, `purchase_count_mean`, `session_number_mean`, `purchase_number_mean`, `session_count_ratio`, `click_count_ratio`, `transaction_count_ratio`, `session_count_month_lag0–3`, `session_count_month_ma3`, `purchase_count_month_lag0–3`, `purchase_count_month_ma3` | 20 |
| **M — Monetary** | `view_revenue_mean`, `cart_revenue_mean`, `purchase_revenue_mean`, `purchase_revenue_month_lag0–3`, `purchase_revenue_month_ma3` | 8 |
| **Session Behaviour** | `length_mean`, `start_hour_mean`, `start_weekday_mean`, `start_isweekend_mean`, `time_to_click_mean`, `time_to_view_mean`, `time_to_cart_mean`, `time_to_purchase_mean` | 8 |
| **Revenue-Timing** | `time_to_click_revenue_mean`, `time_to_view_revenue_mean`, `time_to_cart_revenue_mean`, `time_to_purchase_revenue_mean` | 4 |
| **Customer Value (Historical)** | `customer_value_month_lag0–3`, `customer_value_month_ma3` | 5 |
| **TOTAL** | | **49 features** |

---

## 4. Columns to DROP — Full List Summary

| Category | Columns | Count |
|---|---|---|
| Leakage targets | `target_actual_profit`, `target_revenue`, `target_customer_value`, `target_customer_value_lag1` | 4 |
| View latent factors | `view_latent_factor0`–`view_latent_factor40` | 41 |
| Purchase latent factors | `purchase_latent_factor0`–`purchase_latent_factor17` | 18 |
| Identifiers | `row_id`, `user_id`, `time_step` | 3 |
| Aggregate redundancy (`_sum`) | All `*_sum` columns | 31 |
| Aggregate redundancy (`_min`) | All `*_min` columns | 31 |
| Aggregate redundancy (`_max`) | All `*_max` columns | 31 |
| Aggregate redundancy (`_stddev`) | All `*_stddev` columns | 31 |
| Aggregate redundancy (`_cv`) | All `*_cv` columns | 31 |
| Calendar-period features | `start_year/month/week/yearday/monthday_mean` | 5 |
| **TOTAL DROPPED** | | **226 columns** |

**Remaining columns: 49 features + 1 target (`target_event`) = 50 columns**

---

## 5. Implemented End-to-End Pipeline

> [!NOTE]
> The original plan used a random 80/20 stratified split, with imputation **before** the split. Both were changed after the audit found that each customer appears in up to 7 monthly snapshots: a random split puts the same customer in train and test, and imputing before the split leaks test-set statistics. The pipeline below is what `fyp_churn_pipeline.ipynb` implements.

```mermaid
flowchart TD
    A["Raw CSV\n(276 cols, 112,610 rows, 21,605 customers)"] --> B["Step 1: Load with pandas\ndtype=float32"]
    B --> C["Step 2: Drop 4 leakage targets,\n59 latent factors, 155 redundant aggregates,\n5 calendar-period features"]
    C --> D["Step 3: Keep user_id + time_step aside (meta)\nX = 49 features, y = target_event"]
    D --> E["Step 4: Temporal split\nTrain = snapshots 1–6 (91,005)\nTest = snapshot 0, newest (21,605)"]
    E --> F["Step 5: Median imputation\nfit on TRAIN only"]
    F --> G["Step 6: SMOTE on TRAIN only\n91,005 → 137,128 rows (50:50)"]
    G --> H["Step 7: Train 8 models\nLR, DT, RF, XGBoost, LightGBM\n+ tuned RF / XGBoost / LightGBM"]
    H --> I["Step 8: Tuning\nRandomizedSearchCV, GroupKFold on user_id,\nSMOTE inside each fold, scored on ROC-AUC"]
    I --> J["Step 9: Evaluate on snapshot 0\nROC-AUC (primary), F1, Precision, Recall"]
    J --> K["Step 10: Robustness check (train snapshots 2–6, test snapshot 1)\n+ paired bootstrap 95% CIs"]
    K --> L["Step 11: Select LightGBM (highest ROC-AUC, significant)\nSHAP TreeExplainer on LightGBM"]
    L --> M["Step 12: Rule-based retention engine\n+ Streamlit dashboard"]
```

---

## 6. Academic Rigour & Leakage Prevention Notes

| Concern | Mitigation |
|---|---|
| **Data Leakage (target)** | `target_actual_profit`, `target_revenue`, `target_customer_value*` dropped before any split |
| **Data Leakage (SMOTE)** | SMOTE applied **after** the split, only to the training set, and inside each CV fold during tuning |
| **Data Leakage (repeat customers)** | Temporal split by `time_step`; tuning folds grouped by `user_id` |
| **Data Leakage (imputation)** | Median imputer fitted on the training set only |
| **Period proxy features** | Calendar-period features dropped (Section 2e) |
| **Multicollinearity** | Only `_mean` aggregates retained; reduces VIF and improves SHAP readability |
| **Class Imbalance** | SMOTE on training set; test set remains natural distribution for real-world metrics |
| **Memory Efficiency** | Chunk-free full load; `dtype` narrowing (float32) where possible |
| **Reproducibility** | Fixed `random_state=42` throughout |

---

## 7. Summary of Drops vs. Keeps

```mermaid
xychart-beta
    title "Column Budget (276 total)"
    x-axis ["Leakage Targets", "Latent Factors", "Identifiers", "Redundant + Period", "KEPT (49 + target)"]
    y-axis "Number of Columns" 0 --> 160
    bar [4, 59, 3, 160, 50]
```

---

> [!IMPORTANT]
> **Implemented.** This audit is applied in Steps 3–8 of `fyp_churn_pipeline.ipynb`. Section 2e (calendar-period features) and the temporal split in Section 5 were added after the first model run revealed the period effect and the repeated-customer structure.

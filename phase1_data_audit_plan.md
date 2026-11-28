# Phase 1: Data Audit & Methodology Plan
**Project:** FYP — E-Commerce Customer Churn Prediction (REES46 Dataset)  
**Prepared by:** ML Co-Pilot  
**Status:** ✅ Approved & Fully Implemented

---

## 1. Dataset Overview

| Property | Value |
|---|---|
| File | `rees46_customer_model.csv` (~261 MB) |
| Rows | ~112,000 customers |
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
| `time_step` | Dataset construction timestep — not a customer behaviour feature |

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

## 3. ✅ Final Feature Set (Proposed)

After all drops, the working feature set is:

| Category | Features | Count |
|---|---|---|
| **R — Recency** | `session_recency_mean`, `purchase_recency_mean`, `inter_session_time_mean`, `inter_purchase_time_mean` | 4 |
| **F — Frequency** | `haspurchase_mean`, `click_count_mean`, `view_count_mean`, `cart_count_mean`, `purchase_count_mean`, `session_number_mean`, `purchase_number_mean`, `session_count_ratio`, `click_count_ratio`, `transaction_count_ratio`, `session_count_month_lag0–3`, `session_count_month_ma3`, `purchase_count_month_lag0–3`, `purchase_count_month_ma3` | 18 |
| **M — Monetary** | `view_revenue_mean`, `cart_revenue_mean`, `purchase_revenue_mean`, `purchase_revenue_month_lag0–3`, `purchase_revenue_month_ma3` | 9 |
| **Session Behaviour** | `length_mean`, `start_hour_mean`, `start_weekday_mean`, `start_isweekend_mean`, `time_to_click_mean`, `time_to_view_mean`, `time_to_cart_mean`, `time_to_purchase_mean` | 8 |
| **Revenue-Timing** | `time_to_click_revenue_mean`, `time_to_view_revenue_mean`, `time_to_cart_revenue_mean`, `time_to_purchase_revenue_mean` | 4 |
| **Customer Value (Historical)** | `customer_value_month_lag0–3`, `customer_value_month_ma3` | 5 |
| **Temporal Seasonality** | `start_year_mean`, `start_month_mean`, `start_monthday_mean`, `start_yearday_mean`, `start_week_mean` | 5 |
| **TOTAL** | | **~53 features** |

> [!NOTE]
> The column `start_year_mean` may have near-zero variance if the dataset covers a narrow time window. It will be evaluated and dropped if its variance is effectively zero.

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
| **TOTAL DROPPED** | | **~221 columns** |

**Remaining columns: ~55 features + 1 target = ~56 columns**

---

## 5. Proposed End-to-End Pipeline

```mermaid
flowchart TD
    A["Raw CSV\n(276 cols, ~112k rows)"] --> B["Step 1: Load with pandas\nnrows=None, dtype=float32 for efficiency"]
    B --> C["Step 2: Drop leakage columns\ntarget_actual_profit, target_revenue,\ntarget_customer_value, target_customer_value_lag1"]
    C --> D["Step 3: Drop black-box columns\nview_latent_factor0–40\npurchase_latent_factor0–17"]
    D --> E["Step 4: Drop identifiers\nrow_id, user_id, time_step"]
    E --> F["Step 5: Drop redundant aggregates\n*_sum, *_min, *_max, *_stddev, *_cv"]
    F --> G["Step 6: Separate X and y\nX = all remaining feature cols\ny = target_event"]
    G --> H["Step 7: Impute missing values\nSimpleImputer strategy='median'"]
    H --> I["Step 8: 80/20 Stratified Train/Test Split\ntest_size=0.2, stratify=y, random_state=42"]
    I --> J["Step 9: Apply SMOTE to TRAIN ONLY\nSMOTE on X_train, y_train\nX_train_res, y_train_res"]
    J --> K["Step 10: Export to CSV\nX_train_res + y_train_res → train_balanced.csv\nX_test + y_test → test_clean.csv"]
    K --> L["Step 11: Train XGBClassifier\nscale_pos_weight auto, eval_metric='logloss'"]
    L --> M["Step 12: Evaluate\nClassification Report\nConfusion Matrix"]
    M --> N["Step 13: SHAP Analysis\nTreeExplainer → summary_plot (bar + dot)"]
    N --> O["Step 14: Business Report\nTop-3 churn drivers in plain English"]
```

---

## 6. Academic Rigour & Leakage Prevention Notes

| Concern | Mitigation |
|---|---|
| **Data Leakage (target)** | `target_actual_profit`, `target_revenue`, `target_customer_value*` dropped before any split |
| **Data Leakage (SMOTE)** | SMOTE applied **after** train/test split, only to `X_train` |
| **Multicollinearity** | Only `_mean` aggregates retained; reduces VIF and improves SHAP readability |
| **Class Imbalance** | SMOTE on training set; test set remains natural distribution for real-world metrics |
| **Memory Efficiency** | Chunk-free full load; `dtype` narrowing (float32) where possible |
| **Reproducibility** | Fixed `random_state=42` throughout |

---

## 7. Summary of Drops vs. Keeps

```mermaid
xychart-beta
    title "Column Budget (276 total)"
    x-axis ["Leakage Targets", "Latent Factors", "Identifiers", "Redundant Aggregates", "KEPT Features"]
    y-axis "Number of Columns" 0 --> 160
    bar [4, 59, 3, 155, 55]
```

---

> [!IMPORTANT]
> **Awaiting your approval before writing Phase 2 code.**  
> Please confirm or request changes to:  
> 1. The multicollinearity reduction strategy (keeping only `_mean` variants)  
> 2. The final feature set composition  
> 3. Any additional columns you'd like to include or exclude

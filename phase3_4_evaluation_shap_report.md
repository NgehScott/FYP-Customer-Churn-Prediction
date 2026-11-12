# Phase 3 & 4: Model Evaluation & SHAP Explainability Report
**Project:** Final Year Project (FYP) — E-Commerce Customer Churn Prediction  
**Dataset:** REES46 Customer Model (54 Clean Features, Untouched Ground-Truth Test Set)  
**Status:** ✅ Completed & Evaluated

---

## 1. Executive Summary & Verification

The pipeline has been executed with strict academic rigour. Both exported datasets have been verified in the local workspace:

| Dataset | File | Rows | Columns | Class 0 (Retained) | Class 1 (Churned) | Churn Rate | Methodology Note |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Training Set** | [train_balanced.csv](file:///c:/Users/User/Documents/FYP_Churn_Project/train_balanced.csv) | **122,368** | 55 | 61,184 | 61,184 | **50.00%** | Balanced using **SMOTE on training data only** |
| **Test Set** | [test_clean.csv](file:///c:/Users/User/Documents/FYP_Churn_Project/test_clean.csv) | **22,522** | 55 | 15,296 | 7,226 | **32.08%** | **Untouched real-world distribution** (Zero leakage) |

> [!IMPORTANT]
> **Zero Data Leakage Confirmed:** All 4 future target variables (`target_actual_profit`, `target_revenue`, `target_customer_value`, `target_customer_value_lag1`) and all 59 black-box latent factor embeddings were eliminated prior to model fitting. SMOTE was fitted exclusively on the 80% training split.

---

## 2. Multi-Model Performance Comparison (Phase 3)

Three ensemble architectures were trained on the balanced training set and evaluated on the untouched 22,522-customer test set:

![Model Comparison](file:///C:/Users/User/.gemini/antigravity/brain/5c278da6-e8c0-4fe9-82ce-fefdf1adc977/model_comparison.png)

### Performance Table (Class 1 — Churned Customers)

| Model | Precision | Recall | F1-Score | Overall Accuracy | Caught Churners (TP) | Missed Churners (FN) | False Alarms (FP) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **🌲 Random Forest** | 0.788 | **0.731** 🏆 | **0.759** 🏆 | 85.08% | **5,284** | **1,942** | 1,419 |
| **⚡ Baseline XGBoost** | **0.826** 🏆 | 0.696 | 0.756 | **85.56%** 🏆 | 5,032 | 2,194 | **1,059** |
| **🔧 Tuned XGBoost** | 0.821 | 0.694 | 0.752 | 85.31% | 5,011 | 2,215 | 1,094 |

---

## 3. Confusion Matrix Breakdown & Business Trade-offs

![Confusion Matrices](file:///C:/Users/User/.gemini/antigravity/brain/5c278da6-e8c0-4fe9-82ce-fefdf1adc977/confusion_matrices_comparison.png)

### Academic & Business Insights:

```mermaid
flowchart LR
    A["Marketing Strategy"] --> B{"Intervention Cost"}
    B -->|Low Cost e.g., Push/Email| C["Select Random Forest\nRecall = 73.1%, F1 = 0.759\nCatches 252 more churners"]
    B -->|High Cost e.g., Cash Discounts| D["Select Baseline XGBoost\nPrecision = 82.6%\nSaves 360 wasted discounts"]
```

1. **Why Random Forest Wins on Recall (73.1%) and F1 (0.759):**  
   Random Forest's bagging mechanism and deeper tree aggregation caught **5,284 actual churners** (252 more than XGBoost), leaving only 1,942 missed churners. In retention marketing where customer acquisition cost (CAC) significantly exceeds retention cost, Random Forest delivers the highest total risk coverage.
2. **Why Baseline XGBoost Wins on Precision (82.6%):**  
   XGBoost gradient boosting makes fewer false positive predictions (**only 1,059 false alarms** vs 1,419 for Random Forest). When budget is constrained and retention incentives are expensive (e.g., \$20 credit vouchers), XGBoost prevents giving margin-eroding discounts to loyal customers who were not going to leave.
3. **Hyperparameter Tuning Observation (Academic Justification):**  
   Baseline XGBoost and Tuned XGBoost yielded virtually identical results (0.756 vs 0.752 F1). In tabular datasets with SMOTE pre-balancing and tree regularization (`colsample_bytree=0.8`, `subsample=0.8`), standard tree parameters already operate near the Pareto efficiency boundary.

---

## 4. SHAP Explainability Analysis (Phase 4)

Using `shap.TreeExplainer` on the test set, we unpack the decision mechanics of the model:

### Global Feature Importance (Top 20 Features)
![SHAP Bar Plot](file:///C:/Users/User/.gemini/antigravity/brain/5c278da6-e8c0-4fe9-82ce-fefdf1adc977/shap_bar_plot.jpg)

### Directional Impact (SHAP Dot Plot)
![SHAP Dot Plot](file:///C:/Users/User/.gemini/antigravity/brain/5c278da6-e8c0-4fe9-82ce-fefdf1adc977/shap_dot_plot.jpg)

---

## 5. Plain-English Interpretation of Top 3 Churn Drivers

### 🏆 Driver #1: `purchase_number_mean` (Cumulative Order History)
- **Metric Mean |SHAP|:** ~0.96
- **What the Dot Plot Shows:** High values (red dots) push strongly towards positive SHAP values (increasing churn risk), while lower values (blue dots) push towards negative SHAP values (retention).
- **Domain Explanation:** This reflects customer lifecycle saturation and dormancy among historical repeat buyers. In e-commerce, customers with high historical order counts who subsequently cease engagement have high churn hazard because they have completed their purchasing lifecycle or shifted to a competitor. Newer customers, conversely, are still in active consideration phases.
- **Actionable Business Strategy:** Create a **"Dormant VIP Win-Back"** campaign offering exclusive loyalty status perks or product bundle upgrades to historically high-frequency buyers once their regular re-order interval passes.

---

### 🏆 Driver #2: `session_count_month_lag0` (Recent Monthly Session Frequency)
- **Metric Mean |SHAP|:** ~0.96
- **What the Dot Plot Shows:** Low values (blue dots) push heavily to the right ($+SHAP > 0$, sharply elevating churn probability). High values (red dots) push strongly to the left ($-SHAP < 0$, strong retention indicator).
- **Domain Explanation:** Immediate engagement recency is the single strongest negative predictor of churn. A customer who visited 0 or 1 time in the last 30 days is displaying classic pre-churn behavioral withdrawal.
- **Actionable Business Strategy:** Implement an **automated trigger at Day 14 of inactivity**: send personalized mobile app push notifications or browse-abandonment emails showcasing items related to their last viewed categories before total churn occurs.

---

### 🏆 Driver #3: `purchase_count_month_lag0` (Immediate Monthly Transaction Volume)
- **Metric Mean |SHAP|:** ~0.49
- **What the Dot Plot Shows:** Low/Zero recent purchases (blue dots) extend towards positive churn log-odds, whereas customers with active monthly orders (red dots) are solidly protected against churn.
- **Domain Explanation:** Validates the classic RFM **Recency** and **Frequency** principle. Recent cash transactions signify active utility and brand satisfaction. When 30-day transactions drop to zero, churn probability spikes.
- **Actionable Business Strategy:** Deploy time-sensitive **"Next Order Discount"** coupons (e.g., 10% off if purchased within 7 days) immediately following any 3-week lapse in transactions.

---

## 6. Summary Checklist for FYP Thesis / Defense

| FYP Requirement | Status | Evidence in Project |
|:---|:---:|:---|
| **RFM Feature Engineering** | ✅ Met | Recency (`session_recency`, `purchase_recency`), Frequency (`session_count_lag*`, `purchase_number`), Monetary (`purchase_revenue_month_lag*`) |
| **Zero Data Leakage** | ✅ Met | Future targets dropped; SMOTE fitted only on $X_{train}$ |
| **Handling Class Imbalance** | ✅ Met | SMOTE achieved 50:50 training balance (122,368 rows); test set preserved natural 32% distribution |
| **Model Comparison** | ✅ Met | Random Forest (F1: 0.759) vs Baseline XGBoost (Prec: 0.826) vs Tuned XGBoost |
| **Model Explainability** | ✅ Met | TreeExplainer bar & dot plots with actionable marketing translations |

# Phase 3 & 4: Model Evaluation & SHAP Explainability Report
**Project:** Final Year Project (FYP) — E-Commerce Customer Churn Prediction
**Dataset:** REES46 Customer Model (49 interpretable RFM-style features)
**Evaluation scheme:** Temporal hold-out (newest monthly snapshot, 21,605 customers), plus a second hold-out (snapshot 1) as a robustness check
**Status:** ✅ Evaluated: 8 models · significance tested (paired bootstrap) · **deployed model: LightGBM**

---

## 1. Data Used for Evaluation

| Dataset | File | Rows | Columns | Class 0 (Retained) | Class 1 (Churned) | Churn Rate | Note |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Training set (before SMOTE)** | — | 91,005 | 49 + target | 68,564 | 22,441 | 24.66% | Snapshots 1–6 (older months) |
| **Training set (after SMOTE)** | `train_balanced.csv` | **137,128** | 49 + target | 68,564 | 68,564 | **50.00%** | SMOTE applied to the training set only |
| **Test set** | `test_clean.csv` | **21,605** | 49 + target | 7,916 | 13,689 | **63.36%** | Snapshot 0 (newest month), untouched |

> [!IMPORTANT]
> **Leakage controls:**
> * The 4 future-derived target columns and all 59 latent factors were removed.
> * The 5 calendar-period features (`start_year/month/week/yearday/monthday_mean`) were removed. They identify *when* a snapshot was taken, not how the customer behaves.
> * The data has 112,610 rows but only 21,605 customers (up to 7 monthly snapshots each), so the split is **by time**, not at random. A random split would place the same customer in both train and test.
> * Imputation medians and SMOTE are fitted on the training set only. During tuning, SMOTE runs inside each cross-validation fold, and folds are grouped by `user_id`.

> [!NOTE]
> Churn is the **majority** class in the test month (63.4%), against 24.7% in training. Predicting "churn" for everyone would already give 63.4% accuracy. **ROC-AUC is therefore the primary metric**; Precision, Recall, F1 and Accuracy (at threshold 0.50) are reported alongside it.

---

## 2. Models Compared (Phase 3)

| Group | Models | Purpose |
|:---|:---|:---|
| Simple baselines | Logistic Regression (standardised features), Decision Tree (max depth 8) | Test whether a complex model is needed |
| Ensembles, default settings | Random Forest, XGBoost, LightGBM | Top tabular algorithms in the literature review (LightGBM was best in Siam et al., 2025) |
| Ensembles, tuned | Tuned RF, Tuned XGBoost, Tuned LightGBM | **Equal tuning budget**: RandomizedSearchCV, 15 candidates × 3 customer-grouped folds, scored on ROC-AUC |

---

## 3. Results on the Main Test Set (Snapshot 0)

![ROC Curves](roc_curves.png)
![Model Comparison](model_comparison.png)

| Rank | Model | Group | ROC-AUC | F1 | Precision | Recall | Accuracy | TP | FN | FP | TN |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | **LightGBM** (deployed) | Ensemble | **0.8814** | 0.8029 | **0.9049** | 0.7216 | 0.7756 | 9,878 | 3,811 | 1,038 | 6,878 |
| 2 | Tuned LightGBM | Tuned | 0.8808 | 0.8004 | 0.9040 | 0.7181 | 0.7731 | 9,830 | 3,859 | 1,044 | 6,872 |
| 3 | Random Forest | Ensemble | 0.8800 | **0.8330** | 0.8653 | 0.8031 | **0.7960** | 10,993 | 2,696 | 1,711 | 6,205 |
| 4 | Tuned Random Forest | Tuned | 0.8799 | 0.8215 | 0.8793 | 0.7708 | 0.7878 | 10,552 | 3,137 | 1,448 | 6,468 |
| 5 | Tuned XGBoost | Tuned | 0.8798 | 0.8077 | 0.8980 | 0.7339 | 0.7786 | 10,047 | 3,642 | 1,141 | 6,775 |
| 6 | XGBoost | Ensemble | 0.8781 | 0.7993 | 0.9018 | 0.7177 | 0.7716 | 9,825 | 3,864 | 1,070 | 6,846 |
| 7 | Decision Tree | Baseline | 0.8745 | 0.8285 | 0.8698 | 0.7909 | 0.7925 | 10,827 | 2,862 | 1,620 | 6,296 |
| 8 | Logistic Regression | Baseline | 0.7879 | 0.8176 | 0.7266 | **0.9346** | 0.7358 | 12,794 | 895 | 4,813 | 3,103 |

![Confusion Matrices](confusion_matrices_comparison.png)

---

## 4. Robustness Check (Second Temporal Hold-out)

Each model was re-trained with the same settings (including the tuned hyperparameters) on **snapshots 2–6** and tested on **snapshot 1**. Imputation and SMOTE were re-fitted on that training set only.

| Model | ROC-AUC (test: snapshot 0) | ROC-AUC (test: snapshot 1) | Rank (s0) | Rank (s1) | Mean ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| LightGBM | 0.8814 | 0.9086 | 1 | 1 | **0.8950** |
| Tuned LightGBM | 0.8808 | 0.9080 | 2 | 2 | 0.8944 |
| Tuned XGBoost | 0.8798 | 0.9076 | 5 | 3 | 0.8937 |
| Tuned Random Forest | 0.8799 | 0.9059 | 4 | 4 | 0.8929 |
| XGBoost | 0.8781 | 0.9054 | 6 | 5 | 0.8918 |
| Random Forest | 0.8800 | 0.9020 | 3 | 6 | 0.8910 |
| Decision Tree | 0.8745 | 0.8995 | 7 | 7 | 0.8870 |
| Logistic Regression | 0.7879 | 0.8174 | 8 | 8 | 0.8027 |

Every model scores higher on snapshot 1 than on snapshot 0. The newest month is harder to predict: its churn rate is much higher (63% vs 38%), so it differs more from the training months. On both hold-outs the two simple baselines rank last and the two LightGBM models rank first; the four other ensembles stay close together in the middle.

### 4b. Is the difference real? — Paired bootstrap 95% confidence intervals

The test set (21,605 customers) was resampled with replacement **1,000 times**; in each resample every model was scored on the *same* customers (paired bootstrap), so the differences between models are compared fairly. Differences are relative to the deployed model, LightGBM. A difference is **significant** when its 95% CI does not include 0.

| Model | ROC-AUC | 95% CI | Difference vs LightGBM | 95% CI of difference | Significant? |
|:---|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** | **0.8814** | [0.8771, 0.8857] | — | — | reference |
| Tuned LightGBM | 0.8808 | [0.8764, 0.8851] | −0.0007 | [−0.0013, +0.0001] | no |
| Random Forest | 0.8800 | [0.8755, 0.8842] | −0.0015 | [−0.0026, −0.0002] | yes |
| Tuned Random Forest | 0.8799 | [0.8755, 0.8844] | −0.0016 | [−0.0026, −0.0005] | yes |
| Tuned XGBoost | 0.8798 | [0.8755, 0.8841] | −0.0016 | [−0.0023, −0.0009] | yes |
| XGBoost | 0.8781 | [0.8737, 0.8825] | −0.0034 | [−0.0044, −0.0023] | yes |
| Decision Tree | 0.8745 | [0.8700, 0.8790] | −0.0069 | [−0.0087, −0.0052] | yes |
| Logistic Regression | 0.7879 | [0.7814, 0.7942] | −0.0937 | [−0.0989, −0.0886] | yes |

**Reading the table:** each model's own 95% CI overlaps with LightGBM's, yet the *paired* differences are significant. The paired test is more sensitive because it compares the models on exactly the same customers, cancelling out the variation that comes from which customers happen to be in the sample.

---

## 5. Interpretation

1. **A non-linear model is justified.** Every tree-based model beats Logistic Regression by **+0.08 to +0.09 ROC-AUC** on both hold-outs. Churn depends on thresholds and interactions (e.g. "zero visits last month" combined with purchase history), which a linear model cannot capture.

2. **LightGBM is the best model — by a small but real margin.** All six ensembles lie within **0.004 ROC-AUC** on snapshot 0 and **0.007** on snapshot 1. LightGBM ranks first on **both** hold-outs, and the paired bootstrap (Section 4b) shows its lead is statistically significant over every other model except Tuned LightGBM — e.g. **+0.0016** over Tuned XGBoost (95% CI [+0.0009, +0.0023]). In practical terms the gain is small: it changes the ranking of very few customers.

3. **Ensembles beat a single tree, but only slightly** (+0.003 to +0.009 ROC-AUC). The 49 engineered features already make the problem fairly easy for any tree model; the ensembles add stability and a small, consistent gain.

4. **Hyperparameter tuning gave little or no gain.**

   | Ensemble | Tuning gain (s0) | Tuning gain (s1) |
   |:---|:---:|:---:|
   | Random Forest | −0.0001 | +0.0039 |
   | XGBoost | +0.0017 | +0.0022 |
   | LightGBM | −0.0006 | −0.0006 |

   This is a valid finding rather than a failure. With well-engineered features and a large training set, the library defaults are already close to optimal, and the remaining error comes from the data (for example the shift in churn rate between months), not the hyperparameters. It qualifies the proposal's research gap on tuning: in this study, tuning was carried out but **did not materially improve** performance.

5. **The models sit at different points on the precision–recall trade-off.** At threshold 0.50:
   * the boosting models are **precision-oriented** (about 0.90 precision, 0.72–0.73 recall);
   * Random Forest is **recall-oriented** (0.80 recall, 0.87 precision);
   * Logistic Regression catches the most churners (0.93 recall) but raises 4,813 false alarms.

   The models are trained on 50:50 SMOTE data but tested on a 63% churn month, so their probabilities are not calibrated to the test month. The **threshold slider** in the dashboard lets the user move any model along this trade-off; lowering the threshold raises recall for the boosting models.

---

## 6. Model Selection

**Deployed model: LightGBM (default settings).**

* It has the **highest ROC-AUC on both temporal hold-outs** (0.8814 on snapshot 0, 0.9086 on snapshot 1).
* Its lead over every other model except Tuned LightGBM is **statistically significant** (Section 4b).
* Tuning did not improve it (Tuned LightGBM: 0.8808, difference not significant), so the simpler default configuration is kept.
* It provides **exact Tree SHAP values natively** (`pred_contrib`), which the SHAP analysis, the per-customer explanations and the SHAP-gated retention rules use.

**Relation to the proposal:** XGBoost was the model planned in the proposal, based on its strong record in the churn literature. The benchmark tested that choice against strong alternatives; LightGBM performed slightly but significantly better, so it was adopted. The SHAP drivers of the two models are nearly identical (Section 7), so the business conclusions do not depend on this choice.

**Trade-off at the default threshold:** at 0.50, LightGBM is precision-oriented (precision 0.905, recall 0.722). If catching more churners matters more than avoiding wasted offers, the decision threshold can be lowered — the dashboard's Profit Planner recommends the most profitable threshold for a given offer cost and success rate.

---

## 7. SHAP Explainability (Phase 4)

SHAP `TreeExplainer` on the deployed **LightGBM** model, using a 2,000-customer sample of the test set:

<p align="center">
  <img src="shap_bar_plot.png" width="48%" alt="SHAP Bar Plot" />
  <img src="shap_dot_plot.png" width="48%" alt="SHAP Dot Plot" />
</p>

### Top 10 features (`shap_summary.csv`)

*Direction* is the correlation between a feature's value and its SHAP value: negative means higher values **lower** churn risk.

| Rank | Feature | Mean \|SHAP\| | Direction | Interpretation |
|:---:|:---|:---:|:---:|:---|
| 1 | `session_count_month_lag0` | **0.784** | −0.51 | Visits in the last month. Zero visits sharply raises risk; any recent visit lowers it. |
| 2 | `purchase_number_mean` | **0.708** | +0.05 (non-linear) | Purchase history depth. Customers with very few purchases so far (new buyers) are the least likely to churn; established customers carry higher baseline risk. |
| 3 | `session_count_month_ma3` | 0.565 | −0.43 | 3-month average visits. No visits across recent months is high risk. |
| 4 | `purchase_count_month_lag0` | 0.385 | −0.69 | Orders in the last month. Any order strongly protects against churn. |
| 5 | `session_count_month_lag1` | 0.280 | −0.27 | Visits in the previous month. A falling visit trend is a warning sign. |
| 6 | `purchase_count_month_lag1` | 0.136 | −0.49 | Orders in the previous month. |
| 7 | `session_count_month_lag2` | 0.128 | −0.25 | Visits 2 months ago. |
| 8 | `inter_purchase_time_mean` | 0.114 | −0.23 | Average gap between orders. |
| 9 | `purchase_count_month_lag2` | 0.097 | −0.42 | Orders 2 months ago. |
| 10 | `inter_session_time_mean` | 0.093 | −0.15 | Average gap between visits. |

Further down the ranking, `purchase_recency_mean` (direction +0.76) shows the expected pattern: the longer since the last purchase, the higher the risk. `purchase_count_month_ma3` has high values pushing risk *up*, which matches a falling order trend (a high 3-month average with fewer recent orders) — the situation targeted by rule R6.

**Consistency check:** the top 5 drivers are the same features as for Tuned XGBoost (only the order of #4 and #5 swaps), so the explanation is stable across boosting algorithms.

**Overall pattern:** recent **frequency** (visits and orders in the last 1–3 months) dominates the model. Monetary features have only small effects.

> [!NOTE]
> **About `purchase_number_mean`:** in the newest snapshot, customers with an average purchase number of 5 or less (about 360 new buyers) churned at only 0.4–2.9%, against about 64% for everyone else. The blue points on the far left of the dot plot are these new, still-active customers, **not** loyal VIPs.

---

## 8. From Insight to Action (Objective 3)

The SHAP drivers above are turned into recommendations by the rule engine in `retention_rules.py`. A rule fires only if its IF-condition holds **and** the SHAP values of its driver features show that this behaviour is pushing the customer towards churn.

| SHAP driver | Rule (segment) | Recommended action |
|:---|:---|:---|
| Zero visits last month, top-25% spender | R1 — Lapsed high-value customer | VIP win-back: personal outreach plus an exclusive loyalty reward |
| Zero visits last month, active before | R2 — Recently gone dormant | Re-engagement push / email with recently viewed products |
| No visits for 3 months | R7 — Long-term inactive | Low-cost "we miss you" email; drop from paid campaigns if no response |
| Visiting, high cart activity, no order | R3 — Cart abandoner | Cart reminder with a checkout incentive |
| Visiting but no order last month | R4 — Browsing but not buying | Time-limited voucher (7 days) |
| Visits below half the 3-month average | R5 — Declining visit frequency | Personalised recommendations plus bonus loyalty points |
| Orders below half the 3-month average | R6 — Declining order frequency | Cross-sell / bundle offer |

---

## 9. Limitations & Possible Extensions

* **Significance on one test month.** The paired bootstrap was run on snapshot 0 only; LightGBM also ranked first on snapshot 1, but the significance of that hold-out was not tested separately.
* **Small practical margins.** LightGBM's lead is statistically significant but small (at most 0.0034 ROC-AUC over the other ensembles).
* **Probabilities are not calibrated** to the test month's 63% churn rate (because of SMOTE and the shift in churn rate). The decision threshold could be chosen on a validation month, or the probabilities calibrated.
* **Two temporal hold-outs only.** A rolling evaluation over more months would strengthen the robustness claim.
* **Rule cost levels are indicative** (Low/Medium/High), not real campaign costs.

---

## 10. Summary Checklist for the FYP Thesis & Viva

| FYP requirement | Status | Evidence |
|:---|:---:|:---|
| Objective 1 — behavioural feature analysis | ✅ | Phase 1 audit (276 → 49 features); SHAP top drivers (Section 7) |
| Leakage prevention | ✅ | Temporal split, period features dropped, train-only imputation/SMOTE, grouped CV |
| Class imbalance handling | ✅ | SMOTE on training data only (91,005 → 137,128 rows); test set keeps its natural distribution |
| Objective 2 — model comparison & proposal | ✅ | 8 models ranked by ROC-AUC, robustness check, paired-bootstrap significance test, LightGBM selected (Sections 3–6) |
| Explainable AI | ✅ | SHAP global (bar and dot) plus per-customer explanations in the dashboard |
| Objective 3 — dashboard + rule-based recommendations | ✅ | Streamlit `app.py` (7 tabs) with the Retention Action List, SHAP-gated rules (`retention_rules.py`), Profit Planner (RM) and batch scoring |

# 🛒 ChurnSight — E-Commerce Customer Churn Prediction & Explainable AI (XAI) Retention System

> *See who's leaving, and why.*

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-green.svg)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-brightgreen.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)

An end-to-end Machine Learning and Explainable AI (XAI) system that predicts customer churn on an e-commerce platform, explains each prediction, and recommends a retention action. Built as an undergraduate **Final Year Project (FYP)** on the **REES46 eCommerce customer model dataset**.

---

## 📌 Executive Summary

Acquiring a new customer is estimated to cost **5× to 7× more** than keeping an existing one. This project:
1. **Detects at-risk customers early** — eight models (two simple baselines, three ensembles, three tuned ensembles) are compared on a leak-free temporal hold-out.
2. **Prevents data leakage** — future-derived targets, black-box latent factors and calendar-period features are removed, and the train/test split is by time, so no customer's future is used to predict their past.
3. **Explains predictions (XAI)** — SHAP shows which behaviours push each customer towards churn.
4. **Recommends actions** — a SHAP-guided rule-based engine (`retention_rules.py`) turns each prediction into a concrete retention action, delivered through a Streamlit dashboard.

---

## 🔬 Methodology

```
                         [ REES46 Raw Dataset ]
          112,610 monthly snapshots of 21,605 customers × 276 columns
                                   │
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │ PHASE 1: DATA AUDIT                              │
          │ • Drop 4 future-leakage targets                  │
          │ • Drop 59 black-box latent factors, 3 IDs        │
          │ • Drop 155 redundant aggregates (_sum/_min/...)  │
          │ • Drop 5 calendar-period features (start_year…)  │
          │ • Keep 49 interpretable RFM-style features       │
          └────────────────────────┬─────────────────────────┘
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │ PHASE 2: TEMPORAL SPLIT & PRE-PROCESSING         │
          │ • Train: snapshots 1–6 (91,005 rows, 24.7% churn)│
          │ • Test:  snapshot 0, newest (21,605, 63.4% churn)│
          │ • Median imputation fitted on train only         │
          │ • SMOTE on train only → 137,128 rows (50:50)     │
          └────────────────────────┬─────────────────────────┘
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │ PHASE 3: 8-MODEL BENCHMARK (ranked by ROC-AUC)   │
          │ • Baselines: Logistic Regression, Decision Tree  │
          │ • Ensembles: Random Forest, XGBoost, LightGBM    │
          │ • Tuned: RF, XGBoost, LightGBM (equal budget,    │
          │   customer-grouped CV, SMOTE inside each fold)   │
          │ • Robustness: 2nd hold-out (train 2–6, test 1)   │
          └────────────────────────┬─────────────────────────┘
                                   ▼
          ┌──────────────────────────────────────────────────┐
          │ PHASE 4 & 5: SHAP + RULE ENGINE + DASHBOARD      │
          │ • SHAP TreeExplainer (global + per customer)     │
          │ • SHAP-gated IF-THEN retention rules             │
          │ • Streamlit dashboard with action list export    │
          └──────────────────────────────────────────────────┘
```

**Why a temporal split?** Each customer appears in up to 7 monthly snapshots. A random split would put the same customer in both train and test and inflate the scores. Training on older snapshots and testing on the newest one matches real use: learn from the past, predict next month.

---

## 📊 Model Evaluation (8 Models)

Evaluated on the **untouched newest snapshot (21,605 customers, 63.4% churn)**. Ranked by **ROC-AUC**, which does not depend on the decision threshold. Precision, Recall, F1 and Accuracy are at threshold 0.50. Predicting "churn" for everyone would already give 63.4% accuracy, so accuracy alone is misleading.

| Rank | Model | Group | ROC-AUC | F1 | Precision | Recall | Accuracy |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|
| 1 | **LightGBM** (deployed) | Ensemble | **0.8814** | 0.8029 | **0.9049** | 0.7216 | 0.7756 |
| 2 | Tuned LightGBM | Tuned ensemble | 0.8808 | 0.8004 | 0.9040 | 0.7181 | 0.7731 |
| 3 | Random Forest | Ensemble | 0.8800 | **0.8330** | 0.8653 | 0.8031 | **0.7960** |
| 4 | Tuned Random Forest | Tuned ensemble | 0.8799 | 0.8215 | 0.8793 | 0.7708 | 0.7878 |
| 5 | Tuned XGBoost | Tuned ensemble | 0.8798 | 0.8077 | 0.8980 | 0.7339 | 0.7786 |
| 6 | XGBoost | Ensemble | 0.8781 | 0.7993 | 0.9018 | 0.7177 | 0.7716 |
| 7 | Decision Tree | Baseline | 0.8745 | 0.8285 | 0.8698 | 0.7909 | 0.7925 |
| 8 | Logistic Regression | Baseline | 0.7879 | 0.8176 | 0.7266 | **0.9346** | 0.7358 |

### Robustness check — second temporal hold-out

Every model was re-trained on snapshots 2–6 and tested on snapshot 1:

| Model | ROC-AUC (test: snapshot 0) | ROC-AUC (test: snapshot 1) | Mean |
|:---|:---:|:---:|:---:|
| LightGBM | 0.8814 | 0.9086 | **0.8950** |
| Tuned LightGBM | 0.8808 | 0.9080 | 0.8944 |
| Tuned XGBoost | 0.8798 | 0.9076 | 0.8937 |
| Tuned Random Forest | 0.8799 | 0.9059 | 0.8929 |
| XGBoost | 0.8781 | 0.9054 | 0.8918 |
| Random Forest | 0.8800 | 0.9020 | 0.8910 |
| Decision Tree | 0.8745 | 0.8995 | 0.8870 |
| Logistic Regression | 0.7879 | 0.8174 | 0.8027 |

### Is the difference real? — Paired bootstrap 95% confidence intervals

The test set was resampled 1,000 times (the same resampled customers for every model). Differences are relative to the deployed LightGBM model; a difference is significant when its 95% CI does not include 0.

| Model | ROC-AUC [95% CI] | Difference vs LightGBM [95% CI] | Significant? |
|:---|:---:|:---:|:---:|
| **LightGBM** | **0.8814** [0.8771, 0.8857] | — | reference |
| Tuned LightGBM | 0.8808 [0.8764, 0.8851] | −0.0007 [−0.0013, +0.0001] | no |
| Random Forest | 0.8800 [0.8755, 0.8842] | −0.0015 [−0.0026, −0.0002] | yes |
| Tuned Random Forest | 0.8799 [0.8755, 0.8844] | −0.0016 [−0.0026, −0.0005] | yes |
| Tuned XGBoost | 0.8798 [0.8755, 0.8841] | −0.0016 [−0.0023, −0.0009] | yes |
| XGBoost | 0.8781 [0.8737, 0.8825] | −0.0034 [−0.0044, −0.0023] | yes |
| Decision Tree | 0.8745 [0.8700, 0.8790] | −0.0069 [−0.0087, −0.0052] | yes |
| Logistic Regression | 0.7879 [0.7814, 0.7942] | −0.0937 [−0.0989, −0.0886] | yes |

### Key findings
* **Non-linear models are clearly needed:** every tree model beats Logistic Regression by **+0.08 to +0.09 ROC-AUC** on both hold-outs.
* **LightGBM is the best model, by a small but real margin:** it ranks first on both hold-outs, and the paired bootstrap shows it is significantly better than every other model except Tuned LightGBM. The margins are small in practical terms (e.g. +0.0016 ROC-AUC over Tuned XGBoost): all six ensembles lie within 0.004 ROC-AUC on snapshot 0.
* **Ensembles add a small but consistent gain over a single Decision Tree** (+0.003 to +0.009 ROC-AUC, depending on the model and hold-out).
* **Hyperparameter tuning gave almost no gain** (between −0.0006 and +0.0039 ROC-AUC across both hold-outs). The default settings were already close to optimal for this feature set.
* **Threshold behaviour differs:** at 0.50 the boosting models favour precision (about 0.90) and Random Forest favours recall (0.80). The dashboard's threshold slider moves any model along this trade-off.
* **Deployed model: LightGBM (default settings).** XGBoost was the model planned in the proposal; the benchmark showed LightGBM performs slightly but significantly better, so it was adopted. Tuning did not improve LightGBM, so the default configuration is kept. LightGBM supports exact Tree SHAP natively, which the SHAP analysis and the rule engine use. The tuned models can still be inspected in the dashboard's Model Health tab.

![ROC Curves](roc_curves.png)
![Model Comparison](model_comparison.png)
![Confusion Matrices Comparison](confusion_matrices_comparison.png)

---

## 🔍 Explainable AI (SHAP) Insights

SHAP TreeExplainer on the deployed LightGBM model (2,000-customer test sample):

<p align="center">
  <img src="shap_bar_plot.png" width="48%" alt="SHAP Bar Plot" />
  <img src="shap_dot_plot.png" width="48%" alt="SHAP Dot Plot" />
</p>

1. **`session_count_month_lag0` — visits in the last month (mean |SHAP| 0.784):** the strongest predictor. Zero visits last month pushes churn risk sharply up; any recent activity pulls it down.
2. **`purchase_number_mean` — purchase history depth (0.708):** the effect is non-linear. Customers with very few purchases so far (new buyers) are the *least* likely to churn in the next period, while established customers carry higher baseline risk.
3. **`session_count_month_ma3` — 3-month average visits (0.565):** customers with no visits across recent months are high risk.
4. **`purchase_count_month_lag0` — orders in the last month (0.385):** any order last month strongly protects against churn.
5. **`session_count_month_lag1` — visits in the previous month (0.280):** confirms a falling visit trend as a warning sign.

**Overall:** recent **frequency** (visits and orders in the last 1–3 months) dominates. Monetary features have only small effects. The same top 5 drivers were found with Tuned XGBoost, so the explanation does not depend on the choice of boosting algorithm.

---

## 🖥️ Interactive Streamlit Dashboard

[`app.py`](app.py) uses the deployed **LightGBM** model and has seven tabs:
1. **📊 Overview:** KPI cards, risk donut, and churn risk by recent activity level.
2. **💰 Profit Planner:** answer three questions in RM (offer cost, how many of 10 contacted churners stay, value of a kept customer). It replays the test month, recommends how many customers to contact and the most profitable threshold, explains the profit step by step, and applies the threshold to the whole dashboard with one click.
3. **🎯 Action List:** the SHAP-guided rule engine ([`retention_rules.py`](retention_rules.py)) assigns every at-risk customer a segment, reason, action, channel and cost level. Filter, download as CSV, or click a row to preview the customer (they are then pre-selected in the Profiler). A heatmap shows what drives each segment or risk tier, and the IF-THEN knowledge base is listed.
4. **🔎 Customer Profiler:** customer picker (or random pick), probability gauge, per-customer SHAP chart, recommended actions, and a what-if simulator ("recommended action works" scenario or custom visits/orders).
5. **📤 Batch Scoring:** upload a CSV of customers (template provided) and download their churn risk, reasons and recommended actions.
6. **🏥 Model Health:** live threshold explorer (any saved model: confusion matrix, metrics, probability histogram), the ranked 8-model table, confusion matrices, ROC curves, robustness check, bootstrap confidence intervals, and SHAP global insights.
7. **❓ Help:** a plain-English guide and glossary for non-technical users.

```bash
python -m streamlit run app.py
```

---

## 📂 Repository Structure

```text
├── app.py                              # Streamlit dashboard
├── retention_rules.py                  # SHAP-guided rule-based retention engine
├── business_tools.py                   # profit planner, segment SHAP, batch scoring, bootstrap CIs
├── fyp_churn_pipeline.ipynb            # End-to-end pipeline (audit → 8 models → SHAP)
├── model_results.csv                   # 8-model metrics, ranked by ROC-AUC
├── lightgbm_default_model.joblib       # deployed model (generated by the notebook, Step 16b)
├── robustness_check.csv                # ROC-AUC on two temporal hold-outs
├── bootstrap_ci.csv                    # ROC-AUC 95% confidence intervals (paired bootstrap)
├── shap_summary.csv                    # SHAP feature ranking + effect direction
├── roc_curves.png                      # ROC curves, all models
├── model_comparison.png                # Precision / Recall / F1 / ROC-AUC chart
├── confusion_matrices_comparison.png   # Confusion matrices, all models
├── shap_bar_plot.png / shap_dot_plot.png
├── phase1_data_audit_plan.md           # Phase 1 data audit
├── phase3_4_evaluation_shap_report.md  # Phase 3–4 evaluation & SHAP report
├── requirements.txt
└── README.md
```
The trained models (`*.joblib`, about 25 MB) are included; `train_balanced.csv` and the raw 261 MB CSV are kept locally.

---

## 🚀 How to Run

### Run the dashboard only (no dataset needed)
The trained models (`*.joblib`) and the test set (`test_clean.csv`) are included in the repository.
```bash
git clone https://github.com/NgehScott/FYP-Customer-Churn-Prediction.git
cd FYP-Customer-Churn-Prediction
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m streamlit run app.py      # or double-click run_app.bat on Windows
```
Use the library versions listed at the top of `requirements.txt` if a saved model fails to load.

### Re-run the full pipeline (optional)
1. Put the raw `rees46_customer_model.csv` (261 MB, not in the repository) in the project folder.
2. `pip install ipykernel`, open `fyp_churn_pipeline.ipynb` and **Run All**. Tuning takes the longest; set `TUNE_ITER = 3` in Step 9 for a quick trial.
3. Steps 15b–19 can also be run on their own (after Step 1) to refresh the confidence intervals, the deployed LightGBM model and the SHAP outputs.

> On Windows, keep `SEARCH_JOBS = 1` (Step 9). Running the search in parallel processes can exhaust memory (WinError 1450).

---

## 🎓 Academic Context
* **Project Type:** Final Year Project (FYP), supervised by Dr. Azlin
* **Dataset:** REES46 eCommerce customer model (Kaggle)
* **Core Focus:** temporal validation, class imbalance (SMOTE), model benchmarking, Explainable AI (SHAP), and a rule-based decision support dashboard.

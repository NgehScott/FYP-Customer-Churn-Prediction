# 🛒 E-Commerce Customer Churn Prediction & Explainable AI (XAI) Retention System

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-brightgreen.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![Colab Ready](https://img.shields.io/badge/Google%20Colab-Ready-yellow.svg)](https://colab.research.google.com/)

An end-to-end Machine Learning and Explainable AI (XAI) system designed to predict customer churn in high-volume e-commerce platforms. Built as an undergraduate **Final Year Project (FYP)** using the multi-category **REES46 eCommerce dataset**.

---

## 📌 Executive Summary & Problem Statement

Customer acquisition in competitive e-commerce markets is estimated to cost **5× to 7× more** than retaining existing customers. This project provides an enterprise-grade solution that:
1. **Detects At-Risk Customers Early:** Uses advanced ensemble tree algorithms (Random Forest & XGBoost) to identify customers likely to churn before they abandon the platform.
2. **Mitigates Target Leakage:** Enforces strict temporal data engineering to eliminate future data leakage and dimensional redundancy.
3. **Explains Predictions (XAI):** Employs **SHAP (SHapley Additive exPlanations)** to uncover the specific behavioral root causes behind each customer's churn risk.
4. **Delivers an Interactive Dashboard:** Deploys a modern Streamlit web application for real-time customer risk scoring, threshold tuning, and What-If retention simulation.

---

## 🔬 Methodology & Architecture

```
                                  [ REES46 Raw Dataset ]
                              (112,610 monthly customer snapshots)
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │          PHASE 1: DATA AUDIT & HYGIENE        │
                    │ • Dropped 4 future leakage targets            │
                    │ • Dropped 59 latent factors & 3 ID columns    │
                    │ • Eliminated 155 redundant aggregates         │
                    │ • Retained 50 high-signal RFM mean features   │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │     PHASE 2: PREPROCESSING & TEMPORAL SPLIT   │
                    │ • Temporal Hold-Out (Newest snapshot: 21,605) │
                    │ • Median Imputation (fit on train only)       │
                    │ • SMOTE applied strictly to Historical Train  │
                    │   - Train: 122,368 rows (50% / 50% balanced)  │
                    │   - Test:  21,605 rows (untouched temporal)   │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │        PHASE 3: BENCHMARKING & TUNING         │
                    │ • Random Forest Classifier                    │
                    │ • Baseline XGBoost                            │
                    │ • Hyperparameter Tuned XGBoost                │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │     PHASE 4 & 5: XAI & STREAMLIT DASHBOARD    │
                    │ • TreeExplainer Global & Local Feature Drivers│
                    │ • Interactive What-If Counterfactual Sandbox  │
                    │ • Actionable Marketing Retention Playbook     │
                    └───────────────────────────────────────────────┘
```

---

## 📊 Model Evaluation & Benchmarks

All models were evaluated on the **untouched temporal hold-out test set (21,605 customers)**:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Caught Churners (TP) | Missed Churners (FN) | False Alarms (FP) | Correct Retained (TN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🌲 Random Forest** | 0.7960 | 0.8653 | 0.8031 | 0.8330 | **0.8800** 🏆 | 10,993 | 2,696 | 1,711 | 6,205 |
| **⚡ Baseline XGBoost** | 0.7716 | **0.9018** 🏆 | 0.7177 | 0.7993 | 0.8781 | 9,825 | 3,864 | **1,070** 🏆 | **6,846** 🏆 |
| **🔧 Tuned XGBoost** | **0.7987** 🏆 | 0.8690 | **0.8033** 🏆 | **0.8349** 🏆 | 0.8799 | **10,996** 🏆 | **2,693** 🏆 | 1,657 | 6,259 |

### Visual Comparisons
![Model Comparison](model_comparison.png)
![Confusion Matrices Comparison](confusion_matrices_comparison.png)

### 💡 Strategic Model Selection
* **Tuned XGBoost (Champion for Overall Balance - F1: 83.49%):** Delivers the highest F1-score and caught the most churners (10,996) while keeping precision at 86.9%.
* **Baseline XGBoost (Champion for Precision - 90.18%):** Best when retention budgets are strictly constrained and False Alarms (False Positives) must be minimized (only 1,070 false alarms).
* **Random Forest (Champion for ROC-AUC - 0.8800):** Best discriminative probability ranking across threshold variations.

---

## 🔍 Explainable AI (SHAP) Insights

Using **SHAP TreeExplainer**, we decomposed individual feature contributions across the entire customer base.

<p align="center">
  <img src="shap_bar_plot.png" width="48%" alt="SHAP Bar Plot" />
  <img src="shap_dot_plot.png" width="48%" alt="SHAP Dot Plot" />
</p>

### Key Behavioral Discoveries (Top Features from `shap_summary.csv`):
1. **`session_count_month_lag0` (Recent 30-Day Activity - Mean \|SHAP\|: 0.856):** The single strongest predictor of customer churn. High sessions strongly protect against churn; a drop to zero sessions signals immediate abandonment.
2. **`purchase_number_mean` (Lifetime Purchase Index - Mean \|SHAP\|: 0.643):** Reflects customer lifecycle maturity. Long-tenured repeat buyers who disengage present high churn hazard.
3. **`session_count_month_ma3` (3-Month Moving Average Sessions - Mean \|SHAP\|: 0.372):** Sustained multi-month session engagement is a core pillar of customer loyalty.
4. **`purchase_count_month_lag0` (Recent 30-Day Purchases - Mean \|SHAP\|: 0.243):** Immediate purchasing behavior heavily protects against churn risk.

---

## 🖥️ Interactive Streamlit Dashboard

The project includes an interactive web dashboard ([`app.py`](app.py)) with four core modules:
1. **📊 Executive Overview:** Real-time portfolio KPI metrics (21,605 customers, churn rate, high-risk count), risk donut chart, probability distribution histogram, and live confusion matrix.
2. **🎯 Retention Action List:** Rule-based decision engine (`retention_rules.py`) that couples SHAP risk drivers with marketing actions, segmented by urgency, customer tier, channel, and cost.
3. **🔎 Customer Risk Profiler:** Individual customer lookup, animated churn probability gauge meter, local SHAP waterfall explanation, rule-based retention prescription, and an interactive **What-If simulation sandbox**.
4. **🏥 Model Health & Diagnostics:** Model benchmark bar charts, multi-model confusion matrix heatmaps, and embedded SHAP global insights.

To run the dashboard locally:
```bash
python -m streamlit run app.py
```

---

## 📂 Repository Structure

```text
├── app.py                            # Streamlit interactive dashboard application
├── retention_rules.py                # Rule-based retention decision engine (Prescriptive XAI)
├── fyp_churn_pipeline.ipynb          # End-to-end Jupyter Notebook (Colab ready)
├── model_results.csv                 # Exported model performance metrics
├── shap_summary.csv                  # Exported SHAP feature ranking & correlation
├── phase1_data_audit_plan.md         # Full Phase 1 Data Audit documentation
├── phase3_4_evaluation_shap_report.md# Formal Phase 3 & 4 Academic Evaluation Report
├── model_comparison.png              # Benchmark metrics chart (Precision, Recall, F1)
├── confusion_matrices_comparison.png # Side-by-side Confusion Matrix comparison
├── shap_bar_plot.png / .jpg          # Top 20 SHAP Global Feature Importance plot
├── shap_dot_plot.png / .jpg          # SHAP Beeswarm summary distribution plot
├── test_clean.csv                    # Clean untouched temporal test set (21,605 rows)
├── xgboost_churn_model.json          # Lightweight serialized XGBoost model
├── requirements.txt                  # Python dependency configuration
├── .gitignore                        # Standard git ignore (excludes 260MB raw data)
└── README.md                         # Project documentation and reproduction guide
```

---

## 🚀 How to Run & Reproduce

### Running in Google Colab
1. Upload `fyp_churn_pipeline.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Mount your Google Drive or upload `rees46_customer_model.csv`.
3. Set the file path in cell 2:
   ```python
   DATA_PATH = '/content/drive/MyDrive/FYP/rees46_customer_model.csv'
   ```
4. Run all cells sequentially (Runtime > Run All).

### Dependencies
```bash
pip install -r requirements.txt
```

---

## 🎓 Academic Context
* **Project Type:** Final Year Project (FYP) / Capstone Project
* **Dataset:** REES46 Multi-Category eCommerce Behavior Dataset
* **Core Focus:** Predictive Modeling, Class Imbalance Handling (SMOTE), Explainable Artificial Intelligence (XAI), and Interactive Decision Support Systems.

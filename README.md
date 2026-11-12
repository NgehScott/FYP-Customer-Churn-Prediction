# 🛒 E-Commerce Customer Churn Prediction & Explainable AI (XAI) Retention System

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-brightgreen.svg)](https://shap.readthedocs.io/)
[![Colab Ready](https://img.shields.io/badge/Google%20Colab-Ready-yellow.svg)](https://colab.research.google.com/)

An end-to-end Machine Learning and Explainable AI (XAI) pipeline designed to predict customer churn in high-volume e-commerce platforms. Built as an undergraduate **Final Year Project (FYP)** using the multi-category **REES46 eCommerce dataset**.

---

## 📌 Executive Summary & Problem Statement

Customer acquisition in competitive e-commerce markets is estimated to cost **5× to 7× more** than retaining existing customers. This project provides an enterprise-grade solution that:
1. **Detects At-Risk Customers Early:** Uses advanced ensemble tree algorithms (Random Forest & XGBoost) to identify customers likely to churn before they abandon the platform.
2. **Mitigates Target Leakage:** Enforces strict data engineering to eliminate future data leakage and dimensional redundancy.
3. **Explains Predictions (XAI):** Employs **SHAP (SHapley Additive exPlanations)** to uncover the specific behavioral root causes behind each customer's churn risk, enabling data-driven retention strategies.

---

## 🔬 Methodology & Architecture

```
                                  [ REES46 Raw Dataset ]
                                      (112,608 rows)
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │          PHASE 1: DATA AUDIT & HYGIENE        │
                    │ • Dropped 4 future leakage targets            │
                    │ • Dropped 59 latent factors & 3 ID columns    │
                    │ • Eliminated 155 redundant aggregates         │
                    │ • Retained 54 high-signal RFM mean features   │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │      PHASE 2: PREPROCESSING & SPLIT           │
                    │ • 80/20 Stratified Split (prevents leakage)   │
                    │ • Median Imputation (fit on train only)       │
                    │ • SMOTE applied strictly to Training set      │
                    │   - Train: 122,368 rows (50% / 50% balanced)  │
                    │   - Test:  22,522 rows (untouched natural 32%)│
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │        PHASE 3: BENCHMARKING & TUNING         │
                    │ • Random Forest Classifier                    │
                    │ • Baseline XGBoost                            │
                    │ • Hyperparameter Tuned XGBoost (Optuna/Grid)  │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │        PHASE 4: EXPLAINABLE AI (SHAP)         │
                    │ • TreeExplainer Global Feature Importance     │
                    │ • SHAP Summary Beeswarm / Dot Plot            │
                    │ • Actionable Marketing Retention Playbook     │
                    └───────────────────────────────────────────────┘
```

---

## 📊 Model Evaluation & Benchmarks

All models were evaluated on the **untouched test set (22,522 customers)** reflecting the natural real-world churn distribution (32.08% churn rate):

| Model | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | True Positives (TP) | False Negatives (FN) | False Positives (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.788 | **0.731** | **0.759** | **5,284** | **1,942** | 1,419 |
| **Baseline XGBoost** | **0.826** | 0.696 | 0.756 | 5,032 | 2,194 | **1,059** |
| **Tuned XGBoost** | 0.821 | 0.694 | 0.752 | 5,011 | 2,215 | 1,094 |

### Visual Comparisons
![Model Comparison](model_comparison.png)
![Confusion Matrices Comparison](confusion_matrices_comparison.png)

### 💡 Strategic Model Selection
* **XGBoost (Champion for Precision - 82.6%):** Best when retention marketing budgets are restricted and False Alarms (False Positives) must be minimized.
* **Random Forest (Champion for Recall - 73.1%):** Best when maximizing customer retention is paramount (captures 252 more churners).

---

## 🔍 Explainable AI (SHAP) Insights

Using **SHAP TreeExplainer**, we decomposed individual feature contributions across the entire customer base.

<p align="center">
  <img src="shap_bar_plot.jpg" width="48%" />
  <img src="shap_dot_plot.jpg" width="48%" />
</p>

### Key Behavioral Discoveries:
1. **`purchase_number_mean` (Lifetime Purchase Index):** The single strongest predictor of customer retention. High historical purchase count strongly protects against churn.
2. **`session_count_month_lag0` & `purchase_count_month_lag0` (Recent 30-Day Activity):** A sharp drop to zero sessions or zero purchases in the most recent 30-day window triggers an immediate surge in churn risk.
3. **`session_count_ratio` & Recency:** Consistent visit intervals indicate loyalty, whereas extended inter-session gaps serve as a key leading indicator of abandonment.

---

## 📂 Repository Structure

```text
├── fyp_churn_pipeline.ipynb          # End-to-end Jupyter Notebook (Colab ready)
├── phase1_data_audit_plan.md         # Full Phase 1 Data Audit documentation
├── phase3_4_evaluation_shap_report.md# Formal Phase 3 & 4 Academic Evaluation Report
├── model_comparison.png              # Benchmark metrics chart (Precision, Recall, F1)
├── confusion_matrices_comparison.png # Side-by-side Confusion Matrix comparison
├── shap_bar_plot.jpg                 # Top 20 SHAP Global Feature Importance plot
├── shap_dot_plot.jpg                 # SHAP Beeswarm summary distribution plot
├── test_clean.csv                    # Clean untouched test set (22,522 rows)
├── .gitignore                        # Standard git ignore (excludes 260MB raw data)
└── README.md                         # Project documentation and reproduction guide
```

---

## 🚀 How to Run & Reproduce

### Running in Google Colab (Recommended)
1. Upload `fyp_churn_pipeline.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Mount your Google Drive or upload `rees46_customer_model.csv`.
3. Set the file path in cell 2:
   ```python
   DATA_PATH = '/content/drive/MyDrive/FYP/rees46_customer_model.csv'
   ```
4. Run all cells sequentially (Runtime > Run All).

### Dependencies
```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost shap matplotlib seaborn joblib
```

---

## 🎓 Academic Context
* **Project Type:** Final Year Project (FYP) / Capstone Project
* **Dataset:** REES46 Multi-Category eCommerce Behavior Dataset
* **Core Focus:** Predictive Modeling, Class Imbalance Handling (SMOTE), and Explainable Artificial Intelligence (XAI).

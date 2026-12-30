# Telco Customer Churn Prediction & Retention Economics

End-to-end supervised classification project predicting telecom customer churn and optimizing the **retention intervention threshold** for maximum net profit using **Scikit-Learn**, **leak-free `Pipeline` + `ColumnTransformer`**, and **bootstrap holdout evaluation**.

> **Status:** Modeling & evaluation complete (`models/churn_pipeline.joblib` exported). Ready for **Phase 4** web deployment.

---

## Executive Summary

Instead of optimizing accuracy on an imbalanced dataset (`~26.5%` churn), this project frames churn prediction as a **cost-sensitive retention decision**:

- **Final Model:** `LogisticRegression [Engineered Features]` (`alpha=1.0`, `solver='lbfgs'`)
- **CV (5-Fold Stratified, Train Split Only):** `PR-AUC = 0.6712 ± 0.0152` | `ROC-AUC = 0.8496` | `Brier = 0.1332`
- **Holdout Test (`n = 1,409`, untouched until final evaluation):** `PR-AUC = 0.6648` (`95% CI: [0.6134, 0.7142]`) | `ROC-AUC = 0.8467` (`95% CI: [0.8237, 0.8675]`) | `Brier = 0.1350`
- **Business Decision Impact (`t_biz = 0.340` vs default `t = 0.50`):**
  - Recall: **`53.48%` → `72.73%`**
  - Captured Churned MRR: **`$15,406.10` → `$20,790.75`** (`76.4%` of `$27,214.90` total churned MRR)
  - Simulated 6-Month Net Retention Profit: **`$10,411.69` → `$11,676.34`** (**`+$1,264.65` / `+12.1%`**)
  - *Assumptions:* `offer_cost = $30`, `save_rate = 30%`, `horizon = 6 months`, `gross_margin = 70%`

---

## Model Progression (5-Fold Stratified CV, Train Split Only)

### Feature Engineering Ablation (Raw vs Engineered)

Domain features added inside the pipeline (`add_engineered_features`): `log_tenure`, `avg_monthly_spend`, `charge_delta`, `num_addon_services`, `has_auto_payment`, `is_fiber_no_support`.

| Model | Features | PR-AUC | PR-AUC Std | ROC-AUC | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LogReg** | **Engineered** | **0.6712** | **0.0152** | **0.8496** | **0.1332** |
| LogReg | Raw | 0.6615 | 0.0194 | 0.8462 | 0.1351 |
| Random Forest | Engineered | 0.6569 | 0.0202 | 0.8433 | 0.1361 |
| Random Forest | Raw | 0.6552 | 0.0207 | 0.8447 | 0.1356 |
| HistGB | Raw | 0.6487 | 0.0220 | 0.8385 | 0.1392 |
| HistGB | Engineered | 0.6379 | 0.0244 | 0.8359 | 0.1414 |

### Tuned Models & Calibration Check

| Model | PR-AUC | PR-AUC Std | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: |
| **LogReg [Eng] (Tuned)** | **0.6712** | **0.0152** | **0.8496** | **0.1332** |
| HistGB [Raw] (Tuned) | 0.6675 | 0.0212 | 0.8489 | 0.1338 |
| Random Forest [Eng] (Tuned) | 0.6644 | 0.0213 | 0.8478 | 0.1345 |
| LogReg [Raw] (Tuned) | 0.6615 | 0.0194 | 0.8462 | 0.1351 |

*Sigmoid calibration on train OOF produced identical `PR-AUC` (`0.6692`) and `Brier` (`0.1332`), confirming `LogReg [Eng]` is naturally well-calibrated without extra wrappers.*

---

## Holdout Test Decision Comparison (`n = 1,409`)

Thresholds were frozen strictly from **Train OOF** predictions before scoring `X_test`.

| Strategy | Flagged | TP | FP | FN | Recall | Precision | F1 | Captured MRR | Saved Value | Campaign Cost | Net Profit | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default (`t = 0.50`) | 300 | 200 | 100 | 174 | 53.5% | 66.7% | 0.593 | $15,406.10 | $19,411.69 | $9,000.00 | $10,411.69 | 115.7% |
| **Business-Optimal (`t = 0.340`)** | **484** | **272** | **212** | **102** | **72.7%** | **56.2%** | **0.634** | **$20,790.75** | **$26,196.34** | **$14,520.00** | **$11,676.34** | **80.4%** |

*On Train OOF, targeting everyone (`t = 0.00`) loses `-$28,005.90` (`-16.6%` ROI), highlighting the value of probability-based targeting.*

---

## Key Churn Drivers

Top permutation importance features on holdout `X_test` (mean drop in `PR-AUC`, 15 repeats):

1. **`tenure`** (`0.3508 ± 0.0066`) — strongest signal; amplified because shuffling `tenure` also disrupts derived `log_tenure` and `avg_monthly_spend` inside the pipeline.
2. **`TotalCharges`** (`0.1120 ± 0.0113`)
3. **`MonthlyCharges`** (`0.0954 ± 0.0154`)
4. **`InternetService`** (`0.0887 ± 0.0139`) — Fiber optic sharply raises churn risk (`odds ratio = 2.231`).
5. **`Contract`** (`0.0634 ± 0.0081`) — Month-to-month doubles odds (`2.007`), while two-year contracts strongly retain customers (`0.379`).

---

## Repository Structure

```text
customer-churn-prediction/
├── data/                       # Raw dataset (gitignored) & cleaning scripts
├── models/
│   ├── churn_pipeline.joblib   # Final serialized sklearn Pipeline (8.9 KB, refit on 100% data)
│   └── model_metadata.json     # Locked CV/holdout metrics, threshold, & input feature schema
├── notebooks/
│   ├── 01_eda_churn.ipynb
│   ├── 02_baseline_models.ipynb
│   └── 03_tuning_threshold_final.ipynb
├── src/
│   ├── preprocess.py           # Loading, cleaning, & leak-free feature engineering
│   └── train.py                # Reproducible CV, holdout eval, refit, & artifact export
└── visuals/                    # Exported EDA, tuning, threshold, & evaluation charts
# Telco Customer Churn Prediction & ChurnGuard Analytics
**Live App:** [https://customer-churn-prediction-redz.vercel.app](https://customer-churn-prediction-redz.vercel.app)

End-to-end machine learning project predicting telecom customer churn and optimizing the **retention intervention threshold** for maximum net profit — shipped as a decoupled full-stack web app (**FastAPI** + **Next.js App Router**).

---

## Executive Summary

Instead of optimizing raw accuracy on an imbalanced dataset (`~26.5%` churn), this project frames churn prediction as a **cost-sensitive retention decision**:

- **Final Model:** `LogisticRegression [Engineered Features]` (`alpha=1.0`, `solver='lbfgs'`)
- **CV (5-Fold Stratified, Train Split Only):** `PR-AUC = 0.6712 ± 0.0152` | `ROC-AUC = 0.8496` | `Brier = 0.1332`
- **Holdout Test (`n = 1,409`, untouched until final evaluation):** `PR-AUC = 0.6648` (`95% CI: [0.6134, 0.7142]`) | `ROC-AUC = 0.8467` (`95% CI: [0.8237, 0.8675]`) | `Brier = 0.1350`
- **Business Decision Impact (`t_biz = 0.340` vs default `t = 0.50`):**
  - Recall: **`53.5%` → `72.7%`**
  - Captured Churned MRR: **`$15,406.10` → `$20,790.75`** (`76.4%` of `$27,214.90` total churned MRR)
  - Simulated 6-Month Net Retention Profit: **`$10,411.69` → `$11,676.34`** (**`+$1,264.65` / `+12.1%`**)
  - *Assumptions:* `offer_cost = $30`, `save_rate = 30%`, `horizon = 6 months`, `gross_margin = 70%`

---

## Architecture (ChurnGuard Analytics)

```text
Next.js Frontend (web/ — Vercel)
  │  • Single Predictor (presets, probability gauge, EV breakdown)
  │  • Batch CSV Scoring (upload up to 5 MB, prioritized table, CSV export)
  │  • Model & Business Insights (live metadata from API)
  ▼  HTTPS (NEXT_PUBLIC_API_URL)
FastAPI Backend (api/ — Render / Railway)
  │  • GET  /health         — Readiness check & active threshold
  │  • GET  /metadata       — Locked CV/holdout metrics & feature schema
  │  • POST /predict        — Single customer probability & Expected Net Value
  │  • POST /predict-batch  — Bulk CSV scoring sorted by risk
  ▼
Serialized Scikit-Learn Pipeline (models/churn_pipeline.joblib)

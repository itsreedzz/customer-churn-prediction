from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    ENG_BINARY_FEATURES,
    ENG_NUMERIC_FEATURES,
    NUMERIC_FEATURES,
    add_engineered_features,
    load_modeling_data,
    split_features_target,
)

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Asumsi ekonomi retensi (selaras dengan notebooks/03_tuning_threshold_final.ipynb)
BUSINESS_ASSUMPTIONS = {
    "offer_cost": 30.0,
    "save_rate": 0.30,
    "horizon_months": 6,
    "gross_margin": 0.70,
}


def build_final_pipeline(alpha: float = 1.0) -> Pipeline:
    """Build leak-free LogisticRegression pipeline with engineered domain features."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENG_NUMERIC_FEATURES),
            ("bin", "passthrough", ENG_BINARY_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("fe", FunctionTransformer(add_engineered_features, validate=False)),
            ("prep", preprocessor),
            (
                "clf",
                LogisticRegression(
                    solver="lbfgs",
                    alpha=alpha,
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def eval_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mrr: np.ndarray,
    threshold: float,
    assumptions: dict[str, float] = BUSINESS_ASSUMPTIONS,
) -> dict[str, float | int]:
    """Compute classification and retention-economics metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tp_mask = (y_true == 1) & (y_pred == 1)

    value_multiplier = (
        assumptions["horizon_months"]
        * assumptions["gross_margin"]
        * assumptions["save_rate"]
    )
    saved_value = float((mrr[tp_mask] * value_multiplier).sum())
    captured_mrr = float(mrr[tp_mask].sum())
    campaign_cost = float((tp + fp) * assumptions["offer_cost"])
    net_profit = saved_value - campaign_cost
    roi_pct = (net_profit / campaign_cost * 100.0) if campaign_cost > 0 else 0.0

    return {
        "threshold": round(float(threshold), 3),
        "flagged": int(tp + fp),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "captured_mrr": round(captured_mrr, 2),
        "saved_value": round(saved_value, 2),
        "campaign_cost": round(campaign_cost, 2),
        "net_profit": round(net_profit, 2),
        "roi_pct": round(roi_pct, 1),
    }


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = 2000,
    seed: int = RANDOM_STATE,
) -> dict[str, list[float]]:
    """Compute 95% bootstrap confidence intervals for PR-AUC and ROC-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_pr, boot_roc = [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        yp = y_prob[idx]
        boot_pr.append(average_precision_score(yt, yp))
        boot_roc.append(roc_auc_score(yt, yp))

    return {
        "pr_auc_95ci": [round(float(x), 4) for x in np.percentile(boot_pr, [2.5, 97.5])],
        "roc_auc_95ci": [round(float(x), 4) for x in np.percentile(boot_roc, [2.5, 97.5])],
    }


def build_feature_schema(X: pd.DataFrame) -> dict:
    """Capture input schema stats so Phase 4 web apps stay synced with training data."""
    numeric_stats = {}
    for col in NUMERIC_FEATURES:
        s = X[col].astype(float)
        numeric_stats[col] = {
            "min": round(float(s.min()), 2),
            "median": round(float(s.median()), 2),
            "max": round(float(s.max()), 2),
        }

    categorical_options = {
        col: sorted(X[col].astype(str).str.strip().unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    return {
        "raw_features": ALL_FEATURES,
        "numeric_stats": numeric_stats,
        "binary_features": ["SeniorCitizen"],
        "categorical_options": categorical_options,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_modeling_data()
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Cross-validation & OOF threshold selection strictly on X_train
    eval_pipe = build_final_pipeline(alpha=1.0)
    cv_res = cross_validate(
        eval_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "pr_auc": "average_precision",
            "roc_auc": "roc_auc",
            "neg_brier": "neg_brier_score",
        },
        n_jobs=-1,
    )
    oof_proba = cross_val_predict(
        eval_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    grid_t = np.linspace(0.05, 0.90, 171)
    y_train_arr = y_train.to_numpy()
    mrr_train_arr = X_train["MonthlyCharges"].to_numpy()
    sweep = [eval_threshold(y_train_arr, oof_proba, mrr_train_arr, float(t)) for t in grid_t]
    best_f1_row = max(sweep, key=lambda r: r["f1"])
    best_biz_row = max(sweep, key=lambda r: r["net_profit"])
    t_f1 = float(best_f1_row["threshold"])
    t_biz = float(best_biz_row["threshold"])

    # 2. Evaluate once on holdout X_test using frozen thresholds
    eval_pipe.fit(X_train, y_train)
    test_proba = eval_pipe.predict_proba(X_test)[:, 1]
    y_test_arr = y_test.to_numpy()
    mrr_test_arr = X_test["MonthlyCharges"].to_numpy()

    cis = bootstrap_auc_ci(y_test_arr, test_proba)
    holdout_metrics = {
        "n_test": int(len(y_test)),
        "churn_rate": round(float(y_test.mean()), 4),
        "total_churned_mrr": round(float(mrr_test_arr[y_test_arr == 1].sum()), 2),
        "pr_auc": round(float(average_precision_score(y_test_arr, test_proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_test_arr, test_proba)), 4),
        "brier_loss": round(float(brier_score_loss(y_test_arr, test_proba)), 4),
        **cis,
        "at_default_050": eval_threshold(y_test_arr, test_proba, mrr_test_arr, 0.50),
        "at_f1_opt": eval_threshold(y_test_arr, test_proba, mrr_test_arr, t_f1),
        "at_biz_opt": eval_threshold(y_test_arr, test_proba, mrr_test_arr, t_biz),
    }

    # 3. Refit exact locked configuration on 100% of cleaned data for deployment
    serving_pipe = build_final_pipeline(alpha=1.0)
    serving_pipe.fit(X, y)

    joblib.dump(serving_pipe, MODEL_PATH)

    metadata = {
        "model_name": "LogisticRegression [Engineered Features]",
        "version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "hyperparameters": {"solver": "lbfgs", "alpha": 1.0, "max_iter": 2000},
        "dataset": {
            "total_rows": int(len(X)),
            "train_rows_eval": int(len(X_train)),
            "test_rows_eval": int(len(X_test)),
            "overall_churn_rate": round(float(y.mean()), 4),
            "serving_refit_on_full_data": True,
        },
        "cv_metrics_train": {
            "n_splits": 5,
            "pr_auc_mean": round(float(cv_res["test_pr_auc"].mean()), 4),
            "pr_auc_std": round(float(cv_res["test_pr_auc"].std()), 4),
            "roc_auc_mean": round(float(cv_res["test_roc_auc"].mean()), 4),
            "roc_auc_std": round(float(cv_res["test_roc_auc"].std()), 4),
            "brier_mean": round(float(-cv_res["test_neg_brier"].mean()), 4),
        },
        "thresholds": {
            "default": 0.50,
            "f1_optimal_oof": t_f1,
            "business_optimal_oof": t_biz,
            "recommended": t_biz,
        },
        "business_assumptions": BUSINESS_ASSUMPTIONS,
        "holdout_metrics": holdout_metrics,
        "feature_schema": build_feature_schema(X),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 4. Reload smoke-test to guarantee clean Phase 4 deserialization
    reloaded = joblib.load(MODEL_PATH)
    sample_probs = reloaded.predict_proba(X_test.head(3))[:, 1]

    print(f"Saved model    : {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Saved metadata : {METADATA_PATH}")
    print(
        f"CV (Train)     : PR-AUC={metadata['cv_metrics_train']['pr_auc_mean']:.4f} "
        f"± {metadata['cv_metrics_train']['pr_auc_std']:.4f} | "
        f"ROC-AUC={metadata['cv_metrics_train']['roc_auc_mean']:.4f}"
    )
    print(
        f"Holdout (Test) : PR-AUC={holdout_metrics['pr_auc']:.4f} "
        f"{holdout_metrics['pr_auc_95ci']} | "
        f"ROC-AUC={holdout_metrics['roc_auc']:.4f} "
        f"{holdout_metrics['roc_auc_95ci']} | "
        f"Brier={holdout_metrics['brier_loss']:.4f}"
    )
    print(
        f"Threshold      : t_biz={t_biz:.3f} | "
        f"Test Net Profit=${holdout_metrics['at_biz_opt']['net_profit']:,.2f} "
        f"(vs t=0.50: ${holdout_metrics['at_default_050']['net_profit']:,.2f})"
    )
    print("Reload smoke-test sample probabilities:", [round(float(p), 4) for p in sample_probs])


if __name__ == "__main__":
    main()
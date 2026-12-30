from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Pastikan src.preprocess ter-load agar FunctionTransformer di joblib bisa di-unpickle
from src import preprocess  # noqa: F401, E402

MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

app = FastAPI(
    title="Telco Churn Prediction API",
    version="1.0.0",
    description="FastAPI serving backend for LogisticRegression [Engineered Features] churn pipeline.",
)

allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
extra_origin = os.getenv("EXTRA_ALLOWED_ORIGIN", "").strip()
if extra_origin:
    allowed_origins.append(extra_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

model = joblib.load(MODEL_PATH)
metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

RAW_FEATURES: list[str] = metadata["feature_schema"]["raw_features"]
DEFAULT_THRESHOLD: float = float(metadata["thresholds"]["recommended"])
ASSUMPTIONS: dict[str, float] = metadata["business_assumptions"]
VALUE_MULTIPLIER: float = (
    ASSUMPTIONS["horizon_months"]
    * ASSUMPTIONS["gross_margin"]
    * ASSUMPTIONS["save_rate"]
)


class CustomerInput(BaseModel):
    gender: str = Field(..., examples=["Female"])
    SeniorCitizen: Literal[0, 1] = Field(..., examples=[0])
    Partner: str = Field(..., examples=["Yes"])
    Dependents: str = Field(..., examples=["No"])
    tenure: float = Field(..., ge=0, le=120, examples=[12])
    PhoneService: str = Field(..., examples=["Yes"])
    MultipleLines: str = Field(..., examples=["No"])
    InternetService: str = Field(..., examples=["Fiber optic"])
    OnlineSecurity: str = Field(..., examples=["No"])
    OnlineBackup: str = Field(..., examples=["No"])
    DeviceProtection: str = Field(..., examples=["No"])
    TechSupport: str = Field(..., examples=["No"])
    StreamingTV: str = Field(..., examples=["Yes"])
    StreamingMovies: str = Field(..., examples=["No"])
    Contract: str = Field(..., examples=["Month-to-month"])
    PaperlessBilling: str = Field(..., examples=["Yes"])
    PaymentMethod: str = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0, le=500, examples=[79.85])
    TotalCharges: float = Field(..., ge=0, le=20000, examples=[958.20])


def compute_decision(prob: float, mrr: float, threshold: float = DEFAULT_THRESHOLD) -> dict:
    expected_saved_value = prob * mrr * VALUE_MULTIPLIER
    expected_net_value = expected_saved_value - ASSUMPTIONS["offer_cost"]
    should_target = prob >= threshold

    if prob >= 0.60:
        risk_tier = "High"
    elif prob >= threshold:
        risk_tier = "Medium"
    else:
        risk_tier = "Low"

    return {
        "churn_probability": round(prob, 4),
        "churn_percent": round(prob * 100.0, 2),
        "threshold_used": threshold,
        "risk_tier": risk_tier,
        "recommended_action": "Target Retensi" if should_target else "Aman",
        "expected_saved_value": round(expected_saved_value, 2),
        "expected_net_value": round(expected_net_value, 2),
        "offer_cost": ASSUMPTIONS["offer_cost"],
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": metadata["model_name"],
        "version": metadata["version"],
        "recommended_threshold": DEFAULT_THRESHOLD,
    }


@app.get("/metadata")
def get_metadata() -> dict:
    return metadata


@app.post("/predict")
def predict(customer: CustomerInput) -> dict:
    df = pd.DataFrame([customer.model_dump()])[RAW_FEATURES]
    prob = float(model.predict_proba(df)[0, 1])
    return compute_decision(prob, customer.MonthlyCharges)


@app.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="File harus berformat .csv")

    raw_bytes = await file.read()
    if len(raw_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Ukuran file maksimal 5 MB")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CSV tidak bisa dibaca: {exc}") from exc

    missing = [col for col in RAW_FEATURES if col not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Kolom wajib hilang: {', '.join(missing)}",
        )

    id_col = "customerID" if "customerID" in df.columns else None
    X_batch = df[RAW_FEATURES].copy()
    X_batch["TotalCharges"] = pd.to_numeric(X_batch["TotalCharges"], errors="coerce").fillna(0.0)
    X_batch["MonthlyCharges"] = pd.to_numeric(X_batch["MonthlyCharges"], errors="coerce").fillna(0.0)
    X_batch["tenure"] = pd.to_numeric(X_batch["tenure"], errors="coerce").fillna(0.0)

    probs = model.predict_proba(X_batch)[:, 1]
    results = []
    for i, prob in enumerate(probs):
        mrr = float(X_batch["MonthlyCharges"].iloc[i])
        row = compute_decision(float(prob), mrr)
        row["customerID"] = str(df[id_col].iloc[i]) if id_col else f"ROW-{i + 1}"
        row["tenure"] = float(X_batch["tenure"].iloc[i])
        row["MonthlyCharges"] = round(mrr, 2)
        row["Contract"] = str(X_batch["Contract"].iloc[i])
        row["InternetService"] = str(X_batch["InternetService"].iloc[i])
        results.append(row)

    results.sort(key=lambda r: r["churn_probability"], reverse=True)
    targeted = [r for r in results if r["recommended_action"] == "Target Retensi"]

    return {
        "total_customers": len(results),
        "flagged_count": len(targeted),
        "total_expected_net_value": round(sum(r["expected_net_value"] for r in targeted), 2),
        "results": results,
    }
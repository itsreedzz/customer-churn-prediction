from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_cleaned.csv"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COL = "Churn"
ID_COL = "customerID"


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw Telco Customer Churn CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}. "
            "Pastikan WA_Fn-UseC_-Telco-Customer-Churn.csv sudah ada di data/raw/."
        )
    return pd.read_csv(path)


def clean_telco_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw Telco dataset and return (cleaned_df, cleaning_report)."""
    df = df_raw.copy()
    df.columns = df.columns.str.strip()

    # Trim whitespace on all string/object columns (Pandas 3 safe)
    text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in text_cols:
        df[col] = df[col].str.strip()

    # Convert TotalCharges from string (contains blank spaces for tenure == 0) to float
    total_charges_num = pd.to_numeric(df["TotalCharges"], errors="coerce")
    coerced_nan_count = int(total_charges_num.isna().sum())
    df["TotalCharges"] = total_charges_num

    # Audit duplicates without silently dropping
    dup_row_count = int(df.duplicated().sum())
    dup_id_count = int(df.duplicated(subset=[ID_COL]).sum())

    # Domain rule: tenure == 0 means no billing cycle completed yet -> TotalCharges = 0.0
    zero_tenure_missing_mask = df["TotalCharges"].isna() & (df["tenure"] == 0)
    zero_tenure_imputed = int(zero_tenure_missing_mask.sum())
    df.loc[zero_tenure_missing_mask, "TotalCharges"] = 0.0

    # Enforce numeric dtypes
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="raise").astype(int)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="raise").astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise").astype(float)

    report = {
        "raw_rows": int(len(df_raw)),
        "raw_cols": int(df_raw.shape[1]),
        "duplicate_rows": dup_row_count,
        "duplicate_customer_ids": dup_id_count,
        "total_charges_coerced_to_nan": coerced_nan_count,
        "zero_tenure_imputed_to_0": zero_tenure_imputed,
        "remaining_total_charges_nan": int(df["TotalCharges"].isna().sum()),
        "total_missing_after_clean": int(df.isna().sum().sum()),
    }
    return df, report


def save_cleaned_data(df: pd.DataFrame, path: Path | str = PROCESSED_DATA_PATH) -> Path:
    """Save cleaned dataset to data/processed/."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_INT_FEATURES = ["SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_INT_FEATURES + CATEGORICAL_FEATURES


def load_modeling_data(
    processed_path: Path | str = PROCESSED_DATA_PATH,
    raw_path: Path | str = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Load cleaned dataset; rebuild from raw CSV if cleaned file is missing."""
    processed_path = Path(processed_path)
    if processed_path.exists():
        return pd.read_csv(processed_path)
    df_clean, _ = clean_telco_data(load_raw_data(raw_path))
    save_cleaned_data(df_clean, processed_path)
    return df_clean


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split cleaned dataframe into feature matrix X and binary target y (1 = Churn)."""
    missing_cols = set(ALL_FEATURES + [TARGET_COL]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing_cols)}")

    X = df[ALL_FEATURES].copy()
    y = (df[TARGET_COL].astype(str).str.strip() == "Yes").astype(int)
    return X, y

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ENG_NUMERIC_FEATURES = NUMERIC_FEATURES + [
    "log_tenure",
    "avg_monthly_spend",
    "charge_delta",
    "num_addon_services",
]
ENG_BINARY_FEATURES = BINARY_INT_FEATURES + [
    "has_auto_payment",
    "is_fiber_no_support",
]


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add leak-free, row-wise domain features for Telco churn modeling."""
    df = X.copy()

    tenure = pd.to_numeric(df["tenure"], errors="coerce").astype(float)
    monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").astype(float)
    total = pd.to_numeric(df["TotalCharges"], errors="coerce").astype(float)

    # Log transform untuk menangkap penurunan churn tajam di awal masa langganan
    df["log_tenure"] = np.log1p(np.clip(tenure, 0.0, None))

    # Selisih tagihan saat ini terhadap rata-rata historis (indikasi kenaikan harga / akhir promo)
    avg_spend = np.where(tenure > 0.0, total / np.where(tenure > 0.0, tenure, 1.0), monthly)
    df["avg_monthly_spend"] = avg_spend
    df["charge_delta"] = monthly - avg_spend

    # Jumlah add-on internet aktif (indikator stickiness / bundling)
    addon_count = np.zeros(len(df), dtype=int)
    for col in ADDON_COLS:
        addon_count += (df[col].astype(str).str.strip() == "Yes").to_numpy(dtype=int)
    df["num_addon_services"] = addon_count

    # Flag pembayaran otomatis & kombinasi berisiko tinggi (temuan EDA PR #2)
    df["has_auto_payment"] = (
        df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False).astype(int)
    )
    df["is_fiber_no_support"] = (
        (df["InternetService"].astype(str).str.strip() == "Fiber optic")
        & (df["TechSupport"].astype(str).str.strip() == "No")
    ).astype(int)

    return df
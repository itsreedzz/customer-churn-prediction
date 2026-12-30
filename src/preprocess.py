from pathlib import Path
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
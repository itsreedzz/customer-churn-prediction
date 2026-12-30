export interface CustomerInput {
  gender: string;
  SeniorCitizen: 0 | 1;
  Partner: string;
  Dependents: string;
  tenure: number;
  PhoneService: string;
  MultipleLines: string;
  InternetService: string;
  OnlineSecurity: string;
  OnlineBackup: string;
  DeviceProtection: string;
  TechSupport: string;
  StreamingTV: string;
  StreamingMovies: string;
  Contract: string;
  PaperlessBilling: string;
  PaymentMethod: string;
  MonthlyCharges: number;
  TotalCharges: number;
}

export interface PredictionResult {
  churn_probability: number;
  churn_percent: number;
  threshold_used: number;
  risk_tier: 'Low' | 'Medium' | 'High';
  recommended_action: 'Target Retensi' | 'Aman';
  expected_saved_value: number;
  expected_net_value: number;
  offer_cost: number;
}

export interface BatchCustomerRow extends PredictionResult {
  customerID: string;
  tenure: number;
  MonthlyCharges: number;
  Contract: string;
  InternetService: string;
}

export interface BatchPredictionResponse {
  total_customers: number;
  flagged_count: number;
  total_expected_net_value: number;
  results: BatchCustomerRow[];
}

export interface ModelMetadata {
  model_name: string;
  version: string;
  sklearn_version: string;
  python_version: string;
  dataset: {
    total_rows: number;
    overall_churn_rate: number;
  };
  cv_metrics_train: {
    n_splits: number;
    pr_auc_mean: number;
    pr_auc_std: number;
    roc_auc_mean: number;
    brier_mean: number;
  };
  thresholds: {
    default: number;
    f1_optimal_oof: number;
    business_optimal_oof: number;
    recommended: number;
  };
  business_assumptions: {
    offer_cost: number;
    save_rate: number;
    horizon_months: number;
    gross_margin: number;
  };
  holdout_metrics: {
    n_test: number;
    pr_auc: number;
    roc_auc: number;
    brier_loss: number;
    pr_auc_95ci: [number, number];
    roc_auc_95ci: [number, number];
    at_default_050: { recall: number; precision: number; f1: number; net_profit: number; roi_pct: number };
    at_biz_opt: { recall: number; precision: number; f1: number; net_profit: number; roi_pct: number };
  };
}
'use client';

import { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Download,
  Loader2,
  ShieldCheck,
  Upload,
  UserCheck,
} from 'lucide-react';
import { fetchMetadata, predictBatch, predictSingle } from '@/lib/api';
import type {
  BatchPredictionResponse,
  CustomerInput,
  ModelMetadata,
  PredictionResult,
} from '@/types/churn';

type TabKey = 'single' | 'batch' | 'insights';

const HIGH_RISK_PRESET: CustomerInput = {
  gender: 'Female',
  SeniorCitizen: 0,
  Partner: 'No',
  Dependents: 'No',
  tenure: 4,
  PhoneService: 'Yes',
  MultipleLines: 'No',
  InternetService: 'Fiber optic',
  OnlineSecurity: 'No',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'Yes',
  StreamingMovies: 'Yes',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: 89.5,
  TotalCharges: 358.0,
};

const LOYAL_PRESET: CustomerInput = {
  gender: 'Male',
  SeniorCitizen: 0,
  Partner: 'Yes',
  Dependents: 'Yes',
  tenure: 60,
  PhoneService: 'Yes',
  MultipleLines: 'Yes',
  InternetService: 'DSL',
  OnlineSecurity: 'Yes',
  OnlineBackup: 'Yes',
  DeviceProtection: 'Yes',
  TechSupport: 'Yes',
  StreamingTV: 'No',
  StreamingMovies: 'No',
  Contract: 'Two year',
  PaperlessBilling: 'No',
  PaymentMethod: 'Bank transfer (automatic)',
  MonthlyCharges: 64.0,
  TotalCharges: 3840.0,
};

const SELECT_FIELDS = [
  ['Contract', 'Contract', ['Month-to-month', 'One year', 'Two year']],
  ['InternetService', 'Internet Service', ['Fiber optic', 'DSL', 'No']],
  [
    'PaymentMethod',
    'Payment Method',
    [
      'Electronic check',
      'Mailed check',
      'Bank transfer (automatic)',
      'Credit card (automatic)',
    ],
  ],
  ['PaperlessBilling', 'Paperless Billing', ['Yes', 'No']],
  ['OnlineSecurity', 'Online Security', ['No', 'Yes', 'No internet service']],
  ['TechSupport', 'Tech Support', ['No', 'Yes', 'No internet service']],
  ['StreamingTV', 'Streaming TV', ['No', 'Yes', 'No internet service']],
  ['StreamingMovies', 'Streaming Movies', ['No', 'Yes', 'No internet service']],
] as const;

function riskBadgeClass(tier: PredictionResult['risk_tier']) {
  if (tier === 'High') return 'bg-[#ff3b3b]/15 text-[#ff5c5c] border-[#ff3b3b]/40';
  if (tier === 'Medium') return 'bg-amber-500/15 text-amber-400 border-amber-500/40';
  return 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40';
}

function formatUsd(value: number, showPlus = false): string {
  const formatted = Math.abs(value).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (value < 0) return `-$${formatted}`;
  return `${showPlus ? '+' : ''}$${formatted}`;
}

export default function ChurnApp() {
  const [tab, setTab] = useState<TabKey>('single');
  const [metadata, setMetadata] = useState<ModelMetadata | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  // Single Predictor state
  const [form, setForm] = useState<CustomerInput>(HIGH_RISK_PRESET);
  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Batch CSV state
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchRes, setBatchRes] = useState<BatchPredictionResponse | null>(null);
  const [batchErr, setBatchErr] = useState<string | null>(null);

  useEffect(() => {
    fetchMetadata()
      .then((data) => {
        setMetadata(data);
        setApiOnline(true);
      })
      .catch(() => setApiOnline(false));
  }, []);

  function updateField<K extends keyof CustomerInput>(key: K, value: CustomerInput[K]) {
    setForm((prev) => ({ ...prev, [key]: value }));
  }

  function applyPreset(preset: CustomerInput) {
    setForm(preset);
    setResult(null);
    setErrorMsg(null);
  }

  async function handlePredict(e: React.FormEvent) {
    e.preventDefault();
    setPredicting(true);
    setErrorMsg(null);
    try {
      const data = await predictSingle(form);
      setResult(data);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to reach the API');
    } finally {
      setPredicting(false);
    }
  }

  async function handleBatchSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!batchFile) return;
    setBatchLoading(true);
    setBatchErr(null);
    try {
      const data = await predictBatch(batchFile);
      setBatchRes(data);
    } catch (err) {
      setBatchErr(err instanceof Error ? err.message : 'Failed to process CSV');
    } finally {
      setBatchLoading(false);
    }
  }

  function downloadBatchCsv() {
    if (!batchRes) return;
    const headers = [
      'customerID',
      'Contract',
      'InternetService',
      'tenure',
      'MonthlyCharges',
      'churn_percent',
      'risk_tier',
      'recommended_action',
      'expected_net_value',
    ];
    const rows = batchRes.results.map((r) =>
      [
        r.customerID,
        `"${r.Contract}"`,
        `"${r.InternetService}"`,
        r.tenure,
        r.MonthlyCharges,
        r.churn_percent,
        r.risk_tier,
        `"${r.recommended_action}"`,
        r.expected_net_value,
      ].join(',')
    );
    const blob = new Blob([[headers.join(','), ...rows].join('\n')], {
      type: 'text/csv;charset=utf-8;',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'telco_churn_scored.csv';
    a.click();
    URL.revokeObjectURL(url);
  }

  const thresholdValue = metadata ? metadata.thresholds.recommended : 0.34;
  const isRetentionTarget = result?.recommended_action === 'Target Retensi';

  return (
    <div className="min-h-screen bg-[#0a0a0c] text-[#e6edf3]">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-[#272b33] bg-[#0a0a0c]/85 backdrop-blur-xl">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#ff3b3b]/30 bg-[#ff3b3b]/15 text-[#ff3b3b]">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight sm:text-lg">
                ChurnGuard <span className="text-[#ff3b3b]">Analytics</span>
              </h1>
              <p className="text-xs text-[#8b949e]">
                FastAPI + Next.js • LogisticRegression
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-full border border-[#272b33] bg-[#111318] px-3 py-1 text-xs">
            <span
              className={`h-2 w-2 rounded-full ${
                apiOnline === true
                  ? 'bg-emerald-400'
                  : apiOnline === false
                    ? 'bg-[#ff3b3b]'
                    : 'bg-amber-400'
              }`}
            />
            <span className="text-[#c9d1d9]">
              {apiOnline === true
                ? `API Online • t_biz=${thresholdValue.toFixed(2)}`
                : apiOnline === false
                  ? 'API Offline'
                  : 'Connecting...'}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        {/* Tabs */}
        <div className="mb-6 flex flex-wrap gap-2 rounded-xl border border-[#272b33] bg-[#111318] p-1.5">
          {[
            { id: 'single' as const, label: 'Single Predictor', icon: UserCheck },
            { id: 'batch' as const, label: 'Batch CSV Scoring', icon: Upload },
            { id: 'insights' as const, label: 'Model & Business Insights', icon: BarChart3 },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`flex flex-1 items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
                tab === id
                  ? 'bg-[#ff3b3b] text-white shadow-sm'
                  : 'text-[#8b949e] hover:bg-[#1a1e26] hover:text-white'
              }`}
            >
              <Icon className="h-4 w-4" />
              <span className="whitespace-nowrap">{label}</span>
            </button>
          ))}
        </div>

        {/* Tab 1: Single Predictor */}
        {tab === 'single' && (
          <div className="grid gap-6 lg:grid-cols-12">
            <form
              onSubmit={handlePredict}
              className="space-y-5 rounded-2xl border border-[#272b33] bg-[#111318] p-5 lg:col-span-7"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold uppercase tracking-wider text-[#8b949e]">
                  Customer Profile
                </h2>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => applyPreset(HIGH_RISK_PRESET)}
                    className="rounded-md border border-[#ff3b3b]/40 bg-[#ff3b3b]/10 px-2.5 py-1 text-xs text-[#ff5c5c] hover:bg-[#ff3b3b]/20"
                  >
                    High-Risk Preset
                  </button>
                  <button
                    type="button"
                    onClick={() => applyPreset(LOYAL_PRESET)}
                    className="rounded-md border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1 text-xs text-emerald-400 hover:bg-emerald-500/20"
                  >
                    Loyal Preset
                  </button>
                </div>
              </div>

              <div className="grid gap-4 sm:grid-cols-3">
                <label className="space-y-1 text-xs">
                  <span className="text-[#8b949e]">Tenure (months)</span>
                  <input
                    type="number"
                    min={0}
                    max={120}
                    value={form.tenure}
                    onChange={(e) => {
                      const val = e.target.value === '' ? 0 : Number(e.target.value);
                      updateField('tenure', Number.isFinite(val) ? val : 0);
                    }}
                    className="w-full rounded-lg border border-[#30363d] bg-[#0a0a0c] px-3 py-2 text-sm focus:border-[#ff3b3b] focus:outline-none"
                  />
                </label>
                <label className="space-y-1 text-xs">
                  <span className="text-[#8b949e]">Monthly Charges ($)</span>
                  <input
                    type="number"
                    min={0}
                    step="0.01"
                    value={form.MonthlyCharges}
                    onChange={(e) => {
                      const val = e.target.value === '' ? 0 : Number(e.target.value);
                      updateField('MonthlyCharges', Number.isFinite(val) ? val : 0);
                    }}
                    className="w-full rounded-lg border border-[#30363d] bg-[#0a0a0c] px-3 py-2 text-sm focus:border-[#ff3b3b] focus:outline-none"
                  />
                </label>
                <label className="space-y-1 text-xs">
                  <span className="text-[#8b949e]">Total Charges ($)</span>
                  <input
                    type="number"
                    min={0}
                    step="0.01"
                    value={form.TotalCharges}
                    onChange={(e) => {
                      const val = e.target.value === '' ? 0 : Number(e.target.value);
                      updateField('TotalCharges', Number.isFinite(val) ? val : 0);
                    }}
                    className="w-full rounded-lg border border-[#30363d] bg-[#0a0a0c] px-3 py-2 text-sm focus:border-[#ff3b3b] focus:outline-none"
                  />
                </label>
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                {SELECT_FIELDS.map(([field, label, options]) => (
                  <label key={field} className="space-y-1 text-xs">
                    <span className="text-[#8b949e]">{label}</span>
                    <select
                      value={form[field]}
                      onChange={(e) => updateField(field, e.target.value)}
                      className="w-full rounded-lg border border-[#30363d] bg-[#0a0a0c] px-3 py-2 text-sm focus:border-[#ff3b3b] focus:outline-none"
                    >
                      {options.map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  </label>
                ))}
              </div>

              {errorMsg && (
                <div className="rounded-lg border border-[#ff3b3b]/40 bg-[#ff3b3b]/10 px-3 py-2 text-xs text-[#ff5c5c]">
                  {errorMsg}
                </div>
              )}

              <button
                type="submit"
                disabled={predicting}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#ff3b3b] px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-[#e63232] disabled:opacity-60"
              >
                {predicting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Scoring...
                  </>
                ) : (
                  'Predict Churn Risk'
                )}
              </button>
            </form>

            {/* Result Card */}
            <div className="flex flex-col justify-between rounded-2xl border border-[#272b33] bg-[#111318] p-6 lg:col-span-5">
              {!result ? (
                <div className="flex h-full flex-col items-center justify-center py-12 text-center">
                  <ShieldCheck className="mb-3 h-10 w-10 text-[#30363d]" />
                  <p className="text-sm font-medium text-[#c9d1d9]">Ready to Score Risk</p>
                  <p className="mt-1 max-w-xs text-xs text-[#8b949e]">
                    Click <strong>Predict Churn Risk</strong> to view churn probability,
                    recommended action, and Expected Net Value.
                  </p>
                </div>
              ) : (
                <div className="space-y-6">
                  <div className="flex items-start justify-between">
                    <div>
                      <p className="text-xs uppercase tracking-wider text-[#8b949e]">
                        Churn Probability
                      </p>
                      <p className="mt-1 text-5xl font-bold tracking-tight">
                        {result.churn_percent.toFixed(1)}%
                      </p>
                    </div>
                    <span
                      className={`rounded-full border px-3 py-1 text-xs font-semibold ${riskBadgeClass(
                        result.risk_tier
                      )}`}
                    >
                      {result.risk_tier} Risk
                    </span>
                  </div>

                  {/* Gauge */}
                  <div className="space-y-1.5">
                    <div className="relative h-3 w-full overflow-hidden rounded-full bg-[#1e232b]">
                      <div
                        className={`h-full transition-all duration-500 ${
                          result.risk_tier === 'High'
                            ? 'bg-[#ff3b3b]'
                            : result.risk_tier === 'Medium'
                              ? 'bg-amber-400'
                              : 'bg-emerald-400'
                        }`}
                        style={{ width: `${Math.min(100, result.churn_percent)}%` }}
                      />
                      <div
                        className="absolute top-0 h-full w-0.5 bg-white"
                        style={{ left: `${result.threshold_used * 100}%` }}
                        title={`Business threshold: ${result.threshold_used}`}
                      />
                    </div>
                    <div className="flex justify-between text-[11px] text-[#8b949e]">
                      <span>0%</span>
                      <span className="text-white">
                        Business Threshold: {(result.threshold_used * 100).toFixed(0)}%
                      </span>
                      <span>100%</span>
                    </div>
                  </div>

                  {/* Recommendation */}
                  <div
                    className={`flex items-start gap-3 rounded-xl border p-4 ${
                      isRetentionTarget
                        ? 'border-[#ff3b3b]/40 bg-[#ff3b3b]/10'
                        : 'border-emerald-500/40 bg-emerald-500/10'
                    }`}
                  >
                    {isRetentionTarget ? (
                      <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#ff3b3b]" />
                    ) : (
                      <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-400" />
                    )}
                    <div>
                      <p className="text-sm font-semibold">
                        {isRetentionTarget ? 'Retention Target' : 'No Action Needed'}
                      </p>
                      <p className="mt-0.5 text-xs text-[#c9d1d9]">
                        {isRetentionTarget
                          ? `Probability exceeds the business threshold (${result.threshold_used.toFixed(2)}). Prioritize a retention offer.`
                          : `Risk is below the business threshold (${result.threshold_used.toFixed(2)}). No retention incentive spend is needed right now.`}
                      </p>
                    </div>
                  </div>

                  {/* Economics */}
                  <div className="grid grid-cols-2 gap-3">
                    <div className="rounded-xl border border-[#272b33] bg-[#0a0a0c] p-3">
                      <p className="text-[11px] text-[#8b949e]">Expected Saved (6m)</p>
                      <p className="mt-1 text-lg font-bold text-white">
                        {formatUsd(result.expected_saved_value)}
                      </p>
                    </div>
                    <div className="rounded-xl border border-[#272b33] bg-[#0a0a0c] p-3">
                      <p className="text-[11px] text-[#8b949e]">
                        Expected Net Value (-${result.offer_cost})
                      </p>
                      <p
                        className={`mt-1 text-lg font-bold ${
                          result.expected_net_value >= 0 ? 'text-emerald-400' : 'text-[#ff5c5c]'
                        }`}
                      >
                        {formatUsd(result.expected_net_value, true)}
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Tab 2: Batch CSV Scoring */}
        {tab === 'batch' && (
          <div className="space-y-6 rounded-2xl border border-[#272b33] bg-[#111318] p-6">
            <form onSubmit={handleBatchSubmit} className="flex flex-wrap items-center gap-4">
              <label className="flex flex-1 cursor-pointer items-center gap-3 rounded-xl border border-dashed border-[#30363d] bg-[#0a0a0c] px-4 py-3 text-sm hover:border-[#ff3b3b]/60">
                <Upload className="h-5 w-5 text-[#ff3b3b]" />
                <span className="truncate text-[#c9d1d9]">
                  {batchFile
                    ? batchFile.name
                    : 'Select a customer CSV file (Telco Churn schema, max 5 MB)'}
                </span>
                <input
                  type="file"
                  accept=".csv"
                  className="hidden"
                  onChange={(e) => setBatchFile(e.target.files?.[0] || null)}
                />
              </label>

              <button
                type="submit"
                disabled={!batchFile || batchLoading}
                className="flex items-center gap-2 rounded-xl bg-[#ff3b3b] px-5 py-3 text-sm font-semibold text-white hover:bg-[#e63232] disabled:opacity-50"
              >
                {batchLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : 'Score CSV'}
              </button>
            </form>

            {batchErr && (
              <div className="rounded-lg border border-[#ff3b3b]/40 bg-[#ff3b3b]/10 px-4 py-2 text-xs text-[#ff5c5c]">
                {batchErr}
              </div>
            )}

            {batchRes && (
              <div className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-3">
                  <div className="rounded-xl border border-[#272b33] bg-[#0a0a0c] p-4">
                    <p className="text-xs text-[#8b949e]">Total Customers</p>
                    <p className="mt-1 text-2xl font-bold">
                      {batchRes.total_customers.toLocaleString('en-US')}
                    </p>
                  </div>
                  <div className="rounded-xl border border-[#272b33] bg-[#0a0a0c] p-4">
                    <p className="text-xs text-[#8b949e]">
                      Retention Targets (p ≥ {thresholdValue.toFixed(2)})
                    </p>
                    <p className="mt-1 text-2xl font-bold text-[#ff3b3b]">
                      {batchRes.flagged_count.toLocaleString('en-US')}
                    </p>
                  </div>
                  <div className="rounded-xl border border-[#272b33] bg-[#0a0a0c] p-4">
                    <p className="text-xs text-[#8b949e]">Est. Total Net Value</p>
                    <p className="mt-1 text-2xl font-bold text-emerald-400">
                      {formatUsd(batchRes.total_expected_net_value)}
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-xs text-[#8b949e]">
                    Showing top {Math.min(50, batchRes.results.length).toLocaleString('en-US')} of{' '}
                    {batchRes.results.length.toLocaleString('en-US')} customers. Download CSV for
                    full scored results.
                  </p>
                  <button
                    type="button"
                    onClick={downloadBatchCsv}
                    className="flex items-center gap-2 rounded-lg border border-[#30363d] bg-[#0a0a0c] px-3 py-1.5 text-xs font-medium hover:border-[#ff3b3b]"
                  >
                    <Download className="h-3.5 w-3.5" /> Download Scored CSV
                  </button>
                </div>

                <div className="overflow-x-auto rounded-xl border border-[#272b33]">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-[#0a0a0c] text-[#8b949e]">
                      <tr>
                        <th className="px-4 py-3">Customer ID</th>
                        <th className="px-4 py-3">Contract</th>
                        <th className="px-4 py-3">Internet</th>
                        <th className="px-4 py-3">Tenure</th>
                        <th className="px-4 py-3">MRR</th>
                        <th className="px-4 py-3">Churn %</th>
                        <th className="px-4 py-3">Risk</th>
                        <th className="px-4 py-3">Est. Net EV</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#272b33]">
                      {batchRes.results.slice(0, 50).map((row) => (
                        <tr key={row.customerID} className="hover:bg-[#1a1e26]">
                          <td className="px-4 py-2.5 font-mono">{row.customerID}</td>
                          <td className="px-4 py-2.5">{row.Contract}</td>
                          <td className="px-4 py-2.5">{row.InternetService}</td>
                          <td className="px-4 py-2.5">{row.tenure}m</td>
                          <td className="px-4 py-2.5">{formatUsd(row.MonthlyCharges)}</td>
                          <td className="px-4 py-2.5 font-semibold">
                            {row.churn_percent.toFixed(1)}%
                          </td>
                          <td className="px-4 py-2.5">
                            <span
                              className={`rounded-full border px-2 py-0.5 text-[11px] ${riskBadgeClass(
                                row.risk_tier
                              )}`}
                            >
                              {row.risk_tier}
                            </span>
                          </td>
                          <td className="px-4 py-2.5 font-mono">
                            {formatUsd(row.expected_net_value)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Tab 3: Model Insights */}
        {tab === 'insights' && (
          <div className="space-y-6">
            {!metadata ? (
              <div className="rounded-2xl border border-[#272b33] bg-[#111318] p-6 text-sm text-[#8b949e]">
                Metadata not loaded yet — make sure the FastAPI server is running on port 8000.
              </div>
            ) : (
              <>
                <div className="grid gap-4 sm:grid-cols-4">
                  <div className="rounded-2xl border border-[#272b33] bg-[#111318] p-4">
                    <p className="text-xs text-[#8b949e]">Holdout PR-AUC</p>
                    <p className="mt-1 text-2xl font-bold text-[#ff3b3b]">
                      {metadata.holdout_metrics.pr_auc.toFixed(4)}
                    </p>
                    <p className="mt-1 text-[11px] text-[#8b949e]">
                      95% CI [{metadata.holdout_metrics.pr_auc_95ci.join(', ')}]
                    </p>
                  </div>
                  <div className="rounded-2xl border border-[#272b33] bg-[#111318] p-4">
                    <p className="text-xs text-[#8b949e]">Holdout ROC-AUC</p>
                    <p className="mt-1 text-2xl font-bold">
                      {metadata.holdout_metrics.roc_auc.toFixed(4)}
                    </p>
                    <p className="mt-1 text-[11px] text-[#8b949e]">
                      95% CI [{metadata.holdout_metrics.roc_auc_95ci.join(', ')}]
                    </p>
                  </div>
                  <div className="rounded-2xl border border-[#272b33] bg-[#111318] p-4">
                    <p className="text-xs text-[#8b949e]">Brier Loss</p>
                    <p className="mt-1 text-2xl font-bold">
                      {metadata.holdout_metrics.brier_loss.toFixed(4)}
                    </p>
                    <p className="mt-1 text-[11px] text-[#8b949e]">
                      CV: {metadata.cv_metrics_train.brier_mean.toFixed(4)}
                    </p>
                  </div>
                  <div className="rounded-2xl border border-[#272b33] bg-[#111318] p-4">
                    <p className="text-xs text-[#8b949e]">Optimal Threshold</p>
                    <p className="mt-1 text-2xl font-bold text-emerald-400">
                      {metadata.thresholds.recommended.toFixed(3)}
                    </p>
                    <p className="mt-1 text-[11px] text-[#8b949e]">
                      Test n={metadata.holdout_metrics.n_test.toLocaleString('en-US')}
                    </p>
                  </div>
                </div>

                <div className="rounded-2xl border border-[#272b33] bg-[#111318] p-6">
                  <h3 className="mb-4 text-sm font-semibold">
                    Holdout Test Decision Comparison (t = 0.50 vs t_biz ={' '}
                    {metadata.thresholds.recommended.toFixed(3)})
                  </h3>
                  <div className="grid gap-4 sm:grid-cols-2">
                    <div className="rounded-xl border border-[#272b33] bg-[#0a0a0c] p-4">
                      <p className="text-xs text-[#8b949e]">Default Threshold (0.50)</p>
                      <p className="mt-2 text-2xl font-bold">
                        {formatUsd(metadata.holdout_metrics.at_default_050.net_profit)}
                      </p>
                      <p className="mt-1 text-xs text-[#8b949e]">
                        Recall {(metadata.holdout_metrics.at_default_050.recall * 100).toFixed(1)}%
                        {' • '}Precision{' '}
                        {(metadata.holdout_metrics.at_default_050.precision * 100).toFixed(1)}%
                        {' • '}ROI {metadata.holdout_metrics.at_default_050.roi_pct}%
                      </p>
                    </div>
                    <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4">
                      <p className="text-xs text-emerald-400">
                        Business-Optimal ({metadata.thresholds.recommended.toFixed(3)})
                      </p>
                      <p className="mt-2 text-2xl font-bold text-white">
                        {formatUsd(metadata.holdout_metrics.at_biz_opt.net_profit)}
                      </p>
                      <p className="mt-1 text-xs text-[#c9d1d9]">
                        Recall {(metadata.holdout_metrics.at_biz_opt.recall * 100).toFixed(1)}%
                        {' • '}Precision{' '}
                        {(metadata.holdout_metrics.at_biz_opt.precision * 100).toFixed(1)}%
                        {' • '}ROI {metadata.holdout_metrics.at_biz_opt.roi_pct}%
                      </p>
                    </div>
                  </div>
                </div>
              </>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
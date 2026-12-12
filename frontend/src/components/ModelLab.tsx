import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertCircle,
  ArrowDownRight,
  ArrowUpRight,
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  Grid2x2,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  SlidersHorizontal,
} from 'lucide-react';
import {
  ApiError,
  getAdaptionDatasets,
  getAdaptionEvaluation,
  getAutoScientistModels,
  getAutoScientistRuns,
  getMetrics,
  launchAutoScientistRun,
} from '../api/client';
import type {
  AdaptionDatasetItem,
  AdaptionDatasetsResponse,
  AdaptionEvaluationResponse,
  AutoScientistModelItem,
  AutoScientistRunItem,
  MetricsResponse,
} from '../types/api';
import { ThresholdCurveChart } from './ThresholdCurveChart';

type MatrixCellKey = 'tn' | 'fp' | 'fn' | 'tp';

const CELL_DETAILS: Record<
  MatrixCellKey,
  {
    title: string;
    short: string;
    meaning: string;
    tone: 'emerald' | 'amber' | 'orange';
  }
> = {
  tn: {
    title: 'True Negatives (TN)',
    short: 'Legitimate → Cleared',
    meaning:
      'Legitimate job & internship postings (including hard-negative startups) accurately cleared as non-fraud.',
    tone: 'emerald',
  },
  fp: {
    title: 'False Positives (FP)',
    short: 'Legitimate → Flagged',
    meaning:
      'Legitimate postings falsely flagged above threshold. Minimizing FP protects informal startups & academic roles.',
    tone: 'amber',
  },
  fn: {
    title: 'False Negatives (FN)',
    short: 'Fraudulent → Missed',
    meaning:
      'Fraudulent postings missed below threshold. Minimizing FN protects applicants from fee traps and impersonation.',
    tone: 'orange',
  },
  tp: {
    title: 'True Positives (TP)',
    short: 'Fraudulent → Caught',
    meaning:
      'Fraudulent job & internship scams accurately intercepted on the stratified holdout test split.',
    tone: 'emerald',
  },
};

export function ModelLab() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedCell, setSelectedCell] = useState<MatrixCellKey>('tp');
  const [adaptionData, setAdaptionData] =
    useState<AdaptionDatasetsResponse | null>(null);
  const [adaptionLoading, setAdaptionLoading] = useState(false);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(
    null,
  );
  const [datasetEval, setDatasetEval] =
    useState<AdaptionEvaluationResponse | null>(null);
  const [evalLoading, setEvalLoading] = useState(false);
  const [asModels, setAsModels] = useState<AutoScientistModelItem[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('Qwen/Qwen3.5-4B');
  const [asRuns, setAsRuns] = useState<AutoScientistRunItem[]>([]);
  const [launchingAs, setLaunchingAs] = useState(false);
  const [asMessage, setAsMessage] = useState<string | null>(null);

  const fetchMetrics = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getMetrics();
      setMetrics(data);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? `HTTP ${err.status || 'NET'}: ${err.detail}`
          : 'Failed to load model metrics.',
      );
    } finally {
      setLoading(false);
    }
  }, []);

  const loadEvaluation = useCallback(async (datasetId: string) => {
    setSelectedDatasetId(datasetId);
    setEvalLoading(true);
    try {
      const ev = await getAdaptionEvaluation(datasetId);
      setDatasetEval(ev);
    } catch {
      setDatasetEval(null);
    } finally {
      setEvalLoading(false);
    }
  }, []);

  const fetchAdaption = useCallback(async () => {
    setAdaptionLoading(true);
    try {
      const [res, runsRes, modelsRes] = await Promise.all([
        getAdaptionDatasets(),
        getAutoScientistRuns().catch(() => ({
          configured: false,
          runs: [],
          error: null,
        })),
        getAutoScientistModels().catch(() => []),
      ]);
      setAdaptionData(res);
      setAsRuns(runsRes.runs);
      if (modelsRes.length > 0) {
        setAsModels(modelsRes);
      }
      if (res.connected && res.datasets.length > 0) {
        const verifireDs = res.datasets.find((d) =>
          d.name.toLowerCase().includes('verifire'),
        );
        void loadEvaluation((verifireDs ?? res.datasets[0]).dataset_id);
      }
    } catch {
      setAdaptionData({
        configured: false,
        connected: false,
        datasets: [],
        error: 'Failed to reach /api/adaption/datasets.',
      });
    } finally {
      setAdaptionLoading(false);
    }
  }, [loadEvaluation]);

  const handleLaunchAutoScientist = useCallback(async () => {
    if (!selectedDatasetId) return;
    setLaunchingAs(true);
    setAsMessage(null);
    try {
      const launched = await launchAutoScientistRun(
        selectedDatasetId,
        selectedModel,
        3,
      );
      setAsMessage(
        `AutoScientist run queued (${launched.run_id ?? launched.status}) on ${launched.model}`,
      );
      const runsRes = await getAutoScientistRuns();
      setAsRuns(runsRes.runs);
    } catch (err) {
      setAsMessage(
        err instanceof ApiError
          ? `AutoScientist error: ${err.detail}`
          : 'Failed to launch AutoScientist run.',
      );
    } finally {
      setLaunchingAs(false);
    }
  }, [selectedDatasetId, selectedModel]);

  useEffect(() => {
    void fetchMetrics();
    void fetchAdaption();
  }, [fetchMetrics, fetchAdaption]);

  if (loading) {
    return (
      <div className="flex min-h-[420px] flex-col items-center justify-center rounded-xl border border-[#1F2937] bg-[#111827] p-8">
        <Loader2 className="h-7 w-7 animate-spin text-emerald-400" />
        <p className="mt-3 font-mono text-xs text-slate-400">
          Loading holdout evaluation telemetry from /api/metrics...
        </p>
      </div>
    );
  }

  if (error || !metrics) {
    return (
      <div className="rounded-xl border border-red-500/35 bg-[#111827] p-6">
        <div className="flex items-start gap-3">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
          <div className="space-y-2">
            <h3 className="text-sm font-semibold text-slate-100">
              Model Metrics Unavailable
            </h3>
            <p className="text-xs text-slate-300">
              {error ?? 'Could not retrieve artifacts/metrics.json.'}
            </p>
            <button
              type="button"
              onClick={() => void fetchMetrics()}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#1F2937] bg-[#0B0F17] px-3 py-1.5 font-mono text-xs text-slate-200 hover:border-slate-600"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </button>
          </div>
        </div>
      </div>
    );
  }

  const {
    dataset_summary: ds,
    test_metrics: tm,
    confusion_matrix: cm,
    ablation_comparison: ablations,
    top_global_features: features,
    threshold_sensitivity: thresholds,
  } = metrics;

  const cmTotal = Math.max(1, cm.tn + cm.fp + cm.fn + cm.tp);
  const actualNeg = Math.max(1, cm.tn + cm.fp);
  const actualPos = Math.max(1, cm.fn + cm.tp);
  const accuracy = (cm.tn + cm.tp) / cmTotal;
  const maxImportance = Math.max(
    0.0001,
    ...features.map((f) => Math.abs(f.importance)),
  );

  const cellCounts: Record<
    MatrixCellKey,
    { count: number; rateLabel: string; rateVal: number }
  > = {
    tn: {
      count: cm.tn,
      rateLabel: 'TNR (Specificity)',
      rateVal: (cm.tn / actualNeg) * 100,
    },
    fp: {
      count: cm.fp,
      rateLabel: 'False Positive Rate',
      rateVal: (cm.fp / actualNeg) * 100,
    },
    fn: {
      count: cm.fn,
      rateLabel: 'False Negative Rate',
      rateVal: (cm.fn / actualPos) * 100,
    },
    tp: {
      count: cm.tp,
      rateLabel: 'TPR (Recall)',
      rateVal: (cm.tp / actualPos) * 100,
    },
  };

  return (
    <div className="space-y-6">
      {/* Model Provenance & Dataset Banner */}
      <section className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <Cpu className="h-4 w-4 text-emerald-400" />
              <h2 className="text-base font-semibold text-slate-100">
                Own Your AI — Local Model Telemetry &amp; Ablation Lab
              </h2>
              <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                {metrics.model_version}
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              All metrics measured strictly on the leak-audited stratified holdout{' '}
              <code className="font-mono text-slate-300">test.parquet</code> split.
              Trained at{' '}
              <span className="font-mono text-slate-300">
                {new Date(metrics.trained_at).toLocaleString()}
              </span>
              .
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
            <span className="rounded-md border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1.5 text-slate-300">
              Engine:{' '}
              <strong className="text-emerald-400">
                {metrics.backend_engine}
              </strong>
            </span>
            <span className="rounded-md border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1.5 text-slate-300">
              Calibration:{' '}
              <strong className="text-amber-300">
                {metrics.calibration_method}
              </strong>
            </span>
            <button
              type="button"
              onClick={() => void fetchMetrics()}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1.5 text-slate-300 hover:border-slate-600"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
          </div>
        </div>

        {/* Dataset Split Summary */}
        <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
          {[
            { label: 'Total Corpus', value: ds.total_samples.toLocaleString() },
            { label: 'Train Split (70%)', value: ds.train_samples.toLocaleString() },
            { label: 'Val Split (15%)', value: ds.val_samples.toLocaleString() },
            { label: 'Test Split (15%)', value: ds.test_samples.toLocaleString() },
            {
              label: 'Fraud Base Rate',
              value: `${(ds.fraud_rate * 100).toFixed(1)}%`,
            },
          ].map((item) => (
            <div
              key={item.label}
              className="rounded-lg border border-[#1F2937] bg-[#0B0F17] px-3 py-2"
            >
              <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase text-slate-500">
                <Database className="h-3 w-3 text-slate-500" />
                {item.label}
              </div>
              <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
                {item.value}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Holdout KPI Strip */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
        {[
          {
            label: 'PR-AUC',
            value: tm.pr_auc.toFixed(4),
            gate: tm.pr_auc >= 0.9 ? 'GATE ≥ 0.90 PASS' : 'BELOW GATE',
            pass: tm.pr_auc >= 0.9,
          },
          {
            label: 'ROC-AUC',
            value: tm.roc_auc.toFixed(4),
            gate: 'Ranking',
            pass: true,
          },
          {
            label: 'F1 Score',
            value: tm.f1.toFixed(4),
            gate: tm.f1 >= 0.85 ? 'GATE ≥ 0.85 PASS' : 'BELOW GATE',
            pass: tm.f1 >= 0.85,
          },
          {
            label: 'Precision',
            value: `${(tm.precision * 100).toFixed(1)}%`,
            gate: 'PPV',
            pass: true,
          },
          {
            label: 'Recall',
            value: `${(tm.recall * 100).toFixed(1)}%`,
            gate: 'Sensitivity',
            pass: true,
          },
          {
            label: 'Brier Score',
            value: tm.brier_score.toFixed(4),
            gate: 'Lower = Better',
            pass: tm.brier_score < 0.1,
          },
          {
            label: 'Optimal Threshold',
            value: tm.optimal_threshold.toFixed(2),
            gate: 'Calibrated Cut',
            pass: true,
          },
        ].map((kpi) => (
          <div
            key={kpi.label}
            className="rounded-xl border border-[#1F2937] bg-[#111827] p-3.5"
          >
            <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
              {kpi.label}
            </div>
            <div className="mt-1 font-mono text-xl font-bold text-slate-100">
              {kpi.value}
            </div>
            <div
              className={`mt-1 inline-flex items-center gap-1 font-mono text-[10px] ${
                kpi.pass ? 'text-emerald-400' : 'text-amber-400'
              }`}
            >
              {kpi.gate.includes('PASS') && (
                <CheckCircle2 className="h-3 w-3" />
              )}
              {kpi.gate}
            </div>
          </div>
        ))}
      </section>

      {/* Confusion Matrix + Ablation Study */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Interactive 2x2 Confusion Matrix */}
        <section className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Grid2x2 className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                Interactive 2×2 Confusion Matrix
              </h3>
            </div>
            <span className="font-mono text-xs text-emerald-400">
              Acc: {(accuracy * 100).toFixed(2)}%
            </span>
          </div>

          <div className="overflow-x-auto">
            <div className="min-w-[300px]">
              <div className="mb-2 grid grid-cols-3 gap-2 text-center font-mono text-[10px] uppercase tracking-wider text-slate-400">
                <div />
                <div>Pred: Legit (0)</div>
                <div>Pred: Fraud (1)</div>
              </div>

              {/* Row 1: Actual Legit */}
              <div className="mb-2 grid grid-cols-3 items-stretch gap-2">
                <div className="flex items-center justify-end pr-2 text-right font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  Actual Legit (0)
                </div>
                {(['tn', 'fp'] as MatrixCellKey[]).map((key) => {
                  const info = cellCounts[key];
                  const isSel = selectedCell === key;
                  const toneClasses =
                    key === 'tn'
                      ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
                      : 'border-amber-500/35 bg-amber-500/10 text-amber-300';
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setSelectedCell(key)}
                      onMouseEnter={() => setSelectedCell(key)}
                      className={`rounded-lg border p-3 text-left transition ${toneClasses} ${
                        isSel ? 'ring-2 ring-slate-200/70' : 'hover:brightness-110'
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono text-[10px] uppercase">
                        <span>{key.toUpperCase()}</span>
                        <span>{((info.count / cmTotal) * 100).toFixed(1)}%</span>
                      </div>
                      <div className="mt-1 font-mono text-2xl font-bold text-slate-100">
                        {info.count}
                      </div>
                      <div className="mt-0.5 font-mono text-[10px] opacity-80">
                        {info.rateVal.toFixed(1)}% rate
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Row 2: Actual Fraud */}
              <div className="grid grid-cols-3 items-stretch gap-2">
                <div className="flex items-center justify-end pr-2 text-right font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  Actual Fraud (1)
                </div>
                {(['fn', 'tp'] as MatrixCellKey[]).map((key) => {
                  const info = cellCounts[key];
                  const isSel = selectedCell === key;
                  const toneClasses =
                    key === 'tp'
                      ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
                      : 'border-orange-500/40 bg-orange-500/10 text-orange-300';
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setSelectedCell(key)}
                      onMouseEnter={() => setSelectedCell(key)}
                      className={`rounded-lg border p-3 text-left transition ${toneClasses} ${
                        isSel ? 'ring-2 ring-slate-200/70' : 'hover:brightness-110'
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono text-[10px] uppercase">
                        <span>{key.toUpperCase()}</span>
                        <span>{((info.count / cmTotal) * 100).toFixed(1)}%</span>
                      </div>
                      <div className="mt-1 font-mono text-2xl font-bold text-slate-100">
                        {info.count}
                      </div>
                      <div className="mt-0.5 font-mono text-[10px] opacity-80">
                        {info.rateVal.toFixed(1)}% rate
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Selected Quadrant Inspector */}
          <div className="mt-4 rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3">
            <div className="flex items-center justify-between font-mono text-xs">
              <span className="font-semibold text-slate-100">
                {CELL_DETAILS[selectedCell].title}
              </span>
              <span className="text-emerald-400">
                {cellCounts[selectedCell].rateLabel}:{' '}
                {cellCounts[selectedCell].rateVal.toFixed(2)}%
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              {CELL_DETAILS[selectedCell].meaning}
            </p>
          </div>
        </section>

        {/* Ablation Study Chart */}
        <section className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                Architecture Ablation Study (Test Split)
              </h3>
            </div>
            <span className="font-mono text-[11px] text-slate-400">
              Text-Only vs Forensic-Only vs Hybrid Ensemble
            </span>
          </div>

          {/* Visual Bar Comparison across PR-AUC, ROC-AUC, F1 */}
          <div className="space-y-4">
            {ablations.map((row) => {
              const isHybrid = row.model_name.toLowerCase().includes('hybrid');
              return (
                <div
                  key={row.model_name}
                  className={`rounded-lg border p-3.5 ${
                    isHybrid
                      ? 'border-emerald-500/40 bg-emerald-500/5'
                      : 'border-[#1F2937] bg-[#0B0F17]'
                  }`}
                >
                  <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-slate-100 sm:text-sm">
                        {row.model_name}
                      </span>
                      {isHybrid && (
                        <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                          DEPLOYED
                        </span>
                      )}
                    </div>
                    <span className="font-mono text-xs text-slate-400">
                      Brier:{' '}
                      <strong className="text-slate-200">
                        {row.brier_score.toFixed(4)}
                      </strong>
                    </span>
                  </div>

                  <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                    {[
                      {
                        label: 'PR-AUC',
                        val: row.pr_auc,
                        color: isHybrid ? 'bg-emerald-500' : 'bg-sky-500',
                      },
                      {
                        label: 'ROC-AUC',
                        val: row.roc_auc,
                        color: isHybrid ? 'bg-emerald-400' : 'bg-slate-400',
                      },
                      {
                        label: 'F1 Score',
                        val: row.f1,
                        color: isHybrid ? 'bg-amber-400' : 'bg-amber-500/70',
                      },
                    ].map((metric) => (
                      <div key={metric.label}>
                        <div className="flex items-center justify-between font-mono text-[11px]">
                          <span className="text-slate-400">{metric.label}</span>
                          <span className="font-semibold text-slate-100">
                            {metric.val.toFixed(4)}
                          </span>
                        </div>
                        <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ${metric.color}`}
                            style={{
                              width: `${Math.min(100, Math.max(0, metric.val * 100))}%`,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      </div>

      {/* Top Global Fraud Signals + Threshold Sensitivity */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Top Global Fraud Signals Bar Chart */}
        <section className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5 lg:col-span-7">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BarChart3 className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                Top Global Fraud Signals (Validation Importance)
              </h3>
            </div>
            <div className="flex items-center gap-3 font-mono text-[10px]">
              <span className="inline-flex items-center gap-1 text-red-400">
                <span className="h-2 w-2 rounded-full bg-red-500" />
                Increases Risk
              </span>
              <span className="inline-flex items-center gap-1 text-emerald-400">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                Decreases Risk
              </span>
            </div>
          </div>

          <div className="space-y-2.5">
            {features.map((feat) => {
              const isRiskUp = feat.direction === 'increases_risk';
              const pct = (Math.abs(feat.importance) / maxImportance) * 100;
              return (
                <div
                  key={feat.feature}
                  className="rounded-lg border border-[#1F2937] bg-[#0B0F17] p-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      {isRiskUp ? (
                        <ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-red-400" />
                      ) : (
                        <ArrowDownRight className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      )}
                      <span className="text-xs font-medium text-slate-100">
                        {feat.label}
                      </span>
                      <span className="rounded border border-[#1F2937] bg-[#111827] px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                        {feat.pillar}
                      </span>
                    </div>
                    <span
                      className={`font-mono text-xs font-semibold ${
                        isRiskUp ? 'text-red-400' : 'text-emerald-400'
                      }`}
                    >
                      {feat.importance.toFixed(4)}
                    </span>
                  </div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        isRiskUp ? 'bg-red-500' : 'bg-emerald-500'
                      }`}
                      style={{ width: `${Math.max(3, pct)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Threshold Sensitivity Table */}
        <section className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                Threshold Sensitivity Sweep
              </h3>
            </div>
            <span className="font-mono text-xs text-slate-400">
              Opt:{' '}
              <strong className="text-emerald-400">
                {tm.optimal_threshold.toFixed(2)}
              </strong>
            </span>
          </div>

          <ThresholdCurveChart
            rows={thresholds}
            optimalThreshold={tm.optimal_threshold}
          />

          <div className="overflow-x-auto rounded-lg border border-[#1F2937] bg-[#0B0F17]">
            <table className="w-full text-left font-mono text-xs">
              <thead>
                <tr className="border-b border-[#1F2937] text-[10px] uppercase tracking-wider text-slate-400">
                  <th className="px-3 py-2.5">Thresh</th>
                  <th className="px-3 py-2.5">Prec</th>
                  <th className="px-3 py-2.5">Recall</th>
                  <th className="px-3 py-2.5">F1</th>
                  <th className="px-3 py-2.5">FPR</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2937]">
                {thresholds.map((row) => {
                  const isOptimal =
                    Math.abs(row.threshold - tm.optimal_threshold) < 0.055;
                  return (
                    <tr
                      key={row.threshold}
                      className={
                        isOptimal
                          ? 'bg-emerald-500/10 text-emerald-200'
                          : 'text-slate-300 hover:bg-slate-800/40'
                      }
                    >
                      <td className="px-3 py-2 font-semibold">
                        {row.threshold.toFixed(1)}
                        {isOptimal && (
                          <span className="ml-1.5 rounded bg-emerald-500/20 px-1 py-0.5 text-[9px] text-emerald-300">
                            OPT
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2">
                        {(row.precision * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2">
                        {(row.recall * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2 font-semibold">
                        {row.f1.toFixed(3)}
                      </td>
                      <td className="px-3 py-2 text-slate-400">
                        {(row.fpr * 100).toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Adaption Dataset Observatory */}
      <section className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-emerald-400" />
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Adaption Dataset Observatory
              </h3>
              <p className="text-[11px] text-slate-400">
                Live dataset quality &amp; evaluation telemetry via Adaption API
                (visualization only — classification remains 100% local)
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[11px] ${
                adaptionData?.connected
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  adaptionData?.connected ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
              {adaptionLoading
                ? 'Syncing...'
                : adaptionData?.connected
                  ? `${adaptionData.datasets.length} Datasets Connected`
                  : 'Offline / Unconfigured'}
            </span>
            <button
              type="button"
              onClick={() => void fetchAdaption()}
              disabled={adaptionLoading}
              className="inline-flex items-center gap-1 rounded-md border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1 font-mono text-[11px] text-slate-300 hover:border-slate-600 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3 w-3 ${adaptionLoading ? 'animate-spin' : ''}`}
              />
              Sync
            </button>
          </div>
        </div>

        {adaptionData?.error && (
          <div className="mb-3 rounded-lg border border-amber-500/30 bg-amber-500/5 px-3 py-2 font-mono text-xs text-amber-300">
            {adaptionData.error}
          </div>
        )}

        {adaptionData && adaptionData.datasets.length > 0 && (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Dataset selector cards */}
            <div className="space-y-2 lg:col-span-5">
              {adaptionData.datasets.map((item: AdaptionDatasetItem) => {
                const isSelected = item.dataset_id === selectedDatasetId;
                const ev = item.evaluation_summary;
                return (
                  <button
                    key={item.dataset_id}
                    type="button"
                    onClick={() => void loadEvaluation(item.dataset_id)}
                    className={`w-full rounded-lg border p-3 text-left transition ${
                      isSelected
                        ? 'border-emerald-500/50 bg-emerald-500/10'
                        : 'border-[#1F2937] bg-[#0B0F17] hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-xs font-semibold text-slate-100">
                        {item.name}
                      </span>
                      <span className="shrink-0 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] uppercase text-slate-300">
                        {item.kind}
                      </span>
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-slate-400">
                      <span>{item.row_count.toLocaleString()} rows</span>
                      {ev && (
                        <span className="text-emerald-300">
                          Grade {ev.grade_before ?? '–'} →{' '}
                          {ev.grade_after ?? '–'} (
                          {ev.improvement_percent !== null
                            ? `${ev.improvement_percent >= 0 ? '+' : ''}${ev.improvement_percent}%`
                            : 'N/A'}
                          )
                        </span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Selected dataset quality visualization */}
            <div className="rounded-lg border border-[#1F2937] bg-[#0B0F17] p-4 lg:col-span-7">
              {evalLoading ? (
                <div className="flex h-40 items-center justify-center gap-2 font-mono text-xs text-slate-400">
                  <Loader2 className="h-4 w-4 animate-spin text-emerald-400" />
                  Loading Adaption evaluation telemetry...
                </div>
              ) : datasetEval ? (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1F2937] pb-2.5">
                    <span className="font-mono text-xs text-slate-300">
                      Dataset ID:{' '}
                      <strong className="text-slate-100">
                        {datasetEval.dataset_id.slice(0, 12)}…
                      </strong>
                    </span>
                    <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
                      Percentile:{' '}
                      {datasetEval.quality.percentile_after ?? 'N/A'}th
                    </span>
                  </div>

                  {/* Before vs After Quality Score Bars */}
                  <div className="space-y-2.5">
                    <div>
                      <div className="mb-1 flex justify-between font-mono text-xs">
                        <span className="text-slate-400">
                          Original Quality (Grade{' '}
                          {datasetEval.quality.grade_before ?? '–'})
                        </span>
                        <span className="text-slate-200">
                          {datasetEval.quality.score_before ?? 0} / 10
                        </span>
                      </div>
                      <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-amber-400 transition-all duration-500"
                          style={{
                            width: `${Math.min(100, Math.max(4, (datasetEval.quality.score_before ?? 0) * 10))}%`,
                          }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="mb-1 flex justify-between font-mono text-xs">
                        <span className="text-slate-400">
                          Enhanced Quality (Grade{' '}
                          {datasetEval.quality.grade_after ?? '–'})
                        </span>
                        <span className="text-emerald-300">
                          {datasetEval.quality.score_after ?? 0} / 10
                        </span>
                      </div>
                      <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-emerald-400 transition-all duration-500"
                          style={{
                            width: `${Math.min(100, Math.max(4, (datasetEval.quality.score_after ?? 0) * 10))}%`,
                          }}
                        />
                      </div>
                    </div>
                  </div>

                  {/* Gains & Timings */}
                  <div className="grid grid-cols-2 gap-2.5 pt-1 sm:grid-cols-3">
                    <div className="rounded border border-[#1F2937] bg-[#111827] p-2.5 font-mono">
                      <div className="text-[10px] uppercase text-slate-400">
                        Overall Gain
                      </div>
                      <div className="mt-0.5 text-sm font-semibold text-emerald-400">
                        {datasetEval.gains.overall_percentage_gain ??
                          datasetEval.quality.improvement_percent ??
                          0}
                        %
                      </div>
                    </div>
                    <div className="rounded border border-[#1F2937] bg-[#111827] p-2.5 font-mono">
                      <div className="text-[10px] uppercase text-slate-400">
                        Eval Rows
                      </div>
                      <div className="mt-0.5 text-sm font-semibold text-slate-100">
                        {datasetEval.input_rows ?? '–'}
                      </div>
                    </div>
                    <div className="rounded border border-[#1F2937] bg-[#111827] p-2.5 font-mono">
                      <div className="text-[10px] uppercase text-slate-400">
                        Load + Eval
                      </div>
                      <div className="mt-0.5 text-sm font-semibold text-slate-200">
                        {datasetEval.timings.enhanced_quality != null
                          ? `${datasetEval.timings.enhanced_quality.toFixed(2)}s`
                          : '–'}
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <p className="font-mono text-xs text-slate-400">
                  Select a dataset on the left to visualize its Adaption quality
                  evaluation.
                </p>
              )}
            </div>
          </div>
        )}

        {/* AutoScientist Training Studio */}
        {adaptionData?.connected && (
          <div className="mt-4 rounded-lg border border-[#1F2937] bg-[#0B0F17] p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h4 className="font-mono text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Adaption AutoScientist Training Studio
                </h4>
                <p className="mt-0.5 text-[11px] text-slate-400">
                  Train a custom reasoning/instruction model directly on the
                  selected Adaptive Data corpus
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  className="rounded-md border border-[#1F2937] bg-[#111827] px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-emerald-500/60 focus:outline-none"
                >
                  {(asModels.length > 0
                    ? asModels
                    : [
                        {
                          id: 'Qwen/Qwen3.5-4B',
                          display_name: 'Qwen3.5 4B',
                          model_size: '4B',
                          train_with_reasoning: true,
                        },
                        {
                          id: 'Qwen/Qwen3.5-2B',
                          display_name: 'Qwen3.5 2B',
                          model_size: '2B',
                          train_with_reasoning: true,
                        },
                        {
                          id: 'google/gemma-3-4b-pt',
                          display_name: 'Gemma 3 4B PT',
                          model_size: '4B',
                          train_with_reasoning: false,
                        },
                      ]
                  ).map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.display_name} ({m.model_size})
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  disabled={!selectedDatasetId || launchingAs}
                  onClick={() => void handleLaunchAutoScientist()}
                  className="inline-flex items-center gap-1.5 rounded-md border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 font-mono text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {launchingAs ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Play className="h-3.5 w-3.5" />
                  )}
                  Launch AutoScientist Run
                </button>
              </div>
            </div>

            {asMessage && (
              <div className="mt-2.5 rounded border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5 font-mono text-xs text-emerald-200">
                {asMessage}
              </div>
            )}

            <div className="mt-3">
              {asRuns.length === 0 ? (
                <p className="font-mono text-[11px] text-slate-500">
                  No AutoScientist runs yet. Select{' '}
                  <strong className="text-slate-300">
                    verifire_job_fraud_forensics_v1
                  </strong>{' '}
                  above and click Launch AutoScientist Run (or run{' '}
                  <code>
                    python -m ml.adaption_pipeline --upload --launch-autoscientist
                  </code>
                  ).
                </p>
              ) : (
                <div className="overflow-x-auto rounded border border-[#1F2937]">
                  <table className="w-full text-left font-mono text-xs">
                    <thead>
                      <tr className="border-b border-[#1F2937] bg-[#111827] text-[10px] uppercase text-slate-400">
                        <th className="px-3 py-2">Run ID</th>
                        <th className="px-3 py-2">Model</th>
                        <th className="px-3 py-2">Status</th>
                        <th className="px-3 py-2">Iter</th>
                        <th className="px-3 py-2">Win Rate</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1F2937]">
                      {asRuns.map((run) => (
                        <tr key={run.run_id} className="text-slate-300">
                          <td className="px-3 py-2">
                            {run.run_id.slice(0, 10)}…
                          </td>
                          <td className="px-3 py-2">{run.model}</td>
                          <td className="px-3 py-2 uppercase text-emerald-300">
                            {run.status}
                          </td>
                          <td className="px-3 py-2">
                            {run.current_iteration ?? 0}/
                            {run.max_iterations ?? '–'}
                          </td>
                          <td className="px-3 py-2">
                            {run.best_win_rate != null
                              ? `${(run.best_win_rate * 100).toFixed(1)}%`
                              : '–'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

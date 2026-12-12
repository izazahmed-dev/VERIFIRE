export type Verdict =
  | 'LOW_RISK'
  | 'MODERATE_CAUTION'
  | 'HIGH_RISK'
  | 'CRITICAL_SCAM';

export type Severity = 'low' | 'medium' | 'high' | 'critical';

export type CheckStatus = 'pass' | 'warn' | 'fail' | 'info';

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_version: string;
  engine: string;
  ocr_engine: string;
  ocr_available: boolean;
  live_inference_ms: number;
}

export interface AnalyzeRequest {
  title: string;
  company?: string;
  recruiter_email?: string;
  application_url?: string;
  salary_text?: string;
  location?: string;
  description: string;
}

export interface ModelBreakdown {
  nlp_prob: number;
  forensic_prob: number;
  hybrid_prob: number;
  calibrated_prob: number;
  engine: string;
}

export interface PillarScore {
  name: string;
  score: number;
  contribution: number;
  severity: Severity;
  summary: string;
}

export interface HighlightSpan {
  start: number;
  end: number;
  phrase: string;
  severity: Severity;
  pillar: string;
  reason: string;
}

export interface ForensicCheck {
  id: string;
  label: string;
  status: CheckStatus;
  detail: string;
}

export interface AnalyzeResponse {
  risk_score: number;
  verdict: Verdict;
  confidence: number;
  inference_ms: number;
  model_breakdown: ModelBreakdown;
  pillars: PillarScore[];
  highlights: HighlightSpan[];
  forensic_checks: ForensicCheck[];
  action_checklist: string[];
}

export interface PresetItem {
  id: string;
  label: string;
  category: string;
  expected_verdict: Verdict;
  posting: AnalyzeRequest;
}

export interface PresetsResponse {
  presets: PresetItem[];
}

export interface DatasetSummary {
  total_samples: number;
  train_samples: number;
  val_samples: number;
  test_samples: number;
  fraud_rate: number;
}

export interface TestMetrics {
  pr_auc: number;
  roc_auc: number;
  f1: number;
  precision: number;
  recall: number;
  brier_score: number;
  optimal_threshold: number;
}

export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ThresholdSensitivityRow {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  fpr: number;
}

export interface GlobalFeatureSignal {
  feature: string;
  label: string;
  pillar: string;
  importance: number;
  direction: 'increases_risk' | 'decreases_risk';
}

export interface AblationComparisonRow {
  model_name: string;
  pr_auc: number;
  roc_auc: number;
  f1: number;
  precision: number;
  recall: number;
  brier_score: number;
}

export interface MetricsResponse {
  model_version: string;
  trained_at: string;
  backend_engine: 'LGBMClassifier' | 'HistGradientBoostingClassifier' | string;
  calibration_method: 'sigmoid' | 'isotonic' | string;
  dataset_summary: DatasetSummary;
  test_metrics: TestMetrics;
  confusion_matrix: ConfusionMatrix;
  threshold_sensitivity: ThresholdSensitivityRow[];
  top_global_features: GlobalFeatureSignal[];
  ablation_comparison: AblationComparisonRow[];
}

export interface ImageInfo {
  format: string;
  width: number;
  height: number;
}

export interface ImageAnalyzeResponse {
  ocr_available: boolean;
  ocr_engine: string;
  extracted_text: string;
  image_info: ImageInfo;
  warning: string | null;
  analysis: AnalyzeResponse | null;
}

export interface BatchSummary {
  critical_scam: number;
  high_risk: number;
  moderate_caution: number;
  low_risk: number;
  avg_risk_score: number;
  total_inference_ms: number;
}

export interface BatchResultRow {
  index: number;
  title: string;
  company: string;
  risk_score: number;
  verdict: Verdict;
  top_pillar: string;
  inference_ms: number;
  analysis: AnalyzeResponse;
}

export interface BatchAnalyzeResponse {
  total: number;
  summary: BatchSummary;
  results: BatchResultRow[];
  csv_content: string;
}

export interface AdaptionEvaluationSummary {
  grade_before: string | null;
  grade_after: string | null;
  score_before: number | null;
  score_after: number | null;
  improvement_percent: number | null;
}

export interface AdaptionDatasetItem {
  dataset_id: string;
  name: string;
  status: string;
  kind: string;
  row_count: number;
  updated_at: string;
  evaluation_summary: AdaptionEvaluationSummary | null;
}

export interface AdaptionDatasetsResponse {
  configured: boolean;
  connected: boolean;
  datasets: AdaptionDatasetItem[];
  error: string | null;
}

export interface AdaptionEvaluationResponse {
  dataset_id: string;
  status: string;
  quality: {
    grade_before: string | null;
    grade_after: string | null;
    score_before: number | null;
    score_after: number | null;
    percentile_after: number | null;
    improvement_percent: number | null;
  };
  gains: {
    overall_percentage_gain: number | null;
    message_quality_percentage_gain: number | null;
    completion_quality_percentage_gain: number | null;
  };
  timings: {
    data_loading: number | null;
    original_quality: number | null;
    enhanced_quality: number | null;
  };
  input_rows: number | null;
}

export interface AutoScientistModelItem {
  id: string;
  display_name: string;
  model_size: string;
  train_with_reasoning: boolean;
}

export interface AutoScientistRunItem {
  run_id: string;
  dataset_id: string;
  model: string;
  status: string;
  created_at: string;
  best_win_rate: number | null;
  current_iteration: number | null;
  max_iterations: number | null;
}

export interface AutoScientistRunsResponse {
  configured: boolean;
  runs: AutoScientistRunItem[];
  error: string | null;
}

export interface AutoScientistLaunchResponse {
  run_id: string | null;
  dataset_id: string;
  model: string;
  status: string;
}

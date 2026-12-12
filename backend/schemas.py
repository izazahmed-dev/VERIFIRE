"""Pydantic v2 request and response contracts for VERIFIRE FastAPI service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

VerdictType = Literal["LOW_RISK", "MODERATE_CAUTION", "HIGH_RISK", "CRITICAL_SCAM"]
SeverityType = Literal["low", "medium", "high", "critical"]
CheckStatusType = Literal["pass", "warn", "fail", "info"]


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    model_version: str
    engine: str
    ocr_engine: str
    ocr_available: bool
    live_inference_ms: float


class AnalyzeRequest(BaseModel):
    title: str = ""
    company: str = ""
    recruiter_email: str = ""
    application_url: str = ""
    salary_text: str = ""
    location: str = ""
    description: str = ""

    @field_validator(
        "title",
        "company",
        "recruiter_email",
        "application_url",
        "salary_text",
        "location",
        "description",
        mode="before",
    )
    @classmethod
    def _coerce_none_to_empty(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value)

    @model_validator(mode="after")
    def _require_title_or_description(self) -> AnalyzeRequest:
        if not self.title.strip() and not self.description.strip():
            raise ValueError("At least one of 'title' or 'description' must be non-empty.")
        return self


class ModelBreakdown(BaseModel):
    nlp_prob: float = Field(..., ge=0.0, le=1.0)
    forensic_prob: float = Field(..., ge=0.0, le=1.0)
    hybrid_prob: float = Field(..., ge=0.0, le=1.0)
    calibrated_prob: float = Field(..., ge=0.0, le=1.0)
    engine: str


class RiskPillar(BaseModel):
    name: str
    score: float = Field(..., ge=0.0, le=100.0)
    contribution: float
    severity: SeverityType
    summary: str


class HighlightSpan(BaseModel):
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    phrase: str
    severity: SeverityType
    pillar: str
    reason: str


class ForensicCheck(BaseModel):
    id: str
    label: str
    status: CheckStatusType
    detail: str


class AnalyzeResponse(BaseModel):
    risk_score: float = Field(..., ge=0.0, le=100.0)
    verdict: VerdictType
    confidence: float = Field(..., ge=0.5, le=1.0)
    inference_ms: float = Field(..., ge=0.0)
    model_breakdown: ModelBreakdown
    pillars: list[RiskPillar]
    highlights: list[HighlightSpan]
    forensic_checks: list[ForensicCheck]
    action_checklist: list[str]


class PresetItem(BaseModel):
    id: str
    label: str
    category: str
    expected_verdict: VerdictType
    posting: AnalyzeRequest


class PresetsResponse(BaseModel):
    presets: list[PresetItem]


class DatasetSummary(BaseModel):
    total_samples: int
    train_samples: int
    val_samples: int
    test_samples: int
    fraud_rate: float


class TestMetrics(BaseModel):
    pr_auc: float
    roc_auc: float
    f1: float
    precision: float
    recall: float
    brier_score: float
    optimal_threshold: float


class ConfusionMatrix(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int


class ThresholdSensitivityRow(BaseModel):
    threshold: float
    precision: float
    recall: float
    f1: float
    fpr: float


class GlobalFeatureSignal(BaseModel):
    feature: str
    label: str
    pillar: str
    importance: float
    direction: Literal["increases_risk", "decreases_risk"]


class AblationComparisonRow(BaseModel):
    model_name: str
    pr_auc: float
    roc_auc: float
    f1: float
    precision: float
    recall: float
    brier_score: float


class MetricsResponse(BaseModel):
    model_version: str
    trained_at: str
    backend_engine: str
    calibration_method: str
    dataset_summary: DatasetSummary
    test_metrics: TestMetrics
    confusion_matrix: ConfusionMatrix
    threshold_sensitivity: list[ThresholdSensitivityRow]
    top_global_features: list[GlobalFeatureSignal]
    ablation_comparison: list[AblationComparisonRow]


class ImageInfo(BaseModel):
    format: str
    width: int
    height: int


class ImageAnalyzeResponse(BaseModel):
    ocr_available: bool
    ocr_engine: str
    extracted_text: str
    image_info: ImageInfo
    warning: str | None = None
    analysis: AnalyzeResponse | None = None


class BatchSummary(BaseModel):
    critical_scam: int
    high_risk: int
    moderate_caution: int
    low_risk: int
    avg_risk_score: float
    total_inference_ms: float


class BatchResultItem(BaseModel):
    index: int
    title: str
    company: str
    risk_score: float
    verdict: VerdictType
    top_pillar: str
    inference_ms: float
    analysis: AnalyzeResponse


class BatchAnalyzeResponse(BaseModel):
    total: int
    summary: BatchSummary
    results: list[BatchResultItem]
    csv_content: str


class AdaptionEvaluationSummary(BaseModel):
    grade_before: str | None = None
    grade_after: str | None = None
    score_before: float | None = None
    score_after: float | None = None
    improvement_percent: float | None = None


class AdaptionDatasetItem(BaseModel):
    dataset_id: str
    name: str
    status: str
    kind: str
    row_count: int
    updated_at: str
    evaluation_summary: AdaptionEvaluationSummary | None = None


class AdaptionDatasetsResponse(BaseModel):
    configured: bool
    connected: bool
    datasets: list[AdaptionDatasetItem]
    error: str | None = None


class AdaptionEvaluationQuality(BaseModel):
    grade_before: str | None = None
    grade_after: str | None = None
    score_before: float | None = None
    score_after: float | None = None
    percentile_after: float | None = None
    improvement_percent: float | None = None


class AdaptionEvaluationGains(BaseModel):
    overall_percentage_gain: float | None = None
    message_quality_percentage_gain: float | None = None
    completion_quality_percentage_gain: float | None = None


class AdaptionEvaluationTimings(BaseModel):
    data_loading: float | None = None
    original_quality: float | None = None
    enhanced_quality: float | None = None


class AdaptionEvaluationResponse(BaseModel):
    dataset_id: str
    status: str
    quality: AdaptionEvaluationQuality
    gains: AdaptionEvaluationGains
    timings: AdaptionEvaluationTimings
    input_rows: int | None = None


class AutoScientistModelItem(BaseModel):
    id: str
    display_name: str
    model_size: str
    train_with_reasoning: bool = False


class AutoScientistRunItem(BaseModel):
    run_id: str
    dataset_id: str
    model: str
    status: str
    created_at: str
    best_win_rate: float | None = None
    current_iteration: int | None = None
    max_iterations: int | None = None


class AutoScientistRunsResponse(BaseModel):
    configured: bool
    runs: list[AutoScientistRunItem]
    error: str | None = None


class AutoScientistLaunchRequest(BaseModel):
    dataset_id: str
    model: str = "Qwen/Qwen3.5-4B"
    max_iterations: int = 3


class AutoScientistLaunchResponse(BaseModel):
    run_id: str | None = None
    dataset_id: str
    model: str
    status: str

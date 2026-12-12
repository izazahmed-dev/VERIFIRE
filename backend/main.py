"""Typed FastAPI service for VERIFIRE — Job & Internship Fraud Forensics Engine.

Zero external LLM API calls or external model weight downloads.
"""

from __future__ import annotations

from collections import defaultdict, deque
import csv
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from backend.adaption_client import (
    get_adaption_dataset_evaluation,
    launch_autoscientist_training,
    list_adaption_datasets,
    list_autoscientist_models,
    list_autoscientist_runs,
)
from backend.ocr import extract_text_from_image_bytes, get_ocr_status
from backend.presets import get_presets
from backend.schemas import (
    AdaptionDatasetsResponse,
    AdaptionEvaluationResponse,
    AnalyzeRequest,
    AnalyzeResponse,
    AutoScientistLaunchRequest,
    AutoScientistLaunchResponse,
    AutoScientistModelItem,
    AutoScientistRunsResponse,
    BatchAnalyzeResponse,
    BatchResultItem,
    BatchSummary,
    HealthResponse,
    ImageAnalyzeResponse,
    ImageInfo,
    MetricsResponse,
    PresetsResponse,
)
from ml.explainer import analyze_posting, load_model_bundle

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE_PATH = BASE_DIR / "artifacts" / "model_bundle.joblib"
DEFAULT_METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
MAX_BATCH_SIZE = 500


def _resolve_artifact_path(env_key: str, default_path: Path) -> Path:
    override = os.environ.get(env_key)
    if override:
        return Path(override)
    return default_path


def _init_app_state(app: FastAPI) -> None:
    app.state.model_loaded = False
    app.state.model_bundle = None
    app.state.metrics = None
    app.state.model_version = "unavailable"
    app.state.engine = "unavailable"
    app.state.live_inference_ms = 0.0


def _load_artifacts_into_state(app: FastAPI) -> None:
    if getattr(app.state, "_artifacts_attempted", False) and getattr(app.state, "model_loaded", False):
        return
    app.state._artifacts_attempted = True
    bundle_path = _resolve_artifact_path("VERIFIRE_MODEL_PATH", DEFAULT_BUNDLE_PATH)
    metrics_path = _resolve_artifact_path("VERIFIRE_METRICS_PATH", DEFAULT_METRICS_PATH)

    try:
        bundle = load_model_bundle(bundle_path)
        app.state.model_bundle = bundle
        app.state.model_loaded = True
        app.state.model_version = str(bundle.get("model_version", "verifire-hybrid-v1.0"))
        app.state.engine = str(bundle.get("backend_engine", "HistGradientBoostingClassifier"))

        presets = get_presets()
        warmup_posting = presets[0].posting.model_dump()
        _ = analyze_posting(bundle, warmup_posting)
        warm_result = analyze_posting(bundle, warmup_posting)
        app.state.live_inference_ms = float(warm_result["inference_ms"])
    except FileNotFoundError:
        app.state.model_loaded = False
        app.state.model_bundle = None

    try:
        with metrics_path.open("r", encoding="utf-8") as fh:
            app.state.metrics = json.load(fh)
    except FileNotFoundError:
        app.state.metrics = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_app_state(app)
    _load_artifacts_into_state(app)
    yield


app = FastAPI(
    title="VERIFIRE — Job & Internship Fraud Forensics API",
    version="1.0.0",
    description="Local hybrid ML + deterministic forensic analysis API (zero external LLM calls).",
    lifespan=lifespan,
)

_init_app_state(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://localhost:3000",
        "*",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=500)

_logger = logging.getLogger("verifire.api")
_RATE_WINDOW_SEC = 60.0
_RATE_MAX_REQUESTS = 120
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' http://127.0.0.1:8000 http://localhost:8000; "
    "frame-ancestors 'none'; "
    "base-uri 'self';"
)


@app.middleware("http")
async def security_rate_limit_and_logging(request: Request, call_next: Any) -> Any:
    t0 = time.perf_counter()
    path = request.url.path

    if path.startswith("/api/analyze"):
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = _RATE_BUCKETS[client_ip]
        while bucket and now - bucket[0] > _RATE_WINDOW_SEC:
            bucket.popleft()
        if len(bucket) >= _RATE_MAX_REQUESTS:
            retry_after = max(1, int(_RATE_WINDOW_SEC - (now - bucket[0])))
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please retry shortly."},
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)

    response = await call_next(request)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if not path.startswith("/docs") and not path.startswith("/redoc"):
        response.headers.setdefault("Content-Security-Policy", _CSP_POLICY)

    _logger.info(
        json.dumps(
            {
                "event": "http_request",
                "method": request.method,
                "path": path,
                "status": response.status_code,
                "duration_ms": duration_ms,
            }
        )
    )
    return response


def _require_model(request: Request) -> dict[str, Any]:
    if not getattr(request.app.state, "model_loaded", False) or getattr(request.app.state, "model_bundle", None) is None:
        _load_artifacts_into_state(request.app)
    if not getattr(request.app.state, "model_loaded", False) or getattr(request.app.state, "model_bundle", None) is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded. Run 'python -m ml.train' to generate artifacts.",
        )
    return request.app.state.model_bundle


@app.get("/api/health", response_model=HealthResponse)
@app.get("/healthz", response_model=HealthResponse, include_in_schema=False)
def health(request: Request) -> HealthResponse:
    if not getattr(request.app.state, "model_loaded", False):
        _load_artifacts_into_state(request.app)
    ocr_available, ocr_engine = get_ocr_status()
    return HealthResponse(
        status="ok",
        model_loaded=bool(getattr(request.app.state, "model_loaded", False)),
        model_version=str(getattr(request.app.state, "model_version", "unavailable")),
        engine=str(getattr(request.app.state, "engine", "unavailable")),
        ocr_engine=ocr_engine,
        ocr_available=ocr_available,
        live_inference_ms=float(getattr(request.app.state, "live_inference_ms", 0.0)),
    )


@app.get("/api/metrics", response_model=MetricsResponse)
def metrics(request: Request) -> MetricsResponse:
    _require_model(request)
    metrics_data = getattr(request.app.state, "metrics", None)
    if metrics_data is None:
        raise HTTPException(
            status_code=503,
            detail="Model metrics artifact (artifacts/metrics.json) is missing.",
        )
    return MetricsResponse.model_validate(metrics_data)


@app.get("/api/presets", response_model=PresetsResponse)
def presets() -> PresetsResponse:
    return PresetsResponse(presets=get_presets())


@app.get("/api/adaption/datasets", response_model=AdaptionDatasetsResponse)
def adaption_datasets() -> AdaptionDatasetsResponse:
    return AdaptionDatasetsResponse.model_validate(list_adaption_datasets())


@app.get("/api/adaption/datasets/{dataset_id}/evaluation", response_model=AdaptionEvaluationResponse)
def adaption_dataset_evaluation(dataset_id: str) -> AdaptionEvaluationResponse:
    try:
        data = get_adaption_dataset_evaluation(dataset_id)
        return AdaptionEvaluationResponse.model_validate(data)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch Adaption evaluation: {exc}") from exc


@app.get("/api/adaption/autoscientist/runs", response_model=AutoScientistRunsResponse)
def adaption_autoscientist_runs() -> AutoScientistRunsResponse:
    return AutoScientistRunsResponse.model_validate(list_autoscientist_runs())


@app.get("/api/adaption/autoscientist/models", response_model=list[AutoScientistModelItem])
def adaption_autoscientist_models() -> list[AutoScientistModelItem]:
    return [AutoScientistModelItem.model_validate(m) for m in list_autoscientist_models()]


@app.post("/api/adaption/autoscientist/launch", response_model=AutoScientistLaunchResponse)
def adaption_autoscientist_launch(payload: AutoScientistLaunchRequest) -> AutoScientistLaunchResponse:
    try:
        res = launch_autoscientist_training(
            dataset_id=payload.dataset_id,
            model=payload.model,
            max_iterations=payload.max_iterations,
        )
        return AutoScientistLaunchResponse.model_validate(res)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AutoScientist launch failed: {exc}") from exc


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(request: Request, payload: AnalyzeRequest) -> AnalyzeResponse:
    bundle = _require_model(request)
    result = analyze_posting(bundle, payload.model_dump())
    request.app.state.live_inference_ms = float(result["inference_ms"])
    return AnalyzeResponse.model_validate(result)


@app.post("/api/analyze-image", response_model=ImageAnalyzeResponse)
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(""),
    company: str = Form(""),
    recruiter_email: str = Form(""),
    application_url: str = Form(""),
    salary_text: str = Form(""),
    location: str = Form(""),
    description: str = Form(""),
) -> ImageAnalyzeResponse:
    bundle = _require_model(request)
    raw_bytes = await file.read()
    ocr_payload = extract_text_from_image_bytes(raw_bytes, filename=file.filename or "")

    extracted_text = str(ocr_payload["extracted_text"]).strip()
    combined_description = "\n".join(part for part in (description.strip(), extracted_text) if part).strip()

    analysis_model: AnalyzeResponse | None = None
    if combined_description or title.strip():
        posting = AnalyzeRequest(
            title=title.strip() or "Screenshot Posting",
            company=company,
            recruiter_email=recruiter_email,
            application_url=application_url,
            salary_text=salary_text,
            location=location,
            description=combined_description,
        )
        raw_analysis = analyze_posting(bundle, posting.model_dump())
        request.app.state.live_inference_ms = float(raw_analysis["inference_ms"])
        analysis_model = AnalyzeResponse.model_validate(raw_analysis)

    return ImageAnalyzeResponse(
        ocr_available=bool(ocr_payload["ocr_available"]),
        ocr_engine=str(ocr_payload["ocr_engine"]),
        extracted_text=extracted_text,
        image_info=ImageInfo.model_validate(ocr_payload["image_info"]),
        warning=ocr_payload["warning"],
        analysis=analysis_model,
    )


def _parse_json_batch(body: Any) -> list[AnalyzeRequest]:
    if isinstance(body, dict):
        if "postings" not in body or not isinstance(body["postings"], list):
            raise HTTPException(
                status_code=422,
                detail="JSON object body must include a 'postings' array.",
            )
        raw_items = body["postings"]
    elif isinstance(body, list):
        raw_items = body
    else:
        raise HTTPException(
            status_code=422,
            detail="Expected a JSON array of postings or {'postings': [...]}.",
        )

    if len(raw_items) == 0:
        raise HTTPException(status_code=422, detail="Batch contains zero postings.")
    if len(raw_items) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Batch size ({len(raw_items)}) exceeds maximum limit of {MAX_BATCH_SIZE} postings.",
        )

    validated: list[AnalyzeRequest] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise HTTPException(status_code=422, detail=f"Posting at index {idx} must be a JSON object.")
        try:
            validated.append(AnalyzeRequest.model_validate(item))
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid posting at index {idx}: {exc.errors()}") from exc
    return validated


def _parse_csv_batch(raw_bytes: bytes) -> list[AnalyzeRequest]:
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="Uploaded CSV file is empty.")
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"CSV file must be UTF-8 encoded: {exc}") from exc

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise HTTPException(status_code=422, detail="CSV file is missing a header row.")

    normalized_headers = {h.strip().lower() for h in reader.fieldnames if h is not None}
    if "title" not in normalized_headers and "description" not in normalized_headers:
        raise HTTPException(
            status_code=422,
            detail="CSV header must contain at least 'title' or 'description' column.",
        )

    raw_rows = list(reader)
    if len(raw_rows) == 0:
        raise HTTPException(status_code=422, detail="CSV file contains zero data rows.")
    if len(raw_rows) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"CSV batch size ({len(raw_rows)}) exceeds maximum limit of {MAX_BATCH_SIZE} rows.",
        )

    validated: list[AnalyzeRequest] = []
    for idx, row in enumerate(raw_rows):
        norm = {(k.strip().lower() if k else ""): (v or "") for k, v in row.items()}
        candidate = {
            "title": norm.get("title", ""),
            "company": norm.get("company", ""),
            "recruiter_email": norm.get("recruiter_email", norm.get("email", "")),
            "application_url": norm.get("application_url", norm.get("url", "")),
            "salary_text": norm.get("salary_text", norm.get("salary", "")),
            "location": norm.get("location", ""),
            "description": norm.get("description", ""),
        }
        try:
            validated.append(AnalyzeRequest.model_validate(candidate))
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid CSV row {idx + 1}: {exc.errors()}") from exc
    return validated


@app.post("/api/analyze-batch", response_model=BatchAnalyzeResponse)
async def analyze_batch(request: Request) -> BatchAnalyzeResponse:
    bundle = _require_model(request)
    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Malformed JSON payload: {exc}") from exc
        postings = _parse_json_batch(body)
    elif "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(
                status_code=422,
                detail="Multipart upload must include a 'file' CSV field.",
            )
        raw_bytes = await upload.read()
        postings = _parse_csv_batch(raw_bytes)
    else:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported Content-Type '{content_type}'. Use application/json or multipart/form-data.",
        )

    results: list[BatchResultItem] = []
    counts = {
        "CRITICAL_SCAM": 0,
        "HIGH_RISK": 0,
        "MODERATE_CAUTION": 0,
        "LOW_RISK": 0,
    }
    total_inference_ms = 0.0
    total_risk = 0.0

    for idx, req in enumerate(postings):
        raw_analysis = analyze_posting(bundle, req.model_dump())
        analysis_model = AnalyzeResponse.model_validate(raw_analysis)
        verdict = analysis_model.verdict
        counts[verdict] += 1

        top_pillar = max(analysis_model.pillars, key=lambda p: p.score).name if analysis_model.pillars else "Linguistic Patterns"
        total_inference_ms += analysis_model.inference_ms
        total_risk += analysis_model.risk_score

        results.append(
            BatchResultItem(
                index=idx,
                title=req.title.strip() or "(Untitled)",
                company=req.company.strip(),
                risk_score=analysis_model.risk_score,
                verdict=verdict,
                top_pillar=top_pillar,
                inference_ms=analysis_model.inference_ms,
                analysis=analysis_model,
            )
        )

    results.sort(key=lambda item: (-item.risk_score, item.index))
    total = len(results)
    avg_risk_score = round(total_risk / total, 2) if total > 0 else 0.0

    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(
        [
            "index",
            "title",
            "company",
            "risk_score",
            "verdict",
            "confidence",
            "top_pillar",
            "inference_ms",
            "top_action",
        ]
    )
    for row in results:
        top_action = row.analysis.action_checklist[0] if row.analysis.action_checklist else ""
        writer.writerow(
            [
                row.index,
                row.title,
                row.company,
                row.risk_score,
                row.verdict,
                row.analysis.confidence,
                row.top_pillar,
                row.inference_ms,
                top_action,
            ]
        )

    return BatchAnalyzeResponse(
        total=total,
        summary=BatchSummary(
            critical_scam=counts["CRITICAL_SCAM"],
            high_risk=counts["HIGH_RISK"],
            moderate_caution=counts["MODERATE_CAUTION"],
            low_risk=counts["LOW_RISK"],
            avg_risk_score=avg_risk_score,
            total_inference_ms=round(total_inference_ms, 2),
        ),
        results=results,
        csv_content=csv_buf.getvalue(),
    )


FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
if (FRONTEND_DIST_DIR / "index.html").exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="API route not found.")
        dist_root = FRONTEND_DIST_DIR.resolve()
        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        if full_path and candidate.is_relative_to(dist_root) and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))

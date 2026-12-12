# VERIFIRE — Implementation Plan

**Project**: VERIFIRE — Job & Internship Fraud Forensics Engine (AI BuildFest 2026 — Track 01 / PS 01: *Own Your AI*)  
**Runtime**: Python 3.13.14 + Node v25.4.0 (npm 11.8.0)  
**Zero External LLM / Weight Policy**: 100% local classical ML/NLP, deterministic forensic feature analyzers, and local calibration/explainability. No OpenAI/Gemini/Anthropic/LiteLLM calls and no runtime or build-time model weight downloads.

---

## 1. Directory Tree

```text
VERIFIRE/
├── IMPLEMENTATION_PLAN.md
├── requirements.txt
├── .gitignore
├── README.md
├── data/
│   ├── raw/.gitkeep
│   └── processed/
│       ├── train.parquet                 # 70% group-stratified leak-free split
│       ├── val.parquet                   # 15% group-stratified leak-free split
│       └── test.parquet                  # 15% group-stratified leak-free split
├── artifacts/
│   ├── model_bundle.joblib               # Branch A, Branch B, Forensic-only, Calibrator, Baseline
│   └── metrics.json                      # Holdout test metrics, CM, thresholds, ablations
├── ml/
│   ├── __init__.py
│   ├── data_pipeline.py                  # Ingestion/synthetic corpus, dedup, group split, leak audit
│   ├── features.py                       # 24+ deterministic forensic features across 5 Risk Pillars
│   ├── train.py                          # Branch A OOF + Branch B + calibration + ablation export
│   └── explainer.py                      # Log-odds attribution -> 5 Risk Pillars + exact spans + checks
├── backend/
│   ├── __init__.py
│   ├── schemas.py                        # Pydantic v2 request/response contracts
│   ├── presets.py                        # 4 curated demo postings
│   ├── ocr.py                            # Local pytesseract / deterministic fallback inspector
│   └── main.py                           # FastAPI app, CORS, lifespan warmup, 6 endpoints
├── frontend/                             # React + Vite + TypeScript + Tailwind CSS (v3.4.17)
│   ├── package.json
│   ├── tsconfig.json
│   ├── tsconfig.app.json
│   ├── tsconfig.node.json
│   ├── vite.config.ts
│   ├── postcss.config.js
│   ├── tailwind.config.js
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── index.css
│       ├── types/api.ts
│       ├── api/client.ts
│       ├── components/
│       │   ├── Navbar.tsx
│       │   ├── RiskGauge.tsx
│       │   ├── HighlightedDocument.tsx
│       │   ├── PostingAuditor.tsx
│       │   ├── ModelLab.tsx
│       │   └── BatchAudit.tsx
│       └── App.tsx
└── tests/
    ├── test_data_pipeline.py
    ├── test_model_and_explainer.py
    └── test_api.py
```

---

## 2. Dependencies & Compatibility Strategy

- **Core Runtime (`requirements.txt`)**: `fastapi`, `uvicorn[standard]`, `pydantic`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `polars`, `joblib`, `python-multipart`, `httpx`, `pillow`, `opencv-python-headless`, `pytest`.
- **Optional Packages (Commented Out)**: `lightgbm`, `shap`, `pyarrow`, `pytesseract`, `rapidocr-onnxruntime`.
- **Compatibility Design**:
  - **Parquet I/O**: `polars` native Parquet engine (`write_parquet` / `read_parquet`) — zero dependency on `pyarrow`.
  - **GBDT Engine**: Uses `lightgbm.LGBMClassifier` when importable; first-class fallback to `sklearn.ensemble.HistGradientBoostingClassifier(class_weight="balanced", ...)`.
  - **Calibration (scikit-learn 1.8.0)**: Uses `CalibratedClassifierCV(FrozenEstimator(branch_b), method=...)` (`sigmoid` vs `isotonic` selected by validation Brier score) rather than removed `cv="prefit"`.
  - **Explainability**: Uses `shap.TreeExplainer` if `lightgbm` + `shap` are installed; otherwise uses a single-batch vectorized symmetric interventional baseline-reference attribution in log-odds space (`< 10 ms` inference).
  - **Local OCR**: Uses `pytesseract` only if both package and system `tesseract` binary on `PATH` exist (or preinstalled local `rapidocr_onnxruntime` without downloads); otherwise validates image via Pillow, inspects PNG `tEXt`/`iTXt` chunks + OpenCV stats, and returns HTTP `200` with `ocr_available: false`, `ocr_engine: "unavailable_fallback"`, `analysis: null` (if empty text), and a clear `warning`.
  - **Frontend Toolchain**: Pinned `"tailwindcss": "^3.4.17"`, `"postcss": "^8.4.49"`, `"autoprefixer": "^10.4.20"` for deterministic Vite builds on Node v25.

---

## 3. Data Pipeline & Hybrid Two-Branch Model Architecture

### 3.1 Data Pipeline (`ml/data_pipeline.py`)
- CLI: `python -m ml.data_pipeline [--raw-csv data/raw/fake_job_postings.csv] [--output-dir data/processed] [--min-rows 6000] [--seed 42]`.
- Merges optional raw EMSCAD CSV with a deterministic synthetic corpus (`>= 6,000` deduplicated rows; ~30%–35% fraud) covering:
  - **7 Fraud Archetypes**: `scam_upfront_fee`, `scam_telegram_whatsapp`, `scam_brand_impersonation`, `scam_unrealistic_salary`, `scam_urgent_deadline`, `scam_crypto_task`, `scam_vague_boilerplate`.
  - **5 Legitimate Archetypes (incl. Hard Negatives)**: `legit_corporate_tech`, `legit_campus_internship`, `legit_early_startup_gform`, `legit_informal_founder`, `legit_academic_unpaid`.
- Performs normalized `(title, company, description)` exact deduplication, clusters near-duplicates (`group_id` via shingle/TF-IDF similarity), executes a group-aware stratified 70/15/15 split (`train.parquet`, `val.parquet`, `test.parquet`), and enforces a leakage audit (`0` cross-split exact hashes, `0` cross-split TF-IDF cosine `>= 0.88`).

### 3.2 Two-Branch Hybrid Model (`ml/features.py`, `ml/train.py`, `ml/explainer.py`)
- **25+ Deterministic Forensic Features** (`ml/features.py`) mapped to **5 Canonical Risk Pillars**:
  1. `"Fee & Financial Trap"` (`fee_keyword_count`, `fee_with_currency_flag`, `task_deposit_scam_count`, `negative_fee_waiver_flag`)
  2. `"Recruiter Identity"` (`free_email_domain_flag`, `email_company_mismatch_score`, `brand_impersonation_flag`, `suspicious_url_tld_flag`, `missing_recruiter_metadata_score`, `official_or_academic_domain_flag`, `google_form_url_flag`)
  3. `"Compensation Realism"` (`monthly_comp_inr_norm`, `unrealistic_high_comp_flag`, `zero_skill_high_pay_interaction`, `guaranteed_income_phrase_count`, `modest_or_unpaid_flag`)
  4. `"Off-Platform & Urgency"` (`telegram_whatsapp_count`, `phone_in_body_flag`, `urgency_pressure_count`, `bypass_interview_flag`)
  5. `"Linguistic Patterns"` (`uppercase_ratio`, `punctuation_currency_density`, `boilerplate_vagueness_ratio`, `description_char_len`, `concrete_tech_token_count`)
- **Branch A (Text NLP)**: `FeatureUnion` of word `TfidfVectorizer(ngram_range=(1, 2), max_features=20000)` + char `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=25000)` feeding `LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)`. Generates 5-fold stratified OOF **uncalibrated** `predict_proba[:, 1]` on `train` for Branch B, then fits on full `train`. Branch B always consumes uncalibrated Branch A probabilities at train, val, test, and inference time.
- **Branch B (Forensic GBDT + Hybrid)**: `[24+ forensic features, nlp_prob]` -> `LGBMClassifier` or `HistGradientBoostingClassifier`, calibrated on `val.parquet` via `FrozenEstimator` (`sigmoid` vs `isotonic` minimizing Brier score, clipped to `[0.002, 0.998]`).
- **Quality Gates (Holdout `test.parquet`)**: `PR-AUC >= 0.90`, `F1 >= 0.85`, warm inference `< 10 ms`.
- **Explainer (`ml/explainer.py`)**: Computes symmetric interventional log-odds attributions (`phi_j = 0.5 * ((logit(p(x)) - logit(p(x_{-j}))) + (logit(p(b_{+j})) - logit(p(b))))`) + Branch A n-gram log-odds into the 5 Risk Pillars, extracts non-overlapping sorted exact character-offset spans (`description[start:end] == phrase`), runs deterministic `forensic_checks`, and builds 3–5 tailored `action_checklist` items.

---

## 4. FastAPI Service Contract (`backend/`)

CORS enabled for localhost dev origins (`*`). Lifespan loads `artifacts/model_bundle.joblib` & `artifacts/metrics.json` gracefully (`model_loaded: false` -> HTTP `503` on inference/metrics routes if absent) and runs 1 warmup pass.

**Verdict Thresholds** (`risk_score = round(calibrated_prob * 100.0, 1)`):
- `< 25.0` -> `"LOW_RISK"`
- `25.0 .. < 55.0` -> `"MODERATE_CAUTION"`
- `55.0 .. < 80.0` -> `"HIGH_RISK"`
- `>= 80.0` -> `"CRITICAL_SCAM"`
- `confidence = round(max(calibrated_prob, 1.0 - calibrated_prob), 4)`

**Endpoints**:
1. `GET /api/health` -> `{ status, model_loaded, model_version, engine, ocr_engine, ocr_available, live_inference_ms }`
2. `GET /api/metrics` -> Serves `artifacts/metrics.json` (`MetricsResponse`: `model_version`, `trained_at`, `backend_engine`, `calibration_method`, `dataset_summary`, `test_metrics`, `confusion_matrix`, `threshold_sensitivity`, `top_global_features`, `ablation_comparison`)
3. `GET /api/presets` -> `{ presets: list[PresetItem] }` (`preset_1` legit backend intern `< 25`, `preset_2` Indian campus fee + WhatsApp scam `> 80`, `preset_3` `@gmail.com` brand impersonation + unrealistic CTC `> 80`, `preset_4` hard-negative legit startup Google Form `< 25`)
4. `POST /api/analyze` -> Accepts `{ title, company, recruiter_email, application_url, salary_text, location, description }` (422 if both `title` and `description` blank); returns `{ risk_score, verdict, confidence, inference_ms, model_breakdown, pillars, highlights, forensic_checks, action_checklist }`
5. `POST /api/analyze-image` -> Multipart `file` (PNG/JPG/WebP, max 10 MB -> `413`; invalid image -> `400`) + optional metadata; returns `{ ocr_available, ocr_engine, extracted_text, image_info, warning, analysis }` (`analysis: null` on empty extracted text)
6. `POST /api/analyze-batch` -> Inspects `content-type`: `application/json` (`{ postings }` or bare array) or `multipart/form-data` CSV (`utf-8-sig`, `csv.DictReader`). `415` unsupported media type, `422` empty batch, `413` > 500 rows; returns `{ total, summary, results, csv_content }` sorted descending by `risk_score`.

---

## 5. Frontend Structure (`frontend/`)

- **Theme**: Dark obsidian `#0B0F17` canvas, `#111827` cards, `#1F2937` borders, monospace readouts (`font-mono`), semantic risk colors (`#10B981`, `#F59E0B`, `#F97316`, `#EF4444`), zero purple AI gradients.
- **API Client**: Uses `import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000"`.
- **3 Tabs**:
  1. `PostingAuditor`: 4 preset chips, structured form + collapsible recruiter metadata, screenshot upload zone, animated SVG 0–100 `RiskGauge`, `HighlightedDocument` with exact span popovers, 5-pillar bars, `forensic_checks` pills, checklist, JSON/Markdown export.
  2. `ModelLab`: Real metrics from `GET /api/metrics` — KPI strip, 2x2 Confusion Matrix, Ablation Study chart, Top Global Fraud Signals bar chart, Threshold Sensitivity table.
  3. `BatchAudit`: Multi-posting JSON/block paste + CSV upload, verdict filter pills, risk-sorted table with expandable row analysis, CSV export.

---

## 6. Canonical Verification Commands

Run from `c:\Users\izaza\Documents\VERIFIRE`:

```powershell
# 1. Data pipeline & leak audit
python -m ml.data_pipeline

# 2. Model training, calibration & artifact export
python -m ml.train

# 3. Full pytest suite
python -m pytest tests -v

# 4. Backend service (separate terminal)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 5. Frontend typecheck & production build
cd frontend; npm install; npx tsc --noEmit; npm run build
```

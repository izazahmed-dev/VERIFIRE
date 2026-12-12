# VERIFIRE — Job & Internship Fraud Forensics Engine

**AI BuildFest 2026 — Track 01 (PS 01: Intelligent Detection of Fraudulent Job & Internship Opportunities · Theme: *Own Your AI – Train a Model That Solves a Real Problem*)**

VERIFIRE is a local-first job and internship fraud detection and forensics platform built for candidates, campus placement cells, and recruiting teams. Every classification score, probability calibration, pillar attribution, highlight span, and candidate action recommendation is generated strictly by locally trained machine learning / NLP models and deterministic forensic analyzers.

> **Zero External LLM & Weight-Download Policy**
> - **No external LLM APIs**: VERIFIRE makes zero calls to OpenAI, Gemini, Anthropic, LiteLLM, or any cloud inference/OCR service.
> - **No runtime or build-time model weight downloads**: All models, vectorizers, calibrators, and explainers run 100% locally with zero HuggingFace, spaCy, or remote ONNX weight downloads.

---

## Architecture Overview

```text
+-----------------------------------------------------------------------------+
| 1. Leak-Free Data Pipeline (ml/data_pipeline.py)                            |
|    - Optional raw EMSCAD CSV ingestion + 12-archetype realistic corpus      |
|    - Exact normalized hash deduplication + near-duplicate cluster grouping  |
|    - StratifiedGroupKFold 70/15/15 split + cosine >= 0.88 leakage audit     |
|    -> data/processed/{train,val,test}.parquet (via Polars native Parquet)   |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| 2. Hybrid Two-Branch Model & Calibration (ml/features.py, ml/train.py)      |
|    - Branch A (Text NLP): Word (1-2) + Char-WB (3-5) TF-IDF + LogisticReg.  |
|      Generates 5-fold stratified OOF uncalibrated probabilities for Branch B|
|    - Branch B (Forensic GBDT): 25 deterministic features + Branch A prob -> |
|      HistGradientBoostingClassifier (or LightGBM when installed)            |
|    - Calibration: FrozenEstimator sigmoid vs. isotonic selected by Brier    |
|    -> artifacts/model_bundle.joblib + artifacts/metrics.json                |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| 3. Symmetric Log-Odds Explainer & Span Highlighter (ml/explainer.py)        |
|    - Single-batch vectorized interventional log-odds attributions (<10 ms)  |
|    - 5 Canonical Risk Pillars: Fee & Financial Trap, Recruiter Identity,    |
|      Compensation Realism, Off-Platform & Urgency, Linguistic Patterns      |
|    - Exact non-overlapping character-offset spans + forensic hygiene checks |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| 4. Typed FastAPI Service (backend/) & Forensics UI (frontend/)              |
|    - 6 REST endpoints (/api/health, /metrics, /presets, /analyze,           |
|      /analyze-image, /analyze-batch) with lifespan warmup & CORS            |
|    - React + TypeScript + Vite + Tailwind CSS dark forensics console:       |
|      Posting Auditor | Own Your AI: Model Lab | Batch Audit                 |
+-----------------------------------------------------------------------------+
```

---

## Key Capabilities

- **Modern Scam & Hard-Negative Coverage**: Trained and audited across 7 fraud archetypes (*upfront registration/laptop/training fees, Telegram/WhatsApp-only HR funnels, brand impersonation via `@gmail.com`/lookalike portals, unrealistic fresher pay vs. zero-skill claims, artificial countdown urgency, crypto/prepaid task scams, vague corporate boilerplate*) and 5 legitimate archetypes including hard negatives (*early-stage startups using Google Forms, informal founder posts, unpaid/low-paid academic research internships*).
- **5-Pillar Forensic Explainability**: Breaks every prediction into `Fee & Financial Trap`, `Recruiter Identity`, `Compensation Realism`, `Off-Platform & Urgency`, and `Linguistic Patterns`, paired with exact `description[start:end]` evidence spans and a tailored `Before You Apply` checklist.
- **Model Lab & Ablations**: Persists holdout PR-AUC, ROC-AUC, F1, Brier score, confusion matrix, threshold sensitivity (`0.1`–`0.9`), top global permutation/SHAP signals, and a 3-way ablation study (`Text-Only` vs. `Forensic-Only` vs. `Hybrid Ensemble`).
- **Batch Auditing**: Audits JSON arrays (`{ "postings": [...] }` or `[...]`) and CSV uploads up to 500 rows, ranking results highest-to-lowest risk with downloadable audited CSV reports.

---

## Local OCR & Graceful Fallback Behavior (`POST /api/analyze-image`)

VERIFIRE never calls cloud vision APIs or downloads OCR weights at runtime:

1. If both `pytesseract` and a local `tesseract` binary on `PATH` are present (or `rapidocr_onnxruntime` is preinstalled with bundled local `.onnx` files), `backend/ocr.py` extracts text locally from uploaded PNG/JPEG/WebP screenshots.
2. When no local OCR binary is installed, `backend/ocr.py` deterministically validates the image stream with **Pillow + OpenCV**, extracts any embedded PNG `tEXt`/`iTXt`/`zTXt` metadata chunks, and returns **HTTP 200** with `ocr_available: false`, `ocr_engine: "unavailable_fallback"`, `analysis: null` (when extracted text is empty), and an explanatory warning banner in the UI.
3. Invalid or corrupt non-image files return **HTTP 400**; uploads exceeding 10 MB return **HTTP 413**.

---

## Setup & Prerequisites

- **Python**: 3.11+ (verified on Python 3.13.14)
- **Node.js**: 20+ / npm 10+ (verified on Node v25.4.0, npm 11.8.0)

Install slim production runtime dependencies (fits within Vercel's 250 MB serverless bundle limit):

```powershell
pip install -r requirements.txt
```

To also run local data generation, model training, Adaption pipelines, or pytest:

```powershell
pip install -r requirements-train.txt
```

> Note: `lightgbm`, `shap`, `pyarrow`, `pytesseract`, and `rapidocr-onnxruntime` are intentionally optional. Production inference uses `scikit-learn` (`HistGradientBoostingClassifier`), `scipy`, `numpy`, and Pillow, while local explanations use the vectorized symmetric log-odds engine. On Vercel, [`vercel.json`](vercel.json) builds `frontend/dist` and routes `/api/*` and `/healthz` to [`api/index.py`](api/index.py).

---

## Exact Commands: Pipeline, Training, Tests, Backend, Smoke Checks & Frontend

Run all commands from the repository root (`c:\Users\izaza\Documents\VERIFIRE`):

### 1. Build Deduplicated, Leak-Free Splits

```powershell
python -m ml.data_pipeline
```

Generates `data/processed/train.parquet`, `val.parquet`, and `test.parquet` (`>= 6,000` rows, `70/15/15` group-stratified, `0` cross-split exact hashes, `0` cross-split pairs with TF-IDF cosine `>= 0.88`).

### 2. Train, Calibrate & Export Artifacts

```powershell
python -m ml.train
```

Persists `artifacts/model_bundle.joblib` and `artifacts/metrics.json` (holdout gates: `PR-AUC >= 0.90`, `F1 >= 0.85`).

### 3. Run Automated Pytest Suite

```powershell
python -m pytest tests -v
```

### 4. Start the FastAPI Backend

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### 5. Live HTTP Smoke Checks (PowerShell / `curl.exe`)

With `uvicorn` running in another terminal:

```powershell
# Health, Metrics, and Presets
curl.exe -s http://127.0.0.1:8000/api/health
curl.exe -s http://127.0.0.1:8000/api/metrics
curl.exe -s http://127.0.0.1:8000/api/presets

# Single Posting Analysis
curl.exe -s -X POST http://127.0.0.1:8000/api/analyze `
  -H "Content-Type: application/json" `
  -d '{"title":"Software Intern","company":"NexaServe","recruiter_email":"hr.drive@gmail.com","application_url":"https://wa.me/919845123490","salary_text":"Rs 45,000/month","location":"Remote","description":"URGENT HIRING! Pay refundable registration fee of Rs 1,499 via UPI within 2 hours. Message HR on WhatsApp +91 9845123490. Zero technical interview!"}'
```

### 6. Frontend Typecheck, Production Build & Dev Server

```powershell
cd frontend
npm install
npx tsc --noEmit
npm run build
```

To run the Vite development server (`http://127.0.0.1:5173`):

```powershell
npm run dev
```

Set `VITE_API_BASE_URL` if serving the FastAPI backend on a custom host/port (defaults to `http://127.0.0.1:8000`).

---

## AI BuildFest 2026: Adaption Adaptive Data & AutoScientist Workflow

VERIFIRE combines a sub-10ms local hybrid ML/NLP forensics engine (zero external LLM calls at inference time) with **Adaption Labs** (`Adaptive Data` + `AutoScientist`) for dataset curation, evaluation, and model training:

1. **Configure Adaption Credentials** (`.env`, git-ignored):
   ```powershell
   ADAPTION_API_KEY=pt_live_...
   ```
2. **Export & Upload Stratified Forensics Corpus to Adaptive Data**:
   ```powershell
   python -m ml.adaption_pipeline --upload
   ```
   Exports `data/processed/verifire_adaption_sft.jsonl` (`392` stratified `(prompt, completion)` pairs across real EMSCAD + all 12 modern fraud/hard-negative archetypes) and uploads it as `verifire_job_fraud_forensics_v1`.
3. **Train via Adaption AutoScientist** (CLI or via **Model Lab -> AutoScientist Training Studio** in the UI):
   ```powershell
   # Fast 4B baseline
   python -m ml.adaption_pipeline --upload --launch-autoscientist --model Qwen/Qwen3.5-4B

   # Flagship 31B Reasoning Model (with 6,000 domain-augmented rows -> >10k effective rows)
   python -m ml.adaption_pipeline --max-rows 6229 --output-jsonl data/processed/verifire_adaption_6k.jsonl --dataset-name verifire_job_fraud_forensics_6k_v3 --upload --launch-autoscientist --model google/gemma-4-31B-it --max-iterations 5 --augmentation-domain-rows 6000 --target-win-rate 0.90
   ```

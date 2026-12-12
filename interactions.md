# VERIFIRE — Delivery & Pre-Submission Verification Log (`interactions.md`)

**Date (UTC)**: `2026-12-12T04:43:00Z`
**Environment**: Windows 11, Python `3.13.14`, Node `v25.4.0`, Vite `6.4.6`

## 1. Automated Test & Build Verification
- **Frontend Typecheck & Production Build**:
  - `cd frontend && npx tsc --noEmit` -> Exit `0`
  - `cd frontend && npm run build` -> Exit `0` (`1586` modules transformed, built in `5.87s`: `dist/index.html` `3.09 kB`, `dist/assets/index-CIoOmdUA.css` `26.25 kB`, `dist/assets/index-B6BzfTpu.js` `257.79 kB`)
- **Backend, ML, Data Pipeline & Security Test Suite**:
  - `python -m pytest tests -v` -> **`18 passed in 21.78s`** (`test_api.py` 6/6, `test_data_pipeline.py` 4/4, `test_model_and_explainer.py` 8/8 including `< 10.0 ms` warm latency gate)
- **Secret Hygiene Scan**:
  - Scanned `ml/`, `backend/`, `frontend/src/`, and `tests/` for hardcoded `ADAPTION_API_KEY` -> `0` matches (`.env` is git-ignored via `.gitignore`).

## 2. Live `uvicorn` E2E HTTP Smoke Verification
- `GET /api/health`: HTTP `200` (`model_loaded=True`, `model_version=verifire-hybrid-v1.0`, `engine=HistGradientBoostingClassifier`, `live_inference_ms=6.16`)
- `GET /healthz`: HTTP `200` (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `Permissions-Policy`, `Content-Security-Policy`)
- `GET /` (built SPA) & `GET /robots.txt`: HTTP `200`
- `GET /api/metrics` (`n = 1,400` holdout): `PR-AUC = 0.997671`, `ROC-AUC = 0.998863`, `F1 = 0.975336`, `Precision = 0.979730`, `Recall = 0.970982`, `Brier = 0.013086`, `OptThresh = 0.40` (strictly beats Text-Only `0.9970 / 0.9729 / 0.0150` and Forensic-Only `0.9777 / 0.9136 / 0.0389`)
- `POST /api/analyze` across all 4 presets:
  - `preset_1` (Legitimate Backend Intern): `0.2` (`LOW_RISK`, `< 25` PASS)
  - `preset_2` (Indian Campus Fee + WhatsApp Scam): `99.6` (`CRITICAL_SCAM`, `> 80` PASS)
  - `preset_3` (Brand Impersonation `@gmail.com` + Unrealistic CTC): `99.6` (`CRITICAL_SCAM`, `> 80` PASS)
  - `preset_4` (Early-Stage AI Startup Google Form Hard Negative): `0.2` (`LOW_RISK`, `< 25` PASS)
- `POST /api/analyze-batch`: HTTP `200` (`critical_scam=2, low_risk=2, total_inference_ms=13.31`)
- `POST /api/analyze-image`: HTTP `200` (`ocr_engine=unavailable_fallback`, `80x50 PNG`)
- `GET /api/adaption/datasets`: HTTP `200` (`connected=True`, `6` datasets incl. `verifire_job_fraud_forensics_6k_v3` & `verifire_job_fraud_forensics_v2`)
- `GET /api/adaption/autoscientist/runs`: HTTP `200` (`3` runs: `google/gemma-4-31B-it` `succeeded` `win_rate=0.5718`, `Qwen/Qwen3.6-35B-A3B` `running` `iter=3/5` `win_rate=0.3436`, `Qwen/Qwen3.5-4B` `succeeded` `win_rate=0.0354`)

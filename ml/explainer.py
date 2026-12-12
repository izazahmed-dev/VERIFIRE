"""Local real-time forensic explainability engine for VERIFIRE.

Computes per-prediction symmetric interventional log-odds attributions (or TreeSHAP
when lightgbm + shap are available), aggregates them into the 5 Canonical Risk Pillars,
extracts exact character-offset highlight spans, runs deterministic hygiene checks,
and generates tailored candidate safety actions in <10 ms.

Zero external LLM API calls or external model weight downloads.
"""

from __future__ import annotations

import gzip
import math
from pathlib import Path
import pickle
import time
from typing import Any

try:
    import joblib  # type: ignore[import-not-found]
except ImportError:
    joblib = None
import numpy as np
import re

from ml.features import (
    FEATURE_NAMES,
    FEATURE_PILLAR_MAP,
    PILLAR_NAMES,
    _get_field,
    extract_forensic_features,
    extract_highlight_spans,
    format_text_for_nlp,
)

try:
    import shap as _shap  # type: ignore[import-not-found]
except ImportError:
    _shap = None


_WORD_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def _compile_1row_hgb(model: Any) -> tuple[list[list[tuple[int, float, int, int, float, bool, bool]]], float]:
    trees: list[list[tuple[int, float, int, int, float, bool, bool]]] = []
    for predictor in model._predictors:
        nd = predictor[0].nodes
        trees.append(
            [
                (
                    int(r["feature_idx"]),
                    float(r["num_threshold"]),
                    int(r["left"]),
                    int(r["right"]),
                    float(r["value"]),
                    bool(r["is_leaf"]),
                    bool(r["missing_go_to_left"]),
                )
                for r in nd
            ]
        )
    return trees, float(model._baseline_prediction[0][0])


def _eval_1row_hgb(
    compiled: tuple[list[list[tuple[int, float, int, int, float, bool, bool]]], float],
    x_list: list[float],
) -> float:
    trees, total = compiled
    for nodes in trees:
        idx = 0
        while True:
            f, th, l_idx, r_idx, val, leaf, ml = nodes[idx]
            if leaf:
                total += val
                break
            xv = x_list[f]
            idx = l_idx if ((xv != xv and ml) or (xv <= th)) else r_idx
    return 1.0 / (1.0 + math.exp(-total))


def _eval_fast_branch_a(fast_a: dict[str, Any], text: str) -> tuple[float, list[str]]:
    """Exact sparse-free evaluation of FeatureUnion(word, char_wb) + LogisticRegression."""
    tl = text.lower()
    w_vocab: dict[str, tuple[float, float]] = fast_a["w_vocab"]
    c_vocab: dict[str, tuple[float, float]] = fast_a["c_vocab"]
    wv_get = w_vocab.get
    cv_get = c_vocab.get

    toks = _WORD_TOKEN_RE.findall(tl)
    wc: dict[str, int] = {}
    wc_get = wc.get
    for t in toks:
        if wv_get(t) is not None:
            wc[t] = wc_get(t, 0) + 1
    for i in range(len(toks) - 1):
        bg = f"{toks[i]} {toks[i + 1]}"
        if wv_get(bg) is not None:
            wc[bg] = wc_get(bg, 0) + 1

    log = math.log
    w_dot = 0.0
    w_n2 = 0.0
    pos_word_contribs: list[tuple[float, str]] = []
    for g, cnt in wc.items():
        tf = 1.0 if cnt == 1 else 1.0 + log(cnt)
        idf, w = w_vocab[g]
        v = tf * idf
        w_n2 += v * v
        contrib = tf * w
        w_dot += contrib
        if contrib > 0.0 and len(g) >= 3:
            pos_word_contribs.append((contrib, g))

    cc: dict[str, int] = {}
    cc_get = cc.get
    min_n = fast_a.get("char_min_n", 3)
    for word in tl.split():
        pw = f" {word} "
        L = len(pw)
        if min_n <= 3:
            for i in range(L - 2):
                g3 = pw[i : i + 3]
                if cv_get(g3) is not None:
                    cc[g3] = cc_get(g3, 0) + 1
                if i + 4 <= L:
                    g4 = pw[i : i + 4]
                    if cv_get(g4) is not None:
                        cc[g4] = cc_get(g4, 0) + 1
                    if i + 5 <= L:
                        g5 = pw[i : i + 5]
                        if cv_get(g5) is not None:
                            cc[g5] = cc_get(g5, 0) + 1
        else:
            for i in range(L - 3):
                g4 = pw[i : i + 4]
                if cv_get(g4) is not None:
                    cc[g4] = cc_get(g4, 0) + 1
                if i + 5 <= L:
                    g5 = pw[i : i + 5]
                    if cv_get(g5) is not None:
                        cc[g5] = cc_get(g5, 0) + 1

    c_dot = 0.0
    c_n2 = 0.0
    for g, cnt in cc.items():
        tf = 1.0 if cnt == 1 else 1.0 + log(cnt)
        idf, w = c_vocab[g]
        v = tf * idf
        c_n2 += v * v
        c_dot += tf * w

    z = fast_a["intercept"]
    if w_n2 > 0.0:
        z += w_dot / math.sqrt(w_n2)
    if c_n2 > 0.0:
        z += c_dot / math.sqrt(c_n2)

    pos_word_contribs.sort(key=lambda item: item[0], reverse=True)
    top_terms = [g for _, g in pos_word_contribs[:3]]
    return 1.0 / (1.0 + math.exp(-z)), top_terms


def _prepare_runtime_caches(bundle: dict[str, Any]) -> None:
    if "_pillar_feature_indices" not in bundle:
        hybrid_names: list[str] = bundle["hybrid_feature_names"]
        pillar_map: dict[str, str] = bundle["feature_pillar_map"]
        bundle["_pillar_feature_indices"] = {
            pname: [j for j, fname in enumerate(hybrid_names) if pillar_map[fname] == pname]
            for pname in PILLAR_NAMES
        }

    if "branch_a_vectorizer" not in bundle or "branch_a_model" not in bundle:
        return

    if "branch_a_feature_names" not in bundle:
        bundle["branch_a_feature_names"] = bundle["branch_a_vectorizer"].get_feature_names_out().tolist()

    fu = bundle["branch_a_vectorizer"]
    lr = bundle["branch_a_model"]
    if (
        "_fast_branch_a" not in bundle
        and hasattr(fu, "transformer_list")
        and len(fu.transformer_list) == 2
        and hasattr(lr, "coef_")
    ):
        wv = fu.transformer_list[0][1]
        cv = fu.transformer_list[1][1]
        n_word = len(wv.vocabulary_)
        coef = np.asarray(lr.coef_[0], dtype=np.float64)
        w_idf = wv.idf_
        c_idf = cv.idf_
        bundle["_fast_branch_a"] = {
            "w_vocab": {tok: (float(w_idf[idx]), float(w_idf[idx] * coef[idx])) for tok, idx in wv.vocabulary_.items()},
            "c_vocab": {
                tok: (float(c_idf[idx]), float(c_idf[idx] * coef[n_word + idx]))
                for tok, idx in cv.vocabulary_.items()
            },
            "char_min_n": int(cv.ngram_range[0]),
            "intercept": float(lr.intercept_[0]),
        }

    if bundle.get("backend_engine") == "HistGradientBoostingClassifier":
        if "_fast_forensic_only" not in bundle and hasattr(bundle.get("forensic_only_model"), "_predictors"):
            fo = bundle["forensic_only_model"]
            if not any(np.any(p[0].nodes["is_categorical"]) for p in fo._predictors):
                bundle["_fast_forensic_only"] = _compile_1row_hgb(fo)
        if "_fast_branch_b" not in bundle and hasattr(bundle.get("branch_b_model"), "_predictors"):
            bb = bundle["branch_b_model"]
            if not any(np.any(p[0].nodes["is_categorical"]) for p in bb._predictors):
                bundle["_fast_branch_b"] = _compile_1row_hgb(bb)

    if "_pillar_feature_indices" not in bundle:
        hybrid_names: list[str] = bundle["hybrid_feature_names"]
        pillar_map: dict[str, str] = bundle["feature_pillar_map"]
        bundle["_pillar_feature_indices"] = {
            pname: [j for j, fname in enumerate(hybrid_names) if pillar_map[fname] == pname]
            for pname in PILLAR_NAMES
        }

    if bundle.get("backend_engine") == "LGBMClassifier" and _shap is not None and "_shap_explainer" not in bundle:
        bundle["_shap_explainer"] = _shap.TreeExplainer(bundle["branch_b_model"])


def _extract_fast_calibrator(bundle: dict[str, Any]) -> dict[str, Any] | None:
    calibrator = bundle.get("calibrator")
    branch_b = bundle.get("branch_b_model")
    cal_classifiers = getattr(calibrator, "calibrated_classifiers_", None)
    if not (cal_classifiers and len(cal_classifiers) == 1 and hasattr(cal_classifiers[0], "calibrators")):
        return None
    cal_obj = cal_classifiers[0].calibrators[0]
    use_df = bool(hasattr(branch_b, "decision_function"))
    if hasattr(cal_obj, "a_") and hasattr(cal_obj, "b_"):
        return {
            "kind": "sigmoid",
            "a": float(cal_obj.a_),
            "b": float(cal_obj.b_),
            "use_decision_function": use_df,
        }
    if hasattr(cal_obj, "X_thresholds_") and hasattr(cal_obj, "y_thresholds_"):
        return {
            "kind": "isotonic",
            "x": np.asarray(cal_obj.X_thresholds_, dtype=np.float64).tolist(),
            "y": np.asarray(cal_obj.y_thresholds_, dtype=np.float64).tolist(),
            "use_decision_function": use_df,
        }
    return None


def export_runtime_bundle(
    bundle: dict[str, Any],
    output_path: str | Path = Path("artifacts/runtime_bundle.pkl.gz"),
) -> Path:
    """Export pure-Python/NumPy compiled inference bundle (zero sklearn/scipy/joblib deps)."""
    _prepare_runtime_caches(bundle)
    fast_cal = bundle.get("_fast_calibrator") or _extract_fast_calibrator(bundle)
    if fast_cal is None:
        raise ValueError("Cannot export runtime bundle without a supported calibrator.")
    runtime_bundle: dict[str, Any] = {
        "model_version": bundle["model_version"],
        "backend_engine": bundle["backend_engine"],
        "calibration_method": bundle["calibration_method"],
        "feature_names": bundle["feature_names"],
        "hybrid_feature_names": bundle["hybrid_feature_names"],
        "feature_pillar_map": bundle["feature_pillar_map"],
        "blend_alpha": float(bundle.get("blend_alpha", 1.0)),
        "baseline_x": np.asarray(bundle["baseline_x"], dtype=np.float64),
        "baseline_prob": float(bundle["baseline_prob"]),
        "optimal_threshold": float(bundle["optimal_threshold"]),
        "top_global_features": bundle.get("top_global_features", []),
        "_fast_branch_a": bundle["_fast_branch_a"],
        "_fast_forensic_only": bundle["_fast_forensic_only"],
        "_fast_branch_b": bundle["_fast_branch_b"],
        "_pillar_feature_indices": bundle["_pillar_feature_indices"],
        "_fast_calibrator": fast_cal,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wb") as f:
        pickle.dump(runtime_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def load_model_bundle(path: str | Path = Path("artifacts/model_bundle.joblib")) -> dict[str, Any]:
    p = Path(path)
    runtime_p = p if p.name.endswith(".pkl.gz") else p.with_name("runtime_bundle.pkl.gz")
    if runtime_p.exists() and (joblib is None or not p.exists() or p.name.endswith(".pkl.gz")):
        with gzip.open(runtime_p, "rb") as f:
            bundle: dict[str, Any] = pickle.load(f)
        return bundle
    if joblib is None:
        raise RuntimeError(f"joblib is unavailable and {runtime_p} was not found.")
    bundle = joblib.load(p)
    _prepare_runtime_caches(bundle)
    return bundle


def _logit(p: np.ndarray | float) -> np.ndarray | float:
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _verdict_from_score(risk_score: float) -> str:
    if risk_score < 25.0:
        return "LOW_RISK"
    if risk_score < 55.0:
        return "MODERATE_CAUTION"
    if risk_score < 80.0:
        return "HIGH_RISK"
    return "CRITICAL_SCAM"


def _severity_from_pillar_score(score: float) -> str:
    if score >= 75.0:
        return "critical"
    if score >= 50.0:
        return "high"
    if score >= 25.0:
        return "medium"
    return "low"


def _deterministic_pillar_signal(feats: dict[str, float], nlp_prob: float) -> dict[str, float]:
    """Compute bounded [0, 100] deterministic risk intensity per pillar."""
    # 1. Fee & Financial Trap
    fee_sig = (
        min(65.0, feats["fee_keyword_count"] * 35.0)
        + feats["fee_with_currency_flag"] * 30.0
        + min(60.0, feats["task_deposit_scam_count"] * 30.0)
        + feats.get("wire_crypto_upi_flag", 0.0) * 30.0
        + feats.get("sensitive_pii_request_flag", 0.0) * 28.0
        - feats["negative_fee_waiver_flag"] * 20.0
    )
    fee_score = float(np.clip(fee_sig, 0.0, 100.0))

    # 2. Recruiter Identity
    id_sig = (
        feats["free_email_domain_flag"] * 28.0
        + feats["email_company_mismatch_score"] * 28.0
        + feats["brand_impersonation_flag"] * 42.0
        + feats.get("typosquat_brand_flag", 0.0) * 38.0
        + feats["suspicious_url_tld_flag"] * 32.0
        + feats["missing_recruiter_metadata_score"] * 20.0
        + feats["google_form_url_flag"] * 10.0
        - feats["official_or_academic_domain_flag"] * 25.0
    )
    id_score = float(np.clip(id_sig, 0.0, 100.0))

    # 3. Compensation Realism
    comp_sig = (
        feats["unrealistic_high_comp_flag"] * 45.0
        + feats["zero_skill_high_pay_interaction"] * 35.0
        + min(40.0, feats["guaranteed_income_phrase_count"] * 22.0)
        - feats["modest_or_unpaid_flag"] * 18.0
    )
    comp_score = float(np.clip(comp_sig, 0.0, 100.0))

    # 4. Off-Platform & Urgency
    off_sig = (
        min(55.0, feats["telegram_whatsapp_count"] * 30.0)
        + feats["phone_in_body_flag"] * 18.0
        + min(40.0, feats["urgency_pressure_count"] * 20.0)
        + feats["bypass_interview_flag"] * 28.0
    )
    off_score = float(np.clip(off_sig, 0.0, 100.0))

    # 5. Linguistic Patterns
    ling_sig = (
        nlp_prob * 60.0
        + min(30.0, feats["boilerplate_vagueness_ratio"] * 45.0)
        + min(20.0, max(0.0, feats["uppercase_ratio"] - 0.12) * 80.0)
        + min(15.0, feats["punctuation_currency_density"] * 2.5)
        - min(25.0, feats["concrete_tech_token_count"] * 5.0)
    )
    ling_score = float(np.clip(ling_sig, 0.0, 100.0))

    return {
        "Fee & Financial Trap": fee_score,
        "Recruiter Identity": id_score,
        "Compensation Realism": comp_score,
        "Off-Platform & Urgency": off_score,
        "Linguistic Patterns": ling_score,
    }


def _top_nlp_ngrams_from_word_vec(
    X_word: Any,
    coef_word: np.ndarray,
    word_names: list[str],
    top_k: int = 3,
) -> list[str]:
    indices = X_word.indices
    data = X_word.data
    if len(indices) == 0:
        return []

    contribs = data * coef_word[indices]
    pos_mask = contribs > 0.0
    if not np.any(pos_mask):
        return []

    pos_indices = indices[pos_mask]
    pos_contribs = contribs[pos_mask]
    order = np.argsort(pos_contribs)[::-1]

    terms: list[str] = []
    seen: set[str] = set()
    for idx in order:
        tok = word_names[int(pos_indices[idx])].strip()
        if len(tok) < 3 or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
        if len(terms) >= top_k:
            break
    return terms


def _top_nlp_ngrams(
    bundle: dict[str, Any],
    X_vec: Any,
    top_k: int = 3,
) -> list[str]:
    coef = bundle["branch_a_model"].coef_[0]
    feat_names = bundle["branch_a_feature_names"]
    indices = X_vec.indices
    data = X_vec.data
    if len(indices) == 0:
        return []

    contribs = data * coef[indices]
    pos_mask = contribs > 0.0
    if not np.any(pos_mask):
        return []

    pos_indices = indices[pos_mask]
    pos_contribs = contribs[pos_mask]
    order = np.argsort(pos_contribs)[::-1]

    terms: list[str] = []
    seen: set[str] = set()
    for idx in order:
        raw_name: str = feat_names[int(pos_indices[idx])]
        if not raw_name.startswith("word__"):
            continue
        tok = raw_name[6:].strip()
        if len(tok) < 3 or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
        if len(terms) >= top_k:
            break
    return terms


def _pillar_summary(
    pillar: str,
    score: float,
    feats: dict[str, float],
    top_ngrams: list[str],
) -> str:
    if pillar == "Fee & Financial Trap":
        if feats["task_deposit_scam_count"] > 0:
            return "Detected crypto/prepaid task-deposit language requiring applicant recharge or wallet deposits."
        if feats["fee_keyword_count"] > 0:
            return "Detected upfront registration, training, or verification fee/deposit demands."
        if feats["negative_fee_waiver_flag"] > 0:
            return "Posting explicitly affirms zero fees; no financial trap phrases detected."
        return "No upfront fees, security deposits, or prepaid task demands detected."

    if pillar == "Recruiter Identity":
        if feats["brand_impersonation_flag"] > 0:
            return "Major brand name paired with unverified free webmail, lookalike portal, or external form."
        if feats["suspicious_url_tld_flag"] > 0:
            return "Application URL or recruiter domain uses a high-risk disposable TLD or lookalike portal."
        if feats["free_email_domain_flag"] > 0 and feats["google_form_url_flag"] > 0 and feats["concrete_tech_token_count"] >= 2:
            return "Uses free webmail/Google Form common in early-stage teams, alongside concrete technical specs."
        if feats["free_email_domain_flag"] > 0:
            return "Recruiter contact uses a free consumer webmail domain instead of an official company domain."
        if feats["official_or_academic_domain_flag"] > 0:
            return "Verified corporate, academic, or recognized ATS domain matches organization identity."
        if feats["missing_recruiter_metadata_score"] >= 0.65:
            return "Missing verifiable organization name, corporate email, or official application URL."
        return "Recruiter identity metadata shows no strong domain spoofing indicators."

    if pillar == "Compensation Realism":
        if feats["zero_skill_high_pay_interaction"] > 0:
            return "High or guaranteed payout paired with zero-skill / smartphone-only task claims."
        if feats["unrealistic_high_comp_flag"] > 0:
            return "Stipend or fresher compensation significantly exceeds standard market bands for the role."
        if feats["guaranteed_income_phrase_count"] > 0:
            return "Contains unrealistic guaranteed payout or instant daily commission claims."
        if feats["modest_or_unpaid_flag"] > 0:
            return "Modest stipend or unpaid academic credit structure consistent with legitimate roles."
        return "Compensation phrasing falls within normal role expectations."

    if pillar == "Off-Platform & Urgency":
        if feats["telegram_whatsapp_count"] > 0:
            return "Funneling applicants to Telegram or WhatsApp chats bypasses auditable hiring channels."
        if feats["urgency_pressure_count"] > 0 or feats["bypass_interview_flag"] > 0:
            return "Combines artificial deadline pressure or skipped technical screening to rush onboarding."
        if feats["phone_in_body_flag"] > 0:
            return "Solicits direct phone contact inside the job description body."
        return "Standard structured evaluation flow with no off-platform messaging redirects."

    # Linguistic Patterns
    if score >= 50.0:
        if top_ngrams:
            quoted = ", ".join(f"'{t}'" for t in top_ngrams)
            return f"Text n-gram and structural cues elevated risk (top terms: {quoted})."
        return "High boilerplate vagueness or abnormal formatting/punctuation density detected."
    if feats["concrete_tech_token_count"] >= 3:
        return f"Contains {int(feats['concrete_tech_token_count'])} concrete engineering/research stack tokens and grounded role details."
    return "Language and structure align closely with standard legitimate job descriptions."


def _build_forensic_checks(posting: Any, feats: dict[str, float]) -> list[dict[str, str]]:
    email = _get_field(posting, "recruiter_email")
    url = _get_field(posting, "application_url")
    salary = _get_field(posting, "salary_text")

    # 1. Email domain check
    if feats["free_email_domain_flag"] > 0:
        email_check = {
            "id": "email_domain",
            "label": "Recruiter Email Domain",
            "status": "fail" if feats["brand_impersonation_flag"] > 0 else "warn",
            "detail": f"Uses free consumer webmail ({email or 'embedded in text'}) rather than a corporate domain.",
        }
    elif not email and feats["missing_recruiter_metadata_score"] >= 0.35:
        email_check = {
            "id": "email_domain",
            "label": "Recruiter Email Domain",
            "status": "info",
            "detail": "No recruiter email address provided in metadata or posting body.",
        }
    elif feats["suspicious_url_tld_flag"] > 0:
        email_check = {
            "id": "email_domain",
            "label": "Recruiter Email Domain",
            "status": "fail",
            "detail": f"Domain associated with {email or 'recruiter'} uses a suspicious TLD or portal pattern.",
        }
    else:
        email_check = {
            "id": "email_domain",
            "label": "Recruiter Email Domain",
            "status": "pass",
            "detail": f"Domain verified as non-webmail corporate/academic address ({email or 'checked'}).",
        }

    # 2. Email vs Company alignment
    if feats["brand_impersonation_flag"] > 0:
        match_check = {
            "id": "company_match",
            "label": "Email & Brand Alignment",
            "status": "fail",
            "detail": "Claims a major enterprise brand while using an unverified/free email or lookalike portal.",
        }
    elif feats["email_company_mismatch_score"] >= 0.65:
        match_check = {
            "id": "company_match",
            "label": "Email & Brand Alignment",
            "status": "warn",
            "detail": "Recruiter contact domain does not cleanly match the stated company name.",
        }
    elif feats["email_company_mismatch_score"] == 0.0:
        match_check = {
            "id": "company_match",
            "label": "Email & Brand Alignment",
            "status": "pass",
            "detail": "Recruiter email domain aligns with the stated organization.",
        }
    else:
        match_check = {
            "id": "company_match",
            "label": "Email & Brand Alignment",
            "status": "info",
            "detail": "Partial or unverified organization-to-domain alignment.",
        }

    # 3. Application URL / Channel
    if feats["suspicious_url_tld_flag"] > 0:
        url_check = {
            "id": "application_url",
            "label": "Application URL Hygiene",
            "status": "fail",
            "detail": f"Application link ({url or 'in body'}) uses a disposable/high-risk TLD or lookalike domain.",
        }
    elif feats["google_form_url_flag"] > 0:
        url_check = {
            "id": "application_url",
            "label": "Application URL Hygiene",
            "status": "warn" if feats["brand_impersonation_flag"] > 0 or feats["fee_keyword_count"] > 0 else "info",
            "detail": "Uses Google Forms (common for early startups/campus clubs; verify no fees or sensitive IDs are asked).",
        }
    elif feats["official_or_academic_domain_flag"] > 0:
        url_check = {
            "id": "application_url",
            "label": "Application URL Hygiene",
            "status": "pass",
            "detail": f"Points to an official corporate, academic, or recognized ATS portal ({url or 'verified'}).",
        }
    else:
        url_check = {
            "id": "application_url",
            "label": "Application URL Hygiene",
            "status": "info",
            "detail": "No external ATS or official career portal URL supplied.",
        }

    # 4. Upfront fee / deposit
    if feats["fee_keyword_count"] > 0 or feats["task_deposit_scam_count"] > 0:
        fee_check = {
            "id": "upfront_fee",
            "label": "Upfront Fee & Deposit Scan",
            "status": "fail",
            "detail": "Detected registration/training fee, security deposit, or prepaid crypto task demand.",
        }
    else:
        fee_check = {
            "id": "upfront_fee",
            "label": "Upfront Fee & Deposit Scan",
            "status": "pass",
            "detail": "Zero registration fees, security deposits, or prepaid recharge demands found.",
        }

    # 5. Off-platform funnel
    if feats["telegram_whatsapp_count"] > 0:
        off_check = {
            "id": "off_platform",
            "label": "Off-Platform Funnel Check",
            "status": "fail",
            "detail": "Directs candidates to Telegram/WhatsApp chat funnels instead of structured interviews.",
        }
    elif feats["bypass_interview_flag"] > 0 or feats["urgency_pressure_count"] > 0:
        off_check = {
            "id": "off_platform",
            "label": "Off-Platform Funnel Check",
            "status": "warn",
            "detail": "Uses urgent deadline pressure or bypasses standard technical interview stages.",
        }
    else:
        off_check = {
            "id": "off_platform",
            "label": "Off-Platform Funnel Check",
            "status": "pass",
            "detail": "No off-platform Telegram/WhatsApp redirects or artificial urgency traps detected.",
        }

    # 6. Compensation realism
    if feats["unrealistic_high_comp_flag"] > 0 or feats["zero_skill_high_pay_interaction"] > 0:
        comp_check = {
            "id": "compensation",
            "label": "Compensation Realism",
            "status": "fail",
            "detail": f"Stated pay ({salary or 'in text'}) is disproportionately high relative to skill/interview requirements.",
        }
    elif feats["guaranteed_income_phrase_count"] > 0:
        comp_check = {
            "id": "compensation",
            "label": "Compensation Realism",
            "status": "warn",
            "detail": "Contains guaranteed income or instant payout phrasing atypical of standard employment.",
        }
    elif feats["modest_or_unpaid_flag"] > 0:
        comp_check = {
            "id": "compensation",
            "label": "Compensation Realism",
            "status": "pass",
            "detail": f"Compensation ({salary or 'modest/unpaid'}) matches realistic internship or fellowship ranges.",
        }
    else:
        comp_check = {
            "id": "compensation",
            "label": "Compensation Realism",
            "status": "pass" if salary else "info",
            "detail": f"Compensation ({salary or 'not explicitly listed'}) shows no unrealistic anomaly.",
        }

    return [email_check, match_check, url_check, fee_check, off_check, comp_check]


def _build_action_checklist(
    verdict: str,
    feats: dict[str, float],
    posting: Any,
) -> list[str]:
    actions: list[str] = []
    company = _get_field(posting, "company") or "the organization"

    if feats["fee_keyword_count"] > 0 or feats["task_deposit_scam_count"] > 0:
        actions.append(
            "Do NOT pay any registration, laptop, LMS, certificate, or prepaid task deposit—legitimate employers never charge candidates."
        )
    if feats["telegram_whatsapp_count"] > 0 or feats["phone_in_body_flag"] > 0:
        actions.append(
            "Refuse off-platform Telegram/WhatsApp interviews or Aadhaar/PAN document sharing over chat."
        )
    if feats["brand_impersonation_flag"] > 0 or feats["free_email_domain_flag"] > 0:
        actions.append(
            f"Verify this role independently on {company}'s official careers domain (not via Gmail/Outlook or lookalike links)."
        )
    if feats["unrealistic_high_comp_flag"] > 0 or feats["bypass_interview_flag"] > 0:
        actions.append(
            "Treat offers promising instant offer letters without technical screening or inflated fresher pay as high-risk fraud."
        )
    if feats["google_form_url_flag"] > 0 and verdict in ("LOW_RISK", "MODERATE_CAUTION"):
        actions.append(
            "For early-stage Google Form applications, share only your GitHub/resume link and never submit bank details or government IDs."
        )

    if verdict == "LOW_RISK":
        if len(actions) < 3:
            actions.extend(
                [
                    "Confirm the interview invitation comes from the same official domain before sharing personal details.",
                    "Review role deliverables and stipend terms in a written offer letter prior to onboarding.",
                    "Proceed safely via the listed application channel; report immediately if any fee is requested later.",
                ]
            )
    elif len(actions) < 3:
        actions.extend(
            [
                "Cross-check the company registration (MCA/LinkedIn) and recruiter profile before applying.",
                "Never share bank account credentials, UPI PINs, or identity document scans before a verified video interview.",
                "Report suspicious recruitment forwards to your college placement cell or national cybercrime portal.",
            ]
        )

    return actions[:5]


def analyze_posting(bundle: dict[str, Any], posting: dict[str, Any] | Any) -> dict[str, Any]:
    """Run hybrid ML inference + symmetric log-odds attribution + span highlighting."""
    t_start = time.perf_counter()

    _prepare_runtime_caches(bundle)

    feats = extract_forensic_features(posting)
    x_list_fo = [feats[name] for name in FEATURE_NAMES]

    nlp_text = format_text_for_nlp(posting)
    fast_a = bundle.get("_fast_branch_a")
    if fast_a is not None:
        nlp_prob, top_ngrams = _eval_fast_branch_a(fast_a, nlp_text)
        X_vec = None
    else:
        X_vec = bundle["branch_a_vectorizer"].transform([nlp_text])
        nlp_prob = float(bundle["branch_a_model"].predict_proba(X_vec)[:, 1][0])
        top_ngrams = _top_nlp_ngrams(bundle, X_vec, top_k=3)

    x_list = x_list_fo + [nlp_prob]
    n_features = len(x_list)

    branch_b = bundle.get("branch_b_model")
    forensic_only = bundle.get("forensic_only_model")
    calibrator = bundle.get("calibrator")
    engine_name = str(bundle["backend_engine"])

    fast_fo = bundle.get("_fast_forensic_only")
    if fast_fo is not None:
        forensic_prob = float(np.clip(_eval_1row_hgb(fast_fo, x_list_fo), 0.0, 1.0))
    else:
        forensic_prob = float(np.clip(forensic_only.predict_proba(np.asarray(x_list_fo, dtype=np.float64).reshape(1, -1))[:, 1][0], 0.0, 1.0))

    # Feature / pillar attribution in log-odds space
    baseline_x: np.ndarray = bundle["baseline_x"]
    baseline_prob = float(bundle["baseline_prob"])
    pillar_contribs: dict[str, float] = {p: 0.0 for p in PILLAR_NAMES}

    if engine_name == "LGBMClassifier" and "_shap_explainer" in bundle:
        x_hybrid = np.asarray(x_list, dtype=np.float64)
        hybrid_prob = float(np.clip(branch_b.predict_proba(x_hybrid.reshape(1, -1))[:, 1][0], 1e-6, 1.0 - 1e-6))
        logit_x = math.log(hybrid_prob / (1.0 - hybrid_prob))
        shap_vals = bundle["_shap_explainer"].shap_values(x_hybrid.reshape(1, -1))
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        phi = np.asarray(shap_vals[0], dtype=np.float64)
        hybrid_names: list[str] = bundle["hybrid_feature_names"]
        pillar_map: dict[str, str] = bundle["feature_pillar_map"]
        for j, fname in enumerate(hybrid_names):
            pillar_contribs[pillar_map[fname]] += float(phi[j])
    elif "_fast_branch_b" in bundle:
        fast_bb = bundle["_fast_branch_b"]
        b_list = baseline_x.tolist()
        hybrid_prob = float(np.clip(_eval_1row_hgb(fast_bb, x_list), 1e-6, 1.0 - 1e-6))
        logit_x = math.log(hybrid_prob / (1.0 - hybrid_prob))

        pillar_indices: dict[str, list[int]] = bundle["_pillar_feature_indices"]
        for pname in PILLAR_NAMES:
            idxs = pillar_indices[pname]
            if not any(x_list[j] != b_list[j] for j in idxs):
                pillar_contribs[pname] = 0.0
                continue
            x_minus = x_list.copy()
            for j in idxs:
                x_minus[j] = b_list[j]
            p_minus = min(max(_eval_1row_hgb(fast_bb, x_minus), 1e-6), 1.0 - 1e-6)
            logit_minus = math.log(p_minus / (1.0 - p_minus))
            pillar_contribs[pname] = logit_x - logit_minus
    else:
        x_hybrid = np.asarray(x_list, dtype=np.float64)
        changed_idx = np.flatnonzero(x_hybrid != baseline_x)
        m = len(changed_idx)
        batch = np.empty((1 + 2 * m, n_features), dtype=np.float64)
        batch[0] = x_hybrid
        if m > 0:
            batch[1 : m + 1] = x_hybrid
            batch[m + 1 :] = baseline_x
            row_offsets = np.arange(m)
            batch[1 + row_offsets, changed_idx] = baseline_x[changed_idx]
            batch[1 + m + row_offsets, changed_idx] = x_hybrid[changed_idx]

        probs = np.clip(branch_b.predict_proba(batch)[:, 1], 1e-6, 1.0 - 1e-6)
        hybrid_prob = float(probs[0])
        logits = np.log(probs / (1.0 - probs))
        logit_x = float(logits[0])
        logit_b = math.log(baseline_prob / (1.0 - baseline_prob))
        phi = np.zeros(n_features, dtype=np.float64)
        if m > 0:
            phi[changed_idx] = 0.5 * ((logit_x - logits[1 : m + 1]) + (logits[m + 1 :] - logit_b))
        hybrid_names = bundle["hybrid_feature_names"]
        pillar_map = bundle["feature_pillar_map"]
        for j, fname in enumerate(hybrid_names):
            pillar_contribs[pillar_map[fname]] += float(phi[j])

    # Fast calibration from already-computed hybrid_prob/logit_x (avoids redundant branch_b forward pass)
    fast_cal = bundle.get("_fast_calibrator")
    if fast_cal is not None:
        cal_input = logit_x if fast_cal["use_decision_function"] else hybrid_prob
        if fast_cal["kind"] == "sigmoid":
            raw_cal_out = 1.0 / (1.0 + math.exp(fast_cal["a"] * cal_input + fast_cal["b"]))
        else:
            raw_cal_out = float(np.interp(cal_input, fast_cal["x"], fast_cal["y"]))
        branch_b_cal = float(np.clip(raw_cal_out, 0.002, 0.998))
    else:
        cal_classifiers = getattr(calibrator, "calibrated_classifiers_", None)
        if cal_classifiers and len(cal_classifiers) == 1 and hasattr(cal_classifiers[0], "calibrators"):
            cal_input = logit_x if hasattr(branch_b, "decision_function") else hybrid_prob
            cal_obj = cal_classifiers[0].calibrators[0]
            if hasattr(cal_obj, "a_") and hasattr(cal_obj, "b_"):
                raw_cal_out = 1.0 / (1.0 + math.exp(float(cal_obj.a_) * cal_input + float(cal_obj.b_)))
            else:
                raw_cal_out = cal_obj.predict(np.array([cal_input], dtype=np.float64))[0]
            branch_b_cal = float(np.clip(raw_cal_out, 0.002, 0.998))
        else:
            branch_b_cal = float(np.clip(calibrator.predict_proba(np.asarray(x_list, dtype=np.float64).reshape(1, -1))[:, 1][0], 0.002, 0.998))

    blend_alpha = float(bundle.get("blend_alpha", 1.0))
    calibrated_prob = float(np.clip(blend_alpha * branch_b_cal + (1.0 - blend_alpha) * nlp_prob, 0.002, 0.998))

    det_signals = _deterministic_pillar_signal(feats, nlp_prob)

    risk_score = round(calibrated_prob * 100.0, 1)
    verdict = _verdict_from_score(risk_score)
    confidence = round(max(calibrated_prob, 1.0 - calibrated_prob), 4)

    pillars: list[dict[str, Any]] = []
    for pname in PILLAR_NAMES:
        contrib = pillar_contribs[pname]
        # Smooth sigmoid of log-odds contribution blended with deterministic forensic signal
        log_odds_score = 100.0 / (1.0 + math.exp(-(contrib * 1.1 - 1.6)))
        det_score = det_signals[pname]
        blended = 0.45 * log_odds_score + 0.55 * det_score
        if verdict == "LOW_RISK" and det_score < 20.0:
            blended = min(blended, 22.0)
        pillar_score = round(float(np.clip(blended, 0.0, 100.0)), 1)
        pillars.append(
            {
                "name": pname,
                "score": pillar_score,
                "contribution": round(contrib, 4),
                "severity": _severity_from_pillar_score(pillar_score),
                "summary": _pillar_summary(pname, pillar_score, feats, top_ngrams),
            }
        )

    description = _get_field(posting, "description")
    highlights = extract_highlight_spans(description, posting)
    forensic_checks = _build_forensic_checks(posting, feats)
    action_checklist = _build_action_checklist(verdict, feats, posting)

    inference_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return {
        "risk_score": risk_score,
        "verdict": verdict,
        "confidence": confidence,
        "inference_ms": inference_ms,
        "model_breakdown": {
            "nlp_prob": round(nlp_prob, 4),
            "forensic_prob": round(forensic_prob, 4),
            "hybrid_prob": round(hybrid_prob, 4),
            "calibrated_prob": round(calibrated_prob, 4),
            "engine": engine_name,
        },
        "pillars": pillars,
        "highlights": highlights,
        "forensic_checks": forensic_checks,
        "action_checklist": action_checklist,
    }

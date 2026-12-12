"""Black-box acceptance & regression tests for VERIFIRE ML model & explainer (Milestone M3)."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import time

import numpy as np

from backend.presets import get_presets
from ml.explainer import analyze_posting, load_model_bundle
from ml.features import (
    FEATURE_NAMES,
    FEATURE_PILLAR_MAP,
    PILLAR_NAMES,
    _extract_compensation_stats,
    _root_domain,
    extract_forensic_features,
    extract_forensic_matrix,
    extract_highlight_spans,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
BUNDLE_PATH = ROOT_DIR / "artifacts" / "model_bundle.joblib"
METRICS_PATH = ROOT_DIR / "artifacts" / "metrics.json"

CANONICAL_PILLARS = [
    "Fee & Financial Trap",
    "Recruiter Identity",
    "Compensation Realism",
    "Off-Platform & Urgency",
    "Linguistic Patterns",
]


def test_artifacts_exist_and_meet_quality_gates() -> None:
    assert BUNDLE_PATH.exists(), f"Missing model bundle at {BUNDLE_PATH}"
    assert METRICS_PATH.exists(), f"Missing metrics.json at {METRICS_PATH}"

    with METRICS_PATH.open("r", encoding="utf-8") as fh:
        metrics = json.load(fh)

    required_top_keys = {
        "model_version",
        "trained_at",
        "backend_engine",
        "calibration_method",
        "dataset_summary",
        "test_metrics",
        "confusion_matrix",
        "threshold_sensitivity",
        "top_global_features",
        "ablation_comparison",
    }
    assert required_top_keys.issubset(metrics.keys())
    assert metrics["backend_engine"] in ("LGBMClassifier", "HistGradientBoostingClassifier")
    assert metrics["calibration_method"] in ("sigmoid", "isotonic")

    test_m = metrics["test_metrics"]
    for key in ("pr_auc", "roc_auc", "f1", "precision", "recall", "brier_score", "optimal_threshold"):
        assert key in test_m

    assert test_m["pr_auc"] >= 0.90, f"Holdout PR-AUC {test_m['pr_auc']} < 0.90"
    assert test_m["f1"] >= 0.85, f"Holdout F1 {test_m['f1']} < 0.85"

    cm = metrics["confusion_matrix"]
    assert all(k in cm for k in ("tn", "fp", "fn", "tp"))
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == metrics["dataset_summary"]["test_samples"]

    assert len(metrics["threshold_sensitivity"]) == 9
    assert 12 <= len(metrics["top_global_features"]) <= 15
    for feat in metrics["top_global_features"]:
        assert feat["pillar"] in CANONICAL_PILLARS
        assert feat["direction"] in ("increases_risk", "decreases_risk")

    assert len(metrics["ablation_comparison"]) == 3
    ablation_names = [row["model_name"] for row in metrics["ablation_comparison"]]
    assert ablation_names == [
        "Text-Only (Branch A)",
        "Forensic-Only (Tabular)",
        "Hybrid Ensemble (A + B)",
    ]


def test_forensic_features_and_pillar_mapping() -> None:
    assert PILLAR_NAMES == CANONICAL_PILLARS
    assert len(FEATURE_NAMES) >= 24

    presets = get_presets()
    sample = presets[0].posting.model_dump()
    feats = extract_forensic_features(sample)

    assert len(feats) >= 24
    assert list(feats.keys()) == FEATURE_NAMES
    for fname in FEATURE_NAMES:
        assert fname in FEATURE_PILLAR_MAP
        assert FEATURE_PILLAR_MAP[fname] in CANONICAL_PILLARS
        assert isinstance(feats[fname], float)

    matrix = extract_forensic_matrix([p.posting.model_dump() for p in presets])
    assert matrix.shape == (len(presets), len(FEATURE_NAMES))
    assert np.all(np.isfinite(matrix))


def test_explainer_latency_pillars_spans_checks_and_presets() -> None:
    bundle = load_model_bundle(BUNDLE_PATH)
    presets = {p.id: p for p in get_presets()}

    # Warmup call before timing
    warmup_posting = presets["preset_1"].posting.model_dump()
    _ = analyze_posting(bundle, warmup_posting)

    # Measure median warm inference latency across presets
    latencies_ms: list[float] = []
    preset_results: dict[str, dict] = {}
    for pid, preset in presets.items():
        posting_dict = preset.posting.model_dump()
        for _ in range(4):
            t0 = time.perf_counter()
            res = analyze_posting(bundle, posting_dict)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            preset_results[pid] = res

    median_ms = statistics.median(latencies_ms)
    assert median_ms < 10.0, f"Median warm inference latency {median_ms:.2f} ms >= 10.0 ms"

    # Preset calibration gates
    assert preset_results["preset_1"]["risk_score"] < 25.0
    assert preset_results["preset_1"]["verdict"] == "LOW_RISK"
    assert preset_results["preset_4"]["risk_score"] < 25.0
    assert preset_results["preset_4"]["verdict"] == "LOW_RISK"
    assert preset_results["preset_2"]["risk_score"] > 80.0
    assert preset_results["preset_2"]["verdict"] == "CRITICAL_SCAM"
    assert preset_results["preset_3"]["risk_score"] > 80.0
    assert preset_results["preset_3"]["verdict"] in ("HIGH_RISK", "CRITICAL_SCAM")

    # Validate output invariants on all presets
    for pid, res in preset_results.items():
        desc = presets[pid].posting.description

        # 5 canonical pillars in exact order
        assert [p["name"] for p in res["pillars"]] == CANONICAL_PILLARS
        for p in res["pillars"]:
            assert 0.0 <= p["score"] <= 100.0
            assert p["severity"] in ("low", "medium", "high", "critical")
            assert isinstance(p["summary"], str) and len(p["summary"]) > 0

        # Non-overlapping sorted exact highlight spans
        prev_end = -1
        for span in res["highlights"]:
            start = span["start"]
            end = span["end"]
            assert 0 <= start < end <= len(desc)
            assert start >= prev_end, f"Overlapping/unsorted span in {pid}: {span}"
            assert desc[start:end] == span["phrase"], (
                f"Span slice mismatch in {pid}: {desc[start:end]!r} != {span['phrase']!r}"
            )
            assert span["pillar"] in CANONICAL_PILLARS
            assert span["severity"] in ("low", "medium", "high", "critical")
            assert isinstance(span["reason"], str) and len(span["reason"]) > 0
            prev_end = end

        # Forensic checks & action checklist
        assert len(res["forensic_checks"]) >= 5
        for chk in res["forensic_checks"]:
            assert chk["status"] in ("pass", "warn", "fail", "info")
            assert chk["id"] and chk["label"] and chk["detail"]

        assert 3 <= len(res["action_checklist"]) <= 5

    # Ensure scam presets actually emit highlight spans
    assert len(preset_results["preset_2"]["highlights"]) >= 2
    assert len(preset_results["preset_3"]["highlights"]) >= 2


def test_regression_root_domain_prefix_safety() -> None:
    """Gate 2 regression: lstrip('www.') must not corrupt 'w*' domains; wa.me must not look official."""
    assert _root_domain("www.wipro.com") == "wipro.com"
    assert _root_domain("wipro.com") == "wipro.com"
    assert _root_domain("apply.workable.com") == "workable.com"
    assert _root_domain("wa.me") == "wa.me"

    wa_feats = extract_forensic_features(
        {
            "title": "Campus Intern",
            "company": "",
            "recruiter_email": "",
            "application_url": "https://wa.me/919876543210",
            "salary_text": "Rs 15,000 / month",
            "description": "Message us on https://wa.me/919876543210 for details.",
        }
    )
    assert wa_feats["official_or_academic_domain_flag"] == 0.0

    wipro_feats = extract_forensic_features(
        {
            "title": "Software Engineer Intern",
            "company": "Wipro",
            "recruiter_email": "campus@wipro.com",
            "application_url": "https://careers.wipro.com/apply",
            "salary_text": "Rs 30,000 / month",
            "description": "Join our engineering team using Python, SQL, and Linux.",
        }
    )
    assert wipro_feats["official_or_academic_domain_flag"] == 1.0

    workable_feats = extract_forensic_features(
        {
            "title": "Backend Intern",
            "company": "Acme Labs",
            "recruiter_email": "talent@acmelabs.io",
            "application_url": "https://apply.workable.com/acmelabs/j/12345",
            "salary_text": "Rs 25,000 / month",
            "description": "Build REST APIs with FastAPI and PostgreSQL.",
        }
    )
    assert workable_feats["official_or_academic_domain_flag"] == 1.0


def test_regression_notion_site_allowlist() -> None:
    """Gate 2 regression: notion.site job boards must not trigger suspicious TLD flag or highlight."""
    desc = "Full job details and portfolio prompts are published at https://bentostack.notion.site/intern for applicants."
    feats = extract_forensic_features(
        {
            "title": "Product Design Intern",
            "company": "BentoStack",
            "recruiter_email": "hiring@bentostack.io",
            "application_url": "https://bentostack.notion.site/intern",
            "salary_text": "Rs 20,000 / month",
            "description": desc,
        }
    )
    assert feats["suspicious_url_tld_flag"] == 0.0

    spans = extract_highlight_spans(desc)
    assert not any(s["pillar"] == "Recruiter Identity" for s in spans), f"Unexpected identity span: {spans}"


def test_regression_long_sentence_fee_waiver_negation() -> None:
    """Gate 2 regression: long negated fee-waiver disclaimers must not trigger fee traps or high risk."""
    bundle = load_model_bundle(BUNDLE_PATH)
    negated_sentences = [
        (
            "We are hiring a Software Engineering Intern to build FastAPI services, write Pytest unit tests, "
            "and manage PostgreSQL migrations. Please note that our company strictly does not ask applicants "
            "to pay any kind of upfront refundable registration fee or security deposit during hiring."
        ),
        (
            "Join our analytics team working with Python, SQL, and Pandas dashboards. "
            "No security deposit, laptop fee, or registration fee is ever charged."
        ),
    ]

    for desc in negated_sentences:
        posting = {
            "title": "Software Engineering Intern",
            "company": "ClearHire Labs",
            "recruiter_email": "talent@clearhirelabs.io",
            "application_url": "https://boards.greenhouse.io/clearhirelabs/jobs/101",
            "salary_text": "Rs 30,000 / month",
            "location": "Bengaluru, India",
            "description": desc,
        }
        feats = extract_forensic_features(posting)
        assert feats["fee_keyword_count"] == 0.0, f"Unexpected fee_keyword_count for: {desc}"
        assert feats["negative_fee_waiver_flag"] == 1.0, f"Expected fee waiver flag for: {desc}"

        spans = extract_highlight_spans(desc, posting)
        assert not any(s["pillar"] == "Fee & Financial Trap" for s in spans), f"Unexpected fee span: {spans}"

        result = analyze_posting(bundle, posting)
        assert result["risk_score"] < 25.0, f"Expected < 25 risk_score, got {result['risk_score']}"
        assert result["verdict"] == "LOW_RISK"


def test_regression_non_engineering_legitimate_startup_generalization() -> None:
    """Gate 2 regression: non-engineering startup using Google Form + founder email scores LOW_RISK."""
    bundle = load_model_bundle(BUNDLE_PATH)
    posting = {
        "title": "Founders Office & Operations Intern",
        "company": "Karmic Supply",
        "recruiter_email": "rohan@karmicsupply.in",
        "application_url": "https://forms.gle/karmic123",
        "salary_text": "Rs 12,000/month",
        "location": "Bengaluru, India",
        "description": (
            "Karmic Supply is a seed-stage B2B procurement startup looking for a Founders Office & "
            "Operations Intern to work directly with the founding team in Bengaluru.\n\n"
            "What you will own:\n"
            "- Coordinate vendor onboarding, SLA tracking, and weekly fulfillment audits across 3 warehouses.\n"
            "- Maintain unit-economics spreadsheets, supplier scorecards, and customer dispatch trackers.\n"
            "- Shadow founders on enterprise buyer calls and prepare post-meeting action summaries.\n\n"
            "Process & Stipend:\n"
            "- Stipend: Rs 12,000/month for 3 months, with pre-placement review based on performance.\n"
            "- Selection: 20-min introductory call followed by a short operations case discussion.\n"
            "- Zero fees of any kind; apply via our Google Form with your resume."
        ),
    }
    result = analyze_posting(bundle, posting)
    assert result["risk_score"] < 25.0, f"Expected < 25 risk_score, got {result['risk_score']}"
    assert result["verdict"] == "LOW_RISK"


def test_regression_weekly_usdt_parsing() -> None:
    """Gate 2 regression: 'USDT/week' must scale by ~4.33 weeks/month, not 22 days/month."""
    monthly_1500, _, _, usdt_day_1500, _ = _extract_compensation_stats("1500 USDT/week", "")
    assert abs(usdt_day_1500 - (1500.0 / 7.0)) < 1e-6
    expected_1500 = 1500.0 * 4.33 * 85.0
    assert abs(monthly_1500 - expected_1500) < 1e-3
    assert monthly_1500 < 1500.0 * 10.0 * 85.0  # Far below daily (22 * 85) misparse

    feats_200 = extract_forensic_features(
        {
            "title": "Smart Contract QA Contractor",
            "company": "Protocol Works",
            "recruiter_email": "ops@protocolworks.io",
            "application_url": "https://protocolworks.io/careers",
            "salary_text": "200 USDT/week",
            "description": "Part-time QA testing for testnet deployments.",
        }
    )
    expected_norm_200 = round((200.0 * 4.33 * 85.0) / 100_000.0, 6)
    assert abs(feats_200["monthly_comp_inr_norm"] - expected_norm_200) < 1e-5
    assert feats_200["monthly_comp_inr_norm"] < 1.0  # Daily misparse would be 3.0 (capped)

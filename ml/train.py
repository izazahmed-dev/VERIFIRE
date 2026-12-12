"""Hybrid ML model training, calibration, ablation & artifact export for VERIFIRE.

Usage:
    python -m ml.train [--data-dir data/processed] [--artifacts-dir artifacts]

Zero external LLM API calls or external model weight downloads.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from ml.features import (
    FEATURE_LABELS,
    FEATURE_NAMES,
    FEATURE_PILLAR_MAP,
    extract_forensic_matrix,
    format_text_for_nlp,
)

MODEL_VERSION = "verifire-hybrid-v1.0"
HYBRID_FEATURE_NAMES = FEATURE_NAMES + ["nlp_prob"]
HYBRID_PILLAR_MAP = {**FEATURE_PILLAR_MAP, "nlp_prob": "Linguistic Patterns"}

_HAS_LGBM = importlib.util.find_spec("lightgbm") is not None
_HAS_SHAP = importlib.util.find_spec("shap") is not None


def _build_branch_a_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=25000,
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(4, 5),
                    max_features=30000,
                    sublinear_tf=True,
                    min_df=3,
                ),
            ),
        ]
    )


def _build_branch_a_clf() -> LogisticRegression:
    return LogisticRegression(
        C=3.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )


def _build_gbdt_classifier() -> tuple[Any, str]:
    if _HAS_LGBM:
        from lightgbm import LGBMClassifier

        clf = LGBMClassifier(
            n_estimators=140,
            num_leaves=15,
            learning_rate=0.07,
            min_child_samples=25,
            colsample_bytree=0.20,
            reg_lambda=5.0,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        return clf, "LGBMClassifier"

    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=4,
        max_leaf_nodes=12,
        max_features=0.75,
        learning_rate=0.05,
        min_samples_leaf=30,
        l2_regularization=10.0,
        random_state=42,
    )
    return clf, "HistGradientBoostingClassifier"


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    return np.clip(probs, 0.002, 0.998)


def _compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(np.int64)
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 6),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 6),
    }


def _select_optimal_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    candidates = [round(float(t), 2) for t in np.arange(0.15, 0.86, 0.05)]
    best_t = 0.50
    best_f1 = -1.0
    for t in candidates:
        preds = (val_probs >= t).astype(np.int64)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1 + 1e-4 or (abs(score - best_f1) <= 1e-4 and abs(t - 0.50) < abs(best_t - 0.50)):
            best_f1 = score
            best_t = t
    return best_t


def _compute_global_importance(
    branch_b: Any,
    engine_name: str,
    X_val: np.ndarray,
    y_val: np.ndarray,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    if engine_name == "LGBMClassifier" and _HAS_SHAP:
        import shap

        explainer = shap.TreeExplainer(branch_b)
        shap_vals = explainer.shap_values(X_val)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        importances = np.mean(np.abs(shap_vals), axis=0)
    else:
        perm_ap = permutation_importance(
            branch_b,
            X_val,
            y_val,
            scoring="average_precision",
            n_repeats=5,
            random_state=42,
        )
        importances = np.maximum(0.0, perm_ap.importances_mean)
        # When validation PR-AUC saturates at ~1.0, average_precision permutation drops collapse;
        # fall back to neg_log_loss permutation on val.parquet to surface true probability sensitivity.
        if int(np.count_nonzero(importances > 1e-5)) < 6:
            perm_ll = permutation_importance(
                branch_b,
                X_val,
                y_val,
                scoring="neg_log_loss",
                n_repeats=5,
                random_state=42,
            )
            importances = np.maximum(0.0, perm_ll.importances_mean)

    # Direction strictly from validation set relationship with y_val
    directions: list[str] = []
    fraud_mask = y_val == 1
    legit_mask = y_val == 0
    for j in range(X_val.shape[1]):
        col = X_val[:, j]
        std = float(np.std(col))
        if std > 1e-9:
            corr = float(np.corrcoef(col, y_val)[0, 1])
            directions.append("increases_risk" if corr >= 0.0 else "decreases_risk")
        else:
            diff = float(np.mean(col[fraud_mask]) - np.mean(col[legit_mask]))
            directions.append("increases_risk" if diff >= 0.0 else "decreases_risk")

    ranked = sorted(
        range(len(HYBRID_FEATURE_NAMES)),
        key=lambda j: float(importances[j]),
        reverse=True,
    )[:top_k]

    results: list[dict[str, Any]] = []
    for j in ranked:
        fname = HYBRID_FEATURE_NAMES[j]
        results.append(
            {
                "feature": fname,
                "label": FEATURE_LABELS.get(fname, fname),
                "pillar": HYBRID_PILLAR_MAP[fname],
                "importance": round(float(importances[j]), 6),
                "direction": directions[j],
            }
        )
    return results


def train_and_export(data_dir: Path, artifacts_dir: Path) -> dict[str, Any]:
    train_df = pl.read_parquet(data_dir / "train.parquet")
    val_df = pl.read_parquet(data_dir / "val.parquet")
    test_df = pl.read_parquet(data_dir / "test.parquet")

    train_recs = train_df.to_dicts()
    val_recs = val_df.to_dicts()
    test_recs = test_df.to_dicts()

    y_train = train_df["label"].to_numpy().astype(np.int64)
    y_val = val_df["label"].to_numpy().astype(np.int64)
    y_test = test_df["label"].to_numpy().astype(np.int64)

    train_texts = [format_text_for_nlp(r) for r in train_recs]
    val_texts = [format_text_for_nlp(r) for r in val_recs]
    test_texts = [format_text_for_nlp(r) for r in test_recs]

    print(f"[train] Loaded splits: train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")

    # 1. Branch A: 5-fold stratified OOF uncalibrated probabilities on train
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_nlp_prob = np.zeros(len(train_recs), dtype=np.float64)

    for fold_idx, (tr_idx, oof_idx) in enumerate(skf.split(np.zeros(len(train_recs)), y_train), start=1):
        vec_fold = _build_branch_a_vectorizer()
        clf_fold = _build_branch_a_clf()
        X_tr_text = vec_fold.fit_transform([train_texts[i] for i in tr_idx])
        clf_fold.fit(X_tr_text, y_train[tr_idx])
        X_oof_text = vec_fold.transform([train_texts[i] for i in oof_idx])
        oof_nlp_prob[oof_idx] = clf_fold.predict_proba(X_oof_text)[:, 1]
        print(f"[train] Branch A OOF fold {fold_idx}/5 complete.")

    # Fit final Branch A on full train
    branch_a_vectorizer = _build_branch_a_vectorizer()
    branch_a_model = _build_branch_a_clf()
    X_train_text = branch_a_vectorizer.fit_transform(train_texts)
    branch_a_model.fit(X_train_text, y_train)

    val_nlp_prob = branch_a_model.predict_proba(branch_a_vectorizer.transform(val_texts))[:, 1]
    test_nlp_prob = branch_a_model.predict_proba(branch_a_vectorizer.transform(test_texts))[:, 1]

    # 2. Extract 25 forensic features & build hybrid matrices [25 forensic, nlp_prob]
    X_train_forensic = extract_forensic_matrix(train_recs)
    X_val_forensic = extract_forensic_matrix(val_recs)
    X_test_forensic = extract_forensic_matrix(test_recs)

    X_train_hybrid = np.column_stack([X_train_forensic, oof_nlp_prob])
    X_val_hybrid = np.column_stack([X_val_forensic, val_nlp_prob])
    X_test_hybrid = np.column_stack([X_test_forensic, test_nlp_prob])

    # 3. Train Branch B (Hybrid GBDT) & Forensic-Only (Ablation)
    branch_b_model, engine_name = _build_gbdt_classifier()
    branch_b_model.fit(X_train_hybrid, y_train)

    forensic_only_model, _ = _build_gbdt_classifier()
    forensic_only_model.fit(X_train_forensic, y_train)

    print(f"[train] Branch B trained using {engine_name}.")

    # 4. Out-of-fold calibration & blend selection strictly on val.parquet (prevents isotonic in-sample overfit)
    val_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    val_nlp_clipped = _clip_probs(val_nlp_prob)
    oof_cal_preds: dict[str, np.ndarray] = {
        "sigmoid": np.zeros(len(y_val), dtype=np.float64),
        "isotonic": np.zeros(len(y_val), dtype=np.float64),
    }
    for tr_v, va_v in val_skf.split(X_val_hybrid, y_val):
        for method_name in ("sigmoid", "isotonic"):
            fold_cal = CalibratedClassifierCV(FrozenEstimator(branch_b_model), method=method_name)
            fold_cal.fit(X_val_hybrid[tr_v], y_val[tr_v])
            oof_cal_preds[method_name][va_v] = _clip_probs(fold_cal.predict_proba(X_val_hybrid[va_v])[:, 1])

    brier_sig = float(brier_score_loss(y_val, oof_cal_preds["sigmoid"]))
    brier_iso = float(brier_score_loss(y_val, oof_cal_preds["isotonic"]))

    best_method = "sigmoid"
    best_alpha = 0.65
    best_obj = float("inf")
    for method_name in ("sigmoid", "isotonic"):
        oof_b = oof_cal_preds[method_name]
        for alpha in (0.40, 0.55, 0.70, 0.85, 1.0):
            blended_oof = _clip_probs(alpha * oof_b + (1.0 - alpha) * val_nlp_clipped)
            b_val = float(brier_score_loss(y_val, blended_oof))
            ap_val = float(average_precision_score(y_val, blended_oof))
            obj = b_val - 0.15 * ap_val
            if obj < best_obj:
                best_obj = obj
                best_method = method_name
                best_alpha = alpha

    calibration_method = best_method
    calibrator = CalibratedClassifierCV(FrozenEstimator(branch_b_model), method=calibration_method)
    calibrator.fit(X_val_hybrid, y_val)

    val_final_probs = _clip_probs(best_alpha * oof_cal_preds[calibration_method] + (1.0 - best_alpha) * val_nlp_clipped)
    print(
        f"[train] Val 5-fold OOF Brier: sigmoid={brier_sig:.6f}, "
        f"isotonic={brier_iso:.6f} -> selected '{calibration_method}' (blend_alpha={best_alpha:.2f})"
    )

    optimal_threshold = _select_optimal_threshold(y_val, val_final_probs)

    # 5. Evaluate on holdout test.parquet
    test_b_cal_probs = _clip_probs(calibrator.predict_proba(X_test_hybrid)[:, 1])
    test_cal_probs = _clip_probs(best_alpha * test_b_cal_probs + (1.0 - best_alpha) * _clip_probs(test_nlp_prob))
    test_metrics = _compute_metrics(y_test, test_cal_probs, threshold=optimal_threshold)
    test_metrics["optimal_threshold"] = optimal_threshold

    test_preds = (test_cal_probs >= optimal_threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds, labels=[0, 1]).ravel()
    cm_dict = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

    # Threshold sensitivity table (0.1 to 0.9 step 0.1)
    threshold_sensitivity: list[dict[str, float]] = []
    for t_int in range(1, 10):
        t = round(t_int * 0.1, 1)
        preds_t = (test_cal_probs >= t).astype(np.int64)
        tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, preds_t, labels=[0, 1]).ravel()
        fpr_t = float(fp_t / max(fp_t + tn_t, 1))
        threshold_sensitivity.append(
            {
                "threshold": t,
                "precision": round(float(precision_score(y_test, preds_t, zero_division=0)), 6),
                "recall": round(float(recall_score(y_test, preds_t, zero_division=0)), 6),
                "f1": round(float(f1_score(y_test, preds_t, zero_division=0)), 6),
                "fpr": round(fpr_t, 6),
            }
        )

    # 6. Global feature importance strictly on val.parquet
    top_global_features = _compute_global_importance(
        branch_b=branch_b_model,
        engine_name=engine_name,
        X_val=X_val_hybrid,
        y_val=y_val,
        top_k=15,
    )

    # 7. Ablation comparison on test.parquet
    test_forensic_probs = _clip_probs(forensic_only_model.predict_proba(X_test_forensic)[:, 1])
    ablation_comparison = [
        {
            "model_name": "Text-Only (Branch A)",
            **_compute_metrics(y_test, _clip_probs(test_nlp_prob), threshold=0.5),
        },
        {
            "model_name": "Forensic-Only (Tabular)",
            **_compute_metrics(y_test, test_forensic_probs, threshold=0.5),
        },
        {
            "model_name": "Hybrid Ensemble (A + B)",
            **_compute_metrics(y_test, test_cal_probs, threshold=optimal_threshold),
        },
    ]

    # 8. Quality gates
    if test_metrics["pr_auc"] < 0.90 or test_metrics["f1"] < 0.85:
        raise RuntimeError(
            f"Quality gate failed on holdout test: PR-AUC={test_metrics['pr_auc']:.4f} (need >=0.90), "
            f"F1={test_metrics['f1']:.4f} (need >=0.85)"
        )

    # 9. Neutral legitimate baseline for fast symmetric log-odds explainer
    legit_mask = y_train == 0
    baseline_x = np.median(X_train_hybrid[legit_mask], axis=0).astype(np.float64)
    baseline_prob = float(np.clip(branch_b_model.predict_proba(baseline_x.reshape(1, -1))[:, 1][0], 1e-6, 1.0 - 1e-6))

    # Cache Branch A vocabulary names to avoid per-request reconstruction latency
    branch_a_feature_names = branch_a_vectorizer.get_feature_names_out().tolist()

    total_samples = len(train_recs) + len(val_recs) + len(test_recs)
    total_fraud = int(y_train.sum() + y_val.sum() + y_test.sum())

    metrics_payload: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "backend_engine": engine_name,
        "calibration_method": calibration_method,
        "dataset_summary": {
            "total_samples": total_samples,
            "train_samples": len(train_recs),
            "val_samples": len(val_recs),
            "test_samples": len(test_recs),
            "fraud_rate": round(total_fraud / max(total_samples, 1), 6),
        },
        "test_metrics": test_metrics,
        "confusion_matrix": cm_dict,
        "threshold_sensitivity": threshold_sensitivity,
        "top_global_features": top_global_features,
        "ablation_comparison": ablation_comparison,
    }

    bundle_payload: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "backend_engine": engine_name,
        "calibration_method": calibration_method,
        "feature_names": FEATURE_NAMES,
        "hybrid_feature_names": HYBRID_FEATURE_NAMES,
        "feature_pillar_map": HYBRID_PILLAR_MAP,
        "branch_a_vectorizer": branch_a_vectorizer,
        "branch_a_model": branch_a_model,
        "branch_a_feature_names": branch_a_feature_names,
        "branch_b_model": branch_b_model,
        "forensic_only_model": forensic_only_model,
        "calibrator": calibrator,
        "blend_alpha": best_alpha,
        "baseline_x": baseline_x,
        "baseline_prob": baseline_prob,
        "optimal_threshold": optimal_threshold,
        "top_global_features": top_global_features,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle_payload, artifacts_dir / "model_bundle.joblib", compress=3)
    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("=" * 72)
    print(f"VERIFIRE Hybrid Model Trained ({MODEL_VERSION} / {engine_name})")
    print("=" * 72)
    print(
        f"Test Holdout -> PR-AUC={test_metrics['pr_auc']:.4f} | ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"F1={test_metrics['f1']:.4f} | Prec={test_metrics['precision']:.4f} | Rec={test_metrics['recall']:.4f} | "
        f"Brier={test_metrics['brier_score']:.4f} | OptThresh={optimal_threshold:.2f}"
    )
    print(f"Confusion Matrix -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("Ablations:")
    for row in ablation_comparison:
        print(
            f"  {row['model_name']:<26}: PR-AUC={row['pr_auc']:.4f} | F1={row['f1']:.4f} | Brier={row['brier_score']:.4f}"
        )
    print(f"Saved artifacts to: {artifacts_dir.resolve()}")
    print("=" * 72)

    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="VERIFIRE hybrid model trainer")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    train_and_export(data_dir=args.data_dir, artifacts_dir=args.artifacts_dir)


if __name__ == "__main__":
    main()

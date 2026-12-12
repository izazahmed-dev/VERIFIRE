"""Adaption Adaptive Data & AutoScientist integration pipeline for VERIFIRE.

Exports a stratified, leak-free JSONL training corpus from data/processed/train.parquet
with structured (prompt, completion) pairs for Adaptive Data preprocessing and
AutoScientist fine-tuning on Adaption Labs.

Usage:
    python -m ml.adaption_pipeline --export-only
    python -m ml.adaption_pipeline --upload
    python -m ml.adaption_pipeline --upload --launch-autoscientist --model Qwen/Qwen3.5-4B
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from backend.adaption_client import get_adaption_config
from ml.features import extract_forensic_features

DEFAULT_TRAIN_PARQUET = Path("data/processed/train.parquet")
DEFAULT_EXPORT_JSONL = Path("data/processed/verifire_adaption_sft.jsonl")


def _format_prompt(row: dict[str, Any]) -> str:
    return (
        "Analyze the following job or internship posting for recruitment fraud, "
        "upfront fee traps, off-platform funnels, brand impersonation, and compensation anomalies.\n\n"
        f"Title: {row.get('title', '')}\n"
        f"Company: {row.get('company', '') or 'Not specified'}\n"
        f"Recruiter Email: {row.get('recruiter_email', '') or 'Not specified'}\n"
        f"Application URL: {row.get('application_url', '') or 'Not specified'}\n"
        f"Salary / Stipend: {row.get('salary_text', '') or 'Not specified'}\n"
        f"Location: {row.get('location', '') or 'Not specified'}\n"
        f"Description:\n{str(row.get('description', ''))[:1600]}"
    )


def _format_completion(row: dict[str, Any]) -> str:
    label = int(row.get("label", 0))
    feats = extract_forensic_features(row)
    signals: list[str] = []

    if feats["fee_keyword_count"] > 0 or feats["wire_crypto_upi_flag"] > 0:
        signals.append("Fee & Financial Trap (upfront fee, deposit, or UPI/crypto payment demand)")
    if feats["sensitive_pii_request_flag"] > 0:
        signals.append("Sensitive PII Solicitation (Aadhaar/PAN/banking document request)")
    if feats["brand_impersonation_flag"] > 0 or feats["typosquat_brand_flag"] > 0:
        signals.append("Recruiter Identity Spoofing (brand impersonation or lookalike domain)")
    elif feats["free_email_domain_flag"] > 0:
        signals.append("Free Webmail Recruiter Domain")
    if feats["telegram_whatsapp_count"] > 0 or feats["bypass_interview_flag"] > 0:
        signals.append("Off-Platform & Urgency (WhatsApp/Telegram funnel or skipped interview)")
    if feats["unrealistic_high_comp_flag"] > 0 or feats["zero_skill_high_pay_interaction"] > 0:
        signals.append("Compensation Anomaly (inflated pay vs. zero-skill claims)")
    if feats["official_or_academic_domain_flag"] > 0:
        signals.append("Verified corporate, academic, or recognized ATS domain")
    if feats["negative_fee_waiver_flag"] > 0:
        signals.append("Explicit zero-fee policy")
    if feats["concrete_tech_token_count"] >= 2:
        signals.append(f"Concrete technical stack ({int(feats['concrete_tech_token_count'])} domain tokens)")

    verdict = "FRAUDULENT_SCAM" if label == 1 else "LEGITIMATE_POSTING"
    archetype = str(row.get("archetype", "unknown"))
    summary = "; ".join(signals) if signals else (
        "Linguistic and structural fraud patterns detected." if label == 1 else "Standard legitimate hiring structure."
    )
    return (
        f"Verdict: {verdict}\n"
        f"Archetype: {archetype}\n"
        f"Forensic Signals: {summary}"
    )


def export_adaption_jsonl(
    train_parquet: Path = DEFAULT_TRAIN_PARQUET,
    output_jsonl: Path = DEFAULT_EXPORT_JSONL,
    max_rows: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    if not train_parquet.exists():
        raise FileNotFoundError(f"Missing {train_parquet}. Run 'python -m ml.data_pipeline' first.")

    df = pl.read_parquet(train_parquet)
    rows = df.to_dicts()
    rng = np.random.default_rng(seed)

    # Stratify evenly across archetypes so real EMSCAD and all 12 modern archetypes are represented
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_arch.setdefault(str(r.get("archetype", "unknown")), []).append(r)

    selected: list[dict[str, Any]] = []
    n_arch = max(len(by_arch), 1)
    per_arch = max(10, max_rows // n_arch)
    for arch in sorted(by_arch.keys()):
        bucket = by_arch[arch]
        take = min(per_arch, len(bucket))
        idxs = rng.choice(len(bucket), size=take, replace=False)
        for i in idxs:
            selected.append(bucket[int(i)])

    rng.shuffle(selected)
    selected = selected[:max_rows]

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    fraud_cnt = 0
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for r in selected:
            fraud_cnt += int(r.get("label", 0))
            record = {
                "prompt": _format_prompt(r),
                "completion": _format_completion(r),
                "label": int(r.get("label", 0)),
                "archetype": str(r.get("archetype", "")),
                "source": str(r.get("source", "")),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "path": str(output_jsonl),
        "rows": len(selected),
        "fraud_rows": fraud_cnt,
        "legit_rows": len(selected) - fraud_cnt,
        "archetypes": len(by_arch),
    }


def upload_to_adaption(
    jsonl_path: Path,
    dataset_name: str = "verifire_job_fraud_forensics_v2",
    wait_ready: bool = True,
) -> dict[str, Any]:
    from adaption import Adaption

    api_key, base_url = get_adaption_config()
    if not api_key:
        raise RuntimeError("ADAPTION_API_KEY is not configured in environment or .env.")

    root_url = base_url[:-7] if base_url.endswith("/api/v1") else base_url
    client = Adaption(api_key=api_key, base_url=root_url)
    res = client.datasets.upload_file(
        jsonl_path,
        name=dataset_name,
        processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    dataset_id = getattr(res, "dataset_id", None) or getattr(res, "id", None)
    status = getattr(res, "status", "uploaded")
    if wait_ready and dataset_id:
        done = client.datasets.wait_for_completion(str(dataset_id))
        status = getattr(done, "status", status)
    return {
        "dataset_id": dataset_id,
        "name": dataset_name,
        "status": status,
    }


def launch_autoscientist_run(
    dataset_id: str,
    model: str = "Qwen/Qwen3.5-4B",
    max_iterations: int = 3,
    augmentation_domain_rows: int = 0,
    target_win_rate: float = 0.85,
) -> dict[str, Any]:
    from adaption import Adaption

    api_key, base_url = get_adaption_config()
    if not api_key:
        raise RuntimeError("ADAPTION_API_KEY is not configured in environment or .env.")

    root_url = base_url[:-7] if base_url.endswith("/api/v1") else base_url
    client = Adaption(api_key=api_key, base_url=root_url)
    kwargs: dict[str, Any] = {
        "dataset_id": dataset_id,
        "model": model,
        "training_method": "instruction",
        "data_format": "instruction",
        "max_iterations": max_iterations,
        "target_win_rate": target_win_rate,
    }
    if augmentation_domain_rows > 0:
        kwargs["augmentation_domain_rows"] = augmentation_domain_rows
    run = client.autoscientist.create(**kwargs)
    return {
        "run_id": getattr(run, "run_id", None) or getattr(run, "id", None),
        "dataset_id": dataset_id,
        "model": model,
        "status": getattr(run, "status", "queued"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VERIFIRE Adaption Adaptive Data & AutoScientist pipeline")
    parser.add_argument("--train-parquet", type=Path, default=DEFAULT_TRAIN_PARQUET)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_EXPORT_JSONL)
    parser.add_argument("--max-rows", type=int, default=1200)
    parser.add_argument("--upload", action="store_true", help="Upload exported JSONL to Adaption Adaptive Data")
    parser.add_argument("--dataset-name", type=str, default="verifire_job_fraud_forensics_v2")
    parser.add_argument("--launch-autoscientist", action="store_true", help="Launch AutoScientist training run")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--augmentation-domain-rows", type=int, default=0)
    parser.add_argument("--target-win-rate", type=float, default=0.85)
    args = parser.parse_args()

    summary = export_adaption_jsonl(
        train_parquet=args.train_parquet,
        output_jsonl=args.output_jsonl,
        max_rows=args.max_rows,
    )
    print(f"[adaption_pipeline] Exported {summary}")

    if args.upload:
        up = upload_to_adaption(args.output_jsonl, dataset_name=args.dataset_name)
        print(f"[adaption_pipeline] Uploaded to Adaptive Data: {up}")
        if args.launch_autoscientist and up.get("dataset_id"):
            run = launch_autoscientist_run(
                str(up["dataset_id"]),
                model=args.model,
                max_iterations=args.max_iterations,
                augmentation_domain_rows=args.augmentation_domain_rows,
                target_win_rate=args.target_win_rate,
            )
            print(f"[adaption_pipeline] AutoScientist run started: {run}")


if __name__ == "__main__":
    main()

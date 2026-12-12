"""Adaption Labs API client for dataset quality & telemetry visualization.

Reads ADAPTION_API_KEY from environment or project .env (never hardcoded in frontend).
Never used for fraud classification or explanation (strictly dataset observatory).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "https://api.prod.adaptionlabs.ai/api/v1"


def _read_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            values[key.strip()] = val.strip().strip('"').strip("'")
    except OSError:
        return {}
    return values


def get_adaption_config() -> tuple[str, str]:
    env_file = _read_env_file(BASE_DIR / ".env")
    api_key = os.environ.get("ADAPTION_API_KEY") or env_file.get("ADAPTION_API_KEY", "")
    base_url = os.environ.get("ADAPTION_BASE_URL") or env_file.get("ADAPTION_BASE_URL", DEFAULT_BASE_URL)
    return api_key.strip(), base_url.strip().rstrip("/")


def list_adaption_datasets(timeout: float = 10.0) -> dict[str, Any]:
    api_key, base_url = get_adaption_config()
    if not api_key:
        return {
            "configured": False,
            "connected": False,
            "datasets": [],
            "error": "ADAPTION_API_KEY is not configured in environment or .env.",
        }

    try:
        resp = httpx.get(
            f"{base_url}/datasets",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except httpx.HTTPStatusError as exc:
        return {
            "configured": True,
            "connected": False,
            "datasets": [],
            "error": f"Adaption API returned HTTP {exc.response.status_code}.",
        }
    except Exception as exc:
        return {
            "configured": True,
            "connected": False,
            "datasets": [],
            "error": f"Unable to reach Adaption API: {exc}",
        }

    raw_items = payload.get("datasets", []) if isinstance(payload, dict) else []
    datasets: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        ev = item.get("evaluation_summary") or {}
        datasets.append(
            {
                "dataset_id": str(item.get("dataset_id", "")),
                "name": str(item.get("name", "Untitled Dataset")),
                "status": str(item.get("status", "unknown")),
                "kind": str(item.get("kind", "unknown")),
                "row_count": int(item.get("row_count") or 0),
                "updated_at": str(item.get("updated_at", "")),
                "evaluation_summary": {
                    "grade_before": ev.get("grade_before"),
                    "grade_after": ev.get("grade_after"),
                    "score_before": ev.get("score_before"),
                    "score_after": ev.get("score_after"),
                    "improvement_percent": ev.get("improvement_percent"),
                }
                if ev
                else None,
            }
        )

    return {
        "configured": True,
        "connected": True,
        "datasets": datasets,
        "error": None,
    }


def get_adaption_dataset_evaluation(dataset_id: str, timeout: float = 10.0) -> dict[str, Any]:
    api_key, base_url = get_adaption_config()
    if not api_key:
        raise ValueError("ADAPTION_API_KEY is not configured.")

    resp = httpx.get(
        f"{base_url}/datasets/{dataset_id}/evaluation",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()

    quality = payload.get("quality") or {}
    raw_results = payload.get("raw_results") or {}
    gains = raw_results.get("gains") or {}
    metrics = raw_results.get("metrics") or {}
    timings = metrics.get("timings") or {}
    row_counts = metrics.get("row_counts") or {}

    return {
        "dataset_id": str(payload.get("dataset_id", dataset_id)),
        "status": str(payload.get("status", "unknown")),
        "quality": {
            "grade_before": quality.get("grade_before"),
            "grade_after": quality.get("grade_after"),
            "score_before": quality.get("score_before"),
            "score_after": quality.get("score_after"),
            "percentile_after": quality.get("percentile_after"),
            "improvement_percent": quality.get("improvement_percent"),
        },
        "gains": {
            "overall_percentage_gain": gains.get("overall_percentage_gain"),
            "message_quality_percentage_gain": gains.get("message_quality_percentage_gain"),
            "completion_quality_percentage_gain": gains.get("completion_quality_percentage_gain"),
        },
        "timings": {
            "data_loading": timings.get("data_loading"),
            "original_quality": timings.get("original_quality"),
            "enhanced_quality": timings.get("enhanced_quality"),
        },
        "input_rows": row_counts.get("input"),
    }


def list_autoscientist_runs(timeout: float = 10.0) -> dict[str, Any]:
    api_key, base_url = get_adaption_config()
    if not api_key:
        return {"configured": False, "runs": [], "error": "ADAPTION_API_KEY is not configured."}
    try:
        resp = httpx.get(
            f"{base_url}/autoscientist",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        raw_runs = payload.get("runs", []) if isinstance(payload, dict) else []
        runs = [
            {
                "run_id": str(r.get("run_id") or r.get("id") or ""),
                "dataset_id": str(r.get("dataset_id") or ""),
                "model": str(r.get("model") or ""),
                "status": str(r.get("status") or "unknown"),
                "created_at": str(r.get("created_at") or ""),
                "best_win_rate": r.get("best_win_rate"),
                "current_iteration": r.get("iterations_completed") if r.get("iterations_completed") is not None else r.get("current_iteration"),
                "max_iterations": r.get("max_iterations"),
            }
            for r in raw_runs
            if isinstance(r, dict)
        ]
        return {"configured": True, "runs": runs, "error": None}
    except Exception as exc:
        return {"configured": True, "runs": [], "error": f"Failed to fetch AutoScientist runs: {exc}"}


def list_autoscientist_models(timeout: float = 10.0) -> list[dict[str, Any]]:
    api_key, base_url = get_adaption_config()
    if not api_key:
        return []
    try:
        resp = httpx.get(
            f"{base_url}/autoscientist/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        raw_models = payload.get("models", []) if isinstance(payload, dict) else []
        return [
            {
                "id": str(m.get("id", "")),
                "display_name": str(m.get("display_name", m.get("id", ""))),
                "model_size": str(m.get("model_size", "")),
                "train_with_reasoning": bool(m.get("train_with_reasoning", False)),
            }
            for m in raw_models
            if isinstance(m, dict) and m.get("id")
        ]
    except Exception:
        return [
            {"id": "Qwen/Qwen3.5-4B", "display_name": "Qwen3.5 4B", "model_size": "4B", "train_with_reasoning": True},
            {"id": "Qwen/Qwen3.5-2B", "display_name": "Qwen3.5 2B", "model_size": "2B", "train_with_reasoning": True},
            {"id": "google/gemma-3-4b-pt", "display_name": "Gemma 3 4B PT", "model_size": "4B", "train_with_reasoning": False},
        ]


def launch_autoscientist_training(
    dataset_id: str,
    model: str = "Qwen/Qwen3.5-4B",
    max_iterations: int = 3,
) -> dict[str, Any]:
    from ml.adaption_pipeline import launch_autoscientist_run

    return launch_autoscientist_run(dataset_id=dataset_id, model=model, max_iterations=max_iterations)

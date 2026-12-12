"""Adaption AutoScientist run monitor & snapshot logger.

Polls active AutoScientist runs and persists snapshots to artifacts/autoscientist_runs.json.

Usage:
    python -m ml.autoscientist_monitor --once
    python -m ml.autoscientist_monitor --watch --interval 120
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from backend.adaption_client import list_autoscientist_runs

DEFAULT_OUT = Path("artifacts/autoscientist_runs.json")


def snapshot_runs(output_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    res = list_autoscientist_runs(timeout=15.0)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "configured": res.get("configured", False),
        "runs": res.get("runs", []),
        "error": res.get("error"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="VERIFIRE AutoScientist run monitor")
    parser.add_argument("--once", action="store_true", help="Fetch once and exit")
    parser.add_argument("--watch", action="store_true", help="Continuously poll until all runs finish")
    parser.add_argument("--interval", type=int, default=120, help="Polling interval in seconds")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    while True:
        snap = snapshot_runs(args.output)
        runs = snap["runs"]
        print(f"[monitor {snap['updated_at']}] runs={len(runs)} err={snap['error']}")
        for r in runs:
            print(
                f"  - {r['model']} ({r['run_id'][:8]}): status={r['status']} "
                f"iter={r['current_iteration']}/{r['max_iterations']} win_rate={r['best_win_rate']}"
            )
        if not args.watch or args.once:
            break
        if runs and all(r["status"] in ("succeeded", "completed", "failed", "cancelled") for r in runs):
            print("[monitor] All AutoScientist runs reached terminal state.")
            break
        time.sleep(max(15, args.interval))


if __name__ == "__main__":
    main()

"""Run any solution over the 15 public-style seeds, locally.

    python scripts/local_batch.py --solution learned-ascender

Local reference only: this uses the same arena trajectory code but not the
pinned Docker image, so it is not an official score.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from nethackers.arena.seeds import trajectory_spec
from nethackers.arena.trajectory import run_trajectory
from nethackers.contracts.models import Objective


def find_autoascend() -> Path:
    import nethackers

    return Path(nethackers.__file__).resolve().parent / "roots" / "autoascend"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--solution", default="autoascend")
    p.add_argument("--character", default="val-dwa-law-fem")
    p.add_argument("--seeds", type=int, default=15)
    p.add_argument("--max-steps", type=int, default=50_000)
    p.add_argument("--action-timeout", type=float, default=118.0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    solution = (
        find_autoascend()
        if args.solution == "autoascend"
        else Path(args.solution).resolve()
    )
    out = Path(args.out or f"runs/{solution.name}-batch.json")
    objective = Objective(
        args.character,
        max_steps=args.max_steps,
        no_progress_timeout=10_000,
        action_timeout_seconds=args.action_timeout,
        seed_set="public-8",
    )
    rows = []
    for index in range(args.seeds):
        started = time.time()
        result = run_trajectory(
            solution,
            trajectory_spec("public", "local", index),
            objective,
            args.character,
        )
        row = {
            "seed_index": index,
            "status": result.status,
            "progress": result.progress,
            "depth": result.max_depth,
            "turns": result.turns,
            "steps": result.steps,
            "milestone": result.milestone,
            "cause_of_death": result.cause_of_death,
            "wall_seconds": round(time.time() - started, 1),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    progress = [row["progress"] for row in rows]
    summary = {
        "solution": str(solution),
        "character": args.character,
        "episodes": len(rows),
        "progress_mean": statistics.mean(progress),
        "progress_median": statistics.median(progress),
        "progress_max": max(progress),
        "depth_mean": statistics.mean(row["depth"] for row in rows),
        "turns_mean": statistics.mean(row["turns"] for row in rows),
    }
    print(json.dumps(summary), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()

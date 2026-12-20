"""Compare checkpoints on a broad objective instead of one character.

    python scripts/compare_checkpoints.py checkpoints/a.pt checkpoints/b.pt

Exports each checkpoint into a scratch copy of the submission and runs the
official `nethackers eval` on the `random` objective (32 seeds spanning
identities). The point is a lower-variance ranking between candidates than the
15 val-dwa-law-fem seeds can give; the pinned-image identity objective stays
the authority for promotion.

Writes one JSON summary per checkpoint and prints a table.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def export_checkpoint(checkpoint: Path, solution: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "export_checkpoint.py"),
            str(checkpoint),
            str(solution / "weights"),
        ],
        check=True,
    )


def run_eval(
    solution: Path, objective: str, out: Path, max_parallel_evals: int | None
) -> None:
    cmd = ["nethackers", "eval", str(solution), "--objective", objective, "-o", "json"]
    if max_parallel_evals is not None:
        cmd += ["--max-parallel-evals", str(max_parallel_evals)]
    with out.open("w") as handle:
        subprocess.run(cmd, check=True, stdout=handle)


def summarize(evidence: dict) -> dict:
    results = evidence["results"]
    progress = [row["progress"] for row in results]
    depth = [row["max_depth"] for row in results]
    return {
        "objective": evidence["objective"]["seed_set"],
        "episodes": len(results),
        "mean_progress": round(statistics.mean(progress), 5),
        "median_progress": round(statistics.median(progress), 5),
        "max_progress": round(max(progress), 5),
        "mean_depth": round(statistics.mean(depth), 3),
        "max_depth": max(depth),
        "mean_turns": round(statistics.mean(row["turns"] for row in results)),
        "statuses": {
            status: sum(row["status"] == status for row in results)
            for status in {row["status"] for row in results}
        },
        "milestones": [row["milestone"] for row in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--objective", default="random")
    parser.add_argument(
        "--solution",
        type=Path,
        default=ROOT / "learned-ascender",
        help="submission tree to copy for each checkpoint",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "experiments" / "results",
        help="where the per-checkpoint JSON summaries are written",
    )
    parser.add_argument("--max-parallel-evals", type=int, default=None)
    parser.add_argument("--keep-evidence", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for checkpoint in args.checkpoints:
        with tempfile.TemporaryDirectory(prefix="compare-") as tmp:
            solution = Path(tmp) / "solution"
            shutil.copytree(args.solution, solution)
            export_checkpoint(checkpoint, solution)
            evidence = Path(tmp) / "evidence.json"
            run_eval(solution, args.objective, evidence, args.max_parallel_evals)
            data = json.loads(evidence.read_text())
            summary = summarize(data)
            summary["checkpoint"] = str(checkpoint)
            rows.append(summary)
            out = (
                args.out_dir
                / f"compare_{checkpoint.parent.name}_{checkpoint.stem}.json"
            )
            out.write_text(json.dumps(summary, indent=2))
            if args.keep_evidence:
                shutil.copy(evidence, out.with_suffix(".evidence.json"))
            print(
                f"{checkpoint}: mean={summary['mean_progress']} "
                f"median={summary['median_progress']} max={summary['max_progress']} "
                f"depth={summary['mean_depth']}/{summary['max_depth']}"
            )

    ranked = sorted(rows, key=lambda row: row["mean_progress"], reverse=True)
    print("\nranking by mean progress:")
    for row in ranked:
        print(f"  {row['mean_progress']:.5f}  {row['checkpoint']}")


if __name__ == "__main__":
    main()

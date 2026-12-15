"""Run one arena trajectory against a solution directory, without Docker.

    python scripts/local_eval.py --solution learned-ascender --character val-dwa-law-fem

This uses the same nethackers.arena.trajectory code the official evaluator runs
inside the pinned image, so it is a faithful smoke test of the bot contract,
not a substitute for `nethackers eval` on the pinned image.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nethackers.arena.seeds import trajectory_spec
from nethackers.arena.trajectory import run_trajectory
from nethackers.contracts.models import Objective


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--solution", default="learned-ascender")
    p.add_argument("--character", default="val-dwa-law-fem")
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--seed-index", type=int, default=0)
    p.add_argument("--secret", default="public")
    p.add_argument("--evaluation-id", default="local")
    p.add_argument("--action-timeout", type=float, default=118.0)
    args = p.parse_args()

    solution = Path(args.solution).resolve()
    if not (solution / "bot.py").is_file():
        sys.exit(f"{solution}/bot.py not found")
    spec = trajectory_spec(args.secret, args.evaluation_id, args.seed_index)
    objective = Objective(
        args.character,
        max_steps=args.max_steps,
        no_progress_timeout=10_000,
        action_timeout_seconds=args.action_timeout,
        seed_set="public-8",
    )
    result = run_trajectory(solution, spec, objective, args.character)
    print(result)


if __name__ == "__main__":
    main()

"""Read-only progress dashboard for training runs.

    python -m training.dashboard --host 0.0.0.0 --port 8082

Serves a plain HTML page (auto-refreshing) and ``/metrics.json`` with the
latest scalars from every TensorBoard event file under ``runs/``. Standard
library only apart from TensorBoard's reader, which is already a training
dependency. It never writes to the run directories.
"""

from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Metrics worth showing, in display order. Missing tags are skipped.
TAGS = (
    "eval_progress_mean",
    "eval_progress_max",
    "max_depth",
    "mean_depth",
    "rollout_reward",
    "noop_frac",
    "turns_per_step",
    "deaths_per_1k",
    "entropy",
    "option_entropy",
    "high_policy_loss",
    "steps_per_second",
)
SPARK_TAGS = ("eval_progress_mean", "max_depth", "rollout_reward")
MAX_POINTS = 240

_accumulators: dict[Path, EventAccumulator] = {}


def _event_file(run: Path) -> Path | None:
    files = sorted(run.glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def _accumulator(run: Path) -> EventAccumulator | None:
    path = _event_file(run)
    if path is None:
        return None
    acc = _accumulators.get(path)
    if acc is None:
        acc = EventAccumulator(str(path))
        acc.Reload()
        _accumulators[path] = acc
    else:
        acc.Reload()
    return acc


def _downsample(values: list[float]) -> list[float]:
    if len(values) <= MAX_POINTS:
        return values
    stride = len(values) / MAX_POINTS
    return [values[int(i * stride)] for i in range(MAX_POINTS)]


def _sparkline(values: list[float], width: int = 180, height: int = 36) -> str:
    values = _downsample(values)
    if len(values) < 2:
        return ""
    low, high = min(values), max(values)
    span = high - low or 1.0
    points = " ".join(
        f"{i * (width - 2) / (len(values) - 1) + 1:.1f},"
        f"{height - 1 - (value - low) / span * (height - 2):.1f}"
        for i, value in enumerate(values)
    )
    return (
        f'<svg width="{width}" height="{height}" aria-hidden="true">'
        f'<polyline fill="none" stroke="#3b82f6" stroke-width="1.5" '
        f'points="{points}"/></svg>'
    )


def collect(runs_dir: Path) -> list[dict]:
    runs = []
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        acc = _accumulator(run)
        if acc is None:
            continue
        tags = set(acc.Tags().get("scalars", []))
        latest, sparks = {}, {}
        step = 0
        for tag in TAGS:
            if tag not in tags:
                continue
            events = acc.Scalars(tag)
            step = max(step, events[-1].step)
            latest[tag] = round(events[-1].value, 5)
            if tag in SPARK_TAGS:
                sparks[tag] = _sparkline([e.value for e in events])
        latest = {"step": step, **latest}
        checkpoints = (
            sorted(
                (p.name, int(p.stat().st_mtime))
                for p in (Path("checkpoints") / run.name).glob("*.pt")
            )
            if (Path("checkpoints") / run.name).is_dir()
            else []
        )
        runs.append(
            {
                "name": run.name,
                "latest": latest,
                "sparklines": sparks,
                "checkpoints": checkpoints,
            }
        )
    return runs


def render(runs: list[dict], refresh: int) -> str:
    blocks = []
    for run in runs:
        cells = "".join(
            f"<tr><th>{html.escape(tag)}</th><td>{value}</td></tr>"
            for tag, value in run["latest"].items()
        )
        sparks = "".join(
            f"<div class='spark'><span>{html.escape(tag)}</span>{svg}</div>"
            for tag, svg in run["sparklines"].items()
        )
        ckpts = ", ".join(name for name, _ in run["checkpoints"]) or "none"
        blocks.append(
            f"<section><h2>{html.escape(run['name'])}</h2>"
            f"<div class='row'><table>{cells}</table>"
            f"<div class='sparks'>{sparks}</div></div>"
            f"<p class='ckpt'>checkpoints: {html.escape(ckpts)}</p></section>"
        )
    if not blocks:
        blocks.append("<p>No runs yet under runs/.</p>")
    return f"""<!doctype html>
<html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="{refresh}">
<title>n-bot training</title>
<style>
 body {{ font: 14px/1.4 system-ui, sans-serif; margin: 2rem; color: #111; }}
 section {{ border: 1px solid #ddd; border-radius: 8px; padding: 1rem 1.5rem; margin-bottom: 1.5rem; }}
 h1 {{ font-size: 1.3rem; }} h2 {{ font-size: 1.1rem; margin-top: 0; }}
 table {{ border-collapse: collapse; min-width: 280px; }}
 th {{ text-align: left; font-weight: 500; color: #555; padding: 2px 12px 2px 0; }}
 td {{ font-variant-numeric: tabular-nums; }}
 .row {{ display: flex; gap: 2.5rem; flex-wrap: wrap; }}
 .spark {{ margin-bottom: .6rem; }} .spark span {{ display: block; color: #555; }}
 .ckpt {{ color: #666; margin-bottom: 0; }}
</style></head>
<body><h1>n-bot training runs</h1>{"".join(blocks)}</body></html>"""


class Handler(BaseHTTPRequestHandler):
    runs_dir = Path("runs")
    refresh = 30

    def do_GET(self) -> None:
        if self.path == "/healthz":
            body, content = b"ok\n", "text/plain"
        elif self.path == "/metrics.json":
            body = json.dumps(collect(self.runs_dir), indent=2).encode()
            content = "application/json"
        elif self.path in ("/", "/index.html"):
            body = render(collect(self.runs_dir), self.refresh).encode()
            content = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:  # keep the journal quiet
        return


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8082)
    p.add_argument("--runs", default="runs")
    p.add_argument("--refresh", type=int, default=30)
    args = p.parse_args()
    Handler.runs_dir = Path(args.runs)
    Handler.refresh = args.refresh
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard on http://{args.host}:{args.port} reading {args.runs}")
    server.serve_forever()


if __name__ == "__main__":
    main()

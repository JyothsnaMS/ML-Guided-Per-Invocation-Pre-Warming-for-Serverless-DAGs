"""Where results go: one new timestamped folder per script run, so nothing is overwritten.

  results/runs/2026-12-13_14-05-22_evaluate/
      evaluation.csv, evaluation_summary.csv, fig_evaluation.png, run_info.json

Scripts that need an earlier result (profiles.csv, orion_delays.json, ...) use the newest
copy under results/runs/, or the older files directly in results/ if no run has made one yet.
"""
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
RUNS = os.path.join(RESULTS, "runs")


def new_run_dir(name):
    """Create and return results/runs/<YYYY-MM-DD_HH-MM-SS>_<name>/ (never an existing folder)."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, f"{stamp}_{name}")
    n = 2
    while True:
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            path = os.path.join(RUNS, f"{stamp}_{name}_{n}")
            n += 1


def latest(filename, include_old=True):
    """Newest results/runs/*/<filename>, else results/<filename> (the pre-timestamp results).
    With include_old=False, returns None instead of falling back to results/<filename>."""
    if os.path.isdir(RUNS):
        for d in sorted(os.listdir(RUNS), reverse=True):
            path = os.path.join(RUNS, d, filename)
            if os.path.isfile(path):
                return path
    return os.path.join(RESULTS, filename) if include_old else None


def write_run_info(run_dir, args=None, inputs=None):
    """Record how this folder's results were made: command, arguments and input files."""
    info = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([os.path.relpath(sys.argv[0], ROOT)] + sys.argv[1:]),
        "args": vars(args) if args is not None else {},
        "inputs": {k: os.path.relpath(v, ROOT) for k, v in (inputs or {}).items() if v},
    }
    with open(os.path.join(run_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)

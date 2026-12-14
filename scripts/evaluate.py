import argparse
import csv
import json
import os
import random
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from local.dag import HOLD_S, run_dag
from local.policies import INIT_CLASSIFY_S, INIT_EXTRACT_S, build_policies, input_paths
from local.results import latest, new_run_dir, write_run_info
from local.runtime import LocalLambda

PRICE_PER_GB_S = 0.0000166667
PRICE_PER_REQUEST = 0.20 / 1_000_000
MEMORY_GB = 1.0

FIELDS = ["run", "policy", "video_seconds", "chunks", "seed", "e2e_ms", "split_ms", "busy_ms",
          "calls", "cold_calls", "warmup_calls", "idle_ms", "wait_ms",
          "billed_ms", "requests", "cost_usd", "occupied_gb_s"]


def make_inputs(runs, seed):
    rng = random.Random(seed)
    return [{"video_seconds": rng.randint(10, 180), "chunks": rng.choice([2, 3, 4]),
             "seed": seed * 100_000 + run} for run in range(runs)]


def measure(run, policy, dag_input, output, e2e_ms):
    n = int(dag_input["chunks"])
    timings = [chunk[stage]["timing"] for chunk in output["chunk_results"]
               for stage in ("extract", "classify")]
    split_ms = output["split"]["timing"]["duration_ms"]
    busy_ms = sum(t["duration_ms"] for t in timings)
    warmup_calls = 0 if policy.plan(dag_input) is None else 2 * n
    init_ms = n * (INIT_EXTRACT_S + INIT_CLASSIFY_S) * 1000
    billed_ms = split_ms + busy_ms + init_ms + warmup_calls * HOLD_S * 1000
    requests = 1 + 2 * n + warmup_calls
    idle_ms = output["warmup_idle_ms"]
    return {
        "run": run,
        "policy": policy.name,
        "video_seconds": dag_input["video_seconds"],
        "chunks": n,
        "seed": dag_input["seed"],
        "e2e_ms": round(e2e_ms),
        "split_ms": split_ms,
        "busy_ms": busy_ms,
        "calls": len(timings),
        "cold_calls": sum(t["cold"] for t in timings),
        "warmup_calls": warmup_calls,
        "idle_ms": round(idle_ms),
        "wait_ms": round(output["warmup_wait_ms"]),
        "billed_ms": round(billed_ms),
        "requests": requests,
        "cost_usd": billed_ms / 1000 * MEMORY_GB * PRICE_PER_GB_S + requests * PRICE_PER_REQUEST,
        "occupied_gb_s": (billed_ms + idle_ms) / 1000 * MEMORY_GB,
    }


def run_all(policies, inputs, out_csv, resume, mode="local"):
    done = set()
    if resume and os.path.exists(out_csv):
        with open(out_csv) as f:
            done = {(int(r["run"]), r["policy"]) for r in csv.DictReader(f)}
        print(f"Resuming: {len(done)} (video, policy) results already saved")

    new_file = not os.path.exists(out_csv)
    if mode == "cloud":
        from cloud.runtime import CloudLambda
        rt = CloudLambda()
    else:
        rt = LocalLambda()
    try:
        with open(out_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            for run, dag_input in enumerate(inputs):
                todo = [p for p in policies if (run, p.name) not in done]
                for policy in todo:
                    rt.reset()
                    output, e2e_ms = run_dag(rt, dict(dag_input), policy)
                    writer.writerow(measure(run, policy, dag_input, output, e2e_ms))
                f.flush()
                if todo:
                    print(f"Finished video {run + 1} of {len(inputs)}", flush=True)
    finally:
        rt.reset()


def load_rows(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in FIELDS:
            if k != "policy":
                r[k] = float(r[k])
    return rows


def p95_diff_ci(rows, policy, baseline="orion", reps=2000, seed=0):
    a = {r["run"]: r["e2e_ms"] for r in rows if r["policy"] == policy}
    b = {r["run"]: r["e2e_ms"] for r in rows if r["policy"] == baseline}
    runs = sorted(set(a) & set(b))
    if not runs or policy == baseline:
        return None
    x = np.array([a[r] for r in runs]) / 1000
    y = np.array([b[r] for r in runs]) / 1000
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(runs), (reps, len(runs)))
    diffs = np.percentile(x[idx], 95, axis=1) - np.percentile(y[idx], 95, axis=1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def summarize(rows, names):
    summary = []
    for name in names:
        mine = [r for r in rows if r["policy"] == name]
        if not mine:
            continue
        e2e = np.array([r["e2e_ms"] for r in mine]) / 1000
        busy = sum(r["busy_ms"] for r in mine)
        idle = sum(r["idle_ms"] for r in mine)
        ci = p95_diff_ci(rows, name)
        summary.append({
            "policy": name,
            "videos": len(mine),
            "p50_s": float(np.percentile(e2e, 50)),
            "p95_s": float(np.percentile(e2e, 95)),
            "mean_s": float(np.mean(e2e)),
            "p95_vs_orion_ci_low_s": ci[0] if ci else "",
            "p95_vs_orion_ci_high_s": ci[1] if ci else "",
            "cold_start_rate": sum(r["cold_calls"] for r in mine) / sum(r["calls"] for r in mine),
            "idle_s_per_video": idle / len(mine) / 1000,
            "wait_s_per_video": sum(r["wait_ms"] for r in mine) / len(mine) / 1000,
            "utilization": busy / (busy + idle),
            "cost_usd_per_1k_runs": 1000 * float(np.mean([r["cost_usd"] for r in mine])),
            "occupied_gb_s_per_run": float(np.mean([r["occupied_gb_s"] for r in mine])),
        })
    return summary


def print_summary(summary):
    print(f"\n{'policy':<11}{'P50 s':>7}{'P95 s':>7}{'P95 vs ORION (95% CI)':>24}{'cold %':>8}"
          f"{'idle s':>8}{'wait s':>8}{'util':>7}{'$/1k':>8}{'GB-s':>7}")
    for s in summary:
        ci = (f"[{s['p95_vs_orion_ci_low_s']:+.2f}, {s['p95_vs_orion_ci_high_s']:+.2f}]"
              if s["p95_vs_orion_ci_low_s"] != "" else "")
        print(f"{s['policy']:<11}{s['p50_s']:>7.2f}{s['p95_s']:>7.2f}{ci:>24}"
              f"{100 * s['cold_start_rate']:>7.0f}%{s['idle_s_per_video']:>8.2f}"
              f"{s['wait_s_per_video']:>8.2f}{s['utilization']:>7.2f}"
              f"{s['cost_usd_per_1k_runs']:>8.3f}{s['occupied_gb_s_per_run']:>7.1f}")
    print("CI: if it contains 0, the P95 gap vs ORION could be noise. "
          "$/1k = Lambda bill per 1,000 runs (idle not billed). "
          "GB-s = memory held per run, incl. idle.")


def draw_chart(summary, path):
    panels = [("p50_s", "P50 total time (s)"), ("p95_s", "P95 total time (s)"),
              ("idle_s_per_video", "Warm containers idle, per video (s)"),
              ("utilization", "Utilization (busy / busy+idle)")]
    names = [s["policy"] for s in summary]
    colors = ["#a0a7b2" if n in ("none", "zero-delay") else "#f28e2b" if n == "orion"
              else "#3a3a3a" if n == "oracle" else "#2c6fbb" for n in names]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        bars = ax.barh(names, [s[key] for s in summary], height=0.6, color=colors)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color="#52514e")
        ax.set_title(title, fontsize=10, loc="left")
        ax.margins(x=0.2)
        ax.xaxis.set_visible(False)
        ax.tick_params(length=0)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def write_summary(summary, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def check_inputs(profiles_csv, orion_json):
    """Warn when ORION's delays, the ML models and Extract's typical time come from different profiles."""
    profiles = os.path.relpath(os.path.abspath(profiles_csv), ROOT)
    info_path = os.path.join(ROOT, "models", "training_info.json")
    trained_on = None
    if os.path.exists(info_path):
        with open(info_path) as f:
            trained_on = json.load(f).get("profiles")
    with open(orion_json) as f:
        orion_source = json.load(f).get("source", "")
    print(f"ML models trained on: {trained_on or 'unknown (no models/training_info.json)'}")
    print(f"ORION delays from:    {orion_source or 'unknown'}")
    if trained_on and trained_on != profiles:
        print(f"WARNING: the ML models were trained on {trained_on}, but --profiles is {profiles}.")
    orion_profiles = orion_source.partition("(")[2].rstrip(")").replace("\\", "/")
    if orion_profiles.startswith("/"):
        orion_profiles = os.path.relpath(orion_profiles, ROOT)
    if orion_source.startswith("our profiles") and orion_profiles != profiles:
        print(f"WARNING: the ORION delays come from {orion_profiles}, but --profiles is {profiles}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--policies", help="comma-separated names to run (default: all)")
    parser.add_argument("--resume", action="store_true",
                        help="continue the newest results/runs/*/evaluation.csv (or --out-dir's), "
                             "skipping results already saved")
    parser.add_argument("--mode", choices=["local", "cloud"], default="local", help="local emulator or the real AWS Lambda functions")
    parser.add_argument("--summary-only", action="store_true",
                        help="re-summarize --eval-csv into a new folder, without running anything")
    parser.add_argument("--eval-csv", help="with --summary-only: the evaluation.csv to summarize "
                        "(default: the newest one in results/)")
    parser.add_argument("--out-dir", help="folder to write to (default: a new results/runs/<timestamp>_evaluate/)")
    parser.add_argument("--profiles", help="profiles.csv to use (default: the newest one in results/)")
    parser.add_argument("--orion-delays", help="orion_delays.json to use (default: the newest one in results/)")
    args = parser.parse_args()

    profiles_csv, orion_json = input_paths(args.profiles, args.orion_delays)
    print(f"Inputs: {os.path.relpath(profiles_csv, ROOT)}, {os.path.relpath(orion_json, ROOT)}")
    check_inputs(profiles_csv, orion_json)
    policies = build_policies(profiles_csv=profiles_csv, orion_json=orion_json)
    if args.policies:
        wanted = [w.strip() for w in args.policies.split(",")]
        policies = [p for p in policies if p.name in wanted]
    names = [p.name for p in policies]

    if args.summary_only:
        out_csv = args.eval_csv or latest("evaluation.csv")
        args.out_dir = args.out_dir or new_run_dir("summary")
        os.makedirs(args.out_dir, exist_ok=True)
        write_run_info(args.out_dir, args, {"evaluation": out_csv})
    elif args.resume:
        if not args.out_dir:
            found = latest("evaluation.csv", include_old=False)
            if not found:
                sys.exit("--resume: no results/runs/*/evaluation.csv to continue; pass --out-dir.")
            args.out_dir = os.path.dirname(found)
        out_csv = os.path.join(args.out_dir, "evaluation.csv")
    else:
        args.out_dir = args.out_dir or new_run_dir("evaluate")
        os.makedirs(args.out_dir, exist_ok=True)
        out_csv = os.path.join(args.out_dir, "evaluation.csv")
        if os.path.exists(out_csv):
            sys.exit(f"{out_csv} already exists. Use --resume to continue it, or leave out --out-dir "
                     "to write to a new timestamped folder.")
        write_run_info(args.out_dir, args, {"profiles": profiles_csv, "orion_delays": orion_json})
    print(f"Results folder: {os.path.relpath(args.out_dir, ROOT)}")
    if not args.summary_only:
        run_all(policies, make_inputs(args.runs, args.seed), out_csv, args.resume, args.mode)

    summary = summarize(load_rows(out_csv), names)
    print_summary(summary)
    write_summary(summary, os.path.join(args.out_dir, "evaluation_summary.csv"))
    chart = os.path.join(args.out_dir, "fig_evaluation.png")
    draw_chart(summary, chart)
    print(f"\nSaved {out_csv}, evaluation_summary.csv and {chart}")


if __name__ == "__main__":
    main()
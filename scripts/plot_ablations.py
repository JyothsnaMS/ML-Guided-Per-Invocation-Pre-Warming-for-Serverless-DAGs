import argparse
import csv
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from local.results import latest, new_run_dir, write_run_info  # noqa: E402

ORANGE = "#f28e2b"
BLUE = "#2c6fbb"
GRAY = "#a0a7b2"
DARK = "#3a3a3a"
INK = "#52514e"

LABELS = {"ml q0.1": "ML τ=0.1", "ml q0.3": "ML τ=0.3", "ml q0.5": "ML τ=0.5",
          "ml q0.7": "ML τ=0.7", "ml q0.9": "ML τ=0.9", "ml mean": "ML mean",
          "orion": "ORION", "zero-delay": "Zero-delay", "oracle": "Oracle"}
OFFSETS = {"ml q0.1": (8, 6), "ml q0.3": (-4, 16), "ml q0.5": (-14, -18), "ml q0.7": (-30, 42),
           "ml q0.9": (8, 6), "ml mean": (10, 4), "orion": (8, 6), "zero-delay": (8, 6),
           "oracle": (10, -16)}


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def tradeoff_chart(summary, path):
    by = {s["policy"]: s for s in summary}
    orion_p95 = float(by["orion"]["p95_s"])
    fig, ax = plt.subplots(figsize=(8, 5))

    taus = [n for n in ["ml q0.1", "ml q0.3", "ml q0.5", "ml q0.7", "ml q0.9"] if n in by]
    xs = [float(by[n]["idle_s_per_video"]) for n in taus]
    ys = [float(by[n]["p95_s"]) for n in taus]
    ax.plot(xs, ys, color=BLUE, linewidth=2, zorder=2)

    points = [(n, BLUE, "o") for n in taus]
    points += [("ml mean", BLUE, "D"), ("orion", ORANGE, "s"),
               ("zero-delay", GRAY, "s"), ("oracle", DARK, "*")]
    for name, color, marker in points:
        if name not in by:
            continue
        s = by[name]
        x, y = float(s["idle_s_per_video"]), float(s["p95_s"])
        size = 14 if marker == "*" else 8
        face = "white" if marker == "D" else color
        ax.plot(x, y, marker=marker, markersize=size, color=color, markerfacecolor=face,
                markeredgewidth=2, linestyle="none", zorder=3)
        if s.get("p95_vs_orion_ci_low_s"):
            low = orion_p95 + float(s["p95_vs_orion_ci_low_s"])
            high = orion_p95 + float(s["p95_vs_orion_ci_high_s"])
            ax.plot([x, x], [low, high], color=color, linewidth=1, alpha=0.5, zorder=1)
        arrow = dict(arrowstyle="-", color="#9a9a9a", lw=0.8) if name == "ml q0.7" else None
        ax.annotate(LABELS[name], (x, y), textcoords="offset points",
                    xytext=OFFSETS.get(name, (8, 6)), fontsize=9, color=INK, arrowprops=arrow)

    ax.set_xlabel("Warm containers idle, per video (s): lower is better")
    ax.set_ylabel("P95 end-to-end latency (s): lower is better")
    ax.set_title("Latency vs waste: τ moves ML along the curve", loc="left", fontsize=11)
    style(ax)
    fig.text(0.01, 0.01, "Vertical lines: 95% CI of each policy's P95 relative to ORION. "
             "No warm-up (P95 " + f"{float(by['none']['p95_s']):.1f} s" + ") is off the chart."
             if "none" in by else "", fontsize=8, color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)


def idle_vs_length_chart(rows, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, color, label in [("orion", ORANGE, "ORION (fixed delay)"),
                               ("ml q0.5", BLUE, "ML τ=0.5 (per-video delay)"),
                               ("oracle", DARK, "Oracle")]:
        mine = [r for r in rows if r["policy"] == name]
        if not mine:
            continue
        x = np.array([float(r["video_seconds"]) for r in mine])
        y = np.array([float(r["idle_ms"]) for r in mine]) / 1000
        ax.scatter(x, y, s=16, color=color, alpha=0.6, label=label, edgecolors="none")
    ax.set_xlabel("Video length (s)")
    ax.set_ylabel("Warm containers idle in this run (s)")
    ax.set_title("ORION's fixed delay wastes more on longer videos", loc="left", fontsize=11)
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def key_numbers(summary):
    by = {s["policy"]: s for s in summary}
    f = lambda name, key: float(by[name][key])
    print("Key numbers for the report")
    if "none" in by and "orion" in by:
        print(f"  Pre-warming (ORION) cuts P95 by {100 * (1 - f('orion', 'p95_s') / f('none', 'p95_s')):.0f}%"
              f" ({f('none', 'p95_s'):.2f} -> {f('orion', 'p95_s'):.2f} s)")
    for name in ["ml q0.1", "ml q0.3", "ml q0.5"]:
        if name in by and "orion" in by:
            print(f"  {name}: idle {f('orion', 'idle_s_per_video'):.2f} -> {f(name, 'idle_s_per_video'):.2f} s"
                  f" ({f('orion', 'idle_s_per_video') / f(name, 'idle_s_per_video'):.1f}x less),"
                  f" utilization {f('orion', 'utilization'):.2f} -> {f(name, 'utilization'):.2f},"
                  f" memory held {100 * (1 - f(name, 'occupied_gb_s_per_run') / f('orion', 'occupied_gb_s_per_run')):.0f}% less,"
                  f" P95 change vs ORION 95% CI [{f(name, 'p95_vs_orion_ci_low_s'):+.2f}, {f(name, 'p95_vs_orion_ci_high_s'):+.2f}] s")
    if "oracle" in by:
        print(f"  Oracle: P95 {f('oracle', 'p95_s'):.2f} s, utilization {f('oracle', 'utilization'):.2f}")
    if "none" in by and "orion" in by:
        print(f"  Lambda bill per 1k runs: none ${f('none', 'cost_usd_per_1k_runs'):.3f},"
              f" any warm-up policy ${f('orion', 'cost_usd_per_1k_runs'):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", help="folder with evaluation_summary.csv "
                        "(default: the newest one in results/)")
    parser.add_argument("--out-dir", help="default: a new results/runs/<timestamp>_plots/ folder")
    args = parser.parse_args()
    args.results = args.results or os.path.dirname(latest("evaluation_summary.csv"))
    args.out_dir = args.out_dir or new_run_dir("plots")
    os.makedirs(args.out_dir, exist_ok=True)
    write_run_info(args.out_dir, args, {"evaluation": args.results})
    print(f"Input: {os.path.relpath(args.results, ROOT)}")

    summary = read_csv(os.path.join(args.results, "evaluation_summary.csv"))
    tradeoff_chart(summary, os.path.join(args.out_dir, "fig_tradeoff.png"))
    rows_path = os.path.join(args.results, "evaluation.csv")
    info_path = os.path.join(args.results, "run_info.json")
    if not os.path.exists(rows_path) and os.path.exists(info_path):
        # a --summary-only folder: the per-video rows are in the evaluation it summarized
        with open(info_path) as f:
            rows_path = os.path.join(ROOT, json.load(f).get("inputs", {}).get("evaluation", ""))
    if os.path.isfile(rows_path):
        idle_vs_length_chart(read_csv(rows_path), os.path.join(args.out_dir, "fig_idle_vs_length.png"))
    key_numbers(summary)
    print(f"\nSaved fig_tradeoff.png and fig_idle_vs_length.png in {args.out_dir}")


if __name__ == "__main__":
    main()
"""
Read results/all_results.csv and draw the graphs for the report.

Usage:
    py plot_results.py
    py plot_results.py --csv ..\\results\\all_results.csv --out ..\\results\\graphs
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MODEL_COLOR = {"sequential": COLORS[0], "openmp": COLORS[1], "cuda": COLORS[2], "mpi": COLORS[3]}

BEST = {"openmp": "static", "mpi": "interleaved", "cuda": "2d"}
NAMES = {
    "sequential": "Sequential", "openmp": "OpenMP", "mpi": "MPI", "cuda": "CUDA",
    "seq": "Sequential", "spmd": "SPMD", "static": "Static", "static1": "Static,1",
    "sectioned": "Sectioned", "interleaved": "Interleaved",
    "row": "Row per thread", "2d": "2D grid", "shared": "2D shared memory",
}
WORKER_LABEL = {"openmp": "Number of Threads", "mpi": "Number of Processes", "cuda": "Block Size (b x b)"}


def nice_size(num_bytes, _pos=None):
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1000 or unit == "GB":
            return f"{num_bytes:.0f} {unit}" if num_bytes >= 10 or unit == "B" else f"{num_bytes:.1f} {unit}"
        num_bytes /= 1000


def load(path):
    latest = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] == "ERROR":
                continue
            key = (row["dataset"], row["test"], row["model"], row["method"], row["workers"])
            latest[key] = row

    rows = list(latest.values())
    for row in rows:
        row["n"] = int(row["n"])
        row["bytes"] = int(row["bytes"])
        row["workers"] = int(row["workers"])
        row["time"] = float(row["time"])
        row["speedup"] = float(row["speedup"]) if row["speedup"] else None
        row["efficiency"] = float(row["efficiency"]) if row["efficiency"] else None
        row["kernel_time"] = float(row["kernel_time"]) if row["kernel_time"] else None
    return rows



def series(rows, test, model, method, value, workers=None):
    default_workers = {
        "sequential": 1,
        "openmp": 8,
        "mpi": 8,
        "cuda": 16
    }

    if test == "size" and workers is None:
        workers = default_workers.get(model)

    baseline = {
        r["dataset"]: r["time"]
        for r in rows
        if r["test"] == "size"
        and r["model"] == "sequential"
    }

    points = []

    for r in rows:
        if r["test"] != test:
            continue
        if r["model"] != model or r["method"] != method:
            continue
        if workers is not None and r["workers"] != workers:
            continue

        y = r[value]

        if test == "size" and value == "speedup":
            y = baseline[r["dataset"]] / r["time"]

        if y is not None:
            points.append((r["bytes"], y))

    points.sort()

    return [p[0] for p in points], [p[1] for p in points]



def size_axis(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(nice_size))
    ax.set_xlabel("Dataset Size")
    ax.grid(True, which="major", color="#e6e6e6")


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=200)
    plt.close(fig)
    print("saved", name)


def plot_time_vs_size(rows, out):
    fig, ax = plt.subplots(figsize=(10, 6))
    x, y = series(rows, "size", "sequential", "seq", "time")
    ax.plot(x, y, marker="o", markersize=3, color=MODEL_COLOR["sequential"], label="Sequential")
    for model in ["openmp", "mpi", "cuda"]:
        x, y = series(rows, "size", model, BEST[model], "time")
        ax.plot(x, y, marker="o", markersize=3, color=MODEL_COLOR[model],
                label=f"{NAMES[model]} {NAMES[BEST[model]]}")
    size_axis(ax)
    ax.set_yscale("log")
    ax.set_ylabel("Execution Time (s, log scale)")
    ax.set_title("Execution Time by Dataset Size")
    ax.legend()
    save(fig, out, "fig_time_vs_size.png")


def plot_speedup_vs_size(rows, out):
    fig, ax = plt.subplots(figsize=(10, 6))
    for model in ["openmp", "mpi", "cuda"]:
        x, y = series(rows, "size", model, BEST[model], "speedup")
        ax.plot(x, y, marker="o", markersize=3, color=MODEL_COLOR[model],
                label=f"{NAMES[model]} {NAMES[BEST[model]]}")
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1, label="Sequential (speedup = 1)")
    size_axis(ax)
    ax.set_ylabel("Speedup")
    ax.set_title("Speedup over Sequential by Dataset Size")
    ax.legend()
    save(fig, out, "fig_speedup_vs_size.png")


def plot_versions_vs_size(rows, out, model, versions):
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, method in enumerate(versions):
        x, y = series(rows, "size", model, method, "speedup")
        ax.plot(x, y, marker="o", markersize=3, color=COLORS[i], label=NAMES[method])
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1)
    size_axis(ax)
    ax.set_ylabel("Speedup")
    ax.set_title(f"{NAMES[model]} Versions: Speedup by Dataset Size")
    ax.legend()
    save(fig, out, f"fig_{model}_versions.png")


def plot_scaling(rows, out, model, versions, value):
    sizes = sorted({r["bytes"] for r in rows if r["test"] == "scaling" and r["model"] == model})
    if not sizes:
        return
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4.5), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        for i, method in enumerate(versions):
            pts = sorted((r["workers"], r[value]) for r in rows
                         if r["test"] == "scaling" and r["model"] == model and r["method"] == method
                         and r["bytes"] == size and r[value] is not None)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=COLORS[i], label=NAMES[method])
        workers = sorted({r["workers"] for r in rows if r["test"] == "scaling" and r["model"] == model})
        ax.set_xscale("log", base=2)
        ax.set_xticks(workers)
        ax.set_xticklabels([str(w) for w in workers])
        ax.set_xlabel(WORKER_LABEL[model])
        ax.set_ylabel(value.capitalize())
        ax.set_title(f"Dataset size {nice_size(size)}")
        ax.grid(True, color="#e6e6e6")
        ax.legend()
    fig.suptitle(f"{NAMES[model]} {value.capitalize()} by {WORKER_LABEL[model]}")
    save(fig, out, f"fig_{model}_{value}_scaling.png")


def plot_cuda_transfer(rows, out):
    pts = sorted((r["bytes"], (r["time"] - r["kernel_time"]) / r["time"] * 100) for r in rows
                 if r["test"] == "size" and r["model"] == "cuda" and r["method"] == BEST["cuda"]
                 and r["kernel_time"] is not None and r["time"] > 0)
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", markersize=3, color=MODEL_COLOR["cuda"])
    size_axis(ax)
    ax.set_ylabel("Transfer Time (% of total)")
    ax.set_title("CUDA: Share of Time Spent Copying Data between CPU and GPU")
    save(fig, out, "fig_cuda_transfer.png")


def print_fastest(rows):
    best = defaultdict(lambda: (None, float("inf")))
    for r in rows:
        if r["test"] == "size" and (r["model"] == "sequential" or r["method"] == BEST.get(r["model"])):
            if r["time"] < best[r["bytes"]][1]:
                best[r["bytes"]] = (r["model"], r["time"])

    print("\nFastest model for each dataset size:")
    previous = None
    for size in sorted(best):
        model = best[size][0]
        if model != previous:
            print(f"  from {nice_size(size):>8}: {NAMES[model]}")
            previous = model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join(ROOT, "results", "all_results.csv"))
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "graphs"))
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = load(args.csv)
    print(f"{len(rows)} results loaded")

    plot_time_vs_size(rows, args.out)
    plot_speedup_vs_size(rows, args.out)
    plot_versions_vs_size(rows, args.out, "openmp", ["spmd", "static", "static1"])
    plot_versions_vs_size(rows, args.out, "mpi", ["sectioned", "interleaved"])
    plot_versions_vs_size(rows, args.out, "cuda", ["row", "2d", "shared"])
    for value in ["speedup", "efficiency"]:
        plot_scaling(rows, args.out, "openmp", ["spmd", "static", "static1"], value)
        plot_scaling(rows, args.out, "mpi", ["sectioned", "interleaved"], value)
    plot_scaling(rows, args.out, "cuda", ["row", "2d", "shared"], "speedup")
    plot_cuda_transfer(rows, args.out)
    print_fastest(rows)


if __name__ == "__main__":
    main()

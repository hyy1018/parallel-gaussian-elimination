"""
Download every dataset from the GitHub release, then run Sequential, OpenMP, MPI and CUDA
on it and save the results to one CSV file.

The datasets are 100 public matrices from the SuiteSparse Matrix Collection
(https://sparse.tamu.edu), listed in scripts/datasets.csv. They are stored as Matrix Market
files (.mtx.gz) in the "datasets" release of this GitHub repository. For each dataset the script
    1. downloads <group>_<name>.mtx.gz from the release (skipped if it is already downloaded)
    2. converts it to the dense binary file read by the programs (b = A * x, x[i] = 1 + i % 10)
    3. feeds the file to every program, one test at a time

Each program is called once per test and prints one line:
    RESULT,<time>,<max_error>,<residual>[,<kernel_time>]

    openmp.exe <dataset> <seq|spmd|static|static1> <threads> <runs>
    mpiexec -n <processes> mpi.exe <dataset> <sectioned|interleaved> <runs>
    cuda.exe <dataset> <row|2d|shared> <block> <runs>

Two tests:
    size     every dataset, each version with its default setting
             (OpenMP 8 threads, MPI 8 processes, CUDA 16 x 16 block)
    scaling  datasets closest to 1 MB, 100 MB and 1 GB,
             OpenMP / MPI with 1, 2, 4, 8, 16 and CUDA with 8, 16, 32 block sizes

Finished tests are kept in the CSV, so the script can be stopped and started again.

Usage:
    py run_experiments.py --data D:\\gaussian_public
    py run_experiments.py --data D:\\gaussian_public --max-n 512    (quick check)
"""

import argparse
import csv
import gzip
import os
import subprocess
import time
import urllib.request

from mtx import read_mtx, make_system, write_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIST_FILE = os.path.join(ROOT, "scripts", "datasets.csv")
RELEASE_URL = "https://github.com/hyy1018/parallel-gaussian-elimination/releases/download/datasets/"

OPENMP_EXE = os.path.join(ROOT, "openmp", "x64", "Release", "openmp.exe")
MPI_EXE = os.path.join(ROOT, "mpi", "x64", "Release", "mpi.exe")
CUDA_EXE = os.path.join(ROOT, "cuda", "x64", "Release", "cuda.exe")
MPIEXEC = os.path.join(os.environ.get("MSMPI_BIN", ""), "mpiexec.exe")

OPENMP_VERSIONS = ["spmd", "static", "static1"]
MPI_VERSIONS = ["sectioned", "interleaved"]
CUDA_VERSIONS = ["row", "2d", "shared"]

DEFAULT_THREADS = 8
DEFAULT_PROCESSES = 8
DEFAULT_BLOCK = 16

THREAD_COUNTS = [1, 2, 4, 8, 16]
PROCESS_COUNTS = [1, 2, 4, 8, 16]
BLOCK_SIZES = [8, 16, 32]
SCALING_TARGETS = [1e6, 100e6, 1e9]     # bytes

TOLERANCE = 1e-6

FIELDS = ["dataset", "n", "bytes", "test", "model", "method", "workers", "runs",
          "time", "kernel_time", "seq_time", "speedup", "efficiency",
          "max_error", "residual", "status"]


def dataset_bytes(n):
    return n * (n + 1) * 8


def runs_for(n):
    if n <= 512:
        return 10
    if n <= 4096:
        return 3
    return 1


def read_list(max_n):
    datasets = []
    with open(LIST_FILE, newline="") as f:
        for row in csv.DictReader(f):
            n = int(row["n"])
            if n <= max_n:
                datasets.append((row["file"][:-len(".mtx.gz")], row["file"], n))
    return datasets


def prepare_dataset(folder, file_name):
    """Download the .mtx.gz file from the GitHub release and convert it to a .bin file."""
    mtx_path = os.path.join(folder, "mtx", file_name)
    bin_path = os.path.join(folder, "bin", file_name[:-len(".mtx.gz")] + ".bin")
    if os.path.exists(bin_path):
        return bin_path

    if not os.path.exists(mtx_path):
        os.makedirs(os.path.dirname(mtx_path), exist_ok=True)
        print(f"   downloading {file_name}")
        urllib.request.urlretrieve(RELEASE_URL + file_name, mtx_path + ".part")
        os.replace(mtx_path + ".part", mtx_path)

    os.makedirs(os.path.dirname(bin_path), exist_ok=True)
    with gzip.open(mtx_path, "rt", encoding="ascii", errors="replace") as f:
        n, A = read_mtx(f)
    Ab, x_true = make_system(A)
    write_dataset(bin_path + ".part", Ab, x_true)
    os.replace(bin_path + ".part", bin_path)
    return bin_path


def pick_scaling(datasets):
    picked = []
    for target in SCALING_TARGETS:
        best = min(datasets, key=lambda d: abs(dataset_bytes(d[2]) - target))
        if best not in picked:
            picked.append(best)
    return picked


def build_command(model, path, method, workers, runs):
    if model in ("sequential", "openmp"):
        return [OPENMP_EXE, path, method, str(workers), str(runs)]
    if model == "mpi":
        return [MPIEXEC, "-n", str(workers), MPI_EXE, path, method, str(runs)]
    return [CUDA_EXE, path, method, str(workers), str(runs)]


def run_program(command):
    output = subprocess.run(command, capture_output=True, text=True).stdout
    for line in output.splitlines():
        if line.startswith("RESULT,"):
            values = [float(v) for v in line.strip().split(",")[1:]]
            kernel_time = values[3] if len(values) > 3 else ""
            return values[0], kernel_time, values[1], values[2]
    raise RuntimeError(output.strip()[-300:] or "no output")


def load_done(out_path):
    done = {}
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                if row["status"] == "ERROR":      # try again next time
                    continue
                key = (row["dataset"], row["test"], row["model"], row["method"], row["workers"])
                done[key] = row
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"D:\gaussian_public", help="folder for the downloaded datasets")
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "all_results.csv"))
    parser.add_argument("--max-n", type=int, default=10**9, help="skip datasets larger than this n")
    args = parser.parse_args()

    datasets = read_list(args.max_n)

    tasks = []
    for name, file_name, n in datasets:
        tasks.append((name, file_name, n, "size", "sequential", "seq", 1))
        for v in OPENMP_VERSIONS:
            tasks.append((name, file_name, n, "size", "openmp", v, DEFAULT_THREADS))
        for v in MPI_VERSIONS:
            tasks.append((name, file_name, n, "size", "mpi", v, DEFAULT_PROCESSES))
        for v in CUDA_VERSIONS:
            tasks.append((name, file_name, n, "size", "cuda", v, DEFAULT_BLOCK))

    for name, file_name, n in pick_scaling(datasets):
        for v in OPENMP_VERSIONS:
            for t in THREAD_COUNTS:
                tasks.append((name, file_name, n, "scaling", "openmp", v, t))
        for v in MPI_VERSIONS:
            for p in PROCESS_COUNTS:
                tasks.append((name, file_name, n, "scaling", "mpi", v, p))
        for v in CUDA_VERSIONS:
            for b in BLOCK_SIZES:
                tasks.append((name, file_name, n, "scaling", "cuda", v, b))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = load_done(args.out)
    seq_time = {row["dataset"]: float(row["time"]) for row in done.values()
                if row["model"] == "sequential" and row["status"] == "PASS"}

    new_file = not os.path.exists(args.out)
    f = open(args.out, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    start = time.time()
    for i, (name, file_name, n, test, model, method, workers) in enumerate(tasks, start=1):
        label = f"[{i}/{len(tasks)}] n = {n:5d}  {test:7s} {model:10s} {method:11s} {workers:2d}"
        if (name, test, model, method, str(workers)) in done:
            continue

        runs = runs_for(n)
        row = {"dataset": name, "n": n, "bytes": dataset_bytes(n), "test": test, "model": model,
               "method": method, "workers": workers, "runs": runs}
        try:
            path = prepare_dataset(args.data, file_name)
            t, kernel_time, max_error, res = run_program(build_command(model, path, method, workers, runs))
            row.update(time=f"{t:.6e}", kernel_time=kernel_time, max_error=f"{max_error:.3e}",
                       residual=f"{res:.3e}", status="PASS" if max_error < TOLERANCE else "FAIL")

            if model == "sequential":
                seq_time[name] = t
            if name in seq_time:
                speedup = seq_time[name] / t
                row["seq_time"] = f"{seq_time[name]:.6e}"
                row["speedup"] = f"{speedup:.4f}"
                if model in ("openmp", "mpi"):
                    row["efficiency"] = f"{speedup / workers:.4f}"
            print(f"{label}  {t:12.6e} s  {row['status']}")
        except Exception as e:
            row["status"] = "ERROR"
            print(f"{label}  ERROR: {e}")

        writer.writerow(row)
        f.flush()

    f.close()
    print(f"Finished in {(time.time() - start) / 60:.1f} minutes. Results: {args.out}")


if __name__ == "__main__":
    main()

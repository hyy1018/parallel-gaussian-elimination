"""
Choose 100 public matrices from the SuiteSparse Matrix Collection (https://sparse.tamu.edu)
to use as the datasets. This script only needs to be run once, by the person who prepares
the GitHub release. Everybody else uses run_experiments.py, which downloads the chosen
matrices from the GitHub release.

Steps:
    1. read the list of all matrices in the collection (ssstats.csv)
    2. keep square, real matrices with 4 <= n <= 11600
       (the dense augmented matrix [A | b] then takes from about 160 bytes to about 1.07 GB)
    3. pick 100 sizes spread evenly on a log scale, and for each size the closest matrix
    4. download the matrix, solve it once with numpy, and keep it only if the answer is
       accurate (max error below 1e-9), so that singular or badly conditioned matrices are skipped
    5. save the chosen matrices as <group>_<name>.mtx.gz and write scripts/datasets.csv

Usage:
    py select_datasets.py --dir D:\\gaussian_public\\mtx
"""

import argparse
import csv
import gzip
import io
import math
import os
import tarfile
import urllib.request

import numpy as np

from mtx import read_mtx, make_system

SSSTATS_URL = "https://sparse.tamu.edu/files/ssstats.csv"
MATRIX_URL = "https://sparse.tamu.edu/MM/{group}/{name}.tar.gz"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIST_FILE = os.path.join(ROOT, "scripts", "datasets.csv")

NUM_DATASETS = 100
MIN_N = 4
MAX_N = 11600
MAX_NNZ = 5_000_000
CHECK_TOLERANCE = 1e-9


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "gaussian-elimination-assignment"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def read_candidates(folder):
    path = os.path.join(folder, "ssstats.csv")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(download(SSSTATS_URL))

    candidates = []
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()[2:]       # first two lines: count and date
    for row in csv.reader(lines):
        group, name = row[0], row[1]
        nrows, ncols, nnz = int(row[2]), int(row[3]), int(row[4])
        is_real = row[5] == "1"
        if nrows == ncols and is_real and MIN_N <= nrows <= MAX_N and nnz <= MAX_NNZ:
            candidates.append({"group": group, "name": name, "n": nrows, "nnz": nnz,
                               "spd": row[8] == "1", "kind": row[11]})
    return candidates


def fetch_matrix(group, name):
    data = download(MATRIX_URL.format(group=group, name=name))
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            # the main matrix is <name>/<name>.mtx (other files are extra vectors)
            if member.isfile() and os.path.basename(member.name) == name + ".mtx":
                return tar.extractfile(member).read()
    return None


def check(mtx_text):
    n, A = read_mtx(io.StringIO(mtx_text))
    Ab, x_true = make_system(A)
    with np.errstate(all="ignore"):
        try:
            x = np.linalg.solve(Ab[:, :n], Ab[:, n])
        except np.linalg.LinAlgError:
            return n, math.inf
    error = np.max(np.abs(x - x_true))
    return n, (error if np.isfinite(error) else math.inf)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=r"D:\gaussian_public\mtx")
    args = parser.parse_args()
    os.makedirs(args.dir, exist_ok=True)

    candidates = read_candidates(args.dir)
    print(f"{len(candidates)} square real matrices with {MIN_N} <= n <= {MAX_N}")

    targets = np.geomspace(MIN_N, MAX_N, NUM_DATASETS)
    used = set()
    rejected = set()
    chosen = []

    for i, target in enumerate(targets, 1):
        # closest size first; at the same distance prefer symmetric positive definite matrices
        order = sorted((c for c in candidates
                        if (c["group"], c["name"]) not in used | rejected),
                       key=lambda c: (abs(math.log(c["n"] / target)), not c["spd"], c["nnz"]))
        for c in order:
            key = (c["group"], c["name"])
            try:
                raw = fetch_matrix(*key)
            except Exception as e:
                print(f"   download failed {key}: {e}")
                rejected.add(key)
                continue
            if raw is None:
                rejected.add(key)
                continue
            text = raw.decode("ascii", errors="replace")
            if "complex" in text.split("\n", 1)[0]:
                rejected.add(key)
                continue
            n, error = check(text)
            if error >= CHECK_TOLERANCE:
                print(f"   skip {c['group']}/{c['name']} (n = {n}): error {error:.1e}")
                rejected.add(key)
                continue

            file_name = f"{c['group']}_{c['name']}.mtx.gz"
            with gzip.open(os.path.join(args.dir, file_name), "wb") as f:
                f.write(raw)
            used.add(key)
            chosen.append({**c, "file": file_name, "error": error})
            print(f"[{i:3}/{NUM_DATASETS}] target n = {target:7.0f}  ->  {c['group']}/{c['name']} "
                  f"(n = {n}, nnz = {c['nnz']}, error {error:.1e})")
            break

    chosen.sort(key=lambda c: (c["n"], c["name"]))
    with open(LIST_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "group", "name", "n", "nnz", "spd", "kind", "file", "dense_bytes"])
        for i, c in enumerate(chosen, 1):
            writer.writerow([i, c["group"], c["name"], c["n"], c["nnz"], int(c["spd"]), c["kind"],
                             c["file"], c["n"] * (c["n"] + 1) * 8])
    print(f"\n{len(chosen)} matrices saved in {args.dir}, list written to {LIST_FILE}")


if __name__ == "__main__":
    main()

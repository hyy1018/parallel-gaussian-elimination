"""
Generate 100 datasets (systems of linear equations Ax = b) for the experiments.

Each dataset is a binary file:
    int32            n
    double[n*(n+1)]  augmented matrix [A | b], row by row
    double[n]        exact solution x_true

Dataset size (matrix only) = n * (n + 1) * 8 bytes,
from 160 bytes (n = 4) up to about 1.07 GB (n = 11584).

Usage:
    py generate_datasets.py --dir D:\\gaussian_datasets
"""

import argparse
import os
import struct

import numpy as np

ROWS_PER_BLOCK = 256     # write big matrices in pieces to save memory


def make_sizes():
    sizes = [4, 8]                                   # hundreds of bytes
    sizes += list(range(16, 385, 16))                # 24 small sizes, step 16
    big = np.geomspace(384, 11584, 75)[1:]           # 74 sizes, evenly spaced on log scale
    sizes += [int(round(v / 16)) * 16 for v in big]  # multiple of 16 so MPI can split rows evenly

    assert len(sizes) == 100 and len(set(sizes)) == 100
    return sizes


def dataset_bytes(n):
    return n * (n + 1) * 8


def nice_size(num_bytes):
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1000 or unit == "GB":
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{num_bytes} B"
        num_bytes /= 1000


def write_dataset(path, n, seed):
    rng = np.random.default_rng(seed)
    x_true = 1.0 + (np.arange(n) % 10)

    with open(path, "wb") as f:
        f.write(struct.pack("<i", n))

        for start in range(0, n, ROWS_PER_BLOCK):
            rows = min(ROWS_PER_BLOCK, n - start)
            A = rng.uniform(-10.0, 10.0, size=(rows, n))
            b = A @ x_true
            f.write(np.column_stack((A, b)).astype("<f8").tobytes())

        f.write(x_true.astype("<f8").tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="datasets", help="folder to save the datasets")
    args = parser.parse_args()

    os.makedirs(args.dir, exist_ok=True)
    sizes = make_sizes()
    total = sum(dataset_bytes(n) for n in sizes)
    print(f"Generating {len(sizes)} datasets, total {nice_size(total)} -> {args.dir}")

    for i, n in enumerate(sizes, start=1):
        path = os.path.join(args.dir, f"data_{i:03d}_n{n}.bin")
        expected = 4 + dataset_bytes(n) + n * 8

        if os.path.exists(path) and os.path.getsize(path) == expected:
            print(f"[{i:3d}/100] n = {n:5d}  {nice_size(dataset_bytes(n)):>10}  (already exists)")
            continue

        write_dataset(path, n, seed=i)
        print(f"[{i:3d}/100] n = {n:5d}  {nice_size(dataset_bytes(n)):>10}  saved")

    print("Done.")


if __name__ == "__main__":
    main()

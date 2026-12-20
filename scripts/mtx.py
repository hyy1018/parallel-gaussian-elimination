"""
Read a Matrix Market (.mtx) file and turn it into the dense system used by the programs.

The SuiteSparse matrices only give A. The right-hand side is made from a known answer,
x[i] = 1 + (i % 10) and b = A * x, so every result can be checked against x.

Dataset file read by openmp.exe, mpi.exe and cuda.exe (binary, little endian):
    int32       n
    float64     n x (n + 1) augmented matrix [A | b], row by row
    float64     n exact answer x
"""

import numpy as np


def read_mtx(f):
    header = f.readline().lower().split()
    if len(header) < 5 or header[0] != "%%matrixmarket" or header[2] != "coordinate":
        raise ValueError("only Matrix Market coordinate files are supported")
    field, symmetry = header[3], header[4]
    if field == "complex":
        raise ValueError("complex matrices are not supported")

    line = f.readline()
    while line.startswith("%") or not line.strip():
        line = f.readline()
    nrows, ncols, nnz = (int(v) for v in line.split())
    if nrows != ncols:
        raise ValueError("matrix is not square")
    n = nrows

    values = np.array(f.read().split(), dtype=np.float64)
    if field == "pattern":
        entries = values.reshape(nnz, 2)
        rows, cols, vals = entries[:, 0], entries[:, 1], np.ones(nnz)
    else:
        entries = values.reshape(nnz, 3)
        rows, cols, vals = entries[:, 0], entries[:, 1], entries[:, 2]
    rows = rows.astype(np.int64) - 1
    cols = cols.astype(np.int64) - 1

    A = np.zeros((n, n), dtype=np.float64)
    np.add.at(A, (rows, cols), vals)
    if symmetry in ("symmetric", "skew-symmetric", "hermitian"):
        off = rows != cols
        sign = -1.0 if symmetry == "skew-symmetric" else 1.0
        np.add.at(A, (cols[off], rows[off]), sign * vals[off])
    return n, A


def make_system(A):
    n = A.shape[0]
    x_true = 1.0 + (np.arange(n) % 10)
    Ab = np.empty((n, n + 1), dtype=np.float64)
    Ab[:, :n] = A
    Ab[:, n] = A @ x_true
    return Ab, x_true


def write_dataset(path, Ab, x_true):
    with open(path, "wb") as f:
        np.array([Ab.shape[0]], dtype=np.int32).tofile(f)
        Ab.tofile(f)
        x_true.astype(np.float64).tofile(f)

# Parallel Gaussian Elimination (OpenMP, MPI and CUDA)

AMCS2103 Parallel and Distributed Computing, TAR UMT, Group 7 (DCS).

The program solves a system of linear equations **Ax = b** with Gaussian elimination and partial pivoting. It runs a sequential version first as the baseline, then a parallel version, and compares them on execution time, speedup and efficiency. The same algorithm is parallelised in three ways:

| Folder | Model | Versions compared |
|---|---|---|
| `openmp/` | Shared memory (CPU threads) | SPMD (tid stride), `omp for schedule(static)`, `omp for schedule(static,1)` |
| `mpi/` | Distributed memory (processes) | Sectioned (block rows), Interleaved (cyclic rows) |
| `cuda/` | GPU | Row per thread, 2D grid, 2D grid with shared memory |

## Test data and checking

Each program generates an n x n system with a fixed random seed (`mt19937(100)`), so every run uses the same matrices. The values of A are between -10 and 10, and the true answer is set to `x[i] = 1 + (i % 10)`, then `b = A * x`. Because the answer is known, every result is checked with:

- the maximum difference from the sequential answer, and
- the residual `max |Ax - b|`.

A result is marked PASS when the difference is below `1e-6`.

Matrix sizes tested: 256, 512, 1024, 2048 and 4096. Each time is the average of 3 runs.

## Requirements

- Windows with Visual Studio 2022 (Desktop development with C++)
- OpenMP: nothing extra, OpenMP support is turned on in the project
- MPI: [Microsoft MPI (MS-MPI)](https://learn.microsoft.com/message-passing-interface/microsoft-mpi), both the runtime and the SDK. The project reads the `MSMPI_INC` and `MSMPI_LIB64` environment variables set by the installer
- CUDA: an NVIDIA GPU and the CUDA Toolkit (the project uses the CUDA 13.5 build customisation; change the version in `cuda.vcxproj` if a different toolkit is installed)

## How to build and run

Open the `.sln` file in each folder and build in **Release | x64**.

**OpenMP**

```
openmp\x64\Release\openmp.exe
```

**MPI**

```
cd mpi
mpiexec -n 8 x64\Release\mpi.exe
```

`run_mpi.bat` runs the program with 1, 2, 4, 8 and 16 processes for the scalability test.

**CUDA**

```
cuda\x64\Release\cuda.exe
```

Each program shows a menu. Choose option 1 to start. It runs:

1. a small 4 x 4 example that prints the matrix before and after elimination and the answer,
2. the size test (256 to 4096),
3. the scalability test at n = 2048 (threads for OpenMP, block sizes for CUDA, process counts through `run_mpi.bat` for MPI),

then prints a summary. The times are also saved to `results_openmp.csv`, `results_mpi.csv` or `results_cuda.csv`.

## Results (speedup over sequential)

| n | OpenMP static (16 threads) | MPI interleaved (8 processes) | CUDA 2D grid (16 x 16) |
|---|---|---|---|
| 256 | 0.383 | 0.549 | 0.264 |
| 512 | 1.158 | 1.564 | 0.901 |
| 1024 | 2.245 | 2.495 | 1.665 |
| 2048 | 4.982 | 4.346 | 3.872 |
| 4096 | 2.053 | 2.018 | 5.424 |

Best scalability results at n = 2048: OpenMP static with 8 threads 5.160x, MPI interleaved with 8 processes 4.238x, CUDA 2D grid with 16 x 16 blocks 3.769x.

For small matrices the parallel versions are slower than sequential because the cost of creating threads, sending messages or launching kernels is larger than the work. At n = 4096 the matrix no longer fits in the CPU cache, so OpenMP and MPI drop, while CUDA keeps improving and becomes the fastest.

All results gave PASS.

## Files

| File | Purpose |
|---|---|
| `openmp/openmp.cpp` | Sequential baseline, three OpenMP versions, tests and summary |
| `mpi/mpi.cpp` | Sequential baseline, sectioned and interleaved MPI versions, tests and summary |
| `mpi/run_mpi.bat` | Runs the MPI program with 1 to 16 processes |
| `cuda/cuda.cpp` | Sequential baseline, menu, tests and summary for CUDA |
| `cuda/cuda_kernel.cu` | CUDA kernels: pivot search, row swap, three elimination kernels, back substitution |
| `cuda/cuda_kernel.cuh` | Declarations shared by `cuda.cpp` and `cuda_kernel.cu` |

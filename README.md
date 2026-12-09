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
- Experiments and graphs: Python 3 with numpy and matplotlib (`py -m pip install -r requirements.txt`)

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

## Experiments with 100 datasets

The `scripts` folder runs all four versions on 100 datasets automatically and draws the graphs. It needs Python 3 and two packages:

```
py -m pip install -r requirements.txt
```

**1. Generate the datasets** (100 files, n = 4 to 11584, from 160 bytes to 1.07 GB, about 12.2 GB in total)

```
py scripts\generate_datasets.py --dir D:\gaussian_datasets
```

Each file holds n, the augmented matrix [A | b] and the exact answer x. The size of a dataset is n x (n + 1) x 8 bytes.

**2. Run the experiments** (build the three projects in Release | x64 first)

```
py scripts\run_experiments.py --data D:\gaussian_datasets
```

- Size test: every dataset with Sequential, the three OpenMP versions (8 threads), the two MPI versions (8 processes) and the three CUDA versions (16 x 16 block)
- Scaling test: the datasets closest to 1 MB, 100 MB and 1 GB with 1 to 16 threads or processes and 8 x 8 to 32 x 32 CUDA blocks

All results go to `results\all_results.csv`. If the script is stopped, running it again continues from where it stopped. Add `--max-n 512` for a quick check with the small datasets only.

**3. Draw the graphs**

```
py scripts\plot_results.py
```

The PNG files are saved in `results\graphs`.

The script calls each program with the dataset as a command-line argument, for example:

```
openmp\x64\Release\openmp.exe D:\gaussian_datasets\data_042_n800.bin static 8 3
mpiexec -n 8 mpi\x64\Release\mpi.exe D:\gaussian_datasets\data_042_n800.bin interleaved 3
cuda\x64\Release\cuda.exe D:\gaussian_datasets\data_042_n800.bin 2d 16 3
```

Without arguments the programs show the menu as before.

## Results (100 datasets)

Tested on one computer with an Intel Core i5-14450HX (10 cores, 20 MB cache) and an NVIDIA RTX 4050 Laptop GPU. All 1,002 tests gave PASS. The full results are in `results/all_results.csv` and the graphs in `results/graphs`.

Speedup over sequential for 13 of the 100 datasets:

| Dataset size | n | Sequential time (s) | OpenMP static (8 threads) | MPI interleaved (8 processes) | CUDA 2D grid (16 x 16) |
|---|---|---|---|---|---|
| 160 B | 4 | 1.400e-07 | 0.0015 | 0.0028 | 0.0014 |
| 576 B | 8 | 3.300e-07 | 0.0022 | 0.0030 | 0.0020 |
| 8.45 KB | 32 | 4.180e-06 | 0.0144 | 0.0107 | 0.0086 |
| 101 KB | 112 | 1.696e-04 | 0.217 | 0.168 | 0.104 |
| 994 KB | 352 | 0.00237 | 0.860 | 0.587 | 0.413 |
| 5.13 MB | 800 | 0.0319 | 2.867 | 1.455 | 1.237 |
| 9.76 MB | 1104 | 0.0917 | 3.700 | 2.425 | 1.655 |
| 24.8 MB | 1760 | 0.563 | **5.361** | 3.918 | 2.977 |
| 39 MB | 2208 | 1.534 | 4.142 | 3.543 | 4.212 |
| 98.3 MB | 3504 | 7.172 | 2.347 | 2.202 | 5.053 |
| 296 MB | 6080 | 41.01 | 1.867 | 1.793 | 5.772 |
| 978 MB | 11056 | 245.7 | 1.732 | 1.752 | 5.851 |
| 1.07 GB | 11584 | 279.6 | 1.707 | 1.726 | 5.781 |

- Below about 1.3 MB the sequential program is the fastest, because the cost of creating threads, sending messages or launching kernels is larger than the work.
- From about 1.3 MB to 39 MB OpenMP is the fastest, with the highest CPU speedup of 5.36x at 24.8 MB. MPI follows closely (highest 4.17x at 32.5 MB).
- Above 39 MB CUDA is the fastest (highest 5.89x at 170 MB). OpenMP and MPI fall to about 1.7x because the matrix no longer fits in the CPU cache and the cores share the same memory bandwidth.

Scaling test (1 MB, 100 MB and 1 GB datasets): OpenMP reaches only about 1.77x with 16 threads on the 1 GB dataset, MPI interleaved is best with 8 processes, and the CUDA 16 x 16 block is the best block size (5.85x for 1 GB with the 2D grid version).

## Files

| File | Purpose |
|---|---|
| `openmp/openmp.cpp` | Sequential baseline, three OpenMP versions, tests and summary |
| `mpi/mpi.cpp` | Sequential baseline, sectioned and interleaved MPI versions, tests and summary |
| `mpi/run_mpi.bat` | Runs the MPI program with 1 to 16 processes |
| `cuda/cuda.cpp` | Sequential baseline, menu, tests and summary for CUDA |
| `cuda/cuda_kernel.cu` | CUDA kernels: pivot search, row swap, three elimination kernels, back substitution |
| `cuda/cuda_kernel.cuh` | Declarations shared by `cuda.cpp` and `cuda_kernel.cu` |
| `scripts/generate_datasets.py` | Creates the 100 dataset files |
| `scripts/run_experiments.py` | Runs every version on every dataset and saves `results/all_results.csv` |
| `scripts/plot_results.py` | Draws the graphs from the results |
| `requirements.txt` | Python packages needed by the scripts |
| `results/all_results.csv` | Results of all 1,002 tests |
| `results/graphs/` | The 11 graphs used in the report |

# Parallel Gaussian Elimination (OpenMP, MPI and CUDA)

AMCS2103 Parallel and Distributed Computing DCS G7

The program solves a system of linear equations **Ax = b** with Gaussian elimination and partial pivoting. It runs a sequential version first as the baseline, then a parallel version, and compares them on execution time, speedup and efficiency. The same algorithm is parallelised in three ways:

| Folder | Model | Versions compared |
|---|---|---|
| `openmp/` | Shared memory (CPU threads) | SPMD (tid stride), `omp for schedule(static)`, `omp for schedule(static,1)` |
| `mpi/` | Distributed memory (processes) | Sectioned (block rows), Interleaved (cyclic rows) |
| `cuda/` | GPU | Row per thread, 2D grid, 2D grid with shared memory |

## Test data and checking

The main experiments use **100 public matrices from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu)** (see [Experiments with 100 public datasets](#experiments-with-100-public-datasets)). The matrices are stored in the [`datasets` release](https://github.com/hyy1018/parallel-gaussian-elimination/releases/tag/datasets) of this repository and the script downloads them automatically.

For every matrix A the true answer is set to `x[i] = 1 + (i % 10)`, then `b = A * x`. Because the answer is known, every result is checked with:

- the maximum difference from the known answer, and
- the residual `max |Ax - b|`.

A result is marked PASS when the difference is below `1e-6`.

Each program opens a three-option menu when run without arguments. Option 1 is a quick demonstration using small test systems with a fixed random seed (`mt19937(100)`) for n = 256 to 4096. Option 2 runs the public-dataset benchmark for that project's parallel model together with the Sequential baseline; option 3 exits.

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
cd openmp
x64\Release\openmp.exe
```

**MPI**

```
cd mpi
mpiexec -n 8 x64\Release\mpi.exe
```

`run_mpi.bat` runs the program with 1, 2, 4, 8 and 16 processes for the scalability test.

**CUDA**

```
cd cuda
x64\Release\cuda.exe
```

Each program shows a menu:

- **1 — Start demo:** run the original demonstration (the exact label varies by project).
- **2 — Run 100 datasets:** run the project-specific automated benchmark, including the Sequential baseline.
- **3 — End:** exit the program.

Option 1 runs:

1. a small 4 x 4 example that prints the matrix before and after elimination and the answer,
2. the size test (256 to 4096),
3. the scalability test at n = 2048 (threads for OpenMP, block sizes for CUDA, process counts through `run_mpi.bat` for MPI),

then prints a summary. The times are also saved to `results_openmp.csv`, `results_mpi.csv` or `results_cuda.csv`.

For option 2, build the OpenMP executable as well as the selected project in **Release | x64**; `openmp.exe` provides the Sequential baseline for every automated benchmark. Run each project from its project directory (Visual Studio's x64 debugger working directory is configured accordingly). For MPI benchmark mode, use the project menu or run the batch file directly from `mpi/`; the Python runner launches the required process counts with `mpiexec -n`.

The project-specific batch files are `openmp/run_100_datasets.bat`, `mpi/run_100_datasets.bat` and `cuda/run_100_datasets.bat`. Each invokes the Python script with `--model` and `--force`. Run them one at a time to avoid CPU/GPU resource contention. See [HOW_TO_RUN_100_DATASETS.txt](HOW_TO_RUN_100_DATASETS.txt) for details.

## Experiments with 100 public datasets

The `scripts` folder runs all four versions on 100 public datasets automatically and draws the graphs. It needs Python 3 and two packages:

```
py -m pip install -r requirements.txt
```

**Datasets.** 100 square real matrices from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu), with n = 5 to 11445. They come from real problems (circuit simulation, structural mechanics, fluid dynamics, graphs, chemistry and others). The list is in `scripts/datasets.csv`. The matrices are uploaded, as compressed Matrix Market files (`.mtx.gz`, about 12 MB in total), to the GitHub release:

**https://github.com/hyy1018/parallel-gaussian-elimination/releases/tag/datasets**

The programs read a dense augmented matrix [A | b], so a dataset takes n x (n + 1) x 8 bytes in memory: from 240 bytes (n = 5) to 1.05 GB (n = 11445), about 7.2 GB for all 100.

**1. Run the experiments** (build the three projects in Release | x64 first)

```
py scripts\run_experiments.py --data D:\gaussian_public
```

For each dataset, one by one, the script:

1. downloads `<group>_<name>.mtx.gz` from the GitHub release into `<data>\mtx` (skipped if it is already there),
2. converts it to the binary file read by the programs, `<data>\bin\<name>.bin` (n, then [A | b], then the known answer x),
3. feeds the file to every program, one test at a time.

- Size test: every dataset with Sequential, the three OpenMP versions (8 threads), both MPI versions (1, 4, 8 and 16 processes each), and the three CUDA versions (block parameter 16)
- Scaling test: the datasets closest to 1 MB, 100 MB and 1 GB (`JGD_CAG_CAG_mat364`, `HB_lshp3466`, `Oberwolfach_t2dah_e`) with 1 to 16 threads or processes and 8 x 8 to 32 x 32 CUDA blocks

All results go to `results\all_results.csv`. Without `--force`, running the script again resumes by reusing completed configurations. Add `--max-n 512` for a quick check with the small datasets only. The project menus instead invoke a forced rerun of the selected model, replacing its previous rows and the Sequential baseline while retaining the other models' rows. Back up the CSV before forcing a rerun. The full benchmark now defines 1,602 distinct configurations; the historical results committed below have not yet been replaced.

**2. Draw the graphs**

```
py scripts\plot_results.py
```

The PNG files are saved in `results\graphs`. The existing plotting script is designed for the earlier fixed-worker size test. When using the expanded MPI size-test results, select a specific process count for each MPI curve before generating new graphs.

The script calls each program with the dataset as a command-line argument, for example:

```
openmp\x64\Release\openmp.exe D:\gaussian_public\bin\HB_1138_bus.bin static 8 3
mpiexec -n 8 mpi\x64\Release\mpi.exe D:\gaussian_public\bin\HB_1138_bus.bin interleaved 3
cuda\x64\Release\cuda.exe D:\gaussian_public\bin\HB_1138_bus.bin 2d 16 3
```

Without arguments the programs show the menu as before.

`scripts/select_datasets.py` is the script that chose the 100 matrices from the collection (it only needs to be run once, by whoever prepares the release): it keeps square real matrices with 4 <= n <= 11600, picks the matrix closest to each of 100 sizes spread evenly on a log scale, and keeps a matrix only if numpy solves it with an error below `1e-9`, so singular or badly conditioned matrices are skipped.

## Results (100 public datasets)

Tested on one computer with an Intel Core i5-14450HX (10 cores, 20 MB cache) and an NVIDIA RTX 4050 Laptop GPU. All 1,002 tests gave PASS (largest error 4.5e-9). The full results are in `results/all_results.csv` and the graphs in `results/graphs`.

Speedup over sequential for 12 of the 100 datasets:

| Dataset size | n | Matrix | Sequential time (s) | OpenMP static (8 threads) | MPI interleaved (8 processes) | CUDA 2D grid (16 x 16) |
|---|---|---|---|---|---|---|
| 240 B | 5 | vanHeukelum/cage3 | 1.600e-07 | 0.0005 | 0.0024 | 0.0012 |
| 720 B | 9 | vanHeukelum/cage4 | 3.200e-07 | 0.0028 | 0.0032 | 0.0018 |
| 8.45 KB | 32 | Hamrle/Hamrle1 | 5.410e-06 | 0.019 | 0.015 | 0.011 |
| 90.7 KB | 106 | ML_Graph/breasttissue_10NN | 8.109e-05 | 0.104 | 0.077 | 0.050 |
| 1.06 MB | 364 | JGD_CAG/CAG_mat364 | 0.00266 | 0.884 | 0.734 | 0.360 |
| 5.35 MB | 817 | HB/bcsstm19 | 0.0346 | 2.32 | 2.03 | 0.69 |
| 10.4 MB | 1138 | HB/1138_bus | 0.0980 | 3.99 | 2.70 | 0.81 |
| 26.6 MB | 1824 | Nasa/nasa1824 | 0.657 | **5.77** | 4.32 | 1.48 |
| 42.8 MB | 2312 | VDOL/lowThrust_2 | 1.952 | 4.01 | 3.39 | 2.75 |
| 96.1 MB | 3466 | HB/lshp3466 | 7.071 | 2.38 | 2.09 | 2.32 |
| 301 MB | 6136 | Shen/shermanACd | 49.23 | 1.99 | 1.98 | 2.93 |
| 1.05 GB | 11445 | Oberwolfach/t2dah_e | 309.7 | 1.84 | 1.84 | 2.86 |

- Below about 1.3 MB the sequential program is the fastest, because the cost of creating threads, sending messages or launching kernels is larger than the work.
- From about 1.3 MB to about 100 MB OpenMP is the fastest, with the highest CPU speedup of 5.77x at 26.6 MB. MPI follows closely (highest 4.41x at 30.9 MB).
- Above about 115 MB CUDA is the fastest (highest 3.63x at 350 MB). OpenMP and MPI fall to about 1.8x because the matrix no longer fits in the CPU cache and the cores share the same memory bandwidth.
- `HB/fs_760_1` (4.6 MB) is a visible spike in the graphs: its values range from 1e-23 to 3.5e8, which makes the sequential CPU code unusually slow (checked by running it again), so the parallel versions look faster there.

Scaling test (1 MB, 100 MB and 1 GB datasets): on the 1 GB dataset OpenMP and MPI reach only about 2.0x with 16 threads or processes, because memory bandwidth is the limit. On the 1 MB dataset more workers make things slower (best is 4 threads or processes). For CUDA the 8 x 8 and 16 x 16 blocks are the best (2.86x for 1 GB with the 2D grid version), and 32 x 32 is slower.

## Files

| File | Purpose |
|---|---|
| `openmp/openmp.cpp` | Sequential baseline, three OpenMP versions, tests and summary |
| `mpi/mpi.cpp` | Sequential baseline, sectioned and interleaved MPI versions, tests and summary |
| `mpi/run_mpi.bat` | Runs the MPI program with 1 to 16 processes |
| `openmp/run_100_datasets.bat` | Runs Sequential and OpenMP benchmark configurations |
| `mpi/run_100_datasets.bat` | Runs Sequential and MPI benchmark configurations |
| `cuda/run_100_datasets.bat` | Runs Sequential and CUDA benchmark configurations |
| `HOW_TO_RUN_100_DATASETS.txt` | Revised menu and benchmark instructions |
| `cuda/cuda.cpp` | Sequential baseline, menu, tests and summary for CUDA |
| `cuda/cuda_kernel.cu` | CUDA kernels: pivot search, row swap, three elimination kernels, back substitution |
| `cuda/cuda_kernel.cuh` | Declarations shared by `cuda.cpp` and `cuda_kernel.cu` |
| `scripts/datasets.csv` | The 100 SuiteSparse matrices used as datasets |
| `scripts/select_datasets.py` | Chose the 100 matrices from the SuiteSparse collection (run once, before uploading them to the release) |
| `scripts/mtx.py` | Reads Matrix Market files and writes the binary dataset files |
| `scripts/run_experiments.py` | Downloads/reuses datasets, runs all or selected models, and saves `results/all_results.csv` |
| `scripts/plot_results.py` | Draws the graphs from the results |
| `requirements.txt` | Python packages needed by the scripts |
| `results/all_results.csv` | Results of all 1,002 tests |
| `results/graphs/` | The 11 graphs used in the report |

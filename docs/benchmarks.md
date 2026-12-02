# Benchmarks

The repository has a benchmark suite, `omp4py-bench`, in the folder `benchmarks/`. It is a separate package, so it
does not depend on OMP4Py: it runs the same programs with **OMP4Py** (without types and with types), with
[PyOMP](https://github.com/python-for-hpc/pyomp) (OpenMP for Numba) and sequentially, and it prints the times, the
speedups and a final table to compare them. It was made to measure OMP4Py in a laptop, to measure the scalability of a
node of a cluster, and to compare OMP4Py with PyOMP.

The complete guide (installation with the OMP4Py of PyPI or the one of the repository, PyOMP, a Slurm script, how to
add a benchmark, problems) is in the file `benchmarks/README.md` of the repository. Here is the short version.

```bash
uv venv -p 3.14t .venv-bench                 # OMP4Py needs a free-threaded Python
source .venv-bench/bin/activate
uv pip install "./benchmarks[omp4py]"        # the suite and OMP4Py

omp4py-bench info                            # the machine and what can run
omp4py-bench run                             # everything, with a size chosen for this machine
omp4py-bench run pi mandelbrot --size A      # two benchmarks, size A
```

## The implementations

| Implementation | Python it needs | Notes |
| --- | --- | --- |
| OMP4Py | 3.13+ free-threaded | the code without types |
| OMP4Py typed | 3.13+ free-threaded | the same code with type annotations, for the Cython compiler (only measured with `--compile`) |
| PyOMP | 3.13 to 3.14 (also `3.14t`), Linux or macOS | the syntax of PyOMP differs, so it has its own version of every program |
| sequential | any | the reference that every result is compared with |

The suite is installed on its own and OMP4Py and PyOMP are backends that you add to the same environment (both work in a
free-threaded `3.14t`), so one command runs and compares them. With none of them only the sequential reference runs. If
they cannot share a Python, run each environment with `--output` and join the files with `omp4py-bench report`. Where a program cannot be
written for an implementation (PyOMP has no dynamic schedule and does not compile NetworkX), the tables show `n/s`.

## The programs

| Benchmark | What it computes | Directives it uses |
| --- | --- | --- |
| `pi`, `pi-dynamic` | Riemann sum of 4/(1+x²) | `parallel for`, `reduction(+)`, static and dynamic schedule |
| `quad` | Numerical integration | `parallel for`, `reduction(+)` |
| `mandelbrot`, `mandelbrot-dynamic` | Escape iterations of a grid of the complex plane | `parallel for`, `reduction(+)`, static and dynamic schedule |
| `collatz`, `collatz-dynamic` | Starting number with the longest Collatz chain | `parallel for`, `reduction(max)`, static and dynamic schedule |
| `fib` | Recursive Fibonacci | `parallel`, `single`, `task`, `taskwait` |
| `qsort` | Parallel quicksort (tasks above a size limit) | `task` |
| `maze` | Path through a perfect maze | `task firstprivate` |
| `fft` | Fast Fourier Transform | `parallel`, `for` |
| `jacobi` | Jacobi iteration for `A·x = b` | `for reduction`, `barrier`, `single` |
| `jacobi-mpi` | the same, with MPI between processes and OpenMP inside each one (it needs `mpi4py`) | `for reduction`, `single`, MPI |
| `lud` | LU decomposition | `parallel`, `for`, `single` |
| `md` | Molecular dynamics | `parallel reduction`, `for`, `parallel for` |
| `graphc` | Clustering coefficient of a graph (NetworkX) | `parallel for` |
| `wordcount` | Word frequencies | `parallel`, `for`, `critical` |

`jacobi-mpi` shows MPI and OpenMP together and is the only benchmark that is not launched with the plain command: it runs
with `mpirun -n <ranks> omp4py-bench run jacobi-mpi ...` and needs the optional `mpi` extra (`mpi4py` and an MPI
library); without them it is skipped. See the README of the `benchmarks` folder.

## Sizes, threads and results

* **Sizes**: five classes, `S`, `W`, `A`, `B` and `C`, as in the NAS benchmarks (each has about eight times the work of
  the one before). `--size auto`, the default, picks for every benchmark the biggest class that takes about
  `--target` seconds (5 by default) on this machine. `--set pi.n=300000000` changes one parameter.
* **Threads**: `--threads auto` measures 1, the powers of two and the number of cores. Use `--cores N` for the number of
  *physical* cores if it is not detected right (`psutil` detects them), and do not use more threads than
  cores.
* **Modes**: OMP4Py runs `pure` (runtime in Python, `--pure`), `hybrid` (native runtime, the default) or `compiled`
  (`--compile`, the code is compiled with Cython too); `--pure` and `--compile` exclude each other. Every row of the tables says its mode, and the report has
  `GAINS` (what the runtime, the compiler and the types give) and `SCALABILITY` tables. The typed version is the one
  that gains most from the compiler, and it is only measured with `--compile`.
* **Results**: every implementation runs in a process of its own and is checked against the sequential result, so a
  crash or a wrong result is reported and the rest goes on. `--output file.json` saves the results.

For a program that you write yourself, the rules to follow are in {doc}`/user_guide/performance`. When you report
numbers, always say the mode (`pure`, `hybrid` or `compiled`), the Python build (`sys._is_gil_enabled()`), the number of cores and the
size.

This repository does not publish benchmark numbers in the documentation; see the papers cited on the
{doc}`home page <index>` for the measured results.

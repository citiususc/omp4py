# omp4py-bench

Benchmarks for OpenMP in Python. They measure how fast and how well a program scales when it is written with

| Implementation | What it is | Python it needs |
| --- | --- | --- |
| **OMP4Py** | OMP4Py, the code without types | **free-threaded** (`3.13t`, `3.14t`...) |
| **OMP4Py typed** | OMP4Py, the same code with type annotations, which is what Cython can optimize; only measured with `--compile` | the same |
| **PyOMP** | [PyOMP](https://github.com/python-for-hpc/pyomp), OpenMP for Numba | `3.13` and `3.14`, also the free-threaded `3.14t`; Linux or macOS (not Windows) |
| **sequential** | plain Python, the reference that every result is compared with | any |

Every benchmark has the three parallel implementations written for the same problem and the same inputs, so the
times can be compared. You can run the suite on a laptop, to see how OMP4Py behaves, or on a cluster node, to measure
the scalability of a machine.

* [Quick start](#quick-start)
* [Environment and backends](#environment-and-backends)
* [Commands](#commands)
* [Sizes](#sizes)
* [Threads and cores](#threads-and-cores)
* [Reading the results](#reading-the-results)
* [Comparing environments](#comparing-environments)
* [Running on a cluster](#running-on-a-cluster)
* [The benchmarks](#the-benchmarks)
* [Modes of OMP4Py](#modes-of-omp4py)
* [MPI and OpenMP](#mpi-and-openmp)
* [Problems](#problems)
* [Adding a benchmark](#adding-a-benchmark)

## Quick start

You need [uv](https://docs.astral.sh/uv/) (or `pip` and a Python of your own). From the root of the repository:

```bash
uv venv -p 3.14t .venv-bench                 # a free-threaded Python
source .venv-bench/bin/activate              # Windows: .venv-bench\Scripts\activate
uv pip install "./benchmarks[omp4py]"        # the suite and OMP4Py from PyPI

omp4py-bench info                            # what can run here
omp4py-bench run pi --size S                 # one benchmark, the smallest size
omp4py-bench run                             # everything, with the size chosen for this machine
```

`info` is the first thing to run: it says the cores, the Python and which implementations work (and why not, if one
does not). With `--compile` it also checks that OMP4Py can compile here.

## Environment and backends

The suite is installed on its own, and OMP4Py and PyOMP are **backends** that you add to the same environment. None of
them is a dependency: the suite runs the implementations that it finds, and `omp4py-bench info` says which ones it did
not find. With no backend only the sequential reference runs, which is useful to check the installation and the sizes.

Create the environment and install the suite:

```bash
uv venv -p 3.14t .venv-bench                 # free-threaded: OMP4Py needs it, and PyOMP works with it too
source .venv-bench/bin/activate              # Windows: .venv-bench\Scripts\activate
uv pip install ./benchmarks                  # the suite: only `--backends seq` works for now
omp4py-bench run pi --backends seq --size S
```

Now add the backends you want. One, the other or both: with `3.14t` they live in the same environment, and
`omp4py-bench run` runs all of them, so the table has them side by side.

### Add OMP4Py from PyPI

```bash
uv pip install "./benchmarks[omp4py]"        # installs omp4py[all] from PyPI
```

OMP4Py only runs its threads together in a free-threaded Python (`3.13t`, `3.14t`...), so use one for this backend.

### Add OMP4Py of this repository

To measure the code that you are working on, install the repository (instead of the one of PyPI) in the same
environment:

```bash
uv pip install ".[all]"                      # OMP4Py of the repository (it compiles its runtime)
```

Use a normal install (`.`), not an editable one (`-e .`), if you want the kernels compiled: Cython looks for the
`.pxd` files of the runtime in the folders of `sys.path`, and an editable install does not put the repository there. If
you do use an editable install, add the root of the repository to `PYTHONPATH`.

`omp4py-bench info` prints the version of OMP4Py that is in use, so you can check which one it is.

### Add PyOMP

```bash
uv pip install "./benchmarks[pyomp]"
```

PyOMP works with Python 3.13 and 3.14, with or without the GIL. It has packages for Linux (x86_64 and arm64) and macOS
(arm64). There is nothing for Windows: use WSL2 there.

If your Python is not free-threaded (or one of the backends does not install in your version), make one environment
for each backend and join the results, see [Comparing environments](#comparing-environments).

### Requirements and optional packages

The suite needs **Python 3.13 or later**. Its dependencies are always installed with it: `numpy` (the inputs), `networkx`
(the `graphc` benchmark) and `psutil` (the number of physical cores).

The optional packages are the two backends and MPI, which are the extras of the suite:

| Extra | Adds | For |
| --- | --- | --- |
| `omp4py` | `omp4py[all]` | the OMP4Py implementations |
| `pyomp` | `pyomp` | the PyOMP implementations |
| `mpi` | `mpi4py` | the benchmark that combines MPI and OpenMP ([MPI and OpenMP](#mpi-and-openmp)); it needs an MPI library |

Combine them: `uv pip install "./benchmarks[omp4py,pyomp,mpi]"`. `pytest`, for the tests of the suite, is in the `test`
dependency group (`uv pip install --group test` from the `benchmarks` folder), not in an extra.

## Commands

```text
omp4py-bench list                          the benchmarks, their sizes and what they do not support
omp4py-bench info                          the machine, the Python and the implementations that can run
omp4py-bench run [BENCHMARK ...] [options]
omp4py-bench report FILE [FILE ...]        join result files in one table
```

`python -m omp4py_bench` is the same as `omp4py-bench`.

### `run`

Without names it runs every benchmark **except `jacobi-mpi`**, which is only run when you name it and launch it with
`mpirun` ([MPI and OpenMP](#mpi-and-openmp)). Options:

| Option | Meaning |
| --- | --- |
| `--size S\|W\|A\|B\|C\|auto` | Size class (default `auto`, see [Sizes](#sizes)). |
| `--target SECONDS` | Time that `--size auto` aims at for the largest measure (default 5). |
| `--threads 1,2,4,8\|auto` | Numbers of threads to measure (default `auto`, see [Threads and cores](#threads-and-cores)). |
| `--cores N` | Number of physical cores, if they are not detected right. |
| `--backends seq,omp4py,omp4py_typed,pyomp` | Implementations to run (default: all but `seq`). Add `seq` to time the sequential reference. `omp4py_typed` is only measured with `--compile` (the types matter only to the compiler), so without it `run` leaves it out and says so. |
| `--repeats N` | Repetitions of every measure; the best time is the one that counts (default 3). |
| `--set BENCH.PARAM=VALUE` | Change one parameter of a benchmark (`list` shows them), for example `--set pi.n=300000000`. Repeat it for several. The value is a Python literal (`4`, `0.5`, `'text'`) or plain text. A parameter that defines the benchmark cannot be changed: the `schedule` of `pi`, `mandelbrot` and `collatz` (it is what tells their static and dynamic versions apart) and the `chunk` of the static ones. `list` says which, and `run` stops with an error. |
| `--pure` | `pure` mode: the OMP4Py runtime written in Python (the same as `OMP4PY_PURE=1`). See [Modes of OMP4Py](#modes-of-omp4py). |
| `--compile` | `compiled` mode: compile the OMP4Py kernels with Cython (it stops if it cannot) and measure the typed implementation too. It cannot be given with `--pure`. Without either, OMP4Py runs in `hybrid` mode. |
| `--timeout SECONDS` | Kill an implementation that takes more than this in one benchmark. |
| `--skip-memory` | When no benchmark is named, leave out the ones whose memory grows a lot with the class (`qsort`, `maze`, `graphc` and `wordcount`; `list` says which). They are run by default. |
| `--no-verify` | Do not check the implementations against the sequential one first. |
| `--output FILE` | Save the results in a JSON file, to join them with `report`. |
| `--quiet` | Print only the tables. |

Examples:

```bash
omp4py-bench run                                       # all, size chosen for this machine
omp4py-bench run pi mandelbrot --size A                # two benchmarks, class A
omp4py-bench run fib --threads 1,2,4,8,16 --repeats 5  # a scalability curve
omp4py-bench run --size B --target 30 --output big.json
omp4py-bench run pi --set pi.n=1000000000 --backends omp4py_typed
```

Every implementation runs in a **process of its own**. A compilation error, a crash of a library (PyOMP stops the
whole process when it does not support a clause) or a hang is reported as a failure of that implementation, and the
rest goes on.

## Sizes

As in the NAS benchmarks, every benchmark has five size classes, from `S` to `C`. Each class has about **eight times the
work** of the one before, and the classes are balanced between the benchmarks: the sequential Python code takes about the
same time in all of them in a class (`S` about 1 s, `W` about 8 s, `A` about 1 minute, `B` about 8 minutes and `C` about
an hour). A benchmark that takes less than a second in Python is too sensitive to the noise of the machine, which is why
`S` is not smaller.

| Class | Sequential Python | Use |
| --- | --- | --- |
| `S` | about 1 s | Small, and the size used to **verify** the implementations (it runs the sequential code and the implementation once). |
| `W` | about 8 s | Workstation: all the modes with several repetitions in a few hours. |
| `A` | about 1 min | A laptop or a desktop, or the compiled modes with many threads. |
| `B` | about 8 min | A large desktop or a node of a cluster. |
| `C` | about 1 hour | A big node. The memory of `qsort`, `maze`, `graphc` and `wordcount` grows with the class and can be hundreds of gigabytes (`--skip-memory` leaves them out). |

The compiled and typed code is 30 to 1000 times faster than the Python one, so with a class that suits the Python modes
its times are short: use a class `A` or `B` to measure how the compiled typed code and PyOMP scale with many threads.

`omp4py-bench list` prints the parameters of every class. You can change any of them with `--set`.

### How `--size auto` chooses

`--size auto` (the default) picks a class **for every benchmark**, so that it takes about `--target` seconds (5 by
default) with all the threads that you measure. It does not run the big classes to find out: it times the smallest one
and scales:

1. **It picks the implementation to time**: the first of these that is in this run and can run, `omp4py_typed`, `pyomp`,
   `omp4py` or `seq` (the typed one is the fastest, and it is only in the runs with `--compile`).
2. **It times class `S` with ONE thread** (best of three). One thread on purpose: with many, the time of a small class is
   mostly the cost of starting the threads, which has nothing to do with the work, and every class would look too slow.
3. **It divides that time by the largest number of threads** of the run (`--threads`), that is, it assumes the best that can
   happen: the threads divide the time.
4. **It scales that time to each class** with the `work` of the benchmark (a number proportional to the time, which each
   benchmark defines, for example `n log n` for the FFT): the estimate for class `X` is
   `time(S) / threads * work(X) / work(S)`.
5. **It takes the biggest class whose estimate is not above `--target`**, and `S` if none is.

An example: if `S` takes 0.25 s with one thread (a fast implementation), the run measures up to 8 threads and `--target`
is 5, the estimate with 8 threads is `0.25 s / 8 = 31 ms` for `S`, and each class has eight times the work of the one
before: `W` 0.25 s, `A` 2 s, `B` 16 s and `C` 128 s. `B` is above 5 s, so it takes `A`.

Things to know:

* The same class is used for **every implementation** of that benchmark, so the slow ones (`omp4py` without types, or
  `pure` or `hybrid` ones) take much longer than the fast one that set the size. The size is chosen with the
  implementation that is the fastest *in this run*: without `--compile` there is no typed one, so the classes are
  smaller than with `--compile`.
* It is an estimate. It assumes perfect scaling and that the time grows with the `work`, so a benchmark that does not
  scale (or that is limited by the memory) takes longer than `--target` with all the threads. Use `--target` to change
  the aim, or a fixed class (`--size A`) to compare runs.
* On a bigger machine (more threads, faster cores) the same command runs bigger problems, which is the point of `auto`:
  use a fixed class when you want to compare machines.

Before timing, every implementation is run on class `S` and its result is compared with the sequential one. If it is
wrong it is not timed and the report says so. During the timing the results are compared between implementations too.

## Threads and cores

`--threads auto` measures 1 thread, the powers of two and the number of physical cores. With 6 cores that is
`1, 2, 4, 6`; with 12, `1, 2, 4, 8, 12`.

The number of cores is the one that the process may use: a batch system (Slurm, a cgroup, `taskset`) limits it, and the
suite respects that. The **physical** cores are detected with `psutil`; if they are not detected right (a virtual machine
may show every hardware thread as a core, which is twice the number you want), use `--cores N`:

```bash
omp4py-bench run --cores 8                 # a 16-thread machine with 8 cores: measure up to 8 threads
```

Do not measure with more threads than cores: the speedup stops, and the numbers are about the scheduler of the
operating system.

## Reading the results

For every benchmark the suite prints what it is going to do (the parameters), a line per measure and a table:

```text
----------------------------------------------------------------------------------------------------
Mandelbrot (dynamic schedule)  [mandelbrot-dynamic]   class W
  Escape iterations of an n x n grid of the complex plane: irregular work in the rows of a loop.
  uses     : parallel for, reduction(+), schedule(dynamic, chunk)
  n        : 512   points per side
  max_iter : 500   iterations at most per point
  ...
  time (best of the repetitions) and speedup over one thread
  implementation  mode                       1                 2                 4                 8
  OMP4Py          compiled               2.48s     1.28s   1.94x     656ms   3.79x     414ms   6.00x
  OMP4Py typed    compiled                96ms      49ms   1.95x      30ms   3.23x      19ms   5.13x
```

Every row has the **implementation** and its **mode**, the way it ran: `python` (the sequential reference), `pure`,
`hybrid` or `compiled` (OMP4Py, see [Modes](#modes-of-omp4py)) or `jit` (PyOMP, which Numba compiles when it runs).

Each cell has the best time and the **speedup** over the same implementation with one thread (`T(1) / T(n)`). If an
implementation was not measured with 1 thread (`--threads 2,4,8`), **its time with 1 thread is calculated** from the
smallest number of threads that was measured, `m`: `T(1) = m x T(m)` (it assumes that the code scales perfectly up to
`m` threads, so the speedup with `m` threads is `m`). A `warning` under its row, and at the end of the summary, says it.
A row that did not run says why: `unsupported` (the benchmark cannot be written for it), `unavailable` (not installed) or
`failed` (error, wrong result, crash or timeout).

At the end there are three more tables. They are also what `report` prints.

* **SUMMARY**: one row per benchmark and the time of every implementation and mode with the largest number of threads,
  and two rows with the geometric mean, over the benchmarks, of how much faster each one is than the sequential code
  (`vs sequential`) and than PyOMP (`vs PyOMP`). A number over 1 means faster.
* **GAINS**: what each change of OMP4Py gives with the same number of threads, as time before / time after: the
  `native runtime` (`pure` to `hybrid`), `compile` (`hybrid` to `compiled`), the `types` (compiled without and with type
  annotations) and `everything` (`pure` to typed and compiled). It is what tells you where the
  speed comes from. A change appears only if both of its sides were measured.
* **SCALABILITY**: for every implementation and mode, and every number of threads, the geometric mean over the
  benchmarks of the speedup over one thread and the efficiency (`speedup / threads`). Under it, how **stable** the
  measures are: how much the longest repetition of a measure is over the shortest (the median of all the measures, and
  the worst one, with the benchmark that has it). If the worst is over 25 % there is a warning: use more `--repeats`,
  or `--stat median`.

```text
SUMMARY  (time with 8 threads, best of the repetitions)
                              sequential       OMP4Py       OMP4Py       OMP4Py typed
benchmark           class         python         pure     compiled         compiled
pi                  A              9.20s        1.90s       900ms             60ms
...
vs sequential                          -        4.84x       10.2x             153x
```

`n/s` is "not supported": that implementation does not exist for that benchmark (for example PyOMP has no dynamic
schedule), and `-` that it did not run.

## Comparing environments

When both backends are in the same environment, `omp4py-bench run` already puts them in one table. If they cannot be
(a Python with the GIL for PyOMP, a free-threaded one for OMP4Py), or the runs are on different machines, run each
environment with `--output` and join the files. For example, in the environment with OMP4Py:

```bash
omp4py-bench run --size A --output omp4py.json
```

and, in the one with PyOMP (use the same `--size` and `--threads`, so that the parameters are the same):

```bash
omp4py-bench run --size A --output pyomp.json
```

Then, in any environment of the suite:

```bash
omp4py-bench report omp4py.json pyomp.json
omp4py-bench report omp4py.json pyomp.json --threads 4      # the summary and the gains of another number of threads
omp4py-bench report omp4py.json pyomp.json --sections gains,scalability   # only some parts
```

### How `report` joins the files

`run --output file.json` saves the machine (system, Python, GIL, cores, versions of the packages) and, for every benchmark,
its class, its parameters and what happened with each implementation: the times of every repeat with every number of
threads, the mode in which it ran, or why it did not run. `report` reads any number of those files,
**adds nothing and measures nothing**, and prints, for every benchmark, the same table of scalability that `run` printed
(a column per number of threads), and then the summary, the gains and the scalability. `--sections` chooses what to
print, from `environments` (the Python, the GIL, the OMP4Py runtime, the implementations and the versions of the libraries of
every file), `tables` (the table of every benchmark), `summary`, `gains` and `scalability`, for example
`--sections summary,gains`.

* **Which results go together.** Two runs are the same row when they have the same benchmark, the same size class and
  the same number of MPI processes. The implementations of both are put in that row.
* **An implementation is its name and its mode.** `OMP4Py pure` and `OMP4Py compiled` are different columns, so you can
  join the file of a pure run with the one of a compiled run and see both. The order is the sequential reference, then
  by mode (`pure`, `hybrid`, `compiled`, OMP4Py without and with types in each one) and PyOMP at the end. The
  sequential reference is in every file, so it is not a duplicate: the first one is used.
* **If the same implementation in the same mode is in two files**, it prints a warning and keeps the first one that has a
  result (a run that failed or was `unavailable` is replaced by one that worked). So join files of *different*
  implementations or modes, not repeated measures.
* **If the parameters differ** (another `--size`, or a `--set`) it **stops with an error**, because the times are not
  comparable; use the same `--size` and `--set` in every file.
* **How the repetitions are treated** (`--stat`). Every measure has the time of each repetition, and the tables show one
  number: `min` (the default: the best time), `max` (the worst), `mean` (`average` is the same) or `median`. The speedups
  are computed with the same choice, and the title of the tables says which one it is. The best time is the least
  disturbed by the rest of the machine; the mean and the median show how stable the runs are, and the maximum, the worst
  case.
* **The summary and the gains are for one number of threads**, by default the largest one that was measured in some file
  (`--threads N` chooses another); the tables of the benchmarks have all of them. The speedup is over the same
  implementation with 1 thread, so every file needs `1` in `--threads`.
* **The files have to be from the same machine**: the system, the architecture, the processor and the number of cores
  must be equal in all of them, or `report` stops with an error. The Python and the packages may differ (PyOMP and OMP4Py
  usually run in different environments). The machine is printed first, and then the `ENVIRONMENTS` table says, for every file, which Python and which
  libraries it was measured with and which implementations and modes are in it.

To see everything that can be measured, one run for every mode (the sequential reference goes in the first one):

```bash
omp4py-bench run --size A --threads 1,2,4,8 --backends seq,omp4py --pure --output pure.json
omp4py-bench run --size A --threads 1,2,4,8 --backends omp4py --output hybrid.json
omp4py-bench run --size A --threads 1,2,4,8 --backends omp4py,omp4py_typed --compile --output compiled.json
omp4py-bench run --size A --threads 1,2,4,8 --backends pyomp --output pyomp.json     # in the PyOMP environment
omp4py-bench report pure.json hybrid.json compiled.json pyomp.json
omp4py-bench report pure.json hybrid.json compiled.json pyomp.json --stat median     # the median of the repetitions
```

```text
Pi (static schedule)  [pi]   class A
  n=200,000,000, schedule=static, chunk=4,096

  time (best of the repetitions) and speedup over one thread
  implementation  mode                       1                 2                 4                 8
  sequential      python                9.20s
  OMP4Py          pure                  9.02s     4.90s   1.84x     2.71s   3.33x     1.90s   4.74x
  OMP4Py          compiled              4.10s     2.20s   1.86x     1.20s   3.42x    900ms   4.56x
  OMP4Py typed    compiled              180ms      99ms   1.82x      55ms   3.27x      60ms   3.00x
  PyOMP           jit                   177ms      89ms   1.99x      46ms   3.85x      32ms   5.53x
```

(The numbers of this example are invented, to show the layout.)

A benchmark with MPI (`jacobi-mpi`) saves the **number of processes** in its results, so the runs with 1, 2 and 4
processes are three rows (`jacobi-mpi`, `jacobi-mpi x2`, `jacobi-mpi x4`) and are not mixed; the threads of the table are
the ones of each process. Launch it once for every number of processes, with `--output` of its own, and join the files:

```bash
for n in 1 2 4; do mpirun -n $n omp4py-bench run jacobi-mpi --size W --threads 1,2 --compile --output mpi$n.json; done
omp4py-bench report mpi1.json mpi2.json mpi4.json
```

## Running on a cluster

The suite does not need anything special: it counts the processors that the job has. A script for Slurm:

```bash
#!/bin/bash
#SBATCH --job-name=omp4py-bench
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --time=02:00:00

source .venv-omp4py/bin/activate
omp4py-bench run --size auto --target 20 --compile --cores "$SLURM_CPUS_PER_TASK" \
    --output "omp4py-$SLURM_JOB_ID.json" --timeout 900
```

* `--exclusive` (or the equivalent): the measures are only good if nothing else runs in the node.
* `--cores` is the number of **physical** cores that the job has. If the node has hyper-threading and Slurm gives you
  logical CPUs, divide by two.
* `--target` is the time of the largest measure of every benchmark; the whole run takes several times that.
* Compile before the job if the compute nodes have no C compiler: run `omp4py-bench run pi --size S --compile` once in a node
  that has it (it fills the cache of OMP4Py, in `~/.cache/omp4py` or the folder of `OMP4PY_CACHE_DIR`) and use the same
  cache in the job.
* The cache of OMP4Py can be set with `OMP4PY_CACHE_DIR=/path` to keep it out of your home.

## The benchmarks

`omp4py-bench list` has the exact parameters of every size.

| Name | What it computes | Directives | OMP4Py | typed | PyOMP |
| --- | --- | --- | :-: | :-: | :-: |
| `pi` | Riemann sum of 4/(1+x²): a loop of float operations | `parallel for`, `reduction(+)`, static schedule | yes | yes | yes |
| `pi-dynamic` | the same with a dynamic schedule | `schedule(dynamic, chunk)` | yes | yes | n/s |
| `quad` | Numerical integration | `parallel for`, `reduction(+)` | yes | yes | yes |
| `mandelbrot` | Escape iterations of a grid of the complex plane (uneven work) | `parallel for`, `reduction(+)`, static | yes | yes | yes |
| `mandelbrot-dynamic` | the same with a dynamic schedule | `schedule(dynamic, chunk)` | yes | yes | n/s |
| `collatz` | Starting number below `n` with the longest Collatz chain | `parallel for`, `reduction(max)`, static | yes | yes | yes |
| `collatz-dynamic` | the same with a dynamic schedule | `schedule(dynamic, chunk)` | yes | yes | n/s |
| `fib` | Recursive Fibonacci: the cost of creating and waiting for tasks | `parallel`, `single`, `task`, `taskwait` | yes | yes | yes |
| `qsort` | Parallel quicksort (tasks above a size limit) | `task` | yes | yes | n/s |
| `maze` | Walk through a perfect maze that splits into tasks at the junctions | `task firstprivate` | yes | yes | n/s |
| `fft` | Fast Fourier Transform | `parallel`, `for` | yes | yes | yes |
| `jacobi` | Jacobi iteration for `A·x = b` | `for reduction`, `barrier`, `single` | yes | yes | yes |
| `jacobi-mpi` | the same, with the rows split among MPI processes | `for reduction`, `single`, MPI | yes | yes | n/s |
| `lud` | LU decomposition | `parallel`, `for`, `single` | yes | yes | yes |
| `md` | Molecular dynamics | `parallel reduction`, `for`, `parallel for` | yes | yes | yes |
| `graphc` | Clustering coefficient of a graph (NetworkX) | `parallel for`, dynamic schedule | yes | n/a | n/s |
| `wordcount` | Word frequencies | `parallel`, `for`, `critical` | yes | yes | yes |

`n/s` is "not supported" and `n/a` "not applicable". `omp4py-bench list` says why in every case.

The loops with an uneven cost (`mandelbrot`, `collatz`) and `pi` are measured with a static and with a dynamic
schedule, as two benchmarks that share the code: a dynamic schedule is usually better when the machine is not only for
the benchmark or the iterations cost different times.

**Not everything exists for every implementation.** PyOMP 0.6 only has the static schedule (with `dynamic` it stops the
whole process), crashes in recursive tasks that call a function with an array or with clauses such as `task if(...)`,
does not parse `reduction(max:...)` and cannot compile libraries like NetworkX. Where an implementation cannot be
written the benchmark says so in `list` and the tables show `n/s`. Typed OMP4Py is not written where the types cannot
help (`graphc`: the work is inside NetworkX).

## Modes of OMP4Py

OMP4Py can run in three **modes**, which are different programs for the clock, so the suite lets you measure all of them
and the report shows the mode of every row:

| Mode | The runtime | Your code | How |
| --- | --- | --- | --- |
| `pure` | Python | Python | `--pure` (or `OMP4PY_PURE=1`) |
| `hybrid` | native (Cython) | Python | the default, if the native runtime is built |
| `compiled` | native (Cython) | compiled with Cython | `--compile` |

The runtime is the code that creates the threads, schedules the loops and synchronizes (`omp_get_thread_num`, the
barriers...). The native one is built when OMP4Py is installed with its extension; if it was not built, OMP4Py runs
`pure` whatever you ask (the report says `pure`), and `omp4py-bench info` says which runtime it found. Typed OMP4Py
(`omp4py_typed`) is a different implementation of the benchmark, with type annotations, which only the compiler can take
advantage of. That is why it is **only measured with `--compile`**: without the compiler the annotations change nothing
and `run` leaves it out.

All the measures of a run are of one mode: the mode is chosen for the whole command and every implementation runs in its
own process with it. To have all of them, one command for every mode and `report` to join them
([Comparing environments](#comparing-environments)). `--pure` and `--compile` exclude each other (compiling needs the native
runtime), and the command refuses both.

The speed is very different (the compiled typed Mandelbrot is about 25 times faster than the compiled one without
types, and the compiled one is several times faster than `hybrid`), so **you choose**, and the report always says which
one it is. If `--compile` is chosen and OMP4Py cannot compile here (or there is no native runtime) the run stops and says why: there is no fallback
to Python code, because the numbers would not be the ones that you asked for.

Compiling needs:

| System | What to install |
| --- | --- |
| Linux | a C compiler (`gcc`, in `build-essential`) and the Python headers (`python3-dev`) |
| macOS | the Xcode command line tools (`xcode-select --install`) |
| Windows | the Visual Studio Build Tools with "Desktop development with C++". Run the suite from the *x64 Native Tools Command Prompt*, or after `vcvars64.bat`. |

`omp4py-bench info --compile` checks it without running anything.

The kernels are compiled the first time that they run, **before** the clock starts, and the result is kept in the cache
of OMP4Py: the second run does not compile again.

## MPI and OpenMP

`jacobi-mpi` shows that OMP4Py can be used inside an MPI program: **MPI between processes, OpenMP threads inside each
one**. It is the Jacobi iteration of `jacobi`, with the rows of the matrix split among the MPI processes (the ranks).
In every iteration the threads of a rank share its rows (`for reduction(+:norm)`), and one thread of the rank (a `single`)
talks to the others: it adds the norms with an `allreduce` and completes the new solution with an `allgatherv`. Only that
thread calls MPI, so the MPI library is never used by two threads at once.

It needs the `mpi` extra (`mpi4py`) and an MPI library (OpenMPI or MPICH, from your system, or `pip install mpich`
in the environment). Without them the benchmark is skipped, and the normal tests do not need them. It is launched
with `mpirun`, one process for each rank, and all of them run the same command:

```bash
uv pip install "./benchmarks[omp4py,mpi]"
mpirun -n 2 omp4py-bench run jacobi-mpi --size W --threads 1,2,4 --compile
```

With `n` ranks and `t` threads there are `n * t` threads: do not use more than the cores of the machine (`--threads` is
the number of threads **of each rank**).

How it differs from the other benchmarks:

* **The rank 0 prints and writes the results** (`--output`); the others run the same measures and are silent.
* **`--size auto`**: every rank times the smallest class by itself, and all of them use the size that the rank 0
  chooses, so they all work on the same problem.
* **It runs in the process that `mpirun` started**, not in a process of its own like the other benchmarks: a process
  started by the runner would not be one of the MPI program. So `--timeout` does not apply to it, and a crash stops
  the run.
* **PyOMP is `n/s`**: it cannot be combined with several MPI processes. The sequential reference is the one of `jacobi`,
  and it is computed by every rank to check the result.
* **A compiled run**: compile once with a single process before (`mpirun -n 1 ... --size S --compile`), so that
  two processes do not compile the same kernel at the same time.

An example of the scalability (class `W`, compiled typed OMP4Py, a machine with 4 cores and 8 hardware threads; time with
1 and with 2 threads in each rank):

| MPI ranks | 1 thread per rank | 2 threads per rank |
| --- | --- | --- |
| 1 | 1.03 s | 0.54 s |
| 2 | 0.56 s | 0.31 s |
| 4 | 0.31 s | 0.21 s |

## Problems

| What you see | What it means |
| --- | --- |
| `OMP4Py: not available (omp4py is not installed)` | There is no OMP4Py in this Python. Install the `omp4py` extra, or run the benchmarks of PyOMP and join the files with `report`. |
| `OMP4Py: not available (cannot compile: ...)` | You asked for `--compile` and OMP4Py cannot compile here: see [Modes of OMP4Py](#modes-of-omp4py). |
| `the GIL is enabled: the threads do not run together` | The Python is not free-threaded: OMP4Py will not scale. Use `3.13t` or `3.14t`. |
| `PyOMP: not available (pyomp (numba) is not installed)` | There is no PyOMP in this Python. |
| `failed: wrong result for class S` | The implementation does not give the sequential result: it is a bug. Run with `--quiet`-less output to see the values. |
| `failed: killed after N s` | `--timeout` ended it. |
| `failed: the process ended with code 139` (or `-6`) | The implementation crashed. PyOMP does this when it does not support something. |
| A speedup under 1 | More threads are slower. The tasks of OMP4Py do this today with very small tasks (a known limit of its runtime); a loop that does it has too little work for the number of threads: use a bigger size. |

## Adding a benchmark

A benchmark is a package in `src/omp4py_bench/suite/<name>/`. Look at `pi/` or `mandelbrot/` as a model.

```text
suite/<name>/
    __init__.py            the Benchmark: description, sizes, how to check the result
    impl_seq.py            the sequential reference
    impl_omp4py.py         OMP4Py without types
    impl_omp4py_typed.py   OMP4Py with types (for the compiler)
    impl_pyomp.py          PyOMP
```

**`__init__.py`** defines `BENCHMARK = Benchmark(...)` (or `BENCHMARKS = [...]` when the same code is measured in
several ways, as `pi` and `pi-dynamic`) with:

| Field | Meaning |
| --- | --- |
| `name`, `title`, `description`, `directives` | What the reports print. |
| `classes` | The parameters of `S`, `W`, `A`, `B` and `C` (same keys in all of them, about 8× the work each). |
| `meanings` | What each parameter is. |
| `work(params)` | A number proportional to the time: it is how `--size auto` guesses the time of a class. |
| `make_inputs(params)` | Builds the inputs (the same for every implementation; use the seeds in the parameters). |
| `check(result, params)` | `None` if the result is right, or a message. |
| `summarize(result)` | A small number or tuple of the result; it is what is compared between implementations and written to the JSON. |
| `same(a, b)` | Whether two summaries are the same (use a tolerance for sums of floats in a different order). |
| `show(result)` | A short text for the report. |
| `unsupported` | `{"pyomp": "why"}` for the implementations that cannot be written. Do not create their files. |

**Each implementation** has `run(state)`, which is the part that is timed and returns the result, and, if the kernel
changes its data, `prepare(inputs)`, which is not timed and builds the `state` (for example a copy of an array).

Some things that save time:

* **OMP4Py**: decorate the kernels with `@omp(compile=compile_enabled())` (`from omp4py_bench.core.options import
  compile_enabled`) and the functions that they call, too. A variable that is created before a parallel region is
  **shared**: create the per-thread variables inside the loop (`x: float = ...`), or list them in `private`. Use
  `a[i, j]`, not `a[i][j]`. In the typed version use `cython.int`, `cython.double`, `cython.longlong` and memoryviews
  (`cython.double[:, :]`); a plain `int` is a Python integer to Cython.
* **OMP4Py, helpers and the compiler**: a function that a kernel calls many times (the sequential recursion of
  `fib`, the partition of `qsort`) has to be a C function, or every call goes through Python and gets slower with every
  thread: write `@cython.ccall` and `@cython.exceptval(check=False)` **above** `@omp` (`@omp` has to be the innermost
  decorator). Pass `compiler_args=TYPED` (`from omp4py_bench.core.options import TYPED`) to the typed kernels to turn off
  the checks of indexes and divisions, and `**CYTHON` (`from omp4py_bench.core.options import CYTHON`: the `cython_import` modifier with `cython`) so that the function has its `import cython`; to call the C math library (`math.sin`) use `modifiers={"cython_import": True}`.
  Put the loop of the steps **inside** one `parallel` region and not around it: a region costs milliseconds in OMP4Py
  (it creates the threads), but only a barrier if the region is the same.
* **PyOMP**: `from numba.openmp import njit` and `from numba.openmp import openmp_context as openmp`. It only has
  `schedule(static)`; `taskwait` has to be `with openmp("taskwait"): pass`; the clauses do not take expressions with
  variables; `reduction(max:...)` does not exist (use a private variable and a `critical` block).
* **The size `S`** must run in plain Python in a few seconds: it is where every implementation is verified.
* **Test it** with `omp4py-bench run <name> --size S --backends seq,omp4py,omp4py_typed,pyomp` in each environment.

The tests of the suite (`pytest benchmarks/tests`) run every benchmark with the sequential implementation, so a new
benchmark is checked without installing OMP4Py or PyOMP.

## Results files

`--output` writes JSON: the machine (system, Python, GIL, cores, versions of the packages) and, for every benchmark,
the size, the parameters, the numbers of threads and, for every implementation, its state and the times of every
repetition. `report` reads them back, and any other tool can read them too.

"""Jacobi with MPI and OpenMP: the rows are split among the MPI processes, and every process shares its rows among threads.

It is the same iteration as `jacobi`. Every MPI process (rank) computes `n / ranks` rows with a worksharing `for` and a
`reduction` of the change of its rows, the ranks add the norms with an `allreduce` and exchange their rows with an
`allgatherv`, and the OpenMP threads of each rank only wait at the barrier of the `single` where the rank talks to the
others. It shows that OMP4Py can be used inside an MPI program: MPI between processes, OpenMP inside each one.

It needs `mpi4py` (the `mpi` extra) and an MPI library, and it is launched with `mpirun`, one process for each rank:

    mpirun -n 2 omp4py-bench run jacobi-mpi --size W --threads 1,2,4

With `n` ranks and `t` threads there are `n * t` threads in all: do not use more than the cores of the machine.
"""

from __future__ import annotations

from omp4py_bench.core.benchmark import Benchmark
from omp4py_bench.suite.jacobi import _CLASSES, _check, _make_inputs, _same, _summarize

BENCHMARK = Benchmark(
    name="jacobi-mpi",
    title="Jacobi, MPI + OpenMP",
    description="Jacobi iterations where the rows are split among MPI processes and, in each one, among OpenMP threads.",
    directives=("parallel", "for", "reduction(+)", "barrier", "single", "MPI allreduce and allgatherv"),
    classes=_CLASSES,
    meanings={"n": "unknowns", "iterations": "Jacobi sweeps (fixed)", "seed": "random seed"},
    work=lambda params: params["n"] ** 2 * params["iterations"],
    make_inputs=_make_inputs,
    check=_check,
    summarize=_summarize,
    same=_same,
    show=lambda result: f"sum(x) = {_summarize(result)[0]:.9f}, last change = {result[1]:.2e}",
    requires=("mpi4py",),
    in_process=True,
    unsupported={"pyomp": "PyOMP cannot be combined with several MPI processes"},
    notes="Launch it with `mpirun -n <ranks> omp4py-bench run jacobi-mpi ...`: the rank 0 prints the results.",
    package="jacobi_mpi",
)

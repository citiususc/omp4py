"""Jacobi with MPI, sequential reference: the one of `jacobi`, which every rank computes for itself."""

from omp4py_bench.suite.jacobi.impl_seq import prepare, run

__all__ = ["prepare", "run"]

"""Clustering coefficient of every node with OMP4Py.

The dynamic schedule balances the loop: the cost of a node grows with the square of its degree, and the first nodes
of a Barabasi-Albert graph are the ones with the highest degrees. NetworkX is a Python library, so the loop calls it
as it is (the compiled module only contains this function).
"""

import networkx as nx
from omp4py import omp

from omp4py_bench.core.options import compile_enabled


@omp(compile=compile_enabled())
def _clustering(graph, chunk):
    clustering = [0.0] * len(graph)
    with omp("parallel for schedule(dynamic, chunk)"):
        for i in range(len(clustering)):
            clustering[i] = nx.clustering(graph, nodes=i)
    return clustering


def run(state: dict) -> list[float]:
    return _clustering(state["graph"], 16)

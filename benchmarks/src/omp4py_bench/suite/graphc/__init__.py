"""Graph clustering: the clustering coefficient of every node of a Barabasi-Albert graph, with NetworkX.

A `parallel for` over the nodes calls `nx.clustering(G, nodes=i)` for each one. The work is inside NetworkX (sets and
dictionaries of Python objects), so it measures how a parallel loop of plain Python objects scales. The cost of a node
grows with the square of its degree and the early nodes of a Barabasi-Albert graph are the hubs, so the iterations are
very unbalanced and the loop uses a dynamic schedule.
"""

import math

import networkx as nx

from omp4py_bench.core.benchmark import Benchmark, close

# n: nodes. m: edges that each new node adds. The work is about n * m**2 * log(n): a class has eight times the nodes.
_CLASSES = {
    "S": {"n": 12000, "m": 10, "seed": 42},
    "W": {"n": 96000, "m": 10, "seed": 42},
    "A": {"n": 768000, "m": 10, "seed": 42},
    "B": {"n": 6144000, "m": 10, "seed": 42},
    "C": {"n": 49152000, "m": 10, "seed": 42},
}


def _make_inputs(params: dict) -> dict:
    return {"graph": nx.barabasi_albert_graph(params["n"], params["m"], seed=params["seed"])}


def _check(result: list, params: dict) -> str | None:
    if len(result) != params["n"]:
        return f"{len(result)} coefficients for {params['n']} nodes"
    bad = [c for c in result if not 0.0 <= c <= 1.0]
    return f"{len(bad)} coefficients are outside [0, 1]" if bad else None


BENCHMARK = Benchmark(
    name="graphc",
    title="Graph clustering (NetworkX)",
    description="Clustering coefficient of each node of a Barabasi-Albert graph: a parallel loop that calls NetworkX.",
    directives=("parallel for", "schedule(dynamic, chunk)"),
    classes=_CLASSES,
    meanings={"n": "nodes of the graph", "m": "edges added with each new node", "seed": "seed of the graph"},
    memory=True,
    work=lambda params: params["n"] * params["m"] ** 2 * math.log(params["n"]),
    make_inputs=_make_inputs,
    check=_check,
    summarize=lambda result: float(sum(result)),
    same=lambda a, b: close(a, b, 1e-9),
    show=lambda result: f"sum of coefficients = {sum(result):.6f}",
    unsupported={
        "pyomp": "Numba cannot compile NetworkX (it needs Python objects: dicts of nodes, sets, classes)",
        "omp4py_typed": "the work is inside NetworkX, so type annotations in the loop would change nothing",
    },
)

"""Clustering coefficient of every node, sequential."""

import networkx as nx


def run(state: dict) -> list[float]:
    graph = state["graph"]
    return [nx.clustering(graph, nodes=i) for i in range(len(graph))]

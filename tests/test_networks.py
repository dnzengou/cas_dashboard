import networkx as nx

from core import build_graph, minimum_driver_nodes


def test_build_graph_simple():
    G = build_graph(["A", "B"], [("A", "B")])
    assert isinstance(G, nx.DiGraph)
    assert ("A", "B") in G.edges()


def test_minimum_driver_nodes_single_edge():
    G = build_graph(["A", "B"], [("A", "B")])
    drivers = minimum_driver_nodes(G)
    assert isinstance(drivers, list)
    assert len(drivers) >= 1
    assert all(isinstance(x, str) for x in drivers)


def test_minimum_driver_nodes_isolated():
    G = build_graph(["A", "B", "C"], [])
    drivers = minimum_driver_nodes(G)
    assert set(drivers).issubset({"A", "B", "C"})

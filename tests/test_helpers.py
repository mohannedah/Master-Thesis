import numpy as np
from scipy.sparse.csgraph import shortest_path

from sneodesic.helpers import floyd_warshall


def test_floyd_warshall_matches_scipy_on_directed_graph():
    rng = np.random.default_rng(0)
    n = 200
    weights = np.zeros((n, n))  # scipy reads 0 as "no edge"
    neighbour_nodes = [[] for _ in range(n)]
    for i in range(n):
        for j in rng.choice(n, size=3, replace=False):
            if i != j:
                w = rng.random() + 0.01
                neighbour_nodes[i].append((int(j), w))
                weights[i, j] = w
    D = floyd_warshall(n, neighbour_nodes)
    expected = shortest_path(weights, directed=True)
    assert np.array_equal(np.isinf(D), np.isinf(expected))
    assert np.allclose(D, expected)


def test_floyd_warshall_keeps_disconnected_pieces_infinite():
    neighbour_nodes = [[(1, 1.0)], [(0, 1.0)], [(3, 2.0)], [(2, 2.0)]]
    D = floyd_warshall(4, neighbour_nodes)
    expected = np.array([[0, 1, np.inf, np.inf],
                         [1, 0, np.inf, np.inf],
                         [np.inf, np.inf, 0, 2],
                         [np.inf, np.inf, 2, 0]])
    assert np.array_equal(D, expected)

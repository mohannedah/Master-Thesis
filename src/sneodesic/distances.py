"""Pairwise distance computations between data points."""
from abc import ABC, abstractmethod
import numpy as np
from scipy.sparse.csgraph import dijkstra as scipy_dijkstra
from sklearn.neighbors import kneighbors_graph
from .helpers import (floyd_warshall, dijkstra, calculate_perplexity, _pyramid_stochastic_neighbourhood,
                      neighbour_lists_to_csr)

class Distance(ABC):
    """
    Abstract base class for pairwise distance computations.

    A subclass turns a set of N data points into an N x N matrix whose
    distance[i][j] is the distance from point i to point j. Subclasses only
    have to implement `compute`.
    """

    def __init__(self, data_points):
        self.data_points = data_points

    @abstractmethod
    def compute(self):
        raise NotImplementedError('''This is supposed to be an abstract class for the Distance function. Check the implementation in this file.''')



class EuclideanDistance(Distance):
    """
    Euclidean distance between every pair of data points.

    Calling the compute method i this method is supposed to return an N*N matrix (called `distance`), where 
    distance[i][j] = δ̄_ij = ||ξ_i - ξ_j||_2. (i.e the euclidean distance between two points i, j)
    """

    def __init__(self, data_points):
        super().__init__(data_points)

    def compute(self):
        X = np.array([point.coordinates for point in self.data_points], dtype=float)
        # Shifting the data by the mean. Centring keeps the norms
        # small, which reduces rounding error in the subtraction below.
        X = X - X.mean(axis=0)
        sq_norms = np.sum(X ** 2, axis=1)
        sq_distances = sq_norms[:, None] + sq_norms[None, :] - 2 * X @ X.T
        # Rounding can leave tiny negative values for very close points.
        np.maximum(sq_distances, 0, out=sq_distances)
        distances = np.sqrt(sq_distances)
        # Remove the assymetry in the values. This could happen because of rounding errors.
        distances = (distances + distances.T) / 2
        np.fill_diagonal(distances, 0)
        return distances

class IsoMapDistance(Distance):
    """
    Geodesic distances as used by classical Isomap.

    Each point is linked to its `k` nearest neighbours by an edge whose length
    is their Euclidean distance; every other pair has no direct edge (the
    "linear till K then infinity" transform). The geodesic distance
    between two points is the length of the shortest path between them in this
    graph, computed with either Floyd-Warshall or Dijsktra by adding edge lengths.
    """

    def __init__(self, data_points, k=5):
        super().__init__(data_points)
        self.k = k

    def compute(self):
        """
        Compute the N x N matrix of geodesic distances.
        """
        n = len(self.data_points)
        euclid_distances = EuclideanDistance(self.data_points).compute()

        knn_graph = kneighbors_graph(euclid_distances, self.k, mode="distance", metric="precomputed", include_self=False).toarray()

        neighbour_nodes = [[] for i in range(n)]

        for i in range(n):
            for j in range(n):
                if knn_graph[i][j] > 0:
                    neighbour_nodes[i].append((j, euclid_distances[i][j]))
                    neighbour_nodes[j].append((i, euclid_distances[i][j]))

        return dijkstra(n, neighbour_nodes)

class SneodesicDistance(Distance):
    def __init__(self, data_points, k=2):
        super().__init__(data_points)
        self.k = k

    def _get_discounted_distances(self):
        euclidean_distances = EuclideanDistance(self.data_points).compute()
        # A perplexity of K* corresponds to an entropy of log2(K*) bits.
        precision = calculate_perplexity(euclidean_distances, target_entropy=np.log2(self.k), p=1, tolerance=1e-5, max_iterations=100)
        # As dist(i, i) is undefined, I will fill it with INF for them not to interfere with the MIN operation done underneath.
        # min - inf -> -inf; exp(-inf) -> 0
        np.fill_diagonal(euclidean_distances, np.inf)
        min_values = np.min(euclidean_distances, axis=1)
        normalized_distances = euclidean_distances - min_values[:, None]
        weights = np.exp(normalized_distances * -precision[:, None])
        LSE = min_values - np.log(np.sum(weights, axis=1)) / precision 
        discounted_distances = (euclidean_distances - LSE[:, None])
        np.fill_diagonal(discounted_distances, 0)
        return discounted_distances

    def _init_neighbour_graph_full_early(self):
        discounted_distances = self._get_discounted_distances()
        symmetric_distances = (discounted_distances + np.transpose(discounted_distances)) / 2
        return symmetric_distances
    
    def _init_neighbour_graph_full_late(self):
        discounted_distances = self._get_discounted_distances()
        return discounted_distances
    
    def _init_neighbour_graph_sparse_early(self):
        n = len(self.data_points)
        discounted_distances = self._get_discounted_distances()
        symmetric_distances = (discounted_distances + np.transpose(discounted_distances)) / 2
        neighbour_nodes, _ = _pyramid_stochastic_neighbourhood(symmetric_distances, self.k, level_step=1, top=1, random_state=None)
        # The pyramid graph is directed; add the reverse of every edge so that
        # the shortest paths are symmetric too.
        reverse_edges = [[] for i in range(n)]
        for i in range(n):
            for j, distance in neighbour_nodes[i]:
                reverse_edges[j].append((i, distance))
        for i in range(n):
            neighbour_nodes[i].extend(reverse_edges[i])
        return neighbour_nodes

    def _init_neighbour_graph_sparse_late(self):
        discounted_distances = self._get_discounted_distances()
        neighbour_nodes, _ = _pyramid_stochastic_neighbourhood(discounted_distances, self.k, level_step=1, top=1, random_state=None)
        return neighbour_nodes

    def compute(self):
        raise NotImplementedError(''''This is supposed to be an abstract class for different implementations of the Sneodesic Distance.''')
    

class NormalAdditionSneodesicDistanceSparse(SneodesicDistance):
    def __init__(self, data_points, k=8):
        super().__init__(data_points, k)

    def compute(self):
        neighbour_nodes = self._init_neighbour_graph_sparse_early()
        n = len(self.data_points)
        graph = neighbour_lists_to_csr(n, neighbour_nodes)
        return scipy_dijkstra(graph, directed=True)


class NormalAdditionSneodesicDistanceFull(SneodesicDistance):
    def __init__(self, data_points, k=8):
        super().__init__(data_points, k)

    def compute(self):
        neighbour_nodes = self._init_neighbour_graph_full_early()
        n = len(self.data_points)
        return floyd_warshall(n, neighbour_nodes)

class FullyQuadraticDistanceFull(SneodesicDistance):
    def __init__(self, data_points, k=8):
        super().__init__(data_points, k)

    def compute(self):
        neighbour_nodes = self._init_neighbour_graph_full_early()
        n = len(self.data_points)
        squared_distances = floyd_warshall(n, neighbour_nodes ** 2)
        return np.sqrt(squared_distances)

class FullyQuadraticDistanceSparse(SneodesicDistance):
    """
    Same as FullyQuadraticDistanceFull, but on the pyramid graph with Dijkstra.
    """
    def __init__(self, data_points, k=8):
        super().__init__(data_points, k)

    def compute(self):
        neighbour_nodes = self._init_neighbour_graph_sparse_early()
        n = len(self.data_points)
        graph = neighbour_lists_to_csr(n, neighbour_nodes)
        graph.data **= 2                    # squared edge lengths
        squared_distances = scipy_dijkstra(graph, directed=True)
        return np.sqrt(squared_distances)

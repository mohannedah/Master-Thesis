import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.manifold import Isomap

from sneodesic.data import generate_swissroll_data_set
from sneodesic.distances import EuclideanDistance, IsoMapDistance
from sneodesic.point_info import Point


def to_points(X):
    return [Point(x) for x in X]


def test_euclidean_hand_example():
    # 3-4-5 right triangle
    points = to_points([[1, 2], [4, 6], [1, 6]])
    expected = np.array([[0, 5, 4], [5, 0, 3], [4, 3, 0]])
    assert np.allclose(EuclideanDistance(points).compute(), expected)


def test_euclidean_matches_scipy_in_high_dimension():
    X = np.random.default_rng(0).normal(size=(200, 500)) + 100
    D = EuclideanDistance(to_points(X)).compute()
    assert np.allclose(D, cdist(X, X))


def test_euclidean_matrix_properties():
    X = np.random.default_rng(1).normal(size=(100, 20))
    D = EuclideanDistance(to_points(X)).compute()
    assert np.array_equal(D, D.T)
    assert np.all(np.diag(D) == 0)
    assert np.all(D >= 0)


def test_point_distance_matches_matrix_entry():
    X = np.random.default_rng(2).normal(size=(50, 10))
    points = to_points(X)
    D = EuclideanDistance(points).compute()
    assert np.isclose(points[3].calc_euclidean(points[17]), D[3, 17])


@pytest.mark.parametrize("k", [5, 10])
def test_isomap_distance_matches_sklearn(k):
    X, _ = generate_swissroll_data_set(300, 0.05, random_state=0)
    G = IsoMapDistance(to_points(X), k=k).compute()
    assert np.allclose(G, Isomap(n_neighbors=k).fit(X).dist_matrix_)


def test_geodesic_is_never_shorter_than_euclidean():
    X, _ = generate_swissroll_data_set(300, 0.05, random_state=0)
    points = to_points(X)
    G = IsoMapDistance(points, k=10).compute()
    D = EuclideanDistance(points).compute()
    assert np.all(G >= D - 1e-9)

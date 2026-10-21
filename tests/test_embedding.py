import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap

from sneodesic.data import generate_swissroll_data_set
from sneodesic.distances import EuclideanDistance, IsoMapDistance
from sneodesic.embedding import ClassicalMDS
from sneodesic.point_info import Point


def to_points(X):
    return [Point(x) for x in X]


def align_signs(Y, reference):
    """Flip each axis of Y so it points the same way as in `reference`."""
    signs = np.sign(np.sum(Y * reference, axis=0))
    return Y * signs


def test_cmds_reproduces_distances_of_2d_points():
    X = np.random.default_rng(0).normal(size=(50, 2))
    D = EuclideanDistance(to_points(X)).compute()
    Y = ClassicalMDS(D, n_components=2).compute()
    assert np.allclose(EuclideanDistance(to_points(Y)).compute(), D)


def test_cmds_on_euclidean_distances_is_pca():
    X = np.random.default_rng(1).normal(size=(200, 10)) * np.arange(1, 11)
    Y = ClassicalMDS(EuclideanDistance(to_points(X)).compute()).compute()
    expected = PCA(n_components=2).fit_transform(X)
    assert np.allclose(align_signs(Y, expected), expected)


def test_cmds_on_isomap_distances_matches_sklearn_isomap():
    X, _ = generate_swissroll_data_set(300, 0.05, random_state=0)
    Y = ClassicalMDS(IsoMapDistance(to_points(X), k=10).compute()).compute()
    expected = Isomap(n_neighbors=10).fit(X).embedding_
    assert np.allclose(align_signs(Y, expected), expected, atol=1e-6)


def test_cmds_eigenvalues_are_sorted_decreasing():
    X = np.random.default_rng(2).normal(size=(30, 5))
    cmds = ClassicalMDS(EuclideanDistance(to_points(X)).compute())
    cmds.compute()
    assert np.all(np.diff(cmds.eigenvalues) <= 1e-12)


def test_cmds_rejects_infinite_distances():
    D = np.array([[0, 1, np.inf], [1, 0, np.inf], [np.inf, np.inf, 0]])
    with pytest.raises(ValueError, match="disconnected"):
        ClassicalMDS(D).compute()


def test_cmds_rejects_asymmetric_distances():
    D = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 0]])
    with pytest.raises(ValueError, match="symmetric"):
        ClassicalMDS(D).compute()

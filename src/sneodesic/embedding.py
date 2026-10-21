"""Low-dimensional embeddings computed from a matrix of pairwise distances."""
from abc import ABC, abstractmethod
import numpy as np
from sklearn.manifold import ClassicalMDS as SklearnClassicalMDS


class Embedding(ABC):
    """
    Abstract base class for dimensionality reduction from a distance matrix.

    A subclass turns an N x N matrix of high-dimensional distances into N
    points in a `n_components`-dimensional space. Subclasses only have to
    implement `compute`.
    """

    def __init__(self, distances, n_components=2):
        self.distances = distances
        self.n_components = n_components

    @abstractmethod
    def compute(self):
        """
        Compute the low-dimensional coordinates.

        Raises
        ------
        NotImplementedError
            If a subclass calls this base implementation.
        """
        raise NotImplementedError('''This is supposed to be an abstract class for the Embedding. Check the implementation in this file.''')


class ClassicalMDS(Embedding):
    """
    Classical metric multidimensional scaling (CMDS), using scikit-learn's
    ``sklearn.manifold.ClassicalMDS`` on the precomputed distances.

    Squares the distances, double-centres them into a Gram (scalar product)
    matrix B = -1/2 J D^2 J with J = I - 11^T / N, and keeps the eigenvectors
    of B with the largest eigenvalues. Applied to Euclidean distances this is
    PCA; applied to geodesic distances it is the last step of Isomap.

    Parameters
    ----------
    distances : array-like of shape (N, N)
        Symmetric matrix of finite pairwise distances.
    n_components : int, default=2
        Dimension P of the embedding.

    Attributes
    ----------
    eigenvalues : numpy.ndarray of shape (n_components,)
        Eigenvalues of B for the kept components, in decreasing order, set by
        `compute`.
    """

    def __init__(self, distances, n_components=2):
        super().__init__(distances, n_components)
        self.eigenvalues = None

    def compute(self):
        """
        Compute the CMDS embedding.

        Returns
        -------
        numpy.ndarray of shape (N, n_components)
            Coordinates of the N points. Each axis is only defined up to its
            sign, so compare with other embeddings after aligning signs.

        Raises
        ------
        ValueError
            If the distances contain inf or nan (for example a disconnected
            neighbourhood graph), or if the matrix is not symmetric.
        """
        D = np.asarray(self.distances, dtype=float)
        if not np.all(np.isfinite(D)):
            raise ValueError("The distance matrix contains inf or nan values; "
                             "the neighbourhood graph is probably disconnected (try a larger k).")

        cmds = SklearnClassicalMDS(n_components=self.n_components, metric="precomputed")
        embedding = cmds.fit_transform(D)
        self.eigenvalues = cmds.eigenvalues_
        return embedding

import heapq
import numpy as np
from scipy.sparse import csr_matrix

def floyd_warshall(n, edges):
    distances = np.copy(edges)
    np.fill_diagonal(distances, 0)
    for k in range(n):
        for i in range(n):
            distances[i] = np.minimum(distances[i], distances[i][k] + distances[k, :])
    return distances


def dijkstra(n, neighbour_nodes, vectorized=False):
    distances = np.empty((n, n))
    distances.fill(np.inf)

    for i in range(n):
        distances[i, i] = 0

    def _populate_distances(starting_node):
        heap = [(0, starting_node)]
        visited = [0 for i in range(n)]
        while heap:
            curr_distance, curr_node = heapq.heappop(heap)
            if visited[curr_node]: continue
            visited[curr_node] = 1
            for neighbour_node, weight in neighbour_nodes[curr_node]:
                new_distance = curr_distance + weight
                if distances[starting_node][neighbour_node] > new_distance:
                    heapq.heappush(heap, (new_distance, neighbour_node))
                    distances[starting_node][neighbour_node] = new_distance
        
    for i in range(n):
        _populate_distances(starting_node=i)

    return distances


def neighbour_lists_to_csr(n, neighbour_nodes):
    """
    Convert a list of neighbour lists to CSR for SCIPY djkstra computation.
    """
    rows = np.repeat(np.arange(n), [len(neighbours) for neighbours in neighbour_nodes])
    cols = np.fromiter((j for neighbours in neighbour_nodes for j, _ in neighbours), dtype=np.int64, count=len(rows))
    weights = np.fromiter((w for neighbours in neighbour_nodes for _, w in neighbours), dtype=float, count=len(rows))
    # Sorted by weight, np.unique's first occurrence of each edge is its smallest weight.
    order = np.argsort(weights, kind="stable")
    _, first = np.unique(rows[order] * n + cols[order], return_index=True)
    keep = order[first]
    return csr_matrix((weights[keep], (rows[keep], cols[keep])), shape=(n, n))

def calculate_perplexity(distances, target_entropy, p=1, tolerance=1e-5, max_iterations=100):
    distances = np.asarray(distances, dtype=float)
    n = len(distances)
    if not 0 < target_entropy < np.log2(n - 1):
        raise ValueError(f"target_entropy must be strictly between 0 and log2(N - 1) = {np.log2(n - 1):.3f} bits.")

    precisions = np.empty(n)
    for i in range(n):
        # The point itself is not one of its neighbours (sigma_{i|i} = 0).
        u = np.delete(distances[i], i) ** p / p
        # Subtracting the row minimum doesn't change the probabilities
        # but makes the largest weight exp(0) = 1, so the weights
        # can't all underflow to 0.
        u = u - u.min()
        precisions[i] = _search_precision(u, target_entropy, tolerance, max_iterations, i)
    return precisions


def _entropy_in_bits(u, precision):
    """Entropy of the distribution proportional to exp(-precision * u)."""
    weights = np.exp(-precision * u)
    total = weights.sum()
    # With log sigma_j = -precision * u_j - log(total), the entropy
    # -sum sigma_j log sigma_j becomes precision * sum sigma_j u_j + log(total).
    # This never takes the log of a probability, to avoid underflows as log2(0) = nan.
    entropy_in_nats = precision * np.dot(weights, u) / total + np.log(total)
    return entropy_in_nats / np.log(2)


def _search_precision(u, target_entropy, tolerance, max_iterations, point):
    """Binary search on log(precision) for one point."""
    # Search on the log scale because precisions can span many orders of
    # magnitude. Start where precision * u is about 1 for a typical distance.
    positive = u[u > 0]
    log_precision = -np.log(positive.mean()) if positive.size else 0.0
    low, high = -np.inf, np.inf

    for _ in range(max_iterations):
        entropy = _entropy_in_bits(u, np.exp(log_precision))
        if abs(entropy - target_entropy) < tolerance:
            return np.exp(log_precision)
        if entropy > target_entropy:
            # Too many effective neighbours: the precision must grow.
            low = log_precision
            log_precision = log_precision + 1 if np.isinf(high) else (low + high) / 2
        else:
            # Too few effective neighbours: the precision must shrink.
            high = log_precision
            log_precision = log_precision - 1 if np.isinf(low) else (low + high) / 2

    raise ValueError(f"The search for point {point} did not reach {target_entropy} bits "
                     f"(stopped at {entropy:.6f}). Its nearest neighbour may be tied with "
                     "other points, for example duplicates.")


def nearest_neighbours(k, distances):
    masked = np.array(distances, dtype=float)
    np.fill_diagonal(masked, np.inf)
    return np.argsort(masked, axis=1, kind="stable")[:, :k]


def _pyramid_helper(block_distances, n_candidates, k, is_top, rng):
    """
    Pick k - 1 neighbours for every point of one block, as indices inside the block.

    Below the top level, takes the points ranked n_candidates - k + 1 to
    n_candidates - 1 by distance (rank 0 being the point itself). On the top
    level, takes k - 1 random points other than the point itself.
    """
    size = len(block_distances)
    keys = rng.random((size, size)) if is_top else block_distances.copy()
    # Make the point itself rank 0, even if another point is at distance 0.
    np.fill_diagonal(keys, -np.inf)
    order = np.argsort(keys, axis=1, kind="stable")
    if is_top:
        return order[:, 1:k]
    return order[:, n_candidates - k + 1:n_candidates]


def _pyramid_stochastic_neighbourhood(distances, k=8, level_step=1, top=1, random_state=None):
    distances = np.asarray(distances, dtype=float)
    n = len(distances)
    if k < 2 or k & (k - 1):
        raise ValueError("k must be a power of two, at least 2.")
    log2_k = int(np.log2(k))
    top = max(top, log2_k)
    levels = list(range(0, int(np.floor(np.log2(n))) - top + 1, level_step))
    if not levels:
        raise ValueError(f"Too few points ({n}) for k = {k}: at least {2 ** top} are needed.")

    rng = np.random.default_rng(random_state)
    permutation = rng.permutation(n)
    shuffled = distances[np.ix_(permutation, permutation)]

    indices = np.zeros((n, (k - 1) * len(levels)), dtype=int)
    counts = np.zeros(indices.shape)
    for level_number, level in enumerate(levels):
        columns = slice(level_number * (k - 1), (level_number + 1) * (k - 1))
        if level == 0:
            # One block holding every point: its k - 1 nearest neighbours.
            indices[:, columns] = _pyramid_helper(shuffled, k, k, False, rng)
            counts[:, columns] = 1
            continue

        block_size = int(np.ceil(n / 2 ** level))
        n_candidates = 2 ** (log2_k + 1) - 2 ** max(0, log2_k - level) # TODO: I need to ask the prof about this paramater and what is the reasoning behind it.
        is_top = level == levels[-1]
        count = 2 ** level * block_size / (k - 1) if is_top else 2 ** level
        row = 0
        for _ in range(2 ** (level - 1)):
            # Blocks are taken from the front and from the back. With the
            # rounded-up block size they overlap in the middle, where later
            for start in (row, n - row - block_size):
                block = slice(start, start + block_size)
                indices[block, columns] = start + _pyramid_helper(shuffled[block, block], n_candidates, k, is_top, rng)
                counts[block, columns] = count
            row += block_size

    # Undo the shuffle.
    neighbours = np.empty_like(indices)
    neighbours[permutation] = permutation[indices]
    neighbour_counts = np.empty_like(counts)
    neighbour_counts[permutation] = counts
    neighbour_nodes, count_lists = [], []
    for i in range(n):
        _, first = np.unique(neighbours[i], return_index=True)
        first.sort()
        neighbour_nodes.append([(int(j), float(distances[i, j])) for j in neighbours[i, first]])
        count_lists.append(neighbour_counts[i, first].tolist())
    return neighbour_nodes, count_lists

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import KDTree
from sklearn.utils.extmath import randomized_svd

from data import C, D, arr, atomic, check_storage, inputs, read_column
from neighbors import residuals


def category_graph():
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    edges = pq.ParquetFile(D / "df_edges.parquet")

    focal = arr("focal_ids")
    m = len(focal)
    assert np.array_equal(focal, np.arange(m))
    values = read_column(nodes, "node_feature_24")
    types = read_column(nodes, "node_feature_1")
    codes = np.empty(len(types), "i")
    size = 0
    for kind in (0, 1):
        mask = types == kind
        levels, inverse = np.unique(values[mask], return_inverse=True)
        codes[mask] = inverse + size
        size += len(levels)

    src = read_column(edges, "index1")
    dst = read_column(edges, "index2")
    use = (src >= m) & (dst >= m) & (src != dst)
    adjacency = sparse.csr_matrix(
        (np.ones(use.sum(), "f"), (codes[src[use]], codes[dst[use]])),
        shape=(size, size),
    )
    adjacency = adjacency + adjacency.T
    degree = np.asarray(adjacency.sum(axis=1)).ravel().astype(float)
    scale = (degree + 24.0) ** -0.5
    normalized = adjacency.multiply(scale[None, :]).multiply(scale[:, None])

    incoming = (dst < m) & (src != dst)
    order = read_column(edges, "edge_feature_7")
    rank = np.searchsorted(np.unique(order), order[incoming]).astype("i")
    return (
        normalized.tocsr().astype("f"),
        codes[:m],
        codes[src[incoming]],
        dst[incoming],
        rank,
    )


def category_embedding(matrix, seed):
    if seed:
        vectors, weights, _ = randomized_svd(
            matrix, n_components=14, n_iter=5, random_state=seed
        )
    else:
        values, vectors = eigsh(
            matrix.astype(float),
            k=14,
            which="LM",
            v0=np.random.default_rng(491).normal(size=matrix.shape[0]),
            tol=1e-7,
        )
        order = np.argsort(-abs(values))
        weights = abs(values[order])
        vectors = vectors[:, order]
    x = vectors[:, 2:] * np.sqrt(weights[None, 2:])
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(0.0005)


def neighbor_edges(mean, head, own, widths, k):
    valid = (np.linalg.norm(mean, axis=1) > 0.12) & (np.linalg.norm(own, axis=1) > 0.1)
    ids = np.flatnonzero(valid)
    points = (mean + 0.28 * head + 0.25 * own)[ids]
    distance, near = KDTree(points).query(points, k=k)
    for width in widths:
        candidates = distance[:, : width + 2]
        row = np.repeat(ids, width + 2)
        col = ids[near[:, : width + 2].ravel()]
        keep = (row != col) & (candidates < candidates[:, -1:]).ravel()
        yield width, row[keep], col[keep]


def category_edges(seeds, widths):
    matrix, roots, contacts, owners, rank = category_graph()
    m = len(roots)
    starts = np.searchsorted(owners, np.arange(m))

    def aggregate(x, weights):
        totals = np.add.reduceat(x * weights[:, None], starts, axis=0)
        return totals / np.bincount(owners, weights=weights).clip(1e-4)[:, None]

    for seed in seeds:
        embedding = category_embedding(matrix, seed)
        own = embedding[roots]
        peer = embedding[contacts]
        mean = aggregate(peer, np.ones(len(contacts), "f"))
        head = aggregate(peer, np.exp(-0.36 * rank))
        for width, row, col in neighbor_edges(mean, head, own, widths, k=50):
            yield seed, width, row, col


def spectral_neighbors(idx, tasks):
    m = len(arr("focal_ids"))
    graphs = []
    for _, _, row, col in category_edges((693, 694, 695, 0), (16,)):
        neighbors = sparse.csr_matrix(
            (np.ones(len(row), "f"), (row, col)), shape=(m, m)
        )
        graph = neighbors[idx][:, idx].tocoo()
        graph.data *= tasks[graph.row] == tasks[graph.col]
        graph.eliminate_zeros()
        graphs.append(graph.tocsr())
    return graphs


def spectral_correction():
    y, folds, idx, tasks = inputs()
    n = len(y)
    graphs = spectral_neighbors(idx, tasks)
    errors = residuals(y, folds, idx, tasks)
    correction = np.zeros(len(idx))
    for k in range(5):
        train = np.flatnonzero(folds != k)
        valid = np.flatnonzero(folds == k)
        query = np.r_[valid, n : len(idx)]
        assert not np.intersect1d(idx[train], idx[query]).size
        rate = (1 + np.bincount(tasks[train], weights=y[train])) / (
            2 + np.bincount(tasks[train])
        )
        p = rate[tasks[train]]
        signal = np.zeros(len(idx))
        signal[train] = errors[k, train] / np.sqrt(p * (1 - p))
        observed = np.zeros(len(idx))
        observed[train] = 1
        delta = np.zeros(len(query))
        for graph in graphs:
            edges = graph[query]
            weight = np.sqrt(0.55 + edges.power(2) @ observed)
            delta += 0.25 * (0.10 * (edges @ signal) / weight)
        correction[valid] = delta[: len(valid)]
        correction[n:] += delta[len(valid) :] / 5
    if not np.isfinite(correction).all():
        raise ValueError("Invalid spectral correction")
    return correction


if __name__ == "__main__":
    check_storage()
    destination = C / "goal"
    destination.mkdir(exist_ok=True)
    atomic(destination / "codes.npz", {"primary": spectral_correction()})

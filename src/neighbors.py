import gc

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from data import C, D, F, arr, atomic, check_storage, inputs, prop, run_stage, scale


def links():
    focal = arr("focal_ids")
    n = len(focal)
    assert np.array_equal(focal, np.arange(n))
    table = pq.ParquetFile(D / "df_edges.parquet")
    src, dst = np.empty((2, table.metadata.num_rows), dtype=np.int32)
    start = 0
    for batch in table.iter_batches(
        columns=["index1", "index2"], batch_size=65536, use_threads=False
    ):
        end = start + len(batch)
        src[start:end], dst[start:end] = (np.asarray(c) for c in batch.columns)
        start = end
    assert start == len(dst) and np.all(np.diff(dst) >= 0)
    m = int(dst[-1]) + 1
    ind = np.r_[0, np.bincount(dst).cumsum()].astype("i")
    adj = sparse.csr_matrix(
        (np.ones(len(src), "f"), src, ind), shape=(m, int(src.max()) + 1)
    )
    del src, dst
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.sum_duplicates()
    adj.data.fill(1)
    one = adj[:n, :m]
    assert one.nnz == adj[:n].nnz
    two = one @ adj
    del adj
    two.setdiag(0)
    two.eliminate_zeros()
    two.data.fill(1)
    cross = two[:, :m] @ one.T
    graph = {
        "direct": one[:, :n],
        "via": two[:, :n],
        "shared": one @ one.T,
        "cross": cross,
        "distant": two @ two.T,
    }
    for name, kernel in graph.items():
        kernel = kernel.maximum(kernel.T).tocsr()
        kernel.setdiag(0)
        kernel.eliminate_zeros()
        assert not np.any(kernel.diagonal())
        graph[name] = kernel
    return graph


def residuals(y, fold, idx, task):
    n = len(y)
    own = np.nan_to_num(arr("mean_features")[idx[:n], :245], copy=True)
    own = np.clip((own - own.mean(0)) / np.maximum(own.std(0), 0.05), -4, 4)
    x = np.column_stack((own, 6 * np.eye(4)[task[:n]]))
    result = np.zeros((5, n))
    for k in range(5):
        for j in range(k):
            train = np.flatnonzero((fold != k) & (fold != j))
            X, t = x[train], y[train]

            def objective(w):
                s = X @ w
                loss = np.logaddexp(0, s).sum() - t @ s + 250 * (w @ w)
                return loss, X.T @ (expit(s) - t) + 500 * w

            opt = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
            if not opt.success:
                raise RuntimeError(opt.message)
            for outer, sender in ((k, j), (j, k)):
                query = np.flatnonzero(fold == sender)
                result[outer, query] = y[query] - expit(x[query] @ opt.x)
    return result


def fit_links():
    check_storage()
    y, fold, idx, tasks = inputs()
    n = len(y)
    assert not set(idx[:n]) & set(idx[n:])
    graph = links()
    gc.collect()
    res = residuals(y, fold, idx, tasks)
    out = {}
    for k in range(5):
        train = np.flatnonzero(fold != k)
        valid = np.flatnonzero(fold == k)
        query = np.r_[valid, n : len(idx)]
        assert not set(idx[train]) & set(idx[query])
        assert not np.any(res[k, valid])
        task = tasks[train]
        p = (np.bincount(task, weights=y[train]) + 1) / (np.bincount(task) + 2)
        signal = res[k, train] / np.sqrt(p[task] * (1 - p[task]))
        for key in ("direct", "via", "shared", "distant"):
            mat = graph[key][idx[query]][:, idx[train]].tocoo()
            assert not np.any(idx[query[mat.row]] == idx[train[mat.col]])
            matched = tasks[query[mat.row]] == task[mat.col]
            for tail in (("all", "same") if key == "distant" else ("same",)):
                weight = 0.45 + 0.55 * matched if tail == "all" else matched
                msg = sparse.csr_matrix(
                    (weight * np.sqrt(mat.data), (mat.row, mat.col)), shape=mat.shape
                )
                size = np.asarray(msg.power(2).sum(axis=1)).ravel()
                effect = 0.15 * (msg @ signal) / np.sqrt(3.0 + size)
                target = out.setdefault(f"link_{key}_{tail}_resid", np.zeros(len(idx)))
                target[valid] = effect[: len(valid)]
                target[n:] += effect[len(valid) :] / 5

    out["link_blend"] = 2 * (
        out["link_direct_same_resid"]
        + out["link_via_same_resid"]
        + out["link_shared_same_resid"]
    ) + 0.5 * (out["link_distant_same_resid"] + out["link_distant_all_resid"])
    probabilities = {key: expit(val) for key, val in out.items()}
    assert all(
        np.isfinite(p).all() and p.shape == idx.shape for p in probabilities.values()
    )
    check_storage()
    dest = C / "dec24"
    dest.mkdir(exist_ok=True)
    atomic(dest / "dec24_links.npz", probabilities)


def nearest_rows(x, rows, k, size=384):
    result = np.empty((len(rows), k), dtype="i")
    for start in range(0, len(rows), size):
        ids = np.arange(start, min(start + size, len(rows)))
        scores = x[ids] @ x.T
        scores[np.arange(len(ids)), ids] = -np.inf
        top = np.argpartition(-scores, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
        result[ids] = rows[np.take_along_axis(top, order, axis=1)]
    assert not np.any(result == rows[:, None])
    return result


def standardize(x):
    x = x[:, np.isfinite(x).sum(0) > 80]
    x = (x - np.nanmean(x, axis=0)) / np.maximum(0.10, np.nanstd(x, axis=0))
    return np.nan_to_num(x.clip(-3, 3))


def neighbors():
    check_storage()
    target = F.parent / "dec24" / "similarity_index_v2.npz"
    if target.exists():
        return dict(np.load(target, allow_pickle=False))
    m = arr("mean_features")
    graph = prop(m)
    structure = arr("structure")
    assert np.isin(m[:, 0], [0, 1]).all()
    output = {key: np.empty((len(m), 96), "i") for key in ("graph", "near", "context")}
    for ty in (0, 1):
        rows = np.flatnonzero(m[:, 0] == ty)
        raw = m[rows, :245]
        use = np.isfinite(raw).all(0) & (np.nan_to_num(raw).std(0) > 0.001)
        own = standardize(raw[:, use])
        stats = np.column_stack([m[rows, 245:289], m[rows, 781:825], structure[rows]])
        topo = standardize(stats)
        direct = standardize(graph[rows])
        views = {
            "graph": np.column_stack([0.60 * own, 0.6 * topo, 0.65 * direct]),
            "near": direct,
            "context": np.column_stack([direct, 0.55 * topo]),
        }
        for key, block in views.items():
            x = np.ascontiguousarray(block, dtype="f")
            x /= np.sqrt((x * x).sum(1)[:, None] + 1e-3)
            output[key][rows] = nearest_rows(x, rows, 96)
    atomic(target, output)
    return output


def normalized(a):
    return a / np.maximum(0.01, np.linalg.norm(a, axis=1, keepdims=True))


def build():
    src = F.parent / "papers"
    dest = src / "neighbors.npz"
    if dest.exists():
        return dict(np.load(dest))
    types = arr("mean_features")[:, 0]
    with np.load(src / "mae_features.npz") as p:
        block = np.column_stack(
            [scale(p[k]) for k in ("local96", "deep96", "surround96")]
        )
    hidden = normalized(block)
    near = np.full((len(types), 80), -1, "i")
    for ty in (0, 1):
        rows = np.flatnonzero(types == ty)
        x = np.ascontiguousarray(normalized(hidden[rows]), dtype="f")
        near[rows] = nearest_rows(x, rows, 80)
    assert np.all(near >= 0)
    out = {"mae_latent": near}
    atomic(dest, out)
    return out


def propagate(y, fold, idx, tasks, neighbors, recipes):
    n = len(y)
    r = residuals(y, fold, idx, tasks)
    out = {key: np.zeros(len(idx)) for key in recipes}
    for k in range(5):
        train = np.flatnonzero(fold != k)
        valid = np.flatnonzero(fold == k)
        query = np.r_[valid, n : len(idx)]
        labels = tasks[train]
        p = (np.bincount(labels, weights=y[train]) + 1) / (np.bincount(labels) + 2)
        err = np.zeros((idx.max() + 1, 4), "f")
        count = np.zeros_like(err)
        err[idx[train], labels] = r[k, train] / np.sqrt(p[labels] * (1 - p[labels]))
        count[idx[train], labels] = 1
        assert not count[idx[query]].any()
        for key, (name, width, mix, scale) in recipes.items():
            near = neighbors[name][idx[query]]
            a = err[near, tasks[query, None]]
            b = count[near, tasks[query, None]]
            if mix:
                a = (1 - mix) * a + mix * err.sum(1)[near]
                b = (1 - mix) * b + mix * count.sum(1)[near]
            mass = b[:, :width].sum(1)
            effect = scale * a[:, :width].sum(1) / np.sqrt(2 + mass)
            out[key][valid] = effect[: len(valid)]
            out[key][n:] += effect[len(valid) :] / 5
    return out


def fit_similarity():
    recipes = {
        "sim_graph_1_20": ("graph", 20, 0.4, 1),
        "sim_graph_0_4": ("graph", 4, 0, 1),
        "sim_context_0_96": ("context", 96, 0, 1),
        "sim_near_0_96": ("near", 96, 0, 1),
    }
    out = propagate(*inputs(), neighbors(), recipes)
    atomic(
        C / "dec24" / "dec24_similarity.npz",
        {k: expit(0.1 * v) for k, v in out.items()},
    )


def fit_latent():
    check_storage()
    y, f, i, t = inputs()
    neigh = build()
    recipe = {"mae_latent_8": ("mae_latent", 8, 0.35, 0.1)}
    out = propagate(y, f, i, t, neigh, recipe)
    corrupted = y.copy()
    corrupted[f == 2] = 1 - corrupted[f == 2]
    control = propagate(corrupted, f, i, t, neigh, recipe)
    for key, v in out.items():
        np.testing.assert_allclose(
            v[: len(y)][f == 2], control[key][: len(y)][f == 2], rtol=0, atol=1e-8
        )
    atomic(C / "papers" / "latent.npz", out)


if __name__ == "__main__":
    run_stage(links=fit_links, similarity=fit_similarity, latent=fit_latent)

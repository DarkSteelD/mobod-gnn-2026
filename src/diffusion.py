import gc

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit

from data import C, arr, atomic, check_storage, design, inputs, run_stage
from ensemble import graph_terms
from neighbors import links, nearest_rows, residuals


def local_probabilities(y, fold, idx, tasks):
    x = design(idx, tasks)
    n = len(y)
    count = np.zeros((len(idx), 5))
    predictions = np.zeros_like(count)
    for k in range(5):
        for j in range(k):
            tr = np.flatnonzero((fold != j) & (fold != k))
            a, b = x[tr], y[tr]

            def objective(w):
                s = a @ w.astype("f")
                loss = np.logaddexp(0, s.astype(float)).sum() - b @ s + 140 * (w @ w)
                return loss, a.T @ (expit(s) - b).astype("f") + 280 * w

            fit = minimize(
                objective,
                np.zeros(x.shape[1]),
                jac=True,
                method="L-BFGS-B",
                options={"ftol": 1e-7, "maxiter": 100},
            )
            if not fit.success:
                raise RuntimeError(fit.message)
            q = np.r_[np.flatnonzero((fold == j) | (fold == k)), n : len(idx)]
            p = expit(x[q] @ fit.x.astype("f"))
            for outer in (j, k):
                predictions[q, outer] += p
                count[q, outer] += 1
    assert np.all(count > 0)
    return predictions / count


def seeds(y, fold, idx, tasks, own=None):
    local = local_probabilities(y, fold, idx, tasks)
    n = len(y)
    signal = np.zeros_like(local)
    known = np.zeros_like(local, dtype=bool)
    for k in range(5):
        tr = np.flatnonzero(fold != k)
        q = np.r_[np.flatnonzero(fold == k), n : len(idx)]
        assert not np.intersect1d(idx[tr], idx[q]).size
        known[tr, k] = True
        p = (1 + np.bincount(tasks[tr], weights=y[tr])) / (2 + np.bincount(tasks[tr]))
        base = p[tasks[tr]]
        sd = np.sqrt(base * (1 - base))
        signal[tr, k] = (y[tr] - local[tr, k]) / sd
        if own is not None:
            signal[tr, k] = 0.65 * signal[tr, k] + 0.35 * (own[k, tr] / sd)
    assert not signal[~known].any()
    return signal, known


def projection(graph, idx, task):
    root = graph["distant"].power(0.5)
    for name, weight in [("cross", 1.5), ("via", 4), ("shared", 4), ("direct", 6)]:
        root = root.maximum(weight * graph[name].power(0.5))
    edges = root[idx][:, idx].tocoo()
    a, b = edges.row, edges.col
    assert np.all(idx[a] != idx[b])
    edges.data *= np.exp(-1.1 * np.abs(task[a] - task[b]))
    edges.eliminate_zeros()
    return edges.tocsr().astype(float)


def combine(change, fold):
    n = len(fold)
    return np.r_[change[np.arange(n), fold], change[n:].mean(1)]


def fit_diffusion():
    check_storage()
    y, fold, idx, tasks = inputs()
    edges = projection(links(), idx, tasks)
    gc.collect()
    seed, known = seeds(y, fold, idx, tasks)
    inv = (np.asarray(edges.sum(axis=1)).ravel() + 5) ** -0.5
    sym = edges.multiply(inv[:, None]).multiply(inv).tocsr()
    row = edges.multiply((inv**2)[:, None]).tocsr()
    alpha = 0.8
    step = fixed = seed
    for _ in range(12):
        step = (1 - alpha) * seed + alpha * (sym @ step)
        fixed = row @ fixed
        fixed[known] = seed[known]

    _, far, profiles, contacts = graph_terms(len(tasks))
    fixed = 0.5 * (combine(0.54 * fixed, fold) - far)
    long = 0.5 * (combine(0.54 * step / (alpha * (1 - alpha)), fold) - far)
    delta = 0.5 * (long + fixed) - 0.25 * (1.5 * profiles + contacts)
    assert delta.shape == idx.shape and np.isfinite(delta).all()
    atomic(C / "papers/diffusion.npz", {"hybrid_shrink": delta})


def compact(g):
    close = g["shared"] + g["via"] + g["direct"]
    short = g["cross"].power(0.5) + close.power(0.5) * 3
    total = short.maximum(g["distant"].power(0.5)).tocsr()
    total.setdiag(0)
    total.eliminate_zeros()
    return close.tocsr(), total


def normalize(mat, extra=0.0):
    degree = np.asarray(mat.sum(axis=1)).ravel()
    inv = 1 / np.sqrt(np.maximum(1, degree + extra))
    return mat.multiply(inv[:, None]).multiply(inv[None, :]).tocsr()


def embedding(affinity):
    norm = normalize(affinity, 2.0)
    rng = np.random.default_rng(789123)
    latent = rng.standard_normal((len(arr("focal_ids")), 72), dtype=np.float32)
    for _ in range(7):
        latent, _ = np.linalg.qr(norm @ latent + 0.4 * latent)
    _, u = eigh(latent.T @ (norm @ latent))
    embed = latent @ u[:, ::-1]
    sizes = np.diff(affinity.indptr)
    return embed[:, :48], sizes > 1


def nearest(x, allowed, limit=56):
    rows = np.flatnonzero(allowed)
    a = np.ascontiguousarray(x[rows], dtype="f")
    a /= np.maximum(1e-8, np.linalg.norm(a, axis=1, keepdims=True))
    return rows, nearest_rows(a, rows, limit, size=192)


def task_graph(root, idx, task, kernel, types=None):
    m = root[idx][:, idx].tocoo()
    a, b = m.row, m.col
    assert np.all(idx[a] != idx[b])
    gap = np.abs(task[a] - task[b])
    same = gap == 0
    if kernel == "near":
        weight = np.where(same, 1, np.where(gap == 1, 0.25, -0.2))
    elif kernel == "opposite":
        weight = same * (types[idx[a]] != types[idx[b]])
    elif kernel == "negative":
        weight = -(gap >= 2).astype("f")
    elif kernel == "adjacent":
        weight = gap == 1
    else:
        raise ValueError(kernel)
    m.data *= weight
    m.eliminate_zeros()
    return m.tocsr()


def outputs(y, fold, idx, t, g):
    resid, known = seeds(y, fold, idx, t, residuals(y, fold, idx, t))
    typ = arr("mean_features")[:, 0]
    close, total = compact(g)
    result = {}

    def message(root, kind, strength):
        edges = task_graph(root, idx, t, kind, typ)
        z = edges @ resid
        count = edges.power(2) @ known.astype("f")
        effect = strength * z / np.sqrt(3 + count)
        return combine(effect, fold)

    result["close_opposite"] = message(close.power(0.5), "opposite", 0.18)
    result["close_negative"] = message(close.power(0.5), "negative", 0.08)
    result["cross_negative"] = message(g["cross"].power(0.5), "negative", 0.08)
    result["distant_negative"] = message(g["distant"].power(0.5), "negative", 0.08)
    result["distant_adjacent"] = message(g["distant"].power(0.5), "adjacent", 0.08)

    labels = np.zeros((len(typ), 4))
    labels[idx, t] = 1
    for name, kernel in [("community", total.sign()), ("ring", g["cross"].sign())]:
        exposure = kernel @ labels
        d = exposure.sum(1)
        total_sqrt = np.sqrt(2 + d)
        expected = labels.sum(0) / labels.sum()
        local = (exposure - d[:, None] * expected) / total_sqrt[:, None]
        if name == "community":
            result["community_mix"] = -0.075 * local[idx, 3]
        else:
            result["ring_match"] = -0.075 * local[idx, t]

    rows, near = nearest(*embedding(total))
    for k in (10, 56):
        layer = sparse.csr_matrix(
            (
                np.ones(len(rows) * k, "f"),
                (np.repeat(rows, k), near[:, :k].ravel()),
            ),
            shape=total.shape,
        )
        result[f"modes_{k}"] = message(layer, "near", 0.075)
    result["signed"] = 0.75 * (result["distant_negative"] + result["cross_negative"])
    result["cohort"] = 0.55 * (result["community_mix"] + result["ring_match"])
    return 1.5 * (
        result["close_opposite"]
        + result["close_negative"]
        + result["signed"]
        + 0.5 * result["distant_adjacent"]
        + result["cohort"]
        + 0.5 * (result["modes_10"] + result["modes_56"])
    )


def fit_communities():
    check_storage()
    y, fold, idx, t = inputs()
    change = outputs(y, fold, idx, t, links())
    assert change.shape == idx.shape and np.isfinite(change).all()
    (C / "goal").mkdir(exist_ok=True)
    atomic(C / "goal/community.npz", {"community_joint": change})


if __name__ == "__main__":
    run_stage(residuals=fit_diffusion, communities=fit_communities)

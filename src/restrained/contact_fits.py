import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.special import expit

from data import C, arr, atomic, inputs
from restrained.offsets import blocks
from restrained.paths import contact_features


def offset_terms(tasks, logits):
    one_hot = np.eye(4)[tasks]
    return np.column_stack(
        [one_hot, one_hot * (logits[:, None] + 2), (logits + 2) ** 2]
    )


def residual_features(x, z, types, eval_types, tasks, eval_tasks, q, r):
    train = np.empty_like(x)
    query = np.empty_like(z)
    p = expit(q)
    variance = p * (1 - p)
    for kind in (0, 1):
        i, j = types == kind, eval_types == kind
        center = x[i].mean(0)
        scale = x[i].std(0).clip(0.025)
        a = ((x[i] - center) / scale).clip(-4.0, 4.0)
        b = ((z[j] - center) / scale).clip(-4.0, 4.0)
        design = offset_terms(tasks[i], q[i])
        gram = design.T * variance[i]
        beta = np.linalg.solve(gram @ design + np.eye(design.shape[1]), gram @ a)
        a -= design @ beta
        b -= offset_terms(eval_tasks[j], r[j]) @ beta
        norm = np.sqrt(np.average((a * a).sum(1), weights=variance[i])).clip(0.1)
        train[i] = a / norm
        query[j] = b / norm
    return train, query


def point_correction(x, z, tasks, eval_tasks, logits, y):
    p = expit(logits)
    variance = p * (1 - p)
    width = x.shape[1]
    eye = np.eye(width)
    gram = 55 * eye
    rhs = np.zeros(width)
    partial = []
    for task in range(4):
        rows = tasks == task
        g = (x[rows].T * variance[rows]) @ x[rows]
        r = x[rows].T @ (y[rows] - p[rows])
        response = np.linalg.solve(g + 110 * eye, np.column_stack([g, r]))
        gram += 110 * response[:, :width]
        rhs += 110 * response[:, width]
        partial.append(response)
    shared = np.linalg.solve(gram, rhs)
    coef = np.stack([shared + w[:, width] - w[:, :width] @ shared for w in partial])
    return (z * coef[eval_tasks]).sum(1).clip(-0.55, 0.55)


def within_correction(views, t_train, t_eval, q, y_train):
    n = len(q)
    grid = np.rint(q * 32) / 32
    cells, inv = np.unique(
        np.column_stack((t_train, grid)), axis=0, return_inverse=True
    )
    inv = inv.ravel()

    def group(rows):
        ix, back, size = np.unique(inv[rows], return_inverse=True, return_counts=True)
        sums = csr_matrix(
            (np.ones(len(rows)), (back.ravel(), rows)), shape=(len(ix), n)
        )
        return sums, size, cells[ix, 0], cells[ix, 1]

    pos, n_pos, t_pos, a = group(np.flatnonzero(y_train))
    neg, n_neg, t_neg, b = group(np.flatnonzero(1 - y_train))
    gap = b - a[:, None]
    weight = np.exp(-abs(gap) / 0.75) * (t_neg == t_pos[:, None])
    p = expit(gap)
    gradient = weight * p
    curvature = gradient * (1 - p)
    linear = pos.T @ (gradient @ n_neg) - neg.T @ (gradient.T @ n_pos)
    degree = pos.T @ (curvature @ n_neg) + neg.T @ (curvature.T @ n_pos)
    prior = expit(q)
    scale = (prior * (1 - prior)).sum() / degree.sum()
    assert np.isfinite(scale) and scale > 0

    def rank(x, z):
        m = x.shape[1]
        expanded = np.zeros((n, 4, m))
        expanded[np.arange(n), t_train] = x
        expanded = expanded.reshape(n, -1)
        gram = np.zeros((4 * m, 4 * m))
        rhs = np.zeros(4 * m)
        for task in range(4):
            mask = t_train == task
            block = slice(task * m, (task + 1) * m)
            gram[block, block] = (x[mask].T * degree[mask]) @ x[mask]
            rhs[block] = linear[mask] @ x[mask]
        cross = ((pos @ expanded).T @ curvature) @ (neg @ expanded)
        penalty = np.kron(
            110 * np.eye(4) - 110**2 / (55 + 4 * 110) * np.ones((4, 4)), np.eye(m)
        )
        matrix = scale * (gram - cross - cross.T) + penalty
        beta = solve(matrix, scale * rhs, assume_a="pos").reshape(4, m)
        return (beta[t_eval] * z).sum(1).clip(-0.55, 0.55)

    return sum(rank(x, z) for x, z in views)


def contact_corrections():
    y, first, idx, tasks = inputs()
    folds = (first, np.load(C / "dec24/repeat/folds.npy"))
    n = len(y)
    if np.unique(4 * idx + tasks).size != len(idx):
        raise ValueError("Within-label ranking requires unique node and label pairs")
    plan = list(blocks(y, idx))
    types = arr("mean_features")[idx, 0].astype(int)
    raw = contact_features()
    out = np.full((2, len(idx)), np.nan)
    for key, tr, ev, q, r in plan:
        if not np.isfinite(q).all() or not np.isfinite(r).all():
            raise ValueError("Invalid contact model offsets")
        if np.intersect1d(idx[tr], idx[ev]).size:
            raise ValueError("Contact feature fit and evaluation share a node")
        if key == "full":
            keep = ev
            split = slice(None)
            np.testing.assert_array_equal(tr, np.arange(n))
            np.testing.assert_array_equal(ev, np.arange(n, len(idx)))
        else:
            split, fold = map(int, key)
            keep = np.flatnonzero(folds[split] == fold)
            np.testing.assert_array_equal(tr, np.flatnonzero(folds[split] != fold))
            np.testing.assert_array_equal(ev[: len(keep)], keep)

        views = []
        point = {}
        for name in ("focus", "support", "windows", "bridge"):
            features = raw[name]
            x, z = residual_features(
                features[idx[tr]].astype(float),
                features[idx[ev]].astype(float),
                types[tr],
                types[ev],
                tasks[tr],
                tasks[ev],
                q,
                r,
            )
            point[name] = point_correction(x, z, tasks[tr], tasks[ev], q, y[tr])[
                : len(keep)
            ]
            if name in ("focus", "support"):
                views.append((x, z[: len(keep)]))
        paths = point["focus"] + point["support"]
        pairwise = within_correction(views, tasks[tr], tasks[keep], q, y[tr])
        rank = pairwise - paths
        fusion = point["windows"] + rank + point["bridge"]
        out[split, keep] = paths + 0.5 * fusion
    if not np.isfinite(out).all() or not np.array_equal(out[0, n:], out[1, n:]):
        raise ValueError("Incomplete or inconsistent contact corrections")
    return out


if __name__ == "__main__":
    atomic(C / "goal/contact_corrections.npz", {"joint": contact_corrections()})

import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from data import (
    C, F, arr, atomic, check_storage, edge_summary, inputs, prop, report, run_stage,
    scale, shared,
)


def training_data():
    check_storage()
    y, folds, idx, tasks = inputs()
    assert set(folds) == set(range(5))
    assert not np.intersect1d(idx[:len(y)], idx[len(y):]).size
    splits = []
    for k in range(5):
        train = np.flatnonzero(folds != k)
        valid = np.flatnonzero(folds == k)
        query = np.r_[valid, len(y):len(idx)]
        assert not np.intersect1d(idx[train], idx[query]).size
        splits.append((train, valid, query))
    return y, folds, idx, tasks, splits


def tree_features(idx, tasks):
    z = arr("mean_features")[:, :245][idx]
    z = z[:, np.isfinite(z).sum(axis=0) > 80]
    return np.ascontiguousarray(np.column_stack((shared(idx, tasks), z)), dtype="f")


def train_trees():
    y, folds, idx, tasks, splits = training_data()
    x = tree_features(idx, tasks)
    stages = (150, 300, 450)
    scores = np.zeros((len(stages), len(idx)))
    for j in range(3):
        for k, (train, valid, query) in enumerate(splits):
            model = CatBoostClassifier(
                iterations=450, learning_rate=0.064, depth=5, l2_leaf_reg=5,
                random_seed=231 + 128 * j + 7 * k, rsm=0.6, border_count=64,
                thread_count=3, allow_writing_files=False, verbose=False,
                boost_from_average=True, random_strength=1.0,
            )
            model.fit(x[train], y[train])
            for values, end in zip(scores, stages):
                prob = model.predict_proba(x[query], ntree_end=end, thread_count=2)[:, 1]
                values[valid] += prob[:len(valid)]
                values[len(y):] += prob[len(valid):] / 5
        pred = {f"cb_self_5_{end}": v / (j + 1) for end, v in zip(stages, scores)}
        atomic(C / "cb_self.npz", pred)
        print("CatBoost", j + 1, report(y, pred["cb_self_5_450"], folds), flush=True)


def design(idx, task):
    raw = arr("mean_features")
    nodes = raw[:, :245]
    own = scale(nodes)
    rank = scale(nodes, True)
    attr = 0.6 * own + 0.4 * rank
    by_type = [scale(nodes[nodes[:, 0] == k]) for k in (0, 1)]
    features = []
    for k, typed in enumerate(by_type):
        matched = nodes[:, 0] == k
        result = np.zeros((len(nodes), typed.shape[1]), "f")
        result[matched] = typed
        features.append(0.43 * result)
    features.extend(
        [
            0.9 * attr,
            0.4 * rank,
            0.28 * np.abs(own),
            0.22 * scale((nodes == 0).astype("f")),
        ]
    )
    direct = scale(raw[:, 245:])
    second = scale(arr("two_hop"))
    stats = scale(edge_summary(raw, degrees_first=True))
    neighbors = scale(prop(raw))
    features.extend([0.4 * stats, 0.3 * neighbors, 0.2 * direct, 0.145 * second])
    values = np.column_stack(features)
    del features
    context = shared(idx, task)
    node_type = raw[idx, :1]
    indicators = context[:, :4]
    terms = np.column_stack(
        [
            3 * indicators,
            2 * node_type,
            1.5 * indicators * node_type,
            1.8 * context[:, 7:],
        ]
    )

    return (
        np.ascontiguousarray(np.column_stack([terms, values[idx]]), dtype="f"),
        attr[idx],
        node_type.ravel(),
    )


def fit_logit(x, attr, task, groups, y, tr, ev, conditional=False):
    yy = y[tr]
    count = np.bincount(task[tr])
    positives = np.bincount(task[tr], weights=yy)
    offsets = np.log((positives + 2) / (count - positives + 2))
    offset = offsets[task[tr]]
    xf, zf, gf = x[tr], attr[tr], groups[tr]
    width = x.shape[1]
    tau = 0.025 if conditional else 0.019

    def objective(w):
        a = w.astype("f")
        slope = a[width:].reshape(groups.shape[1], -1)
        z = offset + xf @ a[:width] + ((zf @ slope.T) * gf).sum(1)
        err = (expit(z) - yy).astype("f")
        loss = np.logaddexp(0, z).sum() - yy @ z
        grad = np.concatenate([xf.T @ err, ((err[:, None] * gf).T @ zf).ravel()])
        den = np.sqrt(1 + (w / tau) ** 2)
        if conditional:
            loss += 425 * (tau**2) * (den - 1).sum()
            grad = grad + 425 * w / den
        else:
            loss += 440 * (tau**2 * (den - 1).sum())
            grad = grad + 440 * (w / den)
        return loss / len(tr), grad / len(tr)

    result = minimize(
        objective,
        np.zeros(width + groups.shape[1] * zf.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 70 if conditional else 82, "ftol": 1e-8, "gtol": 2e-6},
    )
    coef = result.x.astype("f")
    beta = coef[width:].reshape(groups.shape[1], -1)
    return expit(
        offsets[task[ev]] + x[ev] @ coef[:width]
        + ((attr[ev] @ beta.T) * groups[ev]).sum(1)
    )


def conditional_groups(task, typ, dev, amp):
    return np.column_stack(
        [
            dev * np.eye(4, dtype="f")[task],
            0.75 * dev * (task.astype("f") - 2.1),
            0.9 * dev * (task <= 1).astype("f"),
            amp * (typ - 0.5),
        ]
    )


def fit_conditional(x, attr, task, typ, y, tr, ev, dev, amp):
    groups = conditional_groups(task, typ, dev, amp)
    return fit_logit(x, attr, task, groups, y, tr, ev, conditional=True)


def fit_folds(x, attr, task, groups, y, splits, conditional=False):
    prob = np.zeros(len(task))
    for train, valid, query in splits:
        p = fit_logit(x, attr, task, groups, y, train, query, conditional)
        prob[valid] = p[:len(valid)]
        prob[len(y):] += p[len(valid):] / 5
    assert np.isfinite(prob).all() and 0 < prob.min() < prob.max() < 1
    return prob


def train_conditional():
    y, folds, idx, task, splits = training_data()
    x, attr, typ = design(idx, task)
    groups = conditional_groups(task, typ, 0.35, 0.40)
    p = fit_folds(x, attr, task, groups, y, splits, conditional=True)
    print("conditional_sparse", report(y, p, folds))
    atomic(C / "conditional.npz", {"conditional_sparse": p})


def parts(x, kind):
    x = x[:, np.std(x, axis=0) > 0.005]
    v = scale(x)
    u = ((rankdata(x, axis=0) - 0.5) / len(x)).astype("f")
    z = scale(u)
    r = 0.55 * v + 0.45 * z
    if kind == "ordered":
        return np.column_stack([0.43 * r, 0.24 * scale(np.abs(r))])
    corr = r.T @ r / len(x)
    np.fill_diagonal(corr, 0)
    weights = np.maximum(abs(corr) - 0.5, 0) ** 1.5
    mass = 1 + weights.sum(0)
    if kind == "clusters":
        common = r @ (np.eye(len(mass), dtype="f") + np.sign(corr) * weights) / mass
        return np.column_stack(
            [
                0.55 * r / mass**0.35,
                0.25 * common,
                0.19 * scale(r - common),
                0.25 * scale(abs(v)),
                0.12 * scale((x == 0).astype("f")),
            ]
        )
    raise ValueError(kind)


def features(idx, t, kind):
    x = arr("mean_features")
    raw = x[:, :245]
    g = raw[idx, 0].astype("i")
    buf = []
    for j in (0, 1):
        mask = raw[:, 0] == j
        design = parts(raw[mask], kind)
        joined = np.zeros((len(raw), design.shape[1]), dtype="f")
        joined[mask] = design
        buf.append(joined)
    del design, joined
    own = 0.65 * scale(raw) + 0.35 * scale(raw, True)
    edge = scale(edge_summary(x))
    buf.extend(
        [
            0.86 * own,
            0.36 * edge,
            0.28 * scale(prop(x)),
            0.205 * scale(x[:, 245:]),
            0.145 * scale(arr("two_hop")),
        ]
    )
    context = shared(idx, t)
    labels = context[:, :4]
    features = np.empty((len(idx), 4 + 8 + 5 + sum(v.shape[1] for v in buf)), dtype="f")
    features[:, :17] = np.column_stack(
        [3.5 * labels, 1.75 * np.eye(8, dtype="f")[t * 2 + g], 1.7 * context[:, 7:]]
    )
    offset = 17
    for v in buf:
        for start in range(0, len(idx), 1024):
            rows = slice(start, start + 1024)
            features[rows, offset : offset + v.shape[1]] = v[idx[rows]]
        offset += v.shape[1]

    context = np.column_stack(
        [
            0.22 * labels,
            0.14 * (t.astype("f") - 2),
            0.17 * (t <= 1),
            0.23 * (g.astype("f") - 0.5),
        ]
    )
    if kind == "ordered":
        del buf, v

        q = np.zeros((len(t), raw.shape[1]), dtype="f")
        for j in range(8):
            mask = 2 * t + g == j
            if not mask.any():
                continue
            group = raw[idx[mask]]
            count = np.maximum(1, np.isfinite(group).sum(axis=0))
            quantile = (rankdata(group, axis=0, nan_policy="omit") - 0.5) / count - 0.5
            q[mask] = np.nan_to_num(quantile * 3.464101615)
        features = np.column_stack((features, 0.47 * q, 0.19 * np.abs(q)))

        walk = (t[:, None] > np.arange(3)).astype("f")
        walk -= walk.mean(axis=0)
        context = np.column_stack(
            [0.14 * labels, 0.21 * walk, 0.22 * (g.astype("f") - 0.5)]
        )
    return features, own[idx], context.astype("f")


def train_tasks():
    y, folds, idx, task, splits = training_data()
    assert C.stat().st_dev == F.stat().st_dev
    path = C / "dec24/dec24_tasks.npz"
    path.parent.mkdir(exist_ok=True)
    results = {}
    for kind in ("clusters", "ordered"):
        x, attr, groups = features(idx, task, kind)
        key = f"tasks_{kind}_sparse"
        results[key] = fit_folds(x, attr, task, groups, y, splits)
        print(key, report(y, results[key], folds), flush=True)
        atomic(path, results)
        del x, attr, groups


if __name__ == "__main__":
    run_stage(trees=train_trees, conditional=train_conditional, tasks=train_tasks)

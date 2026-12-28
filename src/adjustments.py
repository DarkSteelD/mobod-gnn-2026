import itertools
import re

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit
from scipy.stats import rankdata

from data import (
    C,
    D,
    arr,
    atomic,
    check_storage,
    edge_summary,
    inputs,
    prop,
    run_stage,
    scale,
    shared,
)
from diffusion import local_probabilities
from ensemble import rank_features


def rules(nodes, idx):
    indices = []
    names = []
    for h in (0, 1):
        rows = np.flatnonzero(nodes[:, 0] == h)
        x = nodes[rows]
        observed = np.all(np.isfinite(x), axis=0)
        assert np.all(observed == np.any(np.isfinite(x), axis=0))
        valid = np.flatnonzero(observed & (np.std(x, axis=0) > 0.001))
        x = x[:, valid].copy()
        ordinal = rankdata(x, axis=0, method="dense").astype("i") - 1
        corr = np.corrcoef(x, rowvar=False)

        a, b = np.where(np.triu(corr, 1) > 0.68)

        def add(name, active, rows=rows, h=h):
            if active.sum() > len(active) // 2:
                active = ~active
                name = "!" + name
            if active.sum() < 58:
                return
            indices.append(rows[active].astype("i"))
            names.append(f"{h}:{name}")

        for j, v in enumerate(valid):
            atom = x[:, j] == 0
            add(f"zero{v}", atom)

            if 0.04 < atom.mean() < 0.96:
                for p in (0.25, 0.7, 0.9):
                    add(
                        f"pos{v}_{p}", (~atom) & (x[:, j] > np.quantile(x[~atom, j], p))
                    )
        for j, k in zip(a, b):
            pair = f"{valid[j]}_{valid[k]}"
            d = ordinal[:, j] - ordinal[:, k]
            add("ord+" + pair, d > 0)
            add("ord-" + pair, d < 0)
            add("equal" + pair, d == 0)
            add("rise" + pair, (x[:, j] > 0) & (x[:, k] == 0))
            add("fall" + pair, (x[:, k] > 0) & (x[:, j] == 0))
    indptr = np.cumsum([0] + [len(v) for v in indices], dtype="i")
    mat = sparse.csr_matrix(
        (np.ones(indptr[-1], "f"), np.concatenate(indices), indptr),
        shape=(len(names), len(nodes)),
    )
    return mat[:, idx].tocsr(), np.array(names)


def predictors(idx, t):
    x = arr("mean_features")
    own = 0.74 * scale(x[:, :245]) + 0.26 * scale(x[:, :245], True)
    edge = scale(edge_summary(x))
    m = shared(idx, t)
    return np.column_stack(
        [
            own[idx],
            0.20 * abs(own[idx]),
            0.43 * edge[idx],
            0.33 * scale(prop(x))[idx],
            2.5 * m[:, :4],
            1.5 * m[:, 7:],
        ]
    ).astype("f")


def baseline(X, t, y, tr, ev):
    selected = X[tr]
    yy = y[tr]
    base = logit((np.bincount(t[tr], weights=yy) + 1) / (np.bincount(t[tr]) + 2))
    offset = base[t[tr]]

    def fg(w):
        z = selected @ w.astype("f") + offset
        err = (expit(z) - yy).astype("f")
        loss = np.logaddexp(0, z).sum() - z @ yy
        return loss + 155 * (w @ w), selected.T @ err + 310 * w

    fit = minimize(
        fg,
        np.zeros(selected.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 58, "ftol": 1e-7},
    )
    return base[t[ev]] + X[ev] @ fit.x.astype("f")


def nested(X, t, y, fold):
    inner = np.full((5, len(y)), np.nan)
    for a, b in itertools.combinations(range(5), 2):
        train = np.flatnonzero((fold != a) & (fold != b))
        val = np.flatnonzero((fold == a) | (fold == b))
        pred = baseline(X, t, y, train, val)
        inner[a, val[fold[val] == b]] = pred[fold[val] == b]
        inner[b, val[fold[val] == a]] = pred[fold[val] == a]
    return inner


def joint(A, names, groups, tr, y, logits, weights=None):
    weights = weights or {3: 1.0}
    work = A[:, tr]
    g = groups[tr]
    freq = np.eye(8, dtype="f")[g]
    sums = work @ freq
    means = sums / np.maximum(freq.sum(axis=0), 1)
    raw = logits.copy()
    for _ in range(3):
        p = expit(raw)
        raw += ((freq.T @ (y[tr] - p)) / (1 + freq.T @ (p * (1 - p))))[g]
    p = expit(raw)
    v = p * (1 - p)
    e = y[tr] - p

    w = work @ (v[:, None] * freq).astype("f")
    den = freq.T @ v
    variance = w.sum(axis=1) - np.sum(w**2 / den.clip(0.1), axis=1)
    score = np.abs(work @ e - means @ (freq.T @ e)) / np.sqrt(variance + 2.5)
    cols = []

    def sources(name):
        typ, rule = name.split(":")
        v = re.findall(r"[0-9]+", rule)
        if rule.lstrip("!").startswith(("pos", "zero")):
            v = v[:1]
        return {(typ, j) for j in v}

    attribute_sets = [sources(name) for name in names]
    change = np.zeros(len(groups))
    for step in range(1, max(weights) + 1):
        j = score.argmax()
        active = work[j].toarray().ravel()
        col = A[j].toarray().ravel() - means[j, groups]
        cols.append(col)

        overlap = work @ active
        strength = overlap / np.sqrt(sums.sum(axis=1) * active.sum()).clip(1)
        score[strength > 0.68] = 0
        score[[bool(s & attribute_sets[j]) for s in attribute_sets]] = 0

        if step not in weights:
            continue
        m = np.column_stack(cols).astype("d")
        coef = np.zeros(step)
        Z = m[tr]
        ridge = 3.5
        for _ in range(5):
            p = expit(raw + Z @ coef)
            grad = Z.T @ (y[tr] - p) - ridge * coef
            fisher = Z.T @ ((p * (1 - p))[:, None] * Z) + ridge * np.eye(step)
            coef += np.linalg.solve(fisher, grad)
        change += weights[step] * (m @ coef)
    return change


def reference():
    check_storage()
    y, fold, idx, t = inputs()
    assert len(idx) == 15203
    assert not set(idx[:len(y)]) & set(idx[len(y):])
    for k in range(5):
        assert not set(idx[:len(y)][fold == k]) & set(idx[:len(y)][fold != k])
    with np.load(C / "papers/ensembles.npz") as raw:
        ref = rank_features(raw["hybrid"][None], fold)[0]
    (C / "goal").mkdir(exist_ok=True)
    return y, fold, idx, t, ref


def fit_attributes():
    y, fold, idx, t, ref = reference()
    nodes = arr("mean_features")[:, :245]
    group = 2 * t + nodes[idx, 0].astype("i")
    inner = nested(predictors(idx, t), t, y, fold)
    A, names = rules(nodes, idx)
    delta = np.zeros(len(idx))
    for k in range(5):
        tr = np.flatnonzero(fold != k)
        va = np.flatnonzero(fold == k)
        change = joint(A, names, group, tr, y, inner[k, tr])
        delta[va] = change[va]
        delta[len(y):] += change[len(y):] / 5

    prob = expit(ref + delta)
    assert prob.shape == idx.shape and 0 < prob.min() < prob.max() < 1
    atomic(C / "goal/attributes.npz", {"attributes_disjoint_hybrid_3": prob})


def temporal():
    check_storage()
    focal = arr("focal_ids")
    n = len(focal)
    assert np.array_equal(focal, np.arange(n))
    edges = pq.ParquetFile(D / "df_edges.parquet")

    src, dst = (
        np.asarray(a, "i")
        for a in edges.read(columns=["index1", "index2"], use_threads=False).columns
    )
    selected = np.flatnonzero((dst < n) & (src != dst))
    selected = selected[np.argsort(dst[selected], kind="stable")]
    ego = dst[selected]
    del src, dst
    start = np.searchsorted(ego, focal)
    count = np.diff(np.r_[start, len(ego)]).astype("f")
    assert np.all(count > 0)

    x = {}
    for j in (1, 2, 3, 5, 7, 9, *range(11, 21), 21, 23, 25, 27, *range(29, 49)):
        raw = np.asarray(
            edges.read(columns=[f"edge_feature_{j}"], use_threads=False).column(0), "f"
        )
        value = raw[selected]
        if j in (7, 13, 14, 15, 16, 39, 40, 41, 42, 43, 44, 45, 46):
            levels = np.unique(raw)
            assert len(levels) == (25 if j == 7 else 66 if j in (39, 40) else 93)
            value = np.searchsorted(levels, value).astype("f")
        x[j] = value
    del raw

    def add(z):
        return np.add.reduceat(np.asarray(z, "f"), start)

    def mean(z):
        return add(z) / count

    def high(z):
        return np.maximum.reduceat(np.asarray(z, "f"), start)

    def low(z):
        return np.minimum.reduceat(np.asarray(z, "f"), start)

    def choose(a, b):
        return gammaln(a + 1.0) - gammaln(b + 1.0) - gammaln(a - b + 1.0)

    def missed(days, last, horizon):
        assert np.all((last >= days) & (horizon >= last))

        return np.maximum(0, choose(horizon, days) - choose(last, days))

    def balance(a, b):
        return (a - b) / (a + b + 1)

    def concentration(z):
        return add(z * z) / np.maximum(0.01, add(z) ** 2)

    rank = x[7] - low(x[7])[ego]
    assert np.all(add(rank == 0) == 1)
    w = np.exp(-0.65 * rank)
    w = w / add(w)[ego]
    out = {"degree": np.log1p(count)}

    def stats(name, z, rich=False):
        z = np.asarray(z, "f")
        out[name + "_avg"] = mean(z)
        out[name + "_head"] = add(z * w)
        out[name + "_max"] = high(z)
        if rich:
            out[name + "_min"] = low(z)
            out[name + "_top"] = add(z * (rank == 0))
            out[name + "_sd"] = np.sqrt(np.maximum(0, mean(z * z) - mean(z) ** 2))
            out[name + "_hhi"] = concentration(np.abs(z))

    for j in (1, 11, 13, 15, 17, 19, 29, 30, 47):
        out[f"own_{j}"] = high(x[j])
        assert np.array_equal(out[f"own_{j}"], low(x[j]))
    for j in (2, 3, 5, 9, 12, 14, 16, 18, 20, 31, 32, 48):
        stats(f"contact_{j}", x[j], True)
    for j in (21, 23, 25, 27, 33, 34, 35, 36, 37, 38):
        stats(f"value_{j}", x[j], True)
        out[f"present_{j}"] = mean(x[j] != 0)

    calendar = np.full(66, 100, "f")
    for j in (39, 40):
        np.minimum.at(calendar, x[j].astype(int), x[j + 2])
    assert np.all(np.diff(calendar) > 0) and calendar[0] == 0 and calendar[-1] == 92
    gaps = []
    for d in (0, 1):
        last = x[41 + d]
        days = x[45 + d]
        own = x[15 - 2 * d]
        peer = x[14 + 2 * d]
        week = calendar[x[39 + d].astype(int)]
        assert np.all(week <= last) and np.all((days > 0) == (last > 0))
        null = missed(days, last, 92.0)
        gaps.append(null)
        tag = f"dir{d}_"
        for key, z in {
            "last": last,
            "days": np.log1p(days),
            "other": x[43 + d],
            "inactive": np.log1p(null),
            "active_recent": np.exp(-null) * (days > 0),
            "quiet": np.log1p(missed(days, last, own)),
            "peer_quiet": np.log1p(missed(days, last, peer)),
            "peer_away": np.log1p(92 - peer),
            "peer_last": (peer == last) & (days > 0),
            "own_last": (own == last) & (days > 0),
            "workdays_only": (week == last) & (days > 0),
            "weekend": last > week,
            "no_workday": (week == 0) & (days > 0),
            "frequency": days / (last + 1),
            "pressure": days * (92 - last) / 92.0,
            "regularity": days / (np.maximum(1, x[33 + 5 * d]) ** 2),
            "other_after": x[43 + d] > last,
            "other_same_day": (x[43 + d] == last) & (days > 0),
            "volume_day": x[34 + 3 * d] / (1 + np.log1p(days)),
            "new": (days == 1) & (last > 85),
            "orphan": (peer == last) & (days == 1),
        }.items():
            stats(
                tag + key,
                z,
                key in ("days", "last", "inactive", "peer_away", "quiet", "other"),
            )
        out[tag + "active_days_hhi"] = concentration(days)
        out[tag + "share_top"] = add(days * (rank == 0)) / (1 + add(days))
        out[tag + "absence_mass"] = add(days * (last <= 78)) / (1 + add(days))
        for j in (1, 3, 7, 14, 30, 60):
            recent = last > 92 - j
            for key, z in {
                "contacts": recent,
                "other": x[43 + d] > 92 - j,
                "both": recent & (x[42 - d] > 92 - j),
                "rare": recent & (days == 1),
                "known": recent & (days >= 4),
            }.items():
                out[tag + f"{key}_{j}"] = mean(z)
            out[tag + f"weighted_{j}"] = add(days * recent) / (1 + add(days))
        for key, z in {
            "quiet": null > 3,
            "very_quiet": null > 5,
            "frequent": days > 4,
            "cold": (last > 0) & (last <= 46),
            "gone": peer < 70,
        }.items():
            out[tag + key + "_rate"] = mean(z)
            out[tag + key + "_weighted"] = add(w * z)
    for name, i, j in (
        ("days", 45, 46),
        ("last", 41, 42),
        ("other", 43, 44),
        ("peer", 14, 16),
        ("count", 33, 38),
        ("total", 34, 37),
        ("mid", 35, 36),
    ):
        a, b = x[i], x[j]
        stats(name + "_balance", balance(a, b), True)
        stats(name + "_imbalance", np.abs(balance(a, b)))
        stats(name + "_ratio", np.log1p(a) - np.log1p(b))
        out[name + "_sum_balance"] = balance(add(a), add(b))
        out[name + "_agree"] = mean((a == b) & (a > 0))
        out[name + "_solo"] = mean((a > 0) ^ (b > 0))
        out[name + "_both"] = mean((a > 0) & (b > 0))
    a, b = gaps
    for key, z in {
        "both_idle": np.minimum(a, b),
        "either_idle": np.maximum(a, b),
        "combined_idle": a + b,
        "day_total": x[45] + x[46],
        "last_any": np.maximum(x[41], x[42]),
        "gap": np.abs(x[41] - x[42]),
        "diff_idle": np.abs(a - b),
    }.items():
        stats(key, np.log1p(z), True)

    for j in (41, 42, 43, 44):
        values = x[j].astype(int)
        hist = np.zeros((n, 93), "f")
        np.add.at(hist, (ego, values), 1)
        hist[:, 0] = 0
        out[f"sync_{j}"] = hist.max(1) / count
        out[f"unique_{j}"] = (hist > 0).sum(1) / count
        out[f"clusters_{j}"] = np.maximum(0, hist - 1).sum(1) / count
        out[f"last_week_{j}"] = (hist[:, 86:] > 0).sum(1)
    values = np.column_stack(list(out.values())).astype("f")
    assert np.isfinite(values).all()
    return values


def peer(y, idx, t, f, columns, ref):
    n = len(y)
    local = local_probabilities(y, f, idx, t)
    x = columns[idx]
    delta = np.zeros(len(idx))
    for k in range(5):
        fit = np.flatnonzero(f != k)
        val = np.flatnonzero(f == k)
        ev = np.r_[val, n : len(idx)]
        a = x[fit]
        q = local[fit, k]
        err = y[fit] - q
        var = q * (1 - q)
        mean = a.mean(0)
        std = a.std(0)
        z = np.clip((a - mean) / np.maximum(0.001, std), -3.5, 3.5)
        score = np.abs(z.T @ err) / np.sqrt(20 + (z * z).T @ var)
        j = [np.argmax(score)]
        xf = z[:, j].astype(float)
        xe = np.clip((x[ev][:, j] - mean[j]) / np.maximum(0.001, std[j]), -3.5, 3.5)

        coef = np.linalg.solve(
            xf.T @ (xf * var[:, None]) + 800 * np.eye(len(j)), xf.T @ err
        )
        shift = xe @ coef
        delta[val] = shift[: len(val)]
        delta[n:] += shift[len(val) :] / 5
    return expit(ref + delta)


def fit_contacts():
    y, f, idx, t, ref = reference()
    pred = peer(y, idx, t, f, temporal(), ref)
    atomic(C / "goal/edges.npz", {"peer_nested": pred})


if __name__ == "__main__":
    run_stage(attributes=fit_attributes, contacts=fit_contacts)

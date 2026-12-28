import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.special import ndtr, ndtri

from data import C, D, F, arr, atomic, check_storage, read_column
from restrained.experts.aligned import node_feature

FAMILIES = [(71, 205, 72, 173, 244), (207, 206, 208, 181, 212)]
NARROW = 0.00042
WIDE = 0.035
COUNT = 12


def population(nodes):
    check_storage()
    path = C / "goal" / "ordinal.npz"
    if path.is_file():
        with np.load(path) as cached:
            codes, support = cached["codes"], cached["support"]
        assert codes.shape == nodes.shape and support.shape == (2, nodes.shape[1])
        assert np.array_equal(codes < 0, ~np.isfinite(nodes))
        assert (codes < support[nodes[:, 0].astype("i")]).all()
        return codes, support
    path.parent.mkdir(exist_ok=True)
    source = pq.ParquetFile(D / "df_nodes.parquet")
    types = node_feature(source, 0)
    output = np.full(nodes.shape, -1, dtype="i")
    support = np.zeros((2, nodes.shape[1]), dtype="i")
    needed = np.flatnonzero(np.isfinite(nodes).any(0))
    for start in range(0, len(needed), 6):
        cols = needed[start : start + 6]
        table = source.read(
            columns=[f"node_feature_{j + 1}" for j in cols], use_threads=False
        )
        for k, j in enumerate(cols):
            raw = table.column(k).to_numpy()
            for h in range(2):
                sel = (nodes[:, 0] == h) & np.isfinite(nodes[:, j])
                if not sel.any():
                    continue
                vals = raw[types == h]
                levels = np.unique(vals[np.isfinite(vals)])
                support[h, j] = len(levels)
                codes = np.searchsorted(levels, nodes[sel, j])
                assert np.array_equal(nodes[sel, j], levels[codes])
                output[sel, j] = codes
        del table
    atomic(path, {"codes": output, "support": support})
    return output, support


def standard_by_degree(x, h, degree):
    y = np.zeros_like(x)
    for j in (0, 1):
        for k in range(4, degree.max() + 1):
            ix = (h == j) & (degree == k)
            if ix.sum() < 20:
                continue
            u = x[ix]
            y[ix] = ((u - u.mean(0)) / u.std(0).clip(1.0e-6)).clip(-4.0, 4.0)
    return y


def cohesion_sample(x, h, typ, d, seed):
    count = np.bincount(d)
    raw = []
    for keys in (
        np.random.default_rng(seed).permutation(np.arange(1, 245)).reshape(2, -1)
    ):
        u = x[:, keys]
        z = u / np.linalg.norm(u, axis=1, keepdims=True).clip(0.1)
        raw.append(z)
    out = np.zeros((len(h), 16))
    pos = np.cumsum(count) - count
    for k in range(4, count.max() + 1):
        ids = np.flatnonzero(count == k)
        for start in range(0, len(ids), 512):
            g = ids[start : start + 512]
            ix = pos[g, None] + np.arange(k)
            u, v = [z[ix].astype(float) for z in raw]
            A = u @ u.swapaxes(1, 2)
            B = v @ v.swapaxes(1, 2)
            for j in (0, 1):
                mask = np.broadcast_to(~np.eye(k, dtype=bool), A.shape).copy()
                if j:
                    mask &= typ[ix][:, None, :] == typ[ix][:, :, None]
                denom = mask.sum((1, 2)).clip(1.0)

                def agg(mat):
                    return (mat * mask).sum((1, 2)) / denom

                a = A - agg(A)[:, None, None]
                b = B - agg(B)[:, None, None]
                z = (a + b) / 2
                agree = agg(a * b)
                first = mask.sum(2) > 0
                peak = np.where(mask, A, -5).argmax(2) == np.where(mask, B, -5).argmax(
                    2
                )
                out[g, j * 8 : j * 8 + 8] = np.column_stack(
                    [
                        agree,
                        agree / np.sqrt(agg(a * a) * agg(b * b) + 0.0001),
                        agg(abs(a - b)),
                        agg(abs(z)),
                        agg((a - b) ** 2),
                        agg((a > 0) & (b > 0)),
                        (first * peak).sum(1) / first.sum(1).clip(1),
                        agg(np.sign(z) * z * z),
                    ]
                )
    return standard_by_degree(out, h, count)


def cohesion():
    with np.load(C / "goal/affinity_map.npz") as data:
        s, d = [data[k] for k in ("s", "d")]
    x = np.load(F.parent / "papers/packed.npy", mmap_mode="r")[s].astype("f")
    h = arr("mean_features")[:, 0].astype(int)
    typ = (x[:, 0] > 0).astype("i")
    seeds = (1195, 3072, 71051, 88184)
    return np.mean([cohesion_sample(x, h, typ, d, seed) for seed in seeds], axis=0)


def radius_score(full, nodes, alters, splits):
    _, k = alters.shape
    z = full[np.column_stack([nodes, alters])].astype("f")
    same = z[:, :, 0] > 0
    outer = []

    def features(use):
        m = use[:, 1:, 1:] & ~np.eye(k, dtype=bool)
        q = use[:, 0, 1:]

        denom = m.sum((1, 2)).clip(1)

        def avg(x):
            return (x * m).sum((1, 2)) / denom

        a, b = A[:, 1:, 1:], B[:, 1:, 1:]
        u, v = avg(a), avg(b)
        x, y = a - u[:, None, None], b - v[:, None, None]
        peak = np.where(m, (a + b) * 0.5, -2.0).reshape(len(u), -1).max(1)
        base = np.column_stack(
            [0.5 * (u + v), avg(x * y), avg(abs(a - b)), avg(abs(0.5 * (x + y))), peak]
        )
        valid = (q.sum(1) >= 3) & (m.sum((1, 2)) >= 6)
        return np.where(valid[:, None], base, np.nan)

    for odd, even in splits:
        sim = []
        for keys in [odd, even]:
            x = np.ascontiguousarray(z[:, :, keys])
            x /= np.linalg.norm(x, axis=-1, keepdims=True).clip(0.1)
            sim.append(x @ x.swapaxes(1, 2))
        A, B = sim
        for cond in (np.ones_like(same), same == same[:, :1]):
            outer.append(features(cond[:, :, None] & cond[:, None, :]))
    return np.column_stack(outer)


def radius():
    full = np.load(F.parent / "papers/packed.npy", mmap_mode="r")
    h = arr("mean_features")[:, 0].astype("i")
    m = len(h)
    with np.load(C / "goal/affinity_map.npz") as bank:
        s, d = bank["s"], bank["d"]
    edge = pq.ParquetFile(D / "df_edges.parquet")
    a, b = [read_column(edge, key).astype("i") for key in ("index1", "index2")]
    n = b.max() + 1
    keep = (a >= n) & (b >= m)
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(b[idx], kind="stable")]
    v = a[idx]
    size = np.bincount(b[idx], minlength=n)
    start = np.cumsum(size) - size
    assert v.min() >= n and s.max() < n and d.max() < m
    splits = [np.arange(1, 245).reshape(-1, 2).T]
    for seed in [29356, 81351]:
        splits.append(
            np.random.default_rng(seed).permutation(np.arange(1, 245)).reshape(2, -1)
        )
    mat = np.full((len(s), 30), np.nan, dtype="f")
    for k in range(4, size.max() + 1):
        ties = np.flatnonzero(size[s] == k)
        for offset in range(0, len(ties), 1024):
            ix = ties[offset : offset + 1024]
            alters = v[start[s[ix], None] + np.arange(k)]
            mat[ix] = radius_score(full, d[ix], alters, splits)
    groups = (2 * h[d] + (full[s, 0] > 0)) * 16 + size[s]
    valid = np.isfinite(mat)
    for j in np.unique(groups):
        x = groups == j
        denom = valid[x].sum(0).clip(1)
        u = np.nansum(mat[x], 0) / denom
        sd = np.sqrt(np.nansum((mat[x] - u) ** 2, 0) / denom)
        mat[x] = np.clip((mat[x] - u) / sd.clip(0.001), -4, 4)
    mat = np.nan_to_num(mat).astype(float)
    out = np.stack([np.bincount(d, weights=col, minlength=m) for col in mat.T], 1)
    den = np.stack([np.bincount(d, weights=col, minlength=m) for col in valid.T], 1)
    out /= den + 0.5
    for j in (0, 1):
        z = out[h == j]
        out[h == j] = ((z - z.mean(0)) / z.std(0).clip(0.03)).clip(-4.0, 4.0)
    return 0.5 * (out[:, 10:20] + out[:, 20:])


def matched_overlap(a, b, u, v, overlap, active, nonfocal, query, rng):
    donor = np.flatnonzero(active & nonfocal)
    sample = rng.choice(donor, 180000, replace=False)
    assert nonfocal[sample].all() and not np.intersect1d(query, sample).size
    valid = active[query]
    target = query[valid]

    def point(i):
        return np.column_stack(
            (
                np.log1p(a[i]),
                np.log1p(b[i]),
                0.55 * np.log(u[i] / a[i]),
                0.55 * np.log(v[i] / b[i]),
            )
        )

    ref = cKDTree(point(sample))
    dist, ix = ref.query(point(target), k=192, workers=1)
    target_rate = overlap[target] / np.minimum(a[target], b[target])
    pool = sample[ix]
    rate = overlap[pool] / np.minimum(a[pool], b[pool])
    weights = 1 / (1 + (dist / (0.025 + dist[:, [-1]])) ** 2)
    weights /= weights.sum(1)[:, None]

    def mean(x):
        return np.sum(x * weights, axis=1)

    mean_rate = mean(rate)
    sd = np.sqrt(0.013 + mean((rate - mean_rate[:, None]) ** 2))
    percentile = mean(
        (rate < target_rate[:, None]) + 0.5 * (rate == target_rate[:, None])
    )
    score = ndtri((191 * percentile + 0.5) / 192)
    zero = (target_rate == 0).astype(float) - mean(rate == 0)
    full = (target_rate == 1).astype(float) - mean(rate == 1)
    out = np.zeros((len(query), 5))
    out[valid] = np.column_stack([score, abs(score), (target_rate - mean_rate) / sd, zero, full])
    return out


def balance(ordinal):
    tab = pq.ParquetFile(D / "df_nodes.parquet")

    h = node_feature(tab, 0)
    np.testing.assert_array_equal(read_column(tab, "index"), np.arange(len(h)))
    ids = arr("focal_ids")
    which = np.flatnonzero(h[ids] == 0)
    members = np.flatnonzero(h == 0)
    query = np.searchsorted(members, ids[which])
    np.testing.assert_array_equal(members[query], ids[which])
    nonfocal = np.ones(len(members), bool)
    nonfocal[query] = False
    rng = np.random.default_rng(58412)

    def col(j):
        x = node_feature(tab, j)[members]
        assert np.isfinite(x).all()
        z = np.unique(x, return_inverse=True)[1].astype("i")
        np.testing.assert_array_equal(z[query], ordinal[which, j])
        return z

    use = np.ones(len(query), bool)
    adjusted = []
    for row in FAMILIES:
        total, a, b, u, v = map(col, row)
        k = a + b - total
        maximum = np.minimum(a, b)
        active = maximum > 0
        assert (k >= 0).all() and (k <= maximum).all()
        assert (u >= a).all() and (v >= b).all()
        adjusted.append(matched_overlap(a, b, u, v, k, active, nonfocal, query, rng))
        use &= active[query]
    left, right = adjusted
    x, y = left[:, 0], right[:, 0]
    cross = np.column_stack(
        [
            x * y, abs(x - y), x - y, x * y < 0, np.minimum(x, y), np.maximum(x, y),
            left[:, 3] - right[:, 3], left[:, 4] - right[:, 4],
        ]
    ) * use[:, None]

    def norm(x):
        out = np.zeros((len(ids), x.shape[1]), dtype="f")
        out[which] = ((x - x.mean(0)) / x.std(0).clip(0.08)).clip(-4, 4)
        return out

    return np.hstack((norm(np.hstack(adjusted)), norm(cross)))


def grid(x, reference, query):
    sample = x[reference]
    half = sample.min() == 0
    v, f = np.unique(sample, return_counts=True)
    if (v == 0).any():
        f = f[v != 0]
        v = v[v != 0]

    def probability(values):
        z = ndtr(values.astype(float))
        return 2 * z - 1 if half else z

    u = probability(v)
    mid = np.cumsum(f) - 0.5 * f
    n = f.sum()
    q = probability(x[query])
    missing = x[query] == 0
    assert np.isfinite(q).all() and len(v) > 2
    u = np.r_[0, u, 1]
    mid = np.r_[0, mid, n]

    def ratio(radius):
        j = (np.searchsorted(u, q - radius, side="right") - 1).clip(0, len(u) - 1)
        k = np.searchsorted(u, q + radius, side="left").clip(0, len(u) - 1)
        expected = n * (u[k] - u[j])
        observed = mid[k] - mid[j]
        z = np.log((observed + 20) / (expected + 20))
        return np.where(missing, 0, z)

    broad = ratio(WIDE)
    return ratio(NARROW) - broad, broad, missing


def shortlist(table, cols, s1, s2, check):
    stats = []

    for j in cols:
        x = node_feature(table, j)
        a, _, skip = grid(x, s1, check)
        b, _, _ = grid(x, s2, check)
        a = a[~skip]
        b = b[~skip]
        if len(a) < 400:
            continue
        a -= a.mean()
        b -= b.mean()
        cov = (a * b).mean()
        corr = cov / max(a.std() * b.std(), 1e-10)
        if corr >= 0.8:
            stats.append((int(j), float(max(cov, 0) ** 0.5)))
    stats.sort(key=lambda item: -item[1])
    best = [j for j, _ in stats[:COUNT]]
    assert len(best) == COUNT
    return best


def standard(x, training):
    mu = x[training].mean(0)
    sd = x[training].std(0).clip(0.07)
    return ((x - mu) / sd).clip(-4, 4).astype("f")


def recover(query, train, keys, table, reference):
    local = []
    broad = []
    zero = []
    for j in keys:
        x = node_feature(table, j)
        narrow, wide, miss = grid(x, reference, query)
        for scores, dest in [(narrow, local), (wide, broad)]:
            obs = train[~miss[train]]
            scores = standard(scores, obs)
            scores[miss] = 0
            dest.append(scores)
        zero.append(miss.astype("f"))
    target = np.column_stack(local)
    coarse = np.column_stack(broad)
    masks = np.column_stack(zero)
    packed = np.load(F.parent / "papers/packed.npy", mmap_mode="r")
    attrs = packed[query].astype("f") / 30.0
    del packed
    ix = np.flatnonzero(attrs[train].std(0) > 0.025)
    raw = standard(attrs[:, ix], train)
    expanded = np.column_stack(
        (raw, 0.55 * standard(abs(raw), train), target, coarse, standard(masks, train))
    )
    names = np.r_[ix, ix, keys, keys, keys]
    X = expanded - expanded[train].mean(0)
    Y = np.hstack((target, masks))
    mu = Y[train].mean(0)
    Z = Y - mu
    gram = (X[train].T @ X[train]).astype(float)
    product = (X[train].T @ Z[train]).astype(float)
    gram += np.eye(len(gram)) * (0.055 * len(train))
    pred = np.zeros(Y.shape)
    for a, j in enumerate(keys):
        keep = names != j
        ids = [a, a + len(keys)]
        w = np.linalg.solve(gram[np.ix_(keep, keep)], product[np.ix_(keep, ids)])
        pred[:, ids] = X[:, keep] @ w + mu[ids]
    fitted, probability = np.split(pred, 2, axis=1)
    error = (target - fitted) * (1 - masks)
    prob = probability.clip(0.01, 0.99)
    lack = (masks - prob) / np.sqrt(0.04 + prob * (1 - prob))

    def pair(a):
        return standard(np.column_stack((a, abs(a))), train)

    good = (masks[train].mean(0) > 0.02) & (masks[train].mean(0) < 0.98)
    return {"masked": pair(error), "zero": pair(lack[:, good])}


def gridmass(support):
    table = pq.ParquetFile(D / "df_nodes.parquet")
    h = node_feature(table, 0).astype("i")
    np.testing.assert_array_equal(read_column(table, "index"), np.arange(len(h)))
    focal = arr("focal_ids")
    np.testing.assert_array_equal(h[focal], arr("mean_features")[:, 0])
    skip = np.zeros(len(h), bool)
    skip[focal] = True
    m = len(focal)
    out = {}
    for t in (0, 1):
        rng = np.random.default_rng(36112 + t)
        hidden = rng.permutation(np.flatnonzero((~skip) & (h == t)))
        check, fit, hold, ref = np.split(hidden, [15000, 51000, 61000])
        s1, s2 = np.array_split(ref, 2)
        s1, s2 = np.sort(s1), np.sort(s2)
        cols = np.flatnonzero((support[t] >= 20) & (support[t] <= 80000))
        best = shortlist(table, cols, s1, s2, check)
        here = np.flatnonzero(h[focal] == t)
        query = np.r_[fit, hold, focal[here]]
        train = np.arange(len(fit))
        assert not np.intersect1d(query, np.r_[ref, check]).size
        fields = recover(query, train, best, table, np.sort(ref))
        for key, values in fields.items():
            block = np.zeros((m, values.shape[1]), "f")
            block[here] = values[-len(here) :]
            out.setdefault(key, []).append(block)
    return np.column_stack((*out["masked"], *out["zero"]))


def build_tree_fields():
    codes, support = population(arr("mean_features")[:, :245])
    for name, make, args in (
        ("cohesion", cohesion, ()),
        ("radius", radius, ()),
        ("gridmass", gridmass, (support,)),
        ("balance", balance, (codes,)),
    ):
        path = C / "goal" / f"{name}_fields.npz"
        if path.is_file():
            continue
        primary = make(*args)
        if len(primary) != len(codes) or not np.isfinite(primary).all():
            raise ValueError(f"Invalid {name} features")
        atomic(path, {"primary": primary})

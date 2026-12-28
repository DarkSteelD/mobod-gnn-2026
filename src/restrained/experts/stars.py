import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from data import C, D, arr, atomic, read_column
from restrained.experts.routes import exclude, exclusions

CORE = [(11,), (29,), (47,)]
COUNTS = [(13, 17), (15, 19), (13, 15), (17, 19)]
PAIRS = [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (29, 31), (47, 48)]


def blocked_graph(base=None):
    from restrained.experts.graph import extra_graphs, graphs

    blocked = (exclude() if base is None else base).astype(bool)
    idx = np.arange(blocked.shape[0])
    for bank in (graphs(idx), extra_graphs(idx)):
        for matrix in bank.values():
            blocked = blocked + matrix.astype(bool) + matrix.T.astype(bool)
    assert not (blocked != blocked.T).nnz and blocked.diagonal().all()
    return blocked


def edge_reader():
    parquet = pq.ParquetFile(D / "df_edges.parquet")

    def read(key):
        return read_column(parquet, key)

    return read


def limits(index, values, size, upper):
    low = np.full(size, upper, "i")
    high = np.full(size, -1, "i")
    np.minimum.at(low, index, values)
    np.maximum.at(high, index, values)
    return low, high


def endpoints(m):
    read = edge_reader()
    src, dst = [read("index" + str(j)).astype("i") for j in (1, 2)]
    n = max(src.max(), dst.max()) + 1
    q = dst.max() + 1
    nonself = np.flatnonzero(src != dst)
    root = np.full(n, -1, "i")
    peer = np.full(n, -1, "i")
    root[dst[nonself]] = nonself
    peer[src[nonself]] = nonself
    both = np.flatnonzero((root >= 0) & (peer >= 0))
    assert np.all(root[:m] >= 0) and np.array_equal(arr("focal_ids"), np.arange(m))
    direct = np.flatnonzero((dst < m) & (src != dst))
    outside = np.flatnonzero((src >= q) & (dst >= m) & (dst < q))
    assert not (src[direct] >= q).any()
    code = {}
    for a, b in PAIRS:
        x, y = read(a), read(b)
        assert np.array_equal(x[nonself], x[root[dst[nonself]]])
        assert np.array_equal(y[nonself], y[peer[src[nonself]]])
        values, own = np.unique(x[root[both]], return_inverse=True)
        levels = np.unique(y[nonself])
        other = np.searchsorted(levels, y[peer[both]])
        small, large = limits(own, other, len(values), len(levels))
        lo, hi = limits(other, own, len(levels), len(values))
        valid = (small == large) & (lo[small] == hi[small])
        raw = x[root[:m]]
        pos = np.searchsorted(values, raw).clip(0, len(values) - 1)
        ok = (values[pos] == raw) & valid[pos]
        matched = np.where(ok, small[pos], -1)
        z = np.searchsorted(levels, y[direct]).astype("i")
        terminal = (
            np.searchsorted(levels, y[outside]).astype("i")
            if a in (11, 29, 47)
            else None
        )
        code[a] = (matched, z, terminal)

    def level(k):
        x = read(k)
        return np.unique(x, return_inverse=True)[1].astype("i")

    rank = level(7)
    day = np.maximum(level(41), level(42))

    def importance(index):
        return (
            (0.4 + np.exp(-0.25 * rank[index]))
            * (0.55 + np.exp((day[index] - 92) * 0.08))
        ).astype("f")

    a, b = dst[direct], src[direct]
    use = b >= m
    weight = importance(direct)
    first = sparse.csr_matrix((weight[use], (a[use], b[use] - m)), shape=(m, q - m))
    terminal = src[outside] - q
    center = dst[outside] - m
    second = importance(outside)
    occurrence = sparse.csr_matrix(
        (np.ones(len(center), bool), (center, terminal)), shape=(q - m, n - q)
    )
    reach = first.astype(bool) @ occurrence
    shared = reach @ reach.T
    return code, a, weight, first, center, second, shared


def build_counterpart():
    blocked = blocked_graph(exclusions())
    m = blocked.shape[0]
    code, d, weight, first, center, second, shared = endpoints(m)
    out = {}

    def piece(keys, outer=False):
        a = np.zeros(m, "i8")
        b = np.zeros(len(center) if outer else len(d), "i8")
        use = np.ones(m, bool)
        for key in keys:
            x = code[key][0]
            y = code[key][2 if outer else 1]
            use &= x >= 0
            base = int(max(x.max(), y.max())) + 1
            a = a * base + x
            b = b * base + y
        levels, ix = np.unique(a[use], return_inverse=True)
        pos = np.searchsorted(levels, b).clip(0, len(levels) - 1)
        valid = levels[pos] == b
        A = sparse.csr_matrix(
            (np.ones(len(ix), "f"), (np.flatnonzero(use), ix)), shape=(m, len(levels))
        )
        if outer:
            B = first @ sparse.csr_matrix(
                (second[valid], (center[valid], pos[valid])),
                shape=(first.shape[1], len(levels)),
            )
        else:
            B = sparse.csr_matrix(
                (weight[valid], (d[valid], pos[valid])), shape=(m, len(levels))
            )
        df = np.bincount((A + B).indices, minlength=len(levels))
        keep = (df >= 2) & (df <= (180 if outer else 84))
        A, B = A[:, keep], B[:, keep]
        mult = (1 + df[keep]) ** (-0.24)
        for H in [A, B]:
            H.data = np.sqrt(H.data) * mult[H.indices].astype("f")
        return A, B

    def norm(mats):
        H = sparse.hstack(mats, format="csr")
        den = np.sqrt(0.3 + H.power(2).sum(1).A1)
        return (sparse.diags(1 / den) @ H).tocsr()

    def save(tag, M):
        rows = []
        cols = []
        weights = []
        for j, (lo, hi) in enumerate(zip(M.indptr, M.indptr[1:])):
            if lo == hi:
                continue
            v = M.data[lo:hi]
            ok = v > np.partition(v, -17)[-17] if len(v) > 16 else v > 0
            if not ok.any():
                continue
            rows.append(np.full(ok.sum(), j, "i"))
            cols.append(M.indices[lo:hi][ok])
            weights.append(v[ok])
        row, col, w = map(np.concatenate, (rows, cols, weights))
        w = np.sqrt(w / np.median(w)).clip(0.1, 3).astype("f")
        A = sparse.csr_matrix((w, (row, col)), shape=(m, m))
        assert not A.multiply(blocked).nnz and not A.diagonal().any()
        for s, value in zip("piv", [A.indptr, A.indices, A.data]):
            out[tag + "_" + s] = value

    def connect(name, parts, outer=False):
        A, B = map(norm, zip(*parts))
        Z = A @ B.T
        Z = Z - Z.multiply(blocked)
        if outer:
            Z = Z - Z.multiply(shared)
        Z.eliminate_zeros()
        save(name + "_receive", Z.tocsr())
        save(name + "_supply", Z.T.tocsr())

    basic = [piece(keys) for keys in CORE]
    connect("core", basic)
    for (j,), part in zip(CORE, basic):
        connect("root" + str(j), [part])
    connect("activity", [piece(keys) for keys in COUNTS])
    connect(
        "profile", [piece((13, 15, 17, 19)), piece((13, 15, 17)), piece((13, 15, 19))]
    )
    indirect = [piece(keys, True) for keys in CORE]
    connect("outside", indirect, True)
    connect("distant", [indirect[1]], True)
    atomic(C / "goal/counterpart_fields.npz", out)


def retrieve(X, blocked, k=16):
    v = np.sqrt(X.power(2).sum(1)).A1
    X.data *= np.repeat(1 / v.clip(0.01), np.diff(X.indptr))
    B = X.T.tocsr()
    pairs = []
    for j in range(0, X.shape[0], 160):
        span = slice(j, j + 160)
        scores = (X[span] @ B).toarray()
        scores[blocked[span].nonzero()] = 0
        cols = np.argpartition(scores, -k - 1, axis=1)[:, -k - 1 :]
        val = np.take_along_axis(scores, cols, axis=1)
        use = val > np.maximum(1.0e-6, val.min(1, keepdims=True))
        row, pos = np.nonzero(use)
        pairs.append((row + j, cols[row, pos], val[row, pos]))
    r, c, z = [np.concatenate(x) for x in zip(*pairs)]
    assert (
        len(z) > 0 and not np.asarray(blocked[r, c]).any() and np.bincount(r).max() <= k
    )
    weight = np.sqrt(z / np.median(z)).clip(0.1, 4).astype("f")
    W = sparse.csr_matrix((weight, (r, c)), shape=blocked.shape)
    assert not W.multiply(blocked).nnz
    return W


def tokens(x, y, weight, row, root_count, route=None, unordered=False, boost_on=True):
    live = (x > 0) & (y > 0)
    x, y = x[live], y[live]
    size = int(max(x.max(), y.max())) + 1
    if unordered:
        freq = 0.5 * (np.bincount(x, minlength=size) + np.bincount(y, minlength=size))
        key = np.minimum(x, y).astype("i8") * size + np.maximum(x, y)
    else:
        key = x.astype("i8") * size + y
    vals, idx, count = np.unique(key, return_inverse=True, return_counts=True)
    del key
    left, right = vals // size, vals % size
    if unordered:
        expected = freq[left] * freq[right] * (1 + (left != right)) / len(x)
    else:
        expected = np.bincount(x)[left] * np.bincount(y)[right] / len(x)
    boost = np.sqrt((count + 2) / (expected + 2)).clip(0.5, 3).astype("f")
    nr = root_count if route is None else route.shape[1]
    M = sparse.csr_matrix((weight[live], (row[live], idx)), shape=(nr, len(vals)))
    X = M if route is None else (route @ M).tocsr()
    df = np.bincount(X.indices, minlength=X.shape[1])
    keep = (df >= 2) & (df <= 120)
    if not boost_on:
        boost[:] = 1
    X = X[:, keep].tocsr()
    mult = (boost[keep] * (df[keep] + 1.0) ** (-0.24)).astype("f")
    X.data = np.sqrt(X.data) * mult[X.indices]
    assert X.dtype == np.float32 and np.all(np.isfinite(X.data))
    return X, df[keep]


def build_profiles():
    n = len(arr("focal_ids"))
    assert np.array_equal(arr("focal_ids"), np.arange(n))
    base = blocked_graph()
    read = edge_reader()

    def col(j):
        x = read(j)
        if isinstance(j, str):
            return x.astype("i")
        return np.searchsorted(np.unique(x), x).astype("i")

    s, d = col("index1"), col("index2")
    m = int(d.max()) + 1
    a = np.flatnonzero((d < n) & (s >= n)).astype("i")
    b = np.flatnonzero((d >= n) & (s >= m)).astype("i")
    u, v = d[a], s[a]
    center, term = d[b], s[b]
    assert v.max() < m and np.all(np.diff(center) >= 0)
    assert (len(a), len(b)) == (261524, 3329452)
    ptr = np.searchsorted(center, np.arange(m + 1)).astype("i")
    assert np.diff(ptr).max() <= 15
    rank = col(7)
    day = np.maximum(col(41), col(42))
    weights = ((0.2 + np.exp(-rank * 0.23)) * (0.4 + np.exp((day - 92) * 0.08))).astype(
        "f"
    )
    direct = sparse.csr_matrix((weights[a], (u, v)), shape=(n, m))
    T = sparse.csr_matrix(
        (np.ones(len(term), bool), term - m, ptr.copy()),
        shape=(m, int(term.max()) + 1 - m),
    )
    T.sum_duplicates()
    assert T.nnz == len(term)
    M = direct.astype(bool) @ T
    common = M @ M.T
    blocked = base + common
    assert blocked.dtype == bool and (blocked != blocked.T).nnz == 0
    del base, M, T, common, s, d, day
    data = {}

    def save(name, pieces, cap=84, k=16):
        views = [x[:, freq <= cap] for x, freq in pieces]
        W = retrieve(sparse.hstack(views, format="csr", dtype="f"), blocked, k=k)
        for tag, vals in zip("piv", (W.indptr, W.indices, W.data)):
            data[name + "_" + tag] = vals

    fields = [(34, 33), (37, 38), (34, 37)]

    def prepare(fields, flat=False, boost_on=True):
        wt = weights[b]
        H = direct
        if flat:
            wt = np.ones_like(wt)
            H = H.copy()
            H.data[:] = 1
        return [
            tokens(col(left)[b], col(right)[b], wt, center, n, H, boost_on=boost_on)
            for left, right in fields
        ]

    raw = prepare(fields)
    save("profile", raw)
    save("narrow", raw, 42, 12)
    save("wide", raw, 120, 24)
    save("single", raw[:2])
    save("mutual", raw[2:])
    del raw
    save("flat", prepare(fields, flat=True))
    save("no_lift", prepare(fields, boost_on=False))
    save("dated", prepare([(34, 41), (37, 42), (35, 41), (36, 42)]))
    atomic(C / "goal/starcheck_fields.npz", data)
    data = {key: val for key, val in data.items() if key.startswith("profile_")}
    f, g = col(34), col(37)
    j = b[rank[b] < 10]
    owner = center[rank[b] < 10]
    assert np.bincount(owner).max() <= 10
    pairs = []
    for k in range(1, 10):
        left = np.flatnonzero(owner[k:] == owner[:-k]).astype("i")
        pairs.append((left, left + k))
    left, right = [np.concatenate(t) for t in zip(*pairs)]
    group = owner[left]
    assert np.array_equal(group, owner[right])
    lnk1, lnk2 = j[left], j[right]
    ww = np.sqrt(weights[lnk1] * weights[lnk2])
    save("star", [tokens(x[lnk1], x[lnk2], ww, group, n, direct, True) for x in (f, g)])
    del pairs, lnk1, lnk2, left, right, group, ww
    count = ptr[v + 1] - ptr[v]
    r = np.repeat(a, count)
    idx = np.arange(len(r), dtype="i") + np.repeat(
        ptr[v] - (np.cumsum(count, dtype="i") - count), count
    )
    assert np.array_equal(center[idx], np.repeat(v, count))
    w = b[idx]
    row = np.repeat(u, count)
    wt = weights[r] * weights[w]
    save("relay", [tokens(x[r], x[w], wt, row, n) for x in (f, g)])
    save("fork", [tokens(x[r], y[w], wt, row, n) for x, y in ((f, g), (g, f))])
    atomic(C / "goal/starpairs_fields.npz", data)


def build_stars():
    build_counterpart()
    build_profiles()

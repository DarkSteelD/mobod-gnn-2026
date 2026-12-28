import tempfile

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from data import C, D, arr, atomic, read_column

GRAPHS = {
    "vocabulary": ["all_recent16", "labels_combined16"],
    "vocabulary_check": [
        k + "_" + j + "16" for k in ("all", "labels") for j in ("cut", "slow", "fast")
    ],
}

VIEWS = {
    "labels": ([23, 60, 105, 118, 164, 166], [23, 60, 105, 118]),
    "spikes": ([184, 185, 211, 224, 236, 237], [45, 98, 103, 104, 106, 130, 131]),
    "cycles": ([195, 196, 203, 204], [14, 94, 134]),
}


def node_reader(limit=None):
    nodes = pq.ParquetFile(D / "df_nodes.parquet")

    def read(index):
        return read_column(nodes, f"node_feature_{index + 1}")[:limit]

    return read


def affinity():
    with np.load(C / "goal/affinity_map.npz") as data:
        return tuple(data[k] for k in ("s", "d", "rank", "day"))


def node_vocab(read, types, view):
    parts = []
    for typ, keys in enumerate(view):
        rows = np.flatnonzero(types == typ)
        for j in keys:
            levels, code = np.unique(read(j)[rows], return_inverse=True)
            parts.append(csr(rows, code, 1, (len(types), len(levels))))
    return sparse.hstack(parts, format="csr")


def norm(A):
    A = A.tocsr()
    z = np.sqrt(A.power(2).sum(axis=1)).A1
    A.data *= np.repeat(1 / z.clip(0.0001), np.diff(A.indptr))
    return A


def csr(row, col, weight, shape):
    A = sparse.csr_matrix(
        (np.broadcast_to(weight, len(row)), (row, col)), shape=shape, dtype="f"
    )
    A.eliminate_zeros()
    return A


def retrieve(name, rows, forbidden, out, width=16):
    n = forbidden.shape[0]
    chosen = []
    scores = []
    for left in range(0, n, 128):
        sl = slice(left, min(n, left + 128))
        values = rows(sl).toarray()
        values[forbidden[sl].nonzero()] = 0
        idx = np.argpartition(values, -width - 1, axis=1)[:, -width - 1 :]
        top = np.take_along_axis(values, idx, axis=1)
        cutoff = np.maximum(top.min(1), 1e-6)
        use = top > cutoff[:, None]
        row, col = np.nonzero(use)
        chosen.append(np.column_stack([row + left, idx[row, col]]))
        scores.append(top[row, col])
    row, col = np.vstack(chosen).astype("i").T
    z = np.concatenate(scores)
    assert len(z) and not np.asarray(forbidden[row, col]).any()
    assert np.all(row != col) and np.bincount(row).max() <= width
    weight = np.sqrt(z / np.median(z)).clip(0.1, 3).astype("f")
    for label, q in zip("ijw", (row, col, weight)):
        out[name + "_" + label] = q


def make_forbidden(n, m, size, s, d, first, terminal, ptr):
    direct = (d < n) & (s != d)
    A = csr(d[direct], s[direct], 1, (n, m)) + sparse.eye(n, m, dtype="f", format="csr")
    T = sparse.csr_matrix(
        (np.ones(len(terminal), "f"), terminal - m, ptr.copy()), shape=(m, size - m)
    )
    B = first @ T
    exclude = (A @ A.T + B @ B.T).astype(bool)

    for family, tags in GRAPHS.items():
        with np.load(C / "goal" / (family + "_fields.npz")) as data:
            for key in tags:
                a, b = [data["g_" + key + "_" + j] for j in "ij"]
                E = csr(a, b, 1, (n, n)).astype(bool)
                exclude = exclude + E + E.T
    assert np.all(exclude.diagonal()) and (exclude != exclude.T).nnz == 0

    return exclude.tocsr()


def conditional_block(field1, field2, center, terminal, weight, first, n):
    a = field1[center]
    b = field2[terminal]
    width = int(field2.max()) + 1
    key = a.astype("i8") * width + b
    levels, j = np.unique(key, return_inverse=True)
    counts = np.bincount(field1[np.unique(center)], minlength=int(field1.max()) + 1)
    total = counts[levels // width]
    H = csr(center, j, weight, (first.shape[1], len(levels)))
    paired = np.bincount(H.indices, minlength=len(levels))
    keep = (paired >= 2) & (paired <= 160) & (paired <= 0.6 * total)
    H = H[:, keep]
    prob = (paired[keep] + 1) / (total[keep] + 2)
    scale = np.sqrt(np.log(1 / prob) * np.log1p(len(center) / total[keep]))
    H.data = np.sqrt(H.data) * scale[H.indices].astype("f")
    H = norm(H)
    X = (first @ H).tocsr()
    df = np.bincount(X.indices, minlength=X.shape[1])
    keep = (df >= 2) & (df <= 180)
    X = X[:, keep]
    X.data = np.sqrt(X.data) * np.log1p(n / df[keep][X.indices]).astype("f")
    return norm(X)


def outside_fields():
    n = len(arr("focal_ids"))
    assert np.array_equal(arr("focal_ids"), np.arange(n))
    edges = pq.ParquetFile(D / "df_edges.parquet")
    node = node_reader()

    def edge(k):
        if isinstance(k, str):
            return read_column(edges, k).astype("i")
        x = read_column(edges, k)
        return np.searchsorted(np.unique(x), x).astype("i")

    s, d = edge("index1"), edge("index2")
    m = int(d.max()) + 1
    assert np.all(np.diff(d) >= 0)
    h = node(0).astype("i")
    assert np.array_equal(h[:n], arr("mean_features")[:, 0])
    a = np.flatnonzero((d < n) & (s >= n))
    b = np.flatnonzero((d >= n) & (s >= m))
    root, peer = d[a], s[a]
    center, terminal = d[b], s[b]
    rank = edge(7)
    last = np.maximum(edge(41), edge(42))
    w1 = (
        (0.20 + np.exp(-0.14 * (92 - last[a]))) * (0.6 + np.exp(-0.24 * rank[a]))
    ).astype("f")
    w2 = (
        (0.30 + np.exp(-0.08 * (92 - last[b]))) * (0.7 + np.exp(-0.20 * rank[b]))
    ).astype("f")
    first = csr(root, peer, w1, (n, m))
    ptr = np.searchsorted(center, np.arange(m + 1))
    forbidden = make_forbidden(n, m, len(h), s, d, first, terminal, ptr)
    del a, b, s, d, last, rank, ptr

    def encode(j, k):
        code = np.empty(len(h), "i")
        offset = 0
        for typ, field in enumerate([j, k]):
            sel = h == typ
            x = node(field)[sel]
            assert np.isfinite(x).all()
            levels, idx = np.unique(x, return_inverse=True)
            code[sel] = idx + offset
            offset += len(levels)
        return code

    cache = {}
    direct = []
    indirect = []
    layout = [
        (23, 23), (105, 105), (118, 118), (60, 60), (166, 23),
        (195, 14), (184, 45), (185, 103), (236, 104),
    ]
    for j, k in layout:
        code = encode(j, k)
        if j in (23, 105, 118, 60, 166, 195):
            cache[j] = code
        levels = int(code.max()) + 1
        A = csr(center, code[terminal], w2, (m, levels))
        df = np.bincount(A.indices, minlength=levels)
        keep = (df >= 2) & (df <= 200)
        A = A[:, keep]
        scale = np.log1p(m / df[keep]).astype("f")
        A.data = np.sqrt(A.data) * scale[A.indices]
        B = csr(np.arange(m), code[:m], 1, (m, levels))[:, keep]
        B.data *= scale[B.indices]
        indirect.append(A)
        direct.append(B)

    outer = norm(sparse.hstack(indirect, format="csr"))
    local = norm(sparse.hstack(direct, format="csr"))
    del A, B, direct, indirect
    A = norm(first @ outer)
    B = norm(first @ local + 1.8 * local[:n])
    out = {}
    At = A.T.tocsr()
    Bt = B.T.tocsr()
    retrieve("outside", lambda sl: A[sl] @ At, forbidden, out)
    retrieve("cross", lambda sl: A[sl] @ Bt + B[sl] @ At, forbidden, out)
    A = B = At = Bt = local = None
    outerT = outer.T.tocsr()
    reach = norm(first.copy())
    back = reach.T.tocsr()

    def square(sl):
        left = reach[sl]
        picked = left.indices
        unique, inverse = np.unique(picked, return_inverse=True)
        reduced = sparse.csr_matrix(
            (left.data, inverse, left.indptr), shape=(left.shape[0], len(unique))
        )
        S = outer[unique] @ outerT
        S.data *= S.data
        return (reduced @ S) @ back

    retrieve("contacts", square, forbidden, out)
    outer = outerT = reach = back = None
    paths = [(23, 23), (105, 23), (118, 23), (60, 23), (166, 166), (195, 195)]
    levels = [
        conditional_block(cache[j], cache[k], center, terminal, w2, first, n)
        for j, k in paths
    ]
    X = norm(sparse.hstack(levels, format="csr"))
    del levels, cache
    Xt = X.T.tocsr()
    retrieve("conditional", lambda sl: X[sl] @ Xt, forbidden, out)
    return out


def topk(M, k):
    M = M.tocsr()
    M.eliminate_zeros()
    M.sort_indices()
    rows = []
    cols = []
    vals = []
    for start_row in range(0, M.shape[0], 128):
        b = M[start_row : start_row + 128].tocoo()
        if not b.nnz:
            continue
        order = np.lexsort((b.col, -b.data, b.row))
        cnt = np.bincount(b.row)
        start = np.cumsum(cnt) - cnt
        take = order[np.arange(len(order)) - start[b.row[order]] < k]
        rows.append(b.row[take] + start_row)
        cols.append(b.col[take])
        vals.append(b.data[take])
    r, c, x = [np.concatenate(t) for t in [rows, cols, vals]]
    assert (r != c).all()
    return sparse.csr_matrix((x, (r, c)), shape=M.shape)


def support():
    m = len(arr("focal_ids"))
    with np.load(C / "goal/affinity_map.npz") as G:
        s, d = G["s"], G["d"]
    u = np.arange(m)
    seen = sparse.csr_matrix(
        (np.ones(m + len(s), "f"), (np.r_[d, u], np.r_[s, u])), shape=(m, s.max() + 1)
    )
    direct = (seen @ seen.T).sign()
    groups = [sparse.csr_matrix((m, m), dtype="f") for _ in range(2)]
    for tag, terms in GRAPHS.items():
        with np.load(C / "goal" / (tag + "_fields.npz")) as v:
            for key in terms:
                r, c, x = [v["g_" + key + "_" + t] for t in "ijw"]
                M = sparse.csr_matrix((x, (r, c)), shape=(m, m))
                j = int(key.startswith("all_"))
                groups[j] = groups[j] + M * 0.25
    A = groups[0] + groups[1]
    forbid = (direct + A + A.T).sign().tocsr()
    return groups, forbid


def normalize(M):
    d1 = np.asarray(M.sum(1)).ravel()
    d2 = np.asarray(M.sum(0)).ravel()
    return (
        sparse.diags(1 / np.sqrt(d1.clip(3)))
        @ M
        @ sparse.diags(1 / np.sqrt(d2.clip(3)))
    )


def store_topk(bank, name, overlap, blocked, width=18, bounds=(0.15, 4)):
    overlap -= overlap.multiply(blocked)
    overlap.eliminate_zeros()
    matrix = topk(overlap, width)
    assert matrix.nnz and not matrix.multiply(blocked).nnz
    scores = np.sqrt(matrix.data / np.median(matrix.data)).clip(*bounds)
    bank[name + "_p"] = matrix.indptr
    bank[name + "_i"] = matrix.indices
    bank[name + "_v"] = scores.astype("f")


def route_fields():
    groups, forbid = support()
    A = groups[0] + groups[1]
    data = {}

    def save(label, matrix, blocked=forbid):
        store_topk(data, label, matrix, blocked, 24, (0.12, 4))

    save("reverse", A.T.tocsr(), A.sign())
    B = normalize(A)
    save("walk", B @ B)
    save("out", B @ B.T)
    save("in", B.T @ B)
    save("back", B.T @ B.T)
    U, V = map(normalize, groups)
    save("cross", U @ V + V @ U)
    save("local", U @ U + V @ V)
    return data


def profile_spaces():
    s, d, r, last = affinity()
    q = s.max() + 1
    read = node_reader(q)
    h = read(0).astype("i")
    m = len(arr("focal_ids"))
    assert np.array_equal(h[:m], arr("mean_features")[:, 0])
    targets = np.arange(m)
    reach = sparse.csr_matrix(
        (np.ones(m + len(s), "f"), (np.r_[d, targets], np.r_[s, targets])), shape=(m, q)
    )
    forbidden = (reach @ reach.T).astype("bool")
    labels = {name: node_vocab(read, h, keys) for name, keys in VIEWS.items()}
    labels["all"] = sparse.hstack(list(labels.values()), format="csr")
    for name in ["labels", "all"]:
        w = (
            np.ones(len(d), "f")
            if name == "labels"
            else (0.15 + np.exp(-0.14 * (92 - last))) * (0.6 + np.exp(-0.24 * r))
        )
        A = (
            sparse.csr_matrix((w.astype("f"), (d, s)), shape=(m, q)) @ labels[name]
            + 2 * labels[name][:m]
        )
        freq = np.bincount(A.indices, minlength=A.shape[1])
        use = (freq >= 2) & (freq <= 240)
        A = A[:, use].tocsr()
        A.data = np.sqrt(A.data) * np.log1p(m / freq[use][A.indices])
        B = sparse.diags(1 / np.sqrt(A.power(2).sum(axis=1)).A1.clip(1)) @ A
        yield name, B, forbidden


def reranked_fields():
    groups, forbid = support()
    M = groups[0] + groups[1]
    m = M.shape[0]
    out = {}

    def store(name, W):
        W = W.tocsr()
        W.eliminate_zeros()
        W.sort_indices()
        assert W.nnz and not W.diagonal().any()

        for k, x in zip("piv", [W.indptr, W.indices, W.data.astype("f")]):
            out[name + "_" + k] = x

    back = M.T.tocsr()
    back -= back.multiply(M.sign())
    back.eliminate_zeros()
    back.data = np.sqrt(back.data / np.median(back.data)).clip(0.12, 4)
    store("reverse8", topk(back, 8))
    store("uncapped", back)
    for name, B, literal in profile_spaces():
        with tempfile.TemporaryFile(dir=C) as fd:
            z = np.memmap(fd, mode="w+", shape=(m, m), dtype="f")
            env = np.empty(m, "f")
            for left in range(0, m, 192):
                sl = slice(left, left + 192)
                a = (B[sl] @ B.T).toarray()
                a[literal[sl].nonzero()] = 0
                env[sl] = np.partition(a, -10, axis=1)[:, -10:].mean(1)
                z[sl] = a

            rows = []
            for left in range(0, m, 192):
                sl = slice(left, left + 192)
                a = z[sl].copy()
                a[forbid[sl].nonzero()] = 0
                cs = 2 * a - env[sl, None] - env[None, :]
                cs[a < 1.0e-6] = -np.inf
                idx = np.argpartition(cs, -16, axis=1)[:, -16:]
                r = np.arange(len(idx)).repeat(16)
                c = idx.ravel()
                vals = a[r, c]
                valid = vals > 1.0e-6
                rows.append((r[valid] + left, c[valid], vals[valid]))
            del z
        a, b, w = [np.concatenate(items) for items in zip(*rows)]
        assert (a != b).all() and not np.asarray(forbid[a, b]).any()
        w = np.sqrt(w / np.median(w)).clip(0.1, 3)
        G = sparse.csr_matrix((w, (a, b)), shape=(m, m))
        store(name + "_csls", G)
        store(name + "_in", topk(G.T.tocsr(), 24))
    return out


def adjacent_fields():
    _, forbid = support()
    node = arr("mean_features")
    m = len(node)
    with np.load(C / "goal/ordinal.npz") as d:
        codes = d["codes"]
        size = d["support"]
    assert len(codes) == m
    bank = {}
    for kind in ["known", "common", "exclusive"]:
        allrows = []
        symbols = []
        step = []
        count = []
        n = 0
        for typ in [0, 1]:
            ids = np.flatnonzero(node[:, 0] == typ)
            previously = {k for view in VIEWS.values() for k in view[typ]}
            for j in np.flatnonzero(size[typ] >= 12):
                block = (
                    "known"
                    if j in previously
                    else ("common" if size[1 - typ, j] > 1 else "exclusive")
                )
                if kind != block:
                    continue
                levels, z, cnt = np.unique(
                    codes[ids, j], return_inverse=True, return_counts=True
                )
                valid = (cnt >= 2) & (cnt <= 32)
                rows = valid[z]
                if rows.sum() < 85:
                    continue
                level = levels[valid]
                uid = np.cumsum(valid) - 1
                allrows.append(ids[rows])
                symbols.append(n + uid[z[rows]])
                step.append(n + np.flatnonzero(np.diff(level) == 1))
                count.append(cnt[valid])
                n += valid.sum()
        a, b, k, nobs = map(np.concatenate, (allrows, symbols, step, count))

        X = sparse.csr_matrix(
            ((1 + nobs[b].astype("f")) ** (-0.31), (a, b)), shape=(m, n)
        )
        equal = X @ X.T
        near = X[:, k] @ X[:, k + 1].T
        near += near.T
        for key, A in [("equal", equal), ("near", near)]:
            A -= A.multiply(forbid)
            A.eliminate_zeros()
            assert not A.diagonal().any() and not A.multiply(forbid).nnz
            bank[kind + "_" + key] = A

    keys = ["known", "common", "exclusive"]
    same = sum(bank[k + "_equal"] for k in keys)
    near = sum(bank[k + "_near"] for k in keys)
    out = {}
    for name, matrix in [
        ("all_signed", same - 0.5 * near),
        ("known_exact", bank["known_equal"]),
    ]:
        matrix = matrix.tocsr()
        matrix.eliminate_zeros()
        matrix.data = matrix.data.astype("f") * 3
        for ch, v in zip("piv", [matrix.indptr, matrix.indices, matrix.data]):
            out[name + "_" + ch] = v
    return out


def exclusions():
    _, forbidden = support()
    forbidden = forbidden.astype(bool)
    sources = {
        "routes": ["reverse", "walk", "in", "out"],
        "rerank": [
            "reverse8", "uncapped", "labels_csls", "all_csls", "labels_in", "all_in"
        ],
        "adjacent": ["all_signed", "known_exact"],
        "horizon": ["outside", "cross", "contacts", "conditional"],
    }
    for family, keys in sources.items():
        with np.load(C / "goal" / (family + "_fields.npz")) as saved:
            for key in keys:
                index = saved[key + "_i"]
                values = np.ones(len(index), bool)
                if key + "_p" in saved:
                    coords = (values, index, saved[key + "_p"])
                else:
                    coords = (values, (index, saved[key + "_j"]))
                edges = sparse.csr_matrix(coords, shape=forbidden.shape)
                forbidden += edges
                forbidden += edges.T
    assert forbidden.diagonal().all() and not (forbidden != forbidden.T).nnz
    return forbidden


def exclude():
    return exclusions().astype("f")


def edge_reader(m):
    table = pq.ParquetFile(D / "df_edges.parquet")
    a, b = read_column(table, "index1"), read_column(table, "index2")
    keep = (b < m) & (a != b)
    s, d, rank, day = affinity()
    assert len(d) == 261657
    assert np.array_equal(s, a[keep]) and np.array_equal(d, b[keep])

    def read(k, levels=False):
        raw = read_column(table, k)
        if levels:
            return np.searchsorted(np.unique(raw), raw[keep]).astype("i8")
        return raw[keep]

    weights = (0.4 + np.exp(-rank * 0.25)) * (0.55 + np.exp((day - 92) * 0.08))
    return d, weights.astype("f"), read


def edge_fields(blocked, varied=False):
    m = blocked.shape[0]
    d, wt, read = edge_reader(m)
    level = {}

    def edge(k):
        if k not in level:
            level[k] = read(k, levels=True)
        return level[k]

    def tokens(fields, maximum=84, weighted=True):
        pieces = []
        for spec in fields:
            spec = (spec,) if isinstance(spec, int) else spec
            code = np.zeros(len(d), dtype="i8")
            for j in spec:
                c = edge(j)
                code = code * (c.max() + 1) + c
            vals = np.unique(code, return_inverse=True)[1]
            h = csr(d, vals, wt if weighted else 1, (m, int(vals.max()) + 1))
            degree = np.bincount(h.indices, minlength=h.shape[1])
            valid = (degree >= 2) & (degree <= maximum)
            h = h[:, valid]
            if h.nnz:
                h.data = np.sqrt(h.data) * (degree[valid][h.indices] + 1.0) ** (-0.24)
                pieces.append(h)
        X = sparse.hstack(pieces, format="csr", dtype="f")
        denom = np.sqrt(X.power(2).sum(1).A1 + 0.12)
        return sparse.diags(1.0 / denom) @ X

    bank = {}

    def save(name, X, k=18):
        store_topk(bank, name, (X @ X.T).tocsr(), blocked, k)

    other = [3, 12, 31, 48]
    dated = [(34, 41), (37, 42), (35, 41), (36, 42), (34, 33), (37, 38)]
    if varied:
        for name, cols in [("other", other), ("dated", dated)]:
            for tag, lim, w, k in [
                ("narrow", 42, True, 12),
                ("wide", 120, True, 24),
                ("flat", 84, False, 18),
            ]:
                save(name + "_" + tag, tokens(cols, lim, w), k)
            for half in (0, 1):
                save(name + "_part" + str(half), tokens(cols[half::2]))
        return bank
    save("volume", tokens([34, 35, 36, 37]))
    save("status", tokens([21, 23, 25, 27]))
    save(
        "calendar", tokens([(41, 42), (43, 44), (41, 45), (42, 46), (41, 43), (42, 44)])
    )
    save("dated", tokens(dated))
    save("other", tokens(other))
    save(
        "root",
        tokens([11, 29, 47, (13, 17), (14, 18), (15, 19), (16, 20)], weighted=False),
    )
    return bank


def singular_fields(blocked):
    m = blocked.shape[0]
    d, w, read = edge_reader(m)
    bank = {}
    for j in [3, 31, 12, 48]:
        values, code = np.unique(read(j), return_inverse=True)
        X = sparse.csr_matrix((w, (d, code)), shape=(m, len(values)))
        freq = np.bincount(X.indices, minlength=X.shape[1])
        valid = freq <= 84
        X = X[:, valid]
        X.data = np.sqrt(X.data) * (freq[valid][X.indices] + 1.0) ** (-0.24)
        X = sparse.diags(1.0 / np.sqrt(X.power(2).sum(1).A1 + 0.12)) @ X
        left = np.flatnonzero(np.diff(np.flatnonzero(valid)) == 1)
        B = X[:, left] @ X[:, left + 1].T
        store_topk(bank, f"equal{j}", X @ X.T, blocked)
        store_topk(bank, f"near{j}", B + B.T, blocked)
    return bank


def port_fields(blocked):
    m = blocked.shape[0]
    s, d, r, day = affinity()
    q = s.max() + 1
    col = node_reader(q)
    h = col(0).astype("i")
    views = [VIEWS["labels"], [a + b for a, b in zip(VIEWS["spikes"], VIEWS["cycles"])]]
    bank = {}

    def save(name, a, b):
        store_topk(bank, name, (a @ b.T).tocsr(), blocked, 16, (0.10, 3))

    def norm(mat):
        return sparse.diags(1.0 / np.sqrt(mat.power(2).sum(1).A1 + 1.0)) @ mat

    rel = np.where(h[d] == h[s], 0, 1)
    weight = (0.5 + np.exp(-r * 0.23)) * (0.3 + np.exp((day - 92) * 0.11))

    def contacts(mask):
        return sparse.csr_matrix(((weight * mask).astype("f"), (d, s)), shape=(m, q))

    E = sparse.eye(m, q, format="csr", dtype="f")
    src = contacts(1)
    for name, view in zip(["first", "second"], views):
        P = node_vocab(col, h, view)
        cnt = np.bincount(((E + src) @ P).indices, minlength=P.shape[1])
        valid = (cnt >= 2) & (cnt <= 112)
        P = P[:, valid]
        idf = np.log1p(m / cnt[valid]).astype("f")

        def vocab(W, P=P, idf=idf):
            u = (W @ P).tocsr()
            u.eliminate_zeros()
            u.data = np.sqrt(u.data) * idf[u.indices]
            return norm(u)

        a = vocab(E)
        b = vocab(src)
        save(name + "_receive", a, b)
        save(name + "_supply", b, a)
        save(name + "_partners", b, b)
        x, y = vocab(contacts(rel == 0)), vocab(contacts(rel == 1))
        save(name + "_same", x, x)
        save(name + "_cross", y, y)
    return bank


def build_routes():
    destination = C / "goal"
    destination.mkdir(parents=True, exist_ok=True)
    atomic(destination / "horizon_fields.npz", outside_fields())
    atomic(destination / "routes_fields.npz", route_fields())
    atomic(destination / "rerank_fields.npz", reranked_fields())
    atomic(destination / "adjacent_fields.npz", adjacent_fields())
    blocked = exclude()
    atomic(destination / "edgevalues_fields.npz", edge_fields(blocked))
    atomic(destination / "edgeperturb_fields.npz", edge_fields(blocked, varied=True))
    atomic(destination / "singular_fields.npz", singular_fields(blocked))
    atomic(destination / "port_fields.npz", port_fields(blocked))

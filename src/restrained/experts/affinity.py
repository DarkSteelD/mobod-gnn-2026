import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from data import C, D, arr, atomic, read_column
from restrained.spectral import category_edges, category_embedding, neighbor_edges


def affinity_map():
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    edges = pq.ParquetFile(D / "df_edges.parquet")

    def read(j):
        return read_column(nodes, f"node_feature_{j + 1}")

    h = read(0).astype("i")
    m = len(arr("focal_ids"))
    assert np.array_equal(h[:m], arr("mean_features")[:, 0])
    src, dst = [read_column(edges, f"index{j}").astype("i") for j in (1, 2)]
    seen = (src >= m) & (dst >= m) & (src != dst)
    use = (dst < m) & (src != dst)
    s, d = src[use], dst[use]
    out = dict(s=s, d=d, source_type=h[s], target_type=h[d])

    def level(j):
        x = read_column(edges, j)
        return np.searchsorted(np.unique(x), x[use]).astype("i")

    out["day"] = np.maximum(level(41), level(42))
    out["count"] = level(45) + level(46)
    out["rank"] = level(7)
    pairs = [
        (105, 105),
        (118, 118),
        (23, 23),
        (60, 60),
        (166, 23),
        (195, 14),
        (186, 94),
        (164, 131),
    ]
    for j, (lo, hi) in enumerate(pairs):
        ids = np.zeros(len(h), "i")
        cats = []
        numbers = []
        for k, col in enumerate((lo, hi)):
            a = h == k
            lv, inv, cnt = np.unique(
                read(col)[a], return_inverse=True, return_counts=True
            )
            ids[a] = inv + sum(len(u) for u in cats)
            cats.append(lv)
            numbers.append(cnt)
        size = len(cats[0]) + len(cats[1])
        kind = np.repeat([0, 1], [len(t) for t in cats])
        pop = np.concatenate(numbers)[ids]
        sel = ids[src[seen]]
        rec = ids[dst[seen]]
        mat = sparse.csr_matrix(
            (np.ones(len(sel), "f"), (sel, rec)), shape=(size, size)
        )
        mat = mat + mat.T
        col = ids[s]
        row = ids[d]
        count = np.asarray(mat[row, col]).ravel()
        margins = mat @ np.eye(2)[kind]
        total = np.eye(2)[kind].T @ margins
        expected = margins[row, h[s]] * margins[col, h[d]] / total[h[d], h[s]].clip(1)
        lift = np.log((count + 2) / (expected + 2))
        sig = lift * np.sqrt(count / (count + 5))
        out["score" + str(j)] = sig.astype("f")
        out["freq" + str(j)] = np.maximum(pop[s], pop[d])
        out["exact" + str(j)] = row == col
        if j < 5:
            deg = margins.sum(1)
            inv_scale = (deg + 24) ** (-0.5)
            M = (
                mat.multiply(inv_scale[None, :])
                .multiply(inv_scale[:, None])
                .tocsr()
                .astype("f")
            )
            x = category_embedding(M, 690 + j)
            out["root" + str(j)] = x[ids[:m]]
            out["peer" + str(j)] = x[col]
    return out


def affinity_fields(data):
    d = data["d"]
    h = arr("mean_features")[:, 0].astype("i")
    m = len(h)
    off = np.searchsorted(d, np.arange(m))
    r = data["rank"]
    c = data["count"]
    last = data["day"]
    recent = np.exp(-0.13 * (92 - last))
    strong = np.exp(-0.36 * r)
    unit = np.ones(len(d), "f")
    out = {}
    fields = {}

    def add(fam, v):
        for typ in [0, 1]:
            sel = h == typ
            a = v[sel].astype(float)
            if a.std() < 1e-6:
                continue
            z = np.zeros(m, "f")
            z[sel] = ((a - a.mean()) / a.std()).clip(-5, 5)
            fields.setdefault(fam, []).append(z)

    def total(w):
        return np.bincount(d, weights=w, minlength=m)

    def agg(x, w):
        return (
            np.add.reduceat(x * w[:, None], off, axis=0) / total(w).clip(1e-4)[:, None]
        )

    def match(fam, w):
        count = total(w)
        add(fam, np.log1p(count))
        for value in (recent, strong, np.log1p(c), recent * (c <= 3), recent * (r < 5)):
            add(fam, total(w * value) / np.sqrt(count + 1))

    score = [data["score" + str(j)] for j in range(8)]
    exact = data["exact0"] & data["exact1"]
    rarity = np.maximum(data["freq0"], data["freq1"])
    for j, z in enumerate(score):
        positive = z.clip(0, 4)
        fam = "association" if j <= 4 else "controls"
        match(fam, positive)
        add(fam, np.maximum.reduceat(z, off))
        add(fam, total(z) / np.sqrt(total(unit)))
        add(fam, total(z * strong))
        add(fam, total(z * (last <= 64)) / np.sqrt(total(unit)))
    for j, k in [(0, 1), (0, 2), (1, 2), (0, 4), (1, 4), (0, 3), (1, 3)]:
        a, b = score[j], score[k]
        for w in [np.minimum(a, b).clip(0, 3), ((a > 0.3) & (b > 0.3)).astype("f")]:
            match("paired", w)
    for w in [
        exact,
        exact & (rarity < 50000),
        exact & (rarity < 5000),
        data["exact0"] & (data["freq0"] < 50000),
        data["exact1"] & (data["freq1"] < 50000),
        data["exact0"] & (score[1] > 0.4),
        data["exact1"] & (score[0] > 0.4),
    ]:
        match("equals", w)
    for w in [
        (score[0] + score[1]).clip(0, 4),
        np.maximum(score[0], score[1]).clip(0, 4),
        np.minimum(score[0], score[1]).clip(0, 4),
    ]:
        for a in [data["source_type"] == 0, data["source_type"] == 1]:
            match("profile", w * a)
    for j in range(5):
        x = data["peer" + str(j)]
        mu = agg(x, unit)
        top = agg(x, strong)
        fresh = agg(x, recent)
        signal = data["root" + str(j)]
        for a, b in [
            (mu, top),
            (mu, fresh),
            (signal, mu),
            (signal, top),
            (signal, fresh),
            (fresh, top),
        ]:
            add("alignment", np.sum(a * b, axis=1))
            add("alignment", np.linalg.norm(a - b, axis=1))
        for a in [mu, top, fresh]:
            add("alignment", np.linalg.norm(a, axis=1))
        for _, rows, cols in neighbor_edges(mu, top, signal, (16,), k=18):
            out[f"g_field{j}_i"] = rows
            out[f"g_field{j}_j"] = cols
            out[f"g_field{j}_w"] = np.ones(len(rows), "f")
    out.update({k: np.column_stack(v) for k, v in fields.items()})
    return out


def code_fields():
    graph = {}
    for seed, width, row, col in category_edges((692, 693, 694, 695, 0), (6, 16, 48)):
        key = f"g_s{seed}_{width}"
        graph[key + "_i"] = row.astype("i")
        graph[key + "_j"] = col.astype("i")
        graph[key + "_w"] = np.ones(len(row), "f")
    return graph


def vocabulary_fields(control=False):
    with np.load(C / "goal/affinity_map.npz") as g:
        s, d, r, last = [g[k] for k in ("s", "d", "rank", "day")]
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    q = s.max() + 1

    def read(k):
        return read_column(nodes, f"node_feature_{k + 1}")[:q]

    h = read(0).astype("i")
    m = len(arr("focal_ids"))
    assert np.array_equal(h[:m], arr("mean_features")[:, 0])
    targets = np.arange(m)
    reach = sparse.csr_matrix(
        (np.ones(m + len(s), "f"), (np.r_[d, targets], np.r_[s, targets])), shape=(m, q)
    )
    forbidden = (reach @ reach.T).astype("bool")
    views = {
        "labels": [[23, 60, 105, 118, 164, 166], [23, 60, 105, 118]],
        "spikes": [[184, 185, 211, 224, 236, 237], [45, 98, 103, 104, 106, 130, 131]],
        "cycles": [[195, 196, 203, 204], [14, 94, 134]],
    }
    labels = {}
    for name, pair in views.items():
        P = []
        size = 0
        for typ, cols in enumerate(pair):
            ids = np.flatnonzero(h == typ)
            for j in cols:
                _, code = np.unique(read(j)[ids], return_inverse=True)
                P.append((ids, code + size))
                size += code.max() + 1
        M = sparse.csr_matrix(
            (
                np.ones(sum(len(a) for a, b in P), "f"),
                (np.concatenate([a for a, b in P]), np.concatenate([b for a, b in P])),
            ),
            shape=(q, size),
        )
        M.eliminate_zeros()
        labels[name] = M
    labels["all"] = sparse.hstack(list(labels.values()), format="csr")
    out = {}
    for name, mat in labels.items():
        if control and name not in ("labels", "all"):
            continue
        modes = ("cut", "slow", "fast") if control else ("peer", "combined", "recent")
        for mode in modes:
            if mode in ("peer", "combined") or (name == "labels" and mode == "cut"):
                w = np.ones(len(d))
            else:
                scale = {"slow": 0.07, "fast": 0.28}.get(mode, 0.14)
                w = (0.15 + np.exp(-scale * (92 - last))) * (0.6 + np.exp(-0.24 * r))
            A = sparse.csr_matrix((w.astype("f"), (d, s)), shape=(m, q)) @ mat
            if mode != "peer":
                A = A + 2 * mat[:m]
            A = A.tocsr()
            freq = np.bincount(A.indices, minlength=A.shape[1])
            valid = (freq >= 2) & (freq <= (140 if mode == "cut" else 240))
            A = A[:, valid]
            freq = freq[valid]
            A.data = np.sqrt(A.data) * np.log1p(m / freq[A.indices])
            norm = np.sqrt(A.power(2).sum(axis=1)).A1
            B = sparse.diags(1 / norm.clip(1)) @ A
            cols = []
            vals = []
            block = 384
            for left in range(0, m, block):
                sl = slice(left, left + block)
                z = (B[sl] @ B.T).toarray()
                z[forbidden[sl].nonzero()] = 0
                idx = np.argpartition(z, -32, axis=1)[:, -32:]
                key = np.take_along_axis(z, idx, axis=1)
                order = np.argsort(-key, axis=1)
                vals.append(np.take_along_axis(key, order, axis=1))
                cols.append(np.take_along_axis(idx, order, axis=1))
            value = np.vstack(vals)
            nbr = np.vstack(cols)
            widths = {"combined": (4, 16, 32), "recent": (8, 16, 24, 32)}
            for width in widths.get(mode, (16,)):
                row = np.repeat(targets, width)
                col = nbr[:, :width].ravel()
                score = value[:, :width].ravel()
                use = score > 0.00001
                row = row[use]
                col = col[use]
                score = score[use]
                assert (row != col).all() and not np.asarray(forbidden[row, col]).any()
                tag = "g_" + name + "_" + mode + str(width)
                out[tag + "_i"] = row.astype("i")
                out[tag + "_j"] = col.astype("i")
                out[tag + "_w"] = (
                    np.sqrt(score / np.median(score)).clip(0.1, 3).astype("f")
                )
    return out


def build_affinity():
    folder = C / "goal"
    data = affinity_map()
    atomic(folder / "affinity_map.npz", data)
    atomic(folder / "affinity_fields.npz", affinity_fields(data))
    del data
    atomic(folder / "codes_fields.npz", code_fields())
    atomic(folder / "vocabulary_fields.npz", vocabulary_fields())
    atomic(folder / "vocabulary_check_fields.npz", vocabulary_fields(control=True))

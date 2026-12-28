import numpy as np
import pyarrow.parquet as pq
import torch
from scipy import sparse
from scipy.linalg import eigh

from data import D, F, arr, read_column


def _embedding():
    path = F.parent / "papers/packed.npy"
    X = np.load(path, mmap_mode="c")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.as_tensor(X, device=device)

    def level(j):
        raw = read_column(source, j)
        return np.searchsorted(np.unique(raw), raw[sel]).astype("f")

    source = pq.ParquetFile(D / "df_edges.parquet")

    s, d = read_column(source, "index1"), read_column(source, "index2")
    sel = s != d
    s, d = s[sel].astype("i"), d[sel].astype("i")
    assert (np.diff(d) >= 0).all() and max(s.max(), d.max()) < len(X)
    r = level(7)
    last = np.maximum(level(41), level(42))
    W = (1 + r) ** (-0.38) * np.maximum(1, np.bincount(s)[s]) ** (-0.24)
    W = W.astype("f")
    W /= W.sum()
    own = arr("mean_features")[:, :245]
    m = len(own)
    inds = [np.flatnonzero(np.isfinite(own[own[:, 0] == h]).any(0))[1:] for h in [0, 1]]
    cols = torch.tensor(np.r_[inds[0], inds[1]], device=device)
    kind = torch.tensor(
        np.r_[np.repeat(False, len(inds[0])), np.repeat(True, len(inds[1]))],
        device=device,
    )

    def feature(rows):
        z = x[rows]
        u = z[:, cols].float() / 30
        u *= (z[:, :1] > 0) == kind
        return torch.cat([u, 0.58 * u.abs()], 1)

    width = 2 * len(cols)
    xx = torch.zeros((width, width), device=device)
    xy = torch.zeros_like(xx)
    mean = torch.zeros(width, device=device)
    for j in range(0, len(d), 8192):
        sl = slice(j, j + 8192)
        a = feature(torch.tensor(s[sl], device=device))
        b = feature(torch.tensor(d[sl], device=device))
        w = torch.tensor(W[sl, None], device=device)
        mean += 0.5 * ((a + b) * w).sum(0)
        xx.addmm_(a.T, a * w, alpha=0.5)
        xx.addmm_(b.T, b * w, alpha=0.5)
        xy.addmm_(a.T, b * w)
    loc = mean.cpu().double().numpy()
    M = xx.cpu().double().numpy() - np.outer(loc, loc)
    H = xy.cpu().double().numpy() - np.outer(loc, loc)
    _, G = eigh(0.5 * (H + H.T), 0.5 * (M + M.T) + np.eye(width) * 0.06)
    order = np.r_[np.arange(width - 1, width - 17, -1), 0:4]
    proj = torch.tensor(G[:, order], device=device, dtype=torch.float32)
    z = np.empty((len(X), len(order)), "f")
    for j in range(0, len(X), 16384):
        sl = slice(j, j + 16384)
        z[sl] = ((feature(sl) - mean) @ proj).cpu().numpy()
    for h in (0, 1):
        a = (X[:, 0] > 0) == h
        z[a] -= z[a].mean(0)
    z = z.clip(-4, 4)
    q = d.max() + 1
    n = len(X)
    adj = sparse.csr_matrix((np.ones(len(d), "f"), (d, s)), shape=(q, n))
    adj.data /= np.repeat(np.diff(adj.indptr).clip(1), np.diff(adj.indptr))
    near = adj @ z
    use = d < m
    peers = s[use]
    assert peers.max() < q
    head = d[use]
    rec = np.asarray(adj[peers, head]).ravel()[:, None]
    rest = (near[peers] - rec * z[head]) / (1 - rec).clip(0.01)
    rest[rec[:, 0] >= 0.999] = z[peers[rec[:, 0] >= 0.999]]
    return dict(
        near=near[:m],
        peer=z[peers],
        other=rest,
        root=head,
        rank=r[use],
        last=last[use],
    )


def _broad(data):
    v = data["root"]
    start = np.searchsorted(v, np.arange(len(data["near"])))

    def agg(x, w):
        return (
            np.add.reduceat(x * w[:, None], start, axis=0)
            / np.add.reduceat(w, start).clip(0.001)[:, None]
        )

    ones = np.ones(len(v), "f")
    last = data["last"]
    weights = {
        "mean": ones,
        "top": np.exp(-0.60 * data["rank"]),
        "recent": np.exp(-0.13 * (92 - last)),
        "rare": 1 - np.exp(-0.14 * (92 - last)),
    }
    other = data["other"]
    near = data["near"]
    outer = agg(other, ones)
    output = {}
    for name, center in (("across", outer), ("outer", near)):
        fields = []
        for width in (3, 5, 6, 8, 10, 12, 16):
            gap = center[v, :width] - other[:, :width]
            r = np.linalg.norm(gap, axis=1)[:, None]
            for w in weights.values():
                mu = agg(r, w)
                std = (agg(r * r, w) - mu**2).clip(0) ** 0.5
                x = np.column_stack([mu, std])
                x = ((x - x.mean(0)) / x.std(0).clip(0.01)).clip(-4, 4)
                fields.append(x)
        output["broad__" + name] = np.column_stack(fields)
    return output


def _roles():
    n = len(arr("focal_ids"))
    assert np.array_equal(arr("focal_ids"), np.arange(n))
    pf = pq.ParquetFile(D / "df_edges.parquet")

    u, v = read_column(pf, "index2"), read_column(pf, "index1")
    ids = np.flatnonzero((u != v) & (u < n))
    d, w = u[ids], v[ids]
    assert (np.diff(d) >= 0).all()
    degree = np.bincount(d, minlength=n)
    slot = np.arange(len(ids)) - np.repeat(np.cumsum(degree) - degree, degree)
    ix = np.zeros((n, degree.max()), "i")
    ix[d, slot] = 1 + ids
    graph = sparse.csr_matrix((np.arange(len(u), dtype="i") + 1, (u, v)))
    assert graph.nnz == len(u)
    other = np.zeros_like(ix)
    other[d, slot] = w
    assert w.max() < graph.shape[0]
    e = ix > 0
    mask = e[:, :, None] & e[:, None, :] & ~np.eye(ix.shape[1], dtype=bool)[None, :, :]
    a, b, c = np.where(mask)
    links = np.zeros(mask.shape, "i")
    links[a, b, c] = np.asarray(graph[other[a, b], other[a, c]]).ravel()
    del a, b, c, mask
    rev = np.zeros_like(ix)
    rev[d, slot] = np.asarray(graph[w, d]).ravel()
    del graph
    pair = np.maximum(links, links.transpose(0, 2, 1))
    assert not np.any(np.diagonal(pair, axis1=1, axis2=2))

    def code(k):
        x = read_column(pf, k)
        return np.r_[np.int32(0), np.searchsorted(np.unique(x), x).astype("i")]

    first, second = code(41), code(42)
    last = np.maximum(first, second)
    return dict(
        mask=e,
        day=last[ix],
        count=(code(45) + code(46))[ix],
        both=(first[ix] > 0) & (second[ix] > 0),
        rank=code(7)[ix],
        reverse=rev > 0,
        links=last[pair].astype("i1"),
    )


def _circles(z):
    graph = _roles()
    present = graph["mask"]
    n, m = present.shape
    assert np.array_equal(graph["rank"][present], z["rank"])
    assert np.array_equal(graph["day"][present], z["last"])
    root = z["root"]
    assert np.array_equal(np.arange(n).repeat(present.sum(1)), root)
    types = arr("mean_features")[:, 0]
    fields = {}

    def add(group, key, values, mask):
        for h in (0, 1):
            valid = (types == h) & mask & np.isfinite(values)
            v = values[valid]
            if len(v) < 100 or v.std() < 1e-6:
                continue
            x = np.zeros(n, "f")
            x[valid] = ((v - v.mean()) / v.std()).clip(-4, 4)
            fields.setdefault(group, {})[f"{h}_{key}"] = x

    def pack(v):
        a = np.zeros((n, m) + v.shape[1:], "f")
        a[present] = v
        return a

    def mean(a, w):
        w = present * w
        return np.einsum("ij...,ij->i...", a, w) / w.sum(1).clip(1e-6).reshape(
            (n,) + (1,) * (a.ndim - 2)
        )

    p = pack(z["peer"])
    neighborhood = pack(z["other"])
    center = mean(neighborhood, present)
    groups = {
        "weak": graph["count"] <= 2,
        "recent": 92 - graph["day"] <= 13,
        "mutual": graph["reverse"],
        "circle": (graph["links"] >= 79).any(2),
        "deep": (graph["links"] > 0).sum(2) >= 2,
        "strong": graph["rank"] <= 3,
        "reciprocal": graph["both"],
    }
    for width in (3, 8, 12):

        def length(x):
            return np.sqrt((x[..., :width] * x[..., :width]).sum(-1))

        for mode, x, c in [("peer", p, z["near"]), ("two", neighborhood, center)]:
            dist = length(x - c[:, None, :])
            for label, v in groups.items():
                tag = f"{mode}_{width}_{label}"
                a = v & present
                b = (~v) & present
                valid = a.any(1) & b.any(1)
                mu = mean(dist, a)
                other = mean(dist, b)
                part = length(mean(x, a) - mean(x, b))
                inside = mean((dist - mu[:, None]) ** 2, a) ** 0.5
                outside = mean((dist - other[:, None]) ** 2, b) ** 0.5
                add("separation", tag, part, valid)
                add("angle", tag, part / (mu + other + 0.01), valid)
                add("context", tag + "i", inside, valid & (a.sum(1) >= 2))
                add("context", tag + "o", outside, valid & (b.sum(1) >= 2))
    return {
        "circles__" + key: np.column_stack(list(fields[key].values()))
        for key in ("angle", "separation", "context")
    }


def _project(x, typ, s, d, r):
    blocks = [np.flatnonzero(x[typ == h].std(0) > 0.05) for h in (0, 1)]
    sizes = np.cumsum([0] + [2 * len(a) for a in blocks])
    width = sizes[-1]

    def transform(rows):
        z = np.zeros((len(rows), width), "f")
        for h in (0, 1):
            mask = typ[rows] == h
            a = x[np.ix_(rows[mask], blocks[h])]
            z[mask, sizes[h] : sizes[h + 1]] = np.column_stack((a, 0.52 * abs(a)))
        return z

    wt = (1 + r) ** -0.27 / np.maximum(1, np.bincount(s)[s]) ** 0.28
    wt /= wt.sum()
    xx = np.zeros((width, width))
    xy = xx.copy()
    mu = np.zeros(width)
    for k in range(0, len(d), 4096):
        j = slice(k, k + 4096)
        a, b = transform(s[j]), transform(d[j])
        w = wt[j, None].astype("f")
        mu += 0.5 * np.sum((a + b) * w, 0)
        xx += 0.5 * (a.T @ (a * w) + b.T @ (b * w))
        xy += a.T @ (b * w)
    xx -= np.outer(mu, mu)
    xy = 0.5 * (xy + xy.T) - np.outer(mu, mu)
    xx.flat[:: width + 1] += 0.055
    _, vec = eigh(xy, xx)
    pick = np.r_[np.arange(-1, -14, -1), np.arange(3)]
    emb = np.empty((len(x), len(pick)), "f")
    for k in range(0, len(x), 4096):
        rows = np.arange(k, min(k + 4096, len(x)))
        emb[rows] = (transform(rows) - mu.astype("f")) @ vec[:, pick].astype("f")
    for h in (0, 1):
        mask = typ == h
        emb[mask] -= emb[mask].mean(0)
    return emb.clip(-4, 4)


def _anchors():
    from restrained.experts.tabular import topology

    s, d, r, last = topology()
    m = len(arr("focal_ids"))
    with np.load(F.parent / "papers/core.npz") as info:
        x, near, ptr = info["x"], info["cols"], info["ptr"]
    typ = (x[:, 0] > 0).astype("i")
    assert np.array_equal(typ[:m], arr("mean_features")[:, 0])
    z = _project(x, typ, s, d, r)
    counts = np.diff(ptr)
    a = sparse.csr_matrix(
        (np.repeat(1 / np.maximum(1, counts), counts).astype("f"), near, ptr),
        shape=(len(z), len(z)),
    )
    adj = a @ z
    two = a @ adj
    loc = np.searchsorted(d, np.arange(m))

    def mean(v, w):
        return (
            np.add.reduceat(v * w[:, None], loc, axis=0)
            / np.maximum(0.001, np.add.reduceat(w, loc))[:, None]
        )

    anchors = {}

    def add(name, value):
        col = np.asarray(value, "f").reshape(m)
        if np.std(col) >= 0.0001:
            anchors[name] = col.copy()

    for width in (3, 5, 7, 9, 10, 12):
        dist = np.linalg.norm(z[d, :width] - z[s, :width], axis=1)
        outer = np.linalg.norm(adj[d, :width] - two[s, :width], axis=1)
        for rate in (0.2, 0.44, 0.8):
            high = np.exp(-rate * r)
            sim = mean(np.exp(-1.5 * dist[:, None]), high)
            add(f"strong_{width}_{rate}", sim)
        for rate in (0.045, 0.08, 0.15):
            recent = np.exp(-rate * (92 - last))
            distances = outer[:, None]
            var = mean(distances**2, recent) - mean(distances, recent) ** 2
            dispersion = np.sqrt(np.maximum(0, var))
            add(f"outer_{width}_{rate}", dispersion)
    x = np.column_stack(list(anchors.values()))
    x = (x - x.mean(0)) / np.maximum(0.03, x.std(0))
    x = x.clip(-3, 3)
    names = np.array(list(anchors))
    return {
        "profile__" + name: x[:, np.char.startswith(names, name)]
        for name in ("outer", "strong")
    }


def inner_profiles():
    embedding = _embedding()
    features = _circles(embedding)
    features.update(_broad(embedding))
    del embedding
    features.update(_anchors())
    return features

from itertools import product

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from data import D, F, arr, check_storage, read_column


def packed_nodes():
    check_storage()
    path = F.parent / "papers/packed.npy"
    if path.is_file():
        return np.load(path, mmap_mode="r")
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    names = [k for k in nodes.schema.names if k.startswith("node_feature_")]
    ref = arr("mean_features")[:, : len(names)]
    stats = []
    for kind in (0, 1):
        values = ref[ref[:, 0] == kind]
        valid = np.isfinite(values).any(0)
        block = values[:, valid]
        stats.append(
            (valid, np.nanmean(block, axis=0), np.maximum(0.09, np.nanstd(block, axis=0)))
        )
    temporary = path.with_suffix(".partial")
    packed = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.int8, shape=(nodes.metadata.num_rows, len(names))
    )
    start = 0
    for batch in nodes.iter_batches(
        batch_size=32768, columns=["index", *names], use_threads=False
    ):
        ids = np.asarray(batch.column(0))
        np.testing.assert_array_equal(ids, np.arange(start, start + len(ids)))
        raw = np.column_stack([np.asarray(col) for col in batch.columns[1:]]).astype(
            "f", copy=False
        )
        block = np.zeros(raw.shape, dtype=np.int8)
        for kind, (valid, mu, sd) in enumerate(stats):
            keys = np.ix_(raw[:, 0] == kind, valid)
            v = np.nan_to_num((raw[keys] - mu) / sd)
            block[keys] = np.rint(np.clip(v, -4, 4) * 30).astype(np.int8)
        block[:, 0] = np.where(raw[:, 0] > 0, 30, -30)
        packed[start : start + len(ids)] = block
        start += len(ids)
    assert start == len(packed)
    packed.flush()
    del packed
    temporary.replace(path)
    return np.load(path, mmap_mode="r")


def triples(dim):
    return [(i, j, k) for i, j, k in product(range(dim), repeat=3) if i <= j and i < k]


def signature(x, scale=True):
    steps = np.diff(x, axis=1)
    if scale:
        length = np.linalg.norm(steps, axis=-1).sum(axis=1)
        steps /= np.where(length > 0, length, 1)[:, None, None]
    n, _, d = steps.shape
    a = np.zeros((n, d))
    b = np.zeros((n, d, d))
    c = np.zeros((n, d, d, d))
    for v in steps.transpose(1, 0, 2):
        vv = v[:, :, None] * v[:, None, :]
        c += (
            b[..., None] * v[:, None, None, :]
            + (a / 2 + v / 6)[:, :, None, None] * vv[:, None, :, :]
        )
        b += a[:, :, None] * v[:, None, :] + vv / 2
        a += v
    j, k = np.triu_indices(d, 1)
    second = b[:, j, k] - a[:, j] * a[:, k] / 2
    i, j, k = np.asarray(triples(d)).T
    third = (
        c[:, i, j, k]
        - (a[:, i] * b[:, j, k] + b[:, i, j] * a[:, k]) / 2
        + a[:, i] * a[:, j] * a[:, k] / 3
    )
    out = np.column_stack((a, second, third))
    if steps.shape[1] == 1:
        out[:, d:] = 0
    return out


def daily_paths(coords, owners, days, size):
    key, inv, count = np.unique(
        93 * owners + (92 - days), return_inverse=True, return_counts=True
    )
    values = np.zeros((len(key), coords.shape[1]))
    np.add.at(values, inv.ravel(), coords)
    values /= count[:, None]
    lengths = np.bincount(key // 93, minlength=size)
    start = np.cumsum(lengths) - lengths
    for length in np.unique(lengths[lengths > 1]):
        ids = np.flatnonzero(lengths == length)
        yield ids, values[start[ids, None] + np.arange(length)]


def paths(coords, slot, day, size):
    dim = coords.shape[1]
    result = np.zeros((size, dim + dim * (dim - 1) // 2 + (dim**3 - dim) // 3))
    for rows, values in daily_paths(coords, slot, day, size):
        result[rows] = signature(values)
    return result


def _basis(covariance, width, whiten=False):
    values, vectors = np.linalg.eigh(covariance)
    basis = vectors[:, ::-1][:, :width]
    basis *= np.sign(basis[abs(basis).argmax(0), np.arange(width)])
    if whiten:
        basis /= np.sqrt(values[::-1][:width])
    return basis


def _potentials(raw, kind, common, n, m, needed):
    covariance = np.zeros((len(common), len(common)))
    params = []
    for g in (0, 1):
        rows = np.flatnonzero(kind[n:m] == g) + n
        x = raw[rows[:, None], common].astype(float)
        mu, sd = x.mean(0), x.std(0).clip(0.5)
        params.append((mu, sd))
        x = np.clip((x - mu) / sd, -4, 4)
        covariance += x.T @ x
    basis = _basis(covariance / (m - n), 8, whiten=True)
    result = np.zeros((len(raw), 4), "f")
    for g, (mu, sd) in enumerate(params):
        rows = np.flatnonzero(needed & (kind == g))
        for start in range(0, len(rows), 16384):
            batch = rows[start : start + 16384]
            x = raw[batch[:, None], common].astype(float)
            result[batch] = (np.clip((x - mu) / sd, -4, 4) @ basis)[:, :4]
    return result.astype(float)


def _contrast(raw, kind, common, peer, outgoing, incoming):
    ids, local = np.unique(peer, return_inverse=True)
    lookup = np.full(len(raw), -1, "i")
    lookup[ids] = np.arange(len(ids))

    def summarize(src, dst):
        take = lookup[src] >= 0
        rows, cols = lookup[src[take]], dst[take]
        blocks = []
        for g in (0, 1):
            mask = kind[cols] == g
            row, col = rows[mask], cols[mask]
            freq = np.bincount(row, minlength=len(ids))
            agg = sparse.csr_matrix(
                ((1 / freq[row]).astype("f"), (row, np.arange(len(row)))),
                shape=(len(ids), len(row)),
            )
            for features in np.array_split(common, 3):
                blocks.append(agg @ (raw[col[:, None], features].astype("f") / 30))
        return np.column_stack(blocks)

    difference = summarize(*incoming) - summarize(*outgoing)
    return np.asfortranarray(difference[local], dtype=float)


def _focus(raw, kind, common, u, v, level, prefix, reverse, outgoing, incoming, n, m):
    left = np.bincount(outgoing[0], minlength=m)
    right = np.bincount(incoming[0], minlength=m)
    active = (left > 0) & (right > 0)
    forward = u * m + v
    keys = np.union1d(forward[prefix], reverse)
    keys = keys[active[keys % m]]
    a, b = np.isin(keys, forward[prefix]), np.isin(keys, reverse)
    node, peer = np.divmod(keys, m)
    ka = np.bincount(node[a], minlength=n)
    kb = np.bincount(node[b], minlength=n)
    keep = (ka[node] > 0) & (kb[node] > 0)
    node, peer, keys, a, b = (x[keep] for x in (node, peer, keys, a, b))
    weights = b / kb[node].astype("f") - a / ka[node].astype("f")
    diff = _contrast(raw, kind, common, peer, outgoing, incoming)
    buckets = np.column_stack(
        (kind[peer], np.floor(np.log2(left[peer])), np.floor(np.log2(right[peer])))
    )
    _, cell, count = np.unique(buckets, axis=0, return_inverse=True, return_counts=True)
    cell = cell.reshape(-1)
    center = sparse.csr_matrix(
        (1 / count[cell], (cell, np.arange(len(node)))), shape=(len(count), len(node))
    )
    diff -= (center @ diff)[cell]
    diff /= diff.std(0).clip(0.025)
    np.clip(diff, -4, 4, out=diff)
    live = weights != 0
    _, first, inv = np.unique(peer[live], return_index=True, return_inverse=True)
    x = diff[live][first]
    basis = _basis(x.T @ x / len(x), 16)
    negative = weights < 0
    coords = (x @ basis)[inv[negative[live]], :4]
    owners = node[negative]
    indices = np.searchsorted(forward, keys[negative])
    np.testing.assert_array_equal(forward[indices], keys[negative])
    days = level[indices]
    slots = np.unique(93 * owners + days)
    present = np.bincount(slots // 93, minlength=n) > 1
    assert len(owners) == 37506 and present.sum() == 8325
    observed = days > 0
    coarse = paths(coords, owners, (days + 1) // 2, n)
    known = paths(coords[observed], owners[observed], days[observed], n)
    full = paths(coords, owners, days, n)
    return ((coarse + known + full) / 3).astype("f"), present


def profile():
    raw = packed_nodes()
    kind = raw[:, 0] > 0
    edges = pq.ParquetFile(D / "df_edges.parquet")

    src, dst = (read_column(edges, k).astype("i") for k in ("index2", "index1"))
    n, m = len(arr("focal_ids")), int(src.max()) + 1
    np.testing.assert_array_equal(arr("focal_ids"), np.arange(n))
    cols = [np.flatnonzero(raw[:m][kind[:m] == g].std(0) > 1e-5) for g in (0, 1)]
    common = np.intersect1d(*cols)
    assert len(common) == 52
    rank = np.unique(read_column(edges, 7), return_inverse=True)[1].reshape(-1)
    base = (src >= n) & (dst >= n) & (src != dst)
    short, back = base & (rank < 15), base & (dst < m)
    outgoing = src[short], dst[short]
    incoming = dst[back], src[back]
    loc = np.flatnonzero((src < n) & (dst >= n))
    loc = loc[np.lexsort((dst[loc], src[loc]))]
    u, v = src[loc].astype("i8"), dst[loc]
    assert len(u) == 261524 and v.max() < m
    rev = (src >= n) & (dst < n)
    reverse = dst[rev].astype("i8") * m + src[rev]
    levels = read_column(edges, 42)
    day = np.searchsorted(np.unique(levels), levels[loc])
    assert day.min() == 0 and day.max() <= 92
    focus, present = _focus(
        raw, kind, common, u, v, day, rank[loc] < 15, reverse, outgoing, incoming, n, m
    )
    needed = np.zeros(len(raw), bool)
    needed[v] = True
    needed[outgoing[1]] = needed[incoming[1]] = True
    p = _potentials(raw, kind, common, n, m, needed)

    def summarize(edges):
        matrix = sparse.csr_matrix(
            (np.ones(len(edges[0]), dtype="f"), edges), shape=(m, len(raw))
        )
        degree = np.diff(matrix.indptr)
        return ((matrix @ p + p[:m]) / (1 + degree[:, None]))[v]

    delta = summarize(incoming) - summarize(outgoing)
    return n, u, day, p[v], delta, present, focus


def activity_windows(n, owners, days, direct):
    values = np.clip(direct, -4, 4)
    values = np.column_stack((values, values * values))
    count = np.bincount(owners, minlength=n)
    result = []
    for cutoff in (46, 69, 85):
        late = days > cutoff
        fraction = np.bincount(owners, weights=late, minlength=n) / count.clip(1)
        weight = late - fraction[owners]
        norm = np.sqrt(np.bincount(owners, weights=weight * weight, minlength=n))
        weight /= np.where(norm > 0, norm, 1.0)[owners]
        contrast = sparse.csr_matrix(
            (weight, (owners, np.arange(len(owners)))), shape=(n, len(owners))
        )
        result.append(contrast @ values)
    return np.column_stack(result).astype("f")


def path_interactions(n, owners, days, direct, delta):
    coords = np.column_stack((direct, delta))
    cubic = [
        8 + 28 + col
        for col, word in enumerate(triples(8))
        if min(word) < 4 <= max(word) and len(set(word)) == 2
    ]

    def normalize(x):
        length = np.linalg.norm(np.diff(x, axis=1), axis=-1).sum(1)
        return (x - x[:, :1]) / np.where(length > 0, length, 1.0)[:, None, None]

    out = np.zeros((n, len(cubic)), dtype="f")
    for ids, z in daily_paths(coords, owners, days, n):
        a, b = np.split(z, 2, axis=2)
        path = np.concatenate((normalize(a), normalize(b)), axis=2)
        out[ids] = signature(path, scale=False)[:, cubic]
    return out


def contact_features():
    n, owners, days, direct, delta, present, focus = profile()
    keep = present[owners] & (days > 0)
    owners, days, direct, delta = (x[keep] for x in (owners, days, direct, delta))
    support = np.column_stack([paths(x, owners, days, n) for x in (direct, delta)])
    windows = activity_windows(n, owners, days, direct)
    bridge = path_interactions(n, owners, days, direct, delta)
    assert windows.shape == (n, 24) and bridge.shape == (n, 32)
    assert np.isfinite(windows).all() and np.isfinite(bridge).all()
    return {"focus": focus, "support": support.astype("f"), "windows": windows, "bridge": bridge}

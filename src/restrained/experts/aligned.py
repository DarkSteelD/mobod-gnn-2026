import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter1d, median_filter

from data import C, D, arr, atomic, read_column


def node_feature(table, index):
    return read_column(table, f"node_feature_{index + 1}")


def _aligned_fields():
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    edges = pq.ParquetFile(D / "df_edges.parquet")
    h = node_feature(nodes, 0).astype("i")
    a, b = read_column(edges, "index1"), read_column(edges, "index2")
    m = len(arr("focal_ids"))
    use = (a >= m) & (b >= m) & (h[a] != h[b])
    left = np.where(h[a[use]] == 0, a[use], b[use])
    right = np.where(h[a[use]] == 0, b[use], a[use])
    with np.load(C / "goal/affinity_map.npz") as z:
        s, d, rank, last, count = [z[k] for k in ["s", "d", "rank", "day", "count"]]
    ok = h[d] != h[s]
    aligned = []
    narrow = []
    quality = []
    direct = []
    for lo, hi in [(105, 105), (118, 118), (23, 23), (60, 60), (195, 14)]:
        code = np.zeros(len(h), "i")
        sizes = []
        for typ, j in enumerate([lo, hi]):
            val = node_feature(nodes, j)[h == typ]
            levels, inv = np.unique(val, return_inverse=True)
            code[h == typ] = inv
            sizes.append(len(levels))
        x, y = code[left], code[right]
        u, v = (
            np.where(ok & (h[s] == 0), code[s], code[d]),
            np.where(ok & (h[s] == 0), code[d], code[s]),
        )
        cols = sizes[1]
        key, num = np.unique(x * cols + y, return_counts=True)
        a1, a2 = key // cols, key % cols
        ex = np.bincount(x)[a1].astype(float) * np.bincount(y)[a2] / len(left)
        lift = (num - ex) / np.sqrt(ex + 3)
        strength = np.maximum(0, np.log((num + 1) / (ex + 1))) * np.log1p(num)
        m1, m2 = [np.zeros(size) for size in sizes]
        np.maximum.at(m1, a1, strength)
        np.maximum.at(m2, a2, strength)
        good = (strength == m1[a1]) & (strength == m2[a2]) & (lift >= 2)
        map1 = np.full(sizes[0], -1, "i")
        map1[a1[good]] = a2[good]
        both = u == v
        both[ok] = map1[u[ok]] == v[ok]
        basic = (u == v) if lo != 195 else (u + ok * 2 == v)
        chance = np.zeros(len(h))
        for typ in (0, 1):
            ii = h == typ
            cc = code[ii]
            chance[ii] = np.bincount(cc)[cc] / len(cc)
        prefer = np.maximum(chance[s], chance[d])
        evidence = both | (basic & (prefer < 0.005))
        aligned.append(evidence & (prefer < 0.08))
        narrow.append(evidence & (prefer < 0.005))
        direct.append(basic & (prefer < 0.08))
        quality.append(both * (np.log(0.2 / prefer)).clip(0, 6))
    fields = {}

    def total(w):
        return np.bincount(d, weights=w, minlength=m)

    def add(tag, v):
        for kind in (0, 1):
            use = h[:m] == kind
            x = v[use]
            if x.std() < 1e-5:
                continue
            y = np.zeros(m, "f")
            y[use] = ((x - x.mean()) / x.std()).clip(-5, 5)
            fields.setdefault(tag, []).append(y)

    fresh = np.exp(-0.13 * (92 - last))

    factors = (
        fresh, np.log1p(count), np.exp(-0.36 * rank), fresh * (count <= 3),
        (last > 85) & (rank <= 4), last < 65,
    )

    def summarize(tag, w):
        w = np.asarray(w, dtype=float)
        support = total(w)
        add(tag, np.log1p(support))
        for z in factors:
            add(tag, total(w * z) / np.sqrt(support + 1))

    for tag, group in [("cross", aligned), ("naive", direct), ("narrow", narrow)]:
        aa, bb, cc, dd, ee = group
        for same in (aa & bb, aa, bb, cc, dd, ee, (aa | bb) & (cc | dd | ee)):
            summarize(tag, same & ok)
    aa, bb, cc, dd, ee = aligned
    combined = (aa | bb) & (cc | dd)
    multiple = np.sum(aligned, axis=0) >= 2
    for weight in (aa & bb, aa | bb, cc | dd, ee, combined, multiple):
        summarize("unified", weight)
    for w in quality:
        summarize("surprise", w)
    for x in (aa & bb, combined, multiple):
        for k in (3, 7, 14, 28):
            summarize("short", x & (last > 92 - k))
    return {k: np.column_stack(v) for k, v in fields.items()}


def _frequency_peaks(cnt):
    a = np.log(cnt + 3.0)
    q = np.arange(len(a))
    keep = (q >= 4) & (q < len(a) - 4)
    low = median_filter(a, size=11, mode="nearest")
    weight = np.sqrt(cnt / (cnt + 30.0))
    peak = (a - low) * weight
    excess = (a - gaussian_filter1d(a, 5.0)) * weight
    mask = (q >= 2) & (q < len(a) - 2)
    return (peak * keep).clip(-3, 4), (excess * mask).clip(-3, 4), keep & (peak > 1.0)


def _rhythm_fields():
    with np.load(C / "goal/affinity_map.npz") as g:
        s, d, r, dt = [g[k] for k in ("s", "d", "rank", "day")]
    nodes = pq.ParquetFile(D / "df_nodes.parquet")

    h = node_feature(nodes, 0).astype("i")
    m = len(arr("focal_ids"))
    assert np.array_equal(h[:m], arr("mean_features")[:, 0])
    q = s.max() + 1
    out = {}
    top = np.exp(-0.36 * r)
    hot = np.exp(0.13 * (dt - 92))

    def total(x):
        return np.bincount(d, weights=x, minlength=m)

    def add(name, a, *xs):
        keep = h[:m] == a
        z = np.column_stack(xs)[keep]
        z = z[:, z.std(0) > 0.0001]
        u = np.zeros((m, z.shape[1]), "f")
        u[keep] = ((z - z.mean(0)) / z.std(0)).clip(-5, 5)
        out.setdefault(name, []).append(u)

    cols = [
        [23, 60, 118, 164, 166, 184, 185, 190, 211, 224, 236, 237],
        [23, 45, 60, 94, 98, 103, 104, 106, 118, 130, 131],
    ]
    for a in [0, 1]:
        edge = h[s] == a
        n = total(edge)
        heads = top * edge
        warmth = hot * edge
        depth = np.sqrt(1 + n)
        denominator = n.clip(1)
        head_total = total(heads).clip(0.01)
        warm_total = total(warmth).clip(0.01)
        for j in cols[a]:
            z = node_feature(nodes, j)
            levels, cnt = np.unique(z[h == a], return_counts=True)
            v = np.zeros(q, "i")
            v[h[:q] == a] = np.searchsorted(levels, z[:q][h[:q] == a])
            peak, excess, sharp = _frequency_peaks(cnt)
            own = v[:m]
            own_peak = peak[own]
            log_count = np.log1p(cnt[own])
            add("individual", a, own_peak, excess[own], sharp[own], own_peak < -0.65)
            add("counts", a, log_count, log_count * sharp[own])
            code = v[s]
            key = d.astype("int64") * (len(cnt) + 1) + np.where(edge, code + 1, 0)
            _, inv, num = np.unique(key, return_inverse=True, return_counts=True)
            overlap = (num[inv] - 1) * edge
            qualified = (overlap > 0) & (cnt[code] < 50000)
            repeated = qualified * sharp[code]
            common = qualified * (peak[code] < 0.25)
            mean = total(edge * peak[code]) / denominator
            high = total(heads * peak[code]) / head_total
            warm = total(warmth * peak[code]) / warm_total
            for b in [0, 1] if a else [1]:
                add(
                    "contact",
                    b,
                    mean,
                    total(edge * sharp[code]) / denominator,
                    total(edge * (peak[code] < -0.65)) / denominator,
                )
                add("counts", b, total(edge * np.log1p(cnt[code])) / denominator)
                add(
                    "shift",
                    b,
                    high - mean,
                    warm - mean,
                    total(edge * hot * sharp[code]) / depth,
                )
                add(
                    "replicated",
                    b,
                    total(repeated) / depth,
                    total(common) / depth,
                    total(qualified * hot) / depth,
                    total(qualified * top),
                    total(repeated * hot) / depth,
                )
            if a == 1:
                shared = (v[s] == v[d]) & edge & (cnt[code] < 50000)
                add(
                    "aligned",
                    a,
                    total(shared),
                    total(shared * hot),
                    total(shared * sharp[code]),
                    own_peak * mean,
                    abs(own_peak - mean),
                )
    return {k: np.column_stack(v) for k, v in out.items()}


def build_aligned():
    atomic(C / "goal/aligned_fields.npz", _aligned_fields())
    atomic(C / "goal/rhythm_fields.npz", _rhythm_fields())

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.special import ndtri

from adjustments import temporal
from data import C, D, arr, read_column

GROUPS = (
    (173, (32, 170, 171, 30)),
    (181, (33, 29, 172, 31)),
    (212, (241, 160, 243, 240)),
    (244, (82, 81, 242, 161)),
)
VOLUME = ((179, (175, 174, 177, 225)), (180, (176, 34, 178, 226)))


def _calendar(nodes):
    n = len(nodes)
    assert np.array_equal(arr("focal_ids"), np.arange(n))
    table = pq.ParquetFile(D / "df_edges.parquet")

    src, dst = [read_column(table, f"index{j}").astype("i") for j in (1, 2)]
    valid = np.flatnonzero(src != dst).astype("i")
    rows = valid[dst[valid] < n]
    rows = rows[np.argsort(dst[rows], kind="stable")]
    u, v = dst[rows], src[rows]
    degree = np.bincount(u, minlength=n)
    pair_starts = [
        np.flatnonzero(u[:-s] == u[s:]).astype("i") for s in range(1, int(degree.max()))
    ]
    left = np.concatenate(pair_starts)
    right = np.concatenate([a + s for s, a in enumerate(pair_starts, 1)])
    del pair_starts
    root = u[left]
    assert np.array_equal(np.bincount(root, minlength=n), degree * (degree - 1) // 2)
    adj = sparse.csr_matrix(
        (valid + 1, (dst[valid], src[valid])), shape=(dst.max() + 1, src.max() + 1)
    )
    assert adj.nnz == len(valid)
    a = np.asarray(adj[v[left], v[right]]).ravel()
    b = np.asarray(adj[v[right], v[left]]).ravel()
    bridge = np.where(a != 0, a, b) - 1
    closed = bridge >= 0
    reciprocal = (a > 0) & (b > 0)
    duplicate = b[reciprocal] - 1
    del a, b, adj, valid, src, dst

    def level(j, full=False):
        x = read_column(table, j)
        return np.searchsorted(np.unique(x), x if full else x[rows]).astype("i2")

    da, db = level(41, True), level(42, True)
    bridge_day = np.maximum(da[bridge], db[bridge])
    assert np.array_equal(
        bridge_day[reciprocal], np.maximum(da[duplicate], db[duplicate])
    )
    bridge_day[~closed] = 0
    day = np.maximum(da[rows], db[rows])
    x, y = da[rows], db[rows]
    del da, db
    count = level(45) + level(46)
    rank = level(7)
    peer = np.maximum(level(14), level(16))
    sparsepair = (count[left] <= 2) & (count[right] <= 2)
    bank = {}

    def put(tag, name, value):
        value = np.array(value, dtype="f")
        for h in [0, 1]:
            sel = (nodes[:, 0] == h) & np.isfinite(value)
            if sel.sum() < 60:
                continue
            d = value[sel]
            if d.std() < 1e-6:
                continue
            z = np.zeros(n, dtype="f")
            z[sel] = np.clip((d - d.mean()) / d.std(), -6, 6)
            bank.setdefault(tag, {})[name + f".{h}"] = z

    def ratio(num, den):
        return np.divide(num, den, out=np.full(n, np.nan), where=den > 0)

    validpair = (day[left] > 0) & (day[right] > 0)
    overlap = (day[left] == day[right]) & validpair
    matching = ((x[left] == x[right]) & (x[left] > 0)) | (
        (y[left] == y[right]) & (y[left] > 0)
    )
    tri = closed & validpair & (bridge_day > 0)

    def agg(z):
        return np.bincount(u, weights=z, minlength=n)

    def participating(mask):
        endpoints = np.r_[left[mask], right[mask]]
        return np.bincount(endpoints, minlength=len(day)) > 0

    for name, sel in (
        ("cl", tri),
        ("fresh", tri & (bridge_day >= 79)),
        ("same", validpair & matching),
        ("repeated", overlap & ~sparsepair),
    ):
        ties = participating(sel)
        other = ~ties
        n_ties, n_other = agg(ties), agg(other)
        for key, w in (
            ("rank", rank),
            ("days", day),
            ("peer", peer),
            ("after", peer - day),
            ("active", day >= 86),
            ("volume", np.log1p(count)),
            ("weak", count <= 2),
            ("bidirectional", (x * y) > 0),
        ):
            a = ratio(agg(ties * w), n_ties)
            b = ratio(agg(other * w), n_other)
            put("cohort", name + key + "diff", a - b)
            put("cohort", name + key + "mean", a)
            put("cohort", name + key + "other", b)
    deg = degree.astype(float)
    for days in [7, 14, 28, 92]:
        mask = tri & (bridge_day >= 93 - days)
        flagged = participating(mask)
        m = agg(flagged)
        q = deg - m
        tag = str(days) + "d"
        for key, w in (
            ("rank", rank),
            ("priority", np.log1p(rank)),
            ("first", rank <= 2),
            ("single", count <= 1),
            ("weak", count <= 2),
            ("infrequent", count <= 4),
            ("rate", np.log1p(count)),
            ("reciprocal", (x * y) > 0),
            ("recent", day >= 79),
        ):
            w = w.astype(float)
            cent = w - ratio(agg(w), deg)[u]
            sq = agg(cent * cent)
            contrast = agg(cent * flagged)
            variance = ratio(sq * m * q, deg * (deg - 1))
            score = ratio(contrast, np.sqrt(variance))
            diff = ratio(contrast * deg, m * q)
            put("circle", tag + key + "z", score)
            put("circle", tag + key + "diff", diff)
            if days == 14:
                put("sorting", key + "z", score)
                put("sorting", key + "diff", diff)
                put("sorting", key + "rest", ratio(agg((~flagged) * w), q))
                put("sorting", key + "closed", ratio(agg(flagged * w), m))
    selected = ("freshweakdiff", "freshrankother", "freshrankdiff", "freshweakother")
    bank["compact"] = {
        f"{key}.{h}": bank["cohort"][f"{key}.{h}"] for h in (0, 1) for key in selected
    }
    return {k: np.column_stack(list(v.values())) for k, v in bank.items()}


def _counts(x, spec):
    total, cols = spec
    parts = x[:, cols]
    return np.column_stack((parts, (x[:, total] - parts.sum(1)).clip(0)))


def _collector(banks, sel, prefix="", epsilon=0, dtype=None):
    def add(group, key, values):
        a = np.asarray(values, dtype=dtype)
        assert np.isfinite(a).all()
        out = banks.setdefault(group, {})
        for j, col in enumerate(a.reshape(len(a), -1).T):
            sd = col.std()
            if sd < 1e-6:
                continue
            label = f"{prefix}{key}_{j}"
            assert label not in out
            v = np.zeros(len(sel), "f")
            v[sel] = np.clip((col - col.mean()) / (sd + epsilon), -4, 4)
            out[label] = v

    return add


def _composition(nodes, codes):
    sel = nodes[:, 0] == 0
    x = codes[sel].astype("f")
    n = len(x)
    banks = {}
    add = _collector(banks, sel, dtype="d")

    edges = pq.ParquetFile(D / "df_edges.parquet")

    src, dst = read_column(edges, "index1"), read_column(edges, "index2")
    centers = arr("focal_ids")
    rows = np.flatnonzero(np.isin(dst, centers) & ~np.isin(src, centers))
    rows = rows[np.argsort(dst[rows], kind="stable")]
    ego = np.searchsorted(centers, dst[rows])
    use = sel[ego]
    rows = rows[use]
    d = np.cumsum(sel)[ego[use]] - 1
    del src, dst, ego

    def edge(k):
        z = read_column(edges, k)
        return np.searchsorted(np.unique(z), z[rows]).astype("f")

    count = [edge(38), edge(33)]
    vol = [edge(37), edge(34)]
    latest = [edge(42), edge(41)]
    days = [edge(46), edge(45)]
    message = [edge(44), edge(43)]
    rank = edge(7)

    def total(z):
        return np.bincount(d, weights=z, minlength=n)

    def average(z, w):
        return total(z * w) / total(w).clip(1e-6)

    def high(z, w):
        r = np.full(n, -np.inf)
        np.maximum.at(r, d, np.where(w, z, -np.inf))
        r[~np.isfinite(r)] = 0
        return r

    weight = np.ones((len(d), 5), "f")
    available = np.ones_like(weight, bool)
    for j in (0, 1):
        a, b = _counts(x, GROUPS[j]), _counts(x, VOLUME[j])
        p = count[j]
        q = vol[j]
        valid = p > 0
        left = a[d] - p[:, None]
        remain = b[d] - q[:, None]
        approx = (b[d] > 3500) | (q[:, None] > 3500)
        ok = ((left > 0) & ((remain >= left) | approx)) | (
            (left == 0) & ((remain == 0) | approx)
        )
        available &= ok | (~valid[:, None])
        exact = (left == 0) & (remain == 0)
        lr = np.log((remain.clip(0) + 80) / (left.clip(0) + 1) / 80)
        likelihood = np.exp(-0.25 * lr**2) * np.where(exact, 5.0, 1.0)
        weight *= np.where(valid[:, None], likelihood, 1.0)
    weight *= available
    posterior = weight / weight.sum(1, keepdims=True).clip(0.0001)
    both = (count[0] > 0) & (count[1] > 0)

    def rank_norm(v, group):
        order = np.lexsort([v, group])
        _ids, first, number = np.unique(
            group[order], return_index=True, return_counts=True
        )
        q = np.empty(len(v), "f")
        for start, size in zip(first, number):
            pos = order[start : start + size]
            val = v[pos]
            r = np.searchsorted(val, val, "left") + np.searchsorted(val, val, "right")
            q[pos] = ndtri((r + 1) / (2 * size + 2))
        return q

    scale = [(total(w) + 1) ** 0.5 for w in posterior.T]
    first_direction = {}
    for j in (0, 1):
        k = days[j]
        size = count[j]
        minute = vol[j] / size.clip(1)
        last, other = latest[j], latest[1 - j]
        msg = message[j]
        valid = k > 0
        grp = np.minimum(15, k) + (k // 15)
        shape = grp * 4 + (size > k) * 2 + (other > 0)
        target = shape * 4 + np.searchsorted([20, 75, 180], minute)
        infrequent = (k == 1) | (k == 2)
        intensity_group = shape * 6 + last // 20
        score = rank_norm(minute, intensity_group)
        for name, recency, mask in [
            ("basic", rank_norm(last, grp), valid),
            ("adjusted", rank_norm(last, target), valid),
            ("given_return", rank_norm(last, shape * 11 + other // 10), valid),
            ("volume", score, valid),
            ("message", rank_norm(msg, intensity_group), msg > 0),
            ("channel", rank_norm(msg - last, shape), valid & (msg > 0)),
        ]:
            label = str(j) + name
            for sub, w in {
                "total": mask,
                "single": mask & infrequent,
                "high": mask & (k >= 3),
                "symmetric": mask & both,
                "oneway": mask & ~both,
            }.items():
                center = average(recency, w)
                freq = total(w)
                rms = average(recency**2, w)
                for code, v in {
                    "mean": center,
                    "score": total(recency * w) / (freq + 1) ** 0.5,
                    "low": high(-recency, w),
                    "spread": (rms - center**2).clip(0) ** 0.5,
                }.items():
                    add("timing", label + sub + code, v)

        one_way = valid & ~both
        for method, dev in {
            "nominal": score,
            "shortrange": np.minimum(score, 0),
            "brief": (minute <= 12).astype("f"),
            "extended": (minute > 120).astype("f"),
            "tanh": np.tanh(score),
            "standard": rank_norm(minute, shape * 5 + rank // 5),
        }.items():
            if method not in ("nominal", "standard", "tanh"):
                dev = dev - dev[one_way].mean()
            for sub, mult in {
                "plain": one_way,
                "early": one_way & (last <= 61),
                "late": one_way & (last > 61),
                "original": one_way & (k == 1),
                "repeated": one_way & (k > 1),
                "message": one_way & (msg > 0),
                "silent": one_way & (msg == 0),
                "distance": one_way * np.sqrt(k),
            }.items():
                tag = method + sub
                value = total(dev * mult) / np.sqrt(total(mult * 1.0) + 1)
                if j == 0:
                    first_direction[tag] = value
                else:
                    add("combined", tag, value + first_direction[tag])
        delta = msg - last
        for name, v in {
            "after": (delta > 0) & valid,
            "before": (delta < 0) & (msg > 0),
            "new": (msg > 78) & (last <= 62),
            "substitute": (msg > 0) & ~valid,
            "switched": (msg > 78) & (last <= 78) & valid,
            "reverse": (msg <= 78) & (last > 78) & (msg > 0),
            "simultaneous": (msg == last) & valid,
            "long_after": (delta > 30) & valid,
            "during": (msg > 0) & (other > msg) & (msg > last),
            "new_inactive": (msg > 83) & (other <= 75) & (last <= 75),
        }.items():
            add("shift", str(j) + name, np.log1p(total(v)))
            for u, w in enumerate(posterior.T):
                add("shift", f"{j}{name}{u}", total(w * v) / scale[u])
    return {k: np.column_stack(list(v.values())) for k, v in banks.items()}


def _slopes(nodes, codes):
    banks = {}
    for h in (0, 1):
        sel = nodes[:, 0] == h
        x = codes[sel].astype("d")

        add = _collector(banks, sel, f"{h}_", epsilon=1e-7)

        def compare(group, name, a, b, add=add):
            fraction = (a - b) / (a + b + 1)
            add(group, name + "fraction", fraction)
            add(group, name + "innovation", np.sqrt(a + 0.375) - np.sqrt(b + 0.375))
            add(group, name + "gain", (a > 0) & (b == 0))
            add(group, name + "lost", (a == 0) & (b > 0))
            add(group, name + "distance", np.abs(fraction))
            add(group, name + "multiple", np.log1p(a) - np.log1p(b))

        if h == 0:
            blocks = [_counts(x, spec) for spec in GROUPS]
            for j, k in [(0, 1), (2, 3), (0, 2), (1, 3)]:
                a, b = blocks[j], blocks[k]
                tag = f"balance{j}{k}"
                umu, vmu = a.sum(0) / a.sum(), b.sum(0) / b.sum()
                left, right = a.sum(1, keepdims=True), b.sum(1, keepdims=True)
                for c in (1.0, 5.0, 15.0):
                    up = (a + c * umu) / (left + c)
                    vp = (b + c * vmu) / (right + c)
                    add("pooled", tag + "share" + str(c), up - vp)
                    add("pooled", tag + "relative" + str(c), np.log(up / vp))
            ratios = [
                (173, 205, 181, 206), (173, 71, 181, 207), (173, 209, 181, 209),
                (219, 205, 220, 207), (219, 173, 220, 181), (238, 82, 239, 241),
                (227, 30, 230, 31), (71, 212, 207, 244), (37, 32, 51, 33),
            ]
            for j, (a, b, c, d) in enumerate(ratios):
                p = x[:, a] / (x[:, b] + 1)
                q = x[:, c] / (x[:, d] + 1)
                add("intensity", f"per{j}", np.log1p(np.column_stack((p, q))))
                compare("intensity", f"per{j}", p, q)
        else:
            a = np.maximum(x[:, 146] - x[:, 136] - x[:, 141], 0)
            b = np.maximum(x[:, 148] - x[:, 138] - x[:, 142], 0)
            left = np.column_stack((x[:, 136], x[:, 141], a))
            right = np.column_stack((x[:, 138], x[:, 142], b))
            pairs = [
                *zip(left.T, right.T),
                *((x[:, 140], x[:, k]) for k in (141, 142)),
                *((x[:, 145], x[:, k]) for k in (146, 148, 147)),
                *((x[:, k], residual) for k in (143, 145) for residual in (a, b)),
            ]
            for j, (small, large) in enumerate(pairs):
                add("intensity", f"per{j}", np.log1p(large / (small + 0.5)))
                add("intensity", f"fraction{j}", small / (large + 0.5))
                add("intensity", f"completeness{j}", (large == small) & (large > 0))
            rates = [
                (135, 144), (136, 146), (137, 147), (138, 148), (139, 149),
                (140, 145), (140, 141), (141, 142), (145, 146), (147, 148),
                (110, 122), (76, 77), (112, 111),
            ]
            for j, k in rates:
                m = x[:, j]
                n = x[:, k]
                code = f"rate{j}to{k}"
                ratio = m / (n + 0.5)
                add("rates", code + "raw", ratio)
                add("rates", code + "mean", (m + np.sum(m) / np.sum(n)) / (n + 1))
                add("rates", code + "log", np.log((m + 0.5) / (n + 1)))
                add("rates", code + "majority", ratio > 0.5)
                add("rates", code + "equal", (m == n) & (m > 0))
                add("rates", code + "high", (ratio > 0.4) & (m > 1))
                add("rates", code + "regular", ratio * np.log1p(m))
            avg = right / (left + 0.5)
            add(
                "intensity",
                "relative",
                np.log1p(avg) - np.log1p(x[:, 148:149] / (x[:, 146:147] + 0.5)),
            )

    return {k: np.column_stack(list(v.values())) for k, v in banks.items()}


def _scale(x, types):
    a = np.zeros_like(x, dtype="f")
    for kind in (0, 1):
        rows = types == kind
        y = x[rows].astype("f")
        mask = np.isfinite(y)
        count = mask.sum(0).clip(1)
        y = np.where(mask, y, 0.0)
        y = (y - y.sum(0) / count) * mask
        sd = np.sqrt((y * y).sum(0) / count)
        a[rows] = (y / sd.clip(0.0001)).clip(-3.4, 3.4)
    return a[:, a.std(0) > 0.15].copy()


def inner_time(nodes):
    with np.load(C / "goal/ordinal.npz") as source:
        codes = source["codes"]
    calendar = _calendar(nodes)
    composition = _composition(nodes, codes)
    slopes = _slopes(nodes, codes)
    slopes["timing"] = temporal()
    result = {}
    for name in ("compact", "circle", "sorting", "cohort"):
        result["calendar2__" + name] = calendar[name]
    for name in ("combined", "shift", "timing"):
        result["composition__" + name] = composition[name]
    for name in ("intensity", "rates", "timing", "pooled"):
        result["slopes__" + name] = _scale(slopes[name], nodes[:, 0])
    return result

import numpy as np
import pyarrow.parquet as pq
from catboost import CatBoostRegressor
from scipy import sparse

from data import C, D, arr, atomic, check_storage, read_column
from restrained.experts.aligned import node_feature


def _edge_table():
    table = pq.ParquetFile(D / "df_edges.parquet")
    src, dst = [read_column(table, f"index{k}").astype("i") for k in (1, 2)]
    return table, src, dst


def _levels(table, rows, dtype="i"):
    def level(j):
        x = read_column(table, j)
        return np.searchsorted(np.unique(x), x[rows]).astype(dtype)

    return level


def _activity_estimates():
    m = len(arr("focal_ids"))
    assert np.array_equal(arr("focal_ids"), np.arange(m))
    E, src, dst = _edge_table()
    N = pq.ParquetFile(D / "df_nodes.parquet")
    typ = node_feature(N, 0).astype("i1")
    assert np.array_equal(read_column(N, "index"), np.arange(len(typ)))
    assert np.array_equal(typ[:m], arr("mean_features")[:, 0])
    query = np.flatnonzero((src != dst) & (dst < m))
    query = query[np.argsort(dst[query], kind="stable")]
    reference = np.flatnonzero((src != dst) & (src >= m) & (dst >= m))
    rng = np.random.default_rng(7172)
    tr = np.sort(rng.choice(reference, 180000, replace=False))
    size = len(tr)
    ix = np.r_[tr, query]
    r = dst[ix]
    v = src[ix]
    assert r[:size].min() >= m and v[:size].min() >= m
    assert np.all(np.diff(r[size:]) >= 0)
    del src, dst, reference

    level = _levels(E, ix)

    def node(j, h):
        a = node_feature(N, j)
        sel = typ == h
        b = np.zeros(len(typ), "i")
        b[sel] = np.unique(a[sel], return_inverse=True)[1]
        return b

    tick = node(14, 1)
    age = node(94, 1) + node(186, 0)
    valid = np.where(typ == 1, age != 43, age > 0)
    adjusted = age + 12.5 * (typ == 0)
    agegap = np.where(valid[r] & valid[v], abs(adjusted[r] - adjusted[v]), -1)
    own = tick[r]
    peer = tick[v]
    rank = level(7)
    days = [level(j) for j in [45, 46]]
    counts = [level(j) for j in [33, 38]]
    latest = [level(j) for j in [41, 42]]
    work = [level(j) for j in [39, 40]]
    calendar = np.full(66, 100)
    for a, b in zip(work, latest):
        np.minimum.at(calendar, a[:size], b[:size])
    assert np.all(np.diff(calendar) > 0) and calendar[0] == 0 and calendar[-1] == 92
    last = np.maximum(*latest)
    business = calendar[np.maximum(*work)]
    assert np.all(business <= last)
    total = days[0] + days[1]
    timing = np.minimum(np.where(own > 0, own, 10000), np.where(peer > 0, peer, 10000))
    both = (own > 0) & (peer > 0)
    gap = np.where(both, abs(peer - own), 10000)
    anchors = []
    first = []
    for j in [0, 1]:
        val = read_column(E, 21 + 2 * j)[ix]
        levels = np.unique(val[days[j] == 2])
        assert len(levels) == 91
        dist = np.interp(val, levels, np.arange(1, 92)).astype("f") * (days[j] > 1)
        anchors.append(dist)
        lo = np.where(days[j] == 2, latest[j] - dist, latest[j])
        lo = np.where(
            (work[j] > 0) & (days[j] > 2), np.minimum(lo, calendar[work[j]]), lo
        )
        first.append(np.where(days[j] > 0, lo, 100))
    earliest = np.minimum(*first)
    align = []
    for j, bias, horizon in [
        (195, 2, 357),
        (203, 0, 357),
        (196, 3, 721),
        (204, 0, 721),
    ]:
        bound = node(j, 0)
        delta = own + peer - (bound[r] + bound[v]) - bias
        possible = (typ[r] != typ[v]) & (bound[r] + bound[v] > 0) & (own + peer > 0)
        strength = possible & (delta >= 0) & (delta <= horizon) & (delta % 7 == 0)
        align.append(strength)
    direct = (gap <= 7) | align[0] | align[1]
    A = np.column_stack([
        typ[r], typ[v], rank, agegap, own, peer, timing, gap,
        gap <= 1, gap <= 7, direct, *align, *counts, *days, *anchors,
        *(level(j) for j in (34, 37, 17, 18, 19, 20)),
    ]).astype("f")
    outcome = {
        "recent": last > 85,
        "quiet": last <= 64,
        "terminal": last == 92,
        "work": business > 78,
        "weekend": (last > 0) & ~np.isin(last, calendar),
        "late0": latest[0] > 78,
        "late1": latest[1] > 78,
    }
    Y = np.column_stack(list(outcome.values())).astype("f")
    reg = CatBoostRegressor(
        loss_function="MultiRMSE",
        thread_count=2,
        random_seed=432,
        depth=6,
        learning_rate=0.118,
        iterations=128,
        border_count=64,
        verbose=False,
        allow_writing_files=False,
    )
    reg.fit(A[:size], Y[:size])
    P = reg.predict(A[size:], thread_count=2).clip(0.002, 0.998)
    data = dict(
        r=r, rank=rank, own=own, peer=peer, timing=timing, agegap=agegap,
        gap=gap, last=last, work=business, total=total, earliest=earliest,
        mutual=np.minimum(*days) > 0, valid=both, age=adjusted[v],
        agevalid=valid[v], kind=typ[v], direct=direct, sparse=np.maximum(*days) <= 2,
        msg=np.maximum(level(43), level(44)),
    )
    result = {k: v[size:] for k, v in data.items()}
    result["anchors"] = [a[size:] for a in align]
    result["outcomes"] = {
        name: (P[:, j].copy(), Y[size:, j].copy()) for j, name in enumerate(outcome)
    }
    return result


def _phase_bank(x):
    r = x["r"]
    m = len(arr("focal_ids"))
    ty = arr("mean_features")[:, 0].astype("i")
    degree = np.bincount(r, minlength=m)
    assert degree.min() > 0
    pos = np.searchsorted(r, np.arange(m))

    def total(z):
        return np.add.reduceat(np.asarray(z, "f"), pos)

    def avg(z, w):
        return total(z * w) / total(w).clip(1e-6)

    rank = x["rank"]
    last = x["last"]
    tick = x["peer"]
    gap = x["gap"]
    days = x["total"]
    live = days > 0
    head = np.exp(-0.45 * rank)
    fresh = np.exp((last - 92) / 14)
    level = (x["agegap"] < 1) & (x["agegap"] >= 0)
    near = (tick > 0) & (tick <= 92)
    banks = {}

    def put(group, key, value, active=None):
        v = np.asarray(value, "d")
        assert v.shape == (m,) and np.isfinite(v).all()
        for h in (0, 1):
            where = ty == h
            if active is not None:
                where &= active
            a = v[where]
            if len(a) < 60 or a.std() < 1e-5:
                continue
            vec = np.zeros(m, "f")
            vec[where] = np.clip((a - a.mean()) / a.std(), -4.5, 4.5)
            banks.setdefault(group, {})[str(h) + "_" + key] = vec

    for tag, (p, y) in x["outcomes"].items():
        e = y - p
        for name, w in [
            ("all", np.ones(len(rank))),
            ("head", head),
            ("cohort", x["direct"]),
            ("young", near),
            ("sparse", x["sparse"]),
            ("comparable", level),
            ("old", tick > 721),
        ]:
            denom = np.sqrt(0.6 + total(w * w * p * (1 - p)))
            z = total(w * e) / denom
            if tag in ("recent", "quiet", "terminal", "work") and name in (
                "all", "head", "cohort", "young"
            ):
                put("primary", tag + "_" + name, z)
                put("uncorrected", tag + "_" + name, avg(y, w))
            if name in ["cohort", "young", "comparable", "old"]:
                put("turnover", tag + "_" + name, z)
            if name in ["all", "head", "sparse"]:
                put("timing", tag + "_" + name, z)
            if tag in ["late0", "late1"]:
                put("direction", tag + "_" + name, z)
        if tag in ["recent", "quiet"]:
            for key, wt in [
                ("faded", x["work"] == 0),
                ("newrole", x["msg"] > last),
                ("sameage", level),
                ("oneway", ~x["mutual"]),
            ]:
                put(
                    "direction",
                    tag + "_" + key,
                    total(e * wt) / np.sqrt(0.6 + total(wt * p * (1 - p))),
                )
    for key, z in [
        ("exact", gap == 0),
        ("one", gap <= 1),
        ("week", gap <= 7),
        ("year", gap <= 364),
        ("season", gap <= 92),
        ("align", x["valid"] & (gap % 7 == 0)),
        ("matched", level & (gap <= 7)),
        ("consistent", level & (gap <= 364)),
        ("unseen", x["valid"] & (gap > 721) & level),
    ]:
        for name, v in [
            ("count", np.log1p(total(z))),
            ("head", total(head * z)),
            ("mass", avg(z, days)),
            ("last", total(fresh * z)),
            ("early", total((1 - fresh) * z)),
            ("alone", total(z * ~x["mutual"])),
        ]:
            put("activation", key + "_" + name, v)
    short_hi, short_lo, long_hi, long_lo = x["anchors"]
    for key, z in [
        ("short_hi", short_hi),
        ("short_lo", short_lo),
        ("long_hi", long_hi),
        ("long_lo", long_lo),
        ("surviving", short_lo & long_lo),
        ("faded", long_lo & ~short_lo),
        ("new", short_lo & ~long_lo),
    ]:
        for name, v in [
            ("mean", total(z) / degree),
            ("head", avg(z, head)),
            ("mass", avg(z, days)),
            ("active", total(fresh * z)),
            ("early", total((1 - fresh) * z)),
            ("weak", total(z * (rank > 5))),
            ("same", total(z * level)),
        ]:
            put("history", key + "_" + name, v)
    known = x["sparse"] & live
    phase = x["timing"] + x["earliest"] - 90
    exposure = x["timing"] <= 92
    for key, z in [
        ("young", exposure),
        ("tooearly", known & exposure & (phase < 0)),
        ("opening", known & exposure & (abs(phase) <= 3)),
        ("delayed", known & exposure & (phase > 14)),
        ("month", near & (tick <= 30)),
        ("unknown", (x["kind"] == 1) & (tick == 0)),
        ("recent", near & (last >= 85)),
        ("old", near & (last < 64)),
        ("joined", x["valid"] & (x["own"] < tick)),
        ("weekly", known & (x["timing"] < 10000) & (phase % 7 == 0)),
    ]:
        for name, v in [
            ("count", np.log1p(total(z))),
            ("head", avg(z, head)),
            ("mass", avg(z, days)),
            ("ratio", total(z) / degree),
        ]:
            put("opening", key + "_" + name, v)
    if degree.max() > 1:
        offsets_row, col = np.triu_indices(degree.max(), 1)
        root, which = np.nonzero(col[None, :] < degree[:, None])
        a = pos[root] + offsets_row[which]
        b = pos[root] + col[which]
        ok = (tick[a] > 0) & (tick[b] > 0)
        a = a[ok]
        b = b[ok]
        root = root[ok]
        d = abs(tick[a] - tick[b])
        age = abs(x["age"][a] - x["age"][b])
        valid = x["agevalid"][a] & x["agevalid"][b]

        def count(v):
            return np.bincount(root, weights=v, minlength=m)

        num = np.bincount(root, minlength=m)
        for key, z in [
            ("same", d == 0),
            ("close", d <= 2),
            ("week", d <= 7),
            ("month", d <= 30),
            ("quarter", d <= 92),
            ("year", d <= 364),
            ("cycle", (d > 0) & (d % 7 == 0)),
            ("same-age", (d <= 92) & valid & (age < 1)),
            ("mismatch", (d > 721) & valid & (age < 1)),
            ("both-new", np.maximum(tick[a], tick[b]) <= 92),
        ]:
            for label, w in [
                ("all", 1),
                ("head", head[a] + head[b]),
                ("split", abs(fresh[a] - fresh[b])),
                ("fresh", fresh[a] * fresh[b]),
                ("aged", (1 - fresh[a]) * (1 - fresh[b])),
            ]:
                put(
                    "peers",
                    key + "_" + label,
                    count(z * w) / np.sqrt(num.clip(1)),
                    num > 0,
                )
    sp = x["sparse"]
    terminal, observed = x["outcomes"]["terminal"]
    denom = np.sqrt(0.6 + total(sp * terminal * (1 - terminal)))
    for label, z in {
        "day92": total(sp * (last == 92)) / denom,
        "day91": total(sp * (last == 91)) / denom,
        "day85": total(sp * (last == 85)) / denom,
        "delay": total(sp * terminal) / denom,
        "surge": total(sp * ((last == 92).astype(float) - 1.6 * (last == 91))) / denom,
        "new": total((sp & ~x["mutual"]) * (observed - terminal)) / denom,
        "mutual": total((sp & x["mutual"]) * (observed - terminal)) / denom,
        "exact": total((gap == 0) * (1 - fresh)),
        "shifted": total((gap == 1) * (1 - fresh)),
        "age_equal": total((gap <= 1) * level * (1 - fresh)),
        "age_other": total((gap <= 1) * (~level) * (1 - fresh)),
        "stale": total((gap <= 1) & (last < 78)),
        "adjacent": total((gap > 1) & (gap <= 7) & (last < 78)),
        "current": total((gap <= 1) * fresh),
        "coincident": total(gap <= 1),
    }.items():
        put("check", label, z)
    out = {tag: np.column_stack(list(bank.values())) for tag, bank in banks.items()}
    atomic(C / "goal/phase_bank.npz", out)


def _canonical_fields():
    A = np.load(C / "papers/packed.npy", mmap_mode="r")
    h = (A[:, 0] > 0).astype("i")
    m = len(arr("focal_ids"))
    assert np.array_equal(arr("mean_features")[:, 0], h[:m])
    E, src, dst = _edge_table()
    q = int(dst.max()) + 1
    near = (dst < m) & (src != dst) & (h[src] == 1)
    d = dst[near]
    s = src[near]
    assert s.max() < q and (np.diff(d) >= 0).all()

    level = _levels(E, near, "f")
    rank = level(7)
    last = np.maximum(level(41), level(42))
    tr = (dst >= m) & (src >= m) & (src != dst) & (h[src] == 1)
    r = dst[tr]
    v = src[tr]
    degree = np.bincount(r, minlength=q)
    B = sparse.csr_matrix(((1 / degree[r]).astype("f"), (r, v)), shape=(q, len(A)))
    query = np.bincount(d, minlength=m)
    groups = {}
    ids, starts = np.unique(d, return_index=True)

    def agg(x, w=1.0, mode="mean"):
        u = np.broadcast_to(w, (len(d),))
        out = np.zeros((m, x.shape[1]), "f")
        if mode == "mean":
            out[ids] = (
                np.add.reduceat(x * u[:, None], starts, axis=0)
                / np.add.reduceat(u, starts).clip(0.00001)[:, None]
            )
        elif mode == "min":
            out[ids] = np.minimum.reduceat(x, starts, axis=0)
        elif mode == "max":
            out[ids] = np.maximum.reduceat(x, starts, axis=0)
        return out

    def which(typ):
        z = arr("mean_features")[:, :245]
        return np.flatnonzero(np.isfinite(z[z[:, 0] == typ]).any(0))[1:]

    c = which(1)
    Y = np.empty((q, len(c)), "f")
    for j in range(0, len(c), 24):
        sl = slice(j, j + 24)
        z = np.ascontiguousarray(A[:, c[sl]], dtype="f")
        Y[:, sl] = (B @ z) / 30
    del z, B

    def white(X):
        cov = X.T @ X / len(X)
        vals, U = np.linalg.eigh(cov)
        return U / np.sqrt(0.038 + vals.clip(0))

    for typ in [0, 1]:
        keep = (h[:q] == typ) & (degree >= 5)
        valid = (h[:m] == typ) & (query >= 2)
        X = A[:q, which(typ)].astype("f") / 30
        mx = X[keep].mean(0, dtype="d")
        my = Y[keep].mean(0, dtype="d")
        a = X[keep].astype("d") - mx
        b = Y[keep].astype("d") - my
        assert np.flatnonzero(keep)[0] >= m
        u = white(a)
        w = white(b)
        L, _, V = np.linalg.svd(u.T @ (a.T @ b / len(a)) @ w, full_matrices=False)
        width = 16
        basis = u @ L[:, :width]
        p = w @ V[:width].T
        sx = (a @ basis).std(0)
        sy = (b @ p).std(0)
        del a, b
        root = (((X[:m] - mx) @ basis) / sx).astype("f").clip(-6, 6)
        peer = (((A[s][:, c].astype("f") / 30 - my) @ p) / sy).astype("f").clip(-8, 8)
        loc = agg(peer)
        gap = peer - root[d]
        z = gap * gap
        distance = np.sqrt(agg(z))
        closest = agg(abs(gap), mode="min")
        extreme = agg(abs(gap), mode="max")
        spread = np.sqrt(agg((peer - loc[d]) ** 2))
        hot = np.exp(0.125 * (last - 92))
        early = 1 - hot + 0.005
        top = np.exp(-0.25 * rank)

        def add(name, *x):
            z = np.column_stack(x)
            keep = z[valid].std(0) > 0.0001
            y = np.zeros((m, keep.sum()), "f")
            x = z[valid][:, keep]
            y[valid] = ((x - x.mean(0)) / x.std(0)).clip(-5, 5)
            groups.setdefault(name, []).append(y)

        add("paired", root, loc, root * loc)
        add("residual", root - loc, abs(root - loc), distance, spread)
        add("boundary", closest, extreme, closest / (0.3 + spread), agg(np.exp(-2 * z)))
        add(
            "timed",
            agg(abs(gap), hot) - agg(abs(gap), early),
            agg(peer, hot) - agg(peer, early),
            agg(abs(gap), top) - agg(abs(gap)),
            agg(peer, top) - loc,
        )
        for n in [3, 6, 10, 16]:
            dist = np.sqrt(z[:, :n].mean(1, keepdims=True))
            add(
                "global",
                agg(dist),
                agg(dist, mode="min"),
                agg(dist, mode="max"),
                agg(dist, hot) - agg(dist, early),
                agg(dist, top),
                np.linalg.norm(root[:, :n] - loc[:, :n], axis=1),
                np.linalg.norm(spread[:, :n], axis=1),
            )
    result = {k: np.column_stack(v) for k, v in groups.items()}
    assert all(np.isfinite(x).all() for x in result.values())
    atomic(C / "goal/canonical_fields.npz", result)


def _signature_fields():
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    edges, src, dst = _edge_table()

    h = node_feature(nodes, 0).astype("i")
    n = len(h)
    m = len(arr("focal_ids"))
    assert np.array_equal(arr("focal_ids"), np.arange(m))
    assert np.array_equal(h[:m], arr("mean_features")[:, 0])
    use = (dst < m) & (src != dst)
    s, d = src[use], dst[use]

    level = _levels(edges, use)
    rank = level(7)
    last = np.maximum(level(41), level(42))
    days = level(45) + level(46)
    low = days <= 3
    high = rank <= 3
    head = np.exp(-0.33 * rank)
    end = last > 85
    win = np.exp(-0.13 * (92 - last))
    order = np.cumsum(np.bincount(d)) - np.bincount(d)

    def total(v):
        return np.bincount(d, weights=v, minlength=m)

    def maxval(v):
        return np.maximum.reduceat(v, order)

    def csr(row, col, data, size):
        return sparse.csr_matrix(
            (np.broadcast_to(data, len(row)), (row, col)), shape=(m, size), dtype="f"
        )

    fields = {}

    def add(name, z):
        for typ in [0, 1]:
            ok = h[:m] == typ
            a = z[ok]
            if not len(a) or a.std() < 1e-6:
                continue
            y = np.zeros(m, "f")
            y[ok] = np.clip((a - a.mean()) / a.std(), -5, 5)
            fields.setdefault(name, []).append(y)

    keys = {
        "linked": (1, [88, 69, 89, 94]),
        "birth": (1, [14, 94]),
        "span": (0, [195, 196]),
        "past": (0, [203, 204]),
        "cat0": (0, [23, 166]),
        "cat1": (1, [23, 118]),
        "profile0": (0, [105, 118]),
        "profile1": (1, [105, 118]),
    }
    for name, (typ, cols) in keys.items():
        sel = h == typ
        mat = np.column_stack([node_feature(nodes, j)[sel] for j in cols])
        assert np.isfinite(mat).all()
        idx = np.lexsort(mat.T)
        r = mat[idx]
        number = np.empty(len(r), "i")
        number[idx] = np.cumsum(np.r_[True, (r[1:] != r[:-1]).any(1)])
        code = np.zeros(n, "i")
        code[sel] = number
        pop = np.bincount(code)
        count = pop[code]
        valid = (count >= 2) & (count <= (500 if name == "linked" else 800)) & sel
        block = (
            "signature"
            if name == "linked"
            else ("cohort" if name in ["birth", "span", "past"] else "joint")
        )
        home = valid[d] & valid[s] & (code[s] == code[d])
        eligible = valid[s]
        code_s = code[s]
        a = csr(d[eligible], code_s[eligible], 1, len(pop))
        freq = np.asarray(a[d, code_s]).ravel()
        rep = eligible & (freq > 1)
        mass = np.log1p(count[s]) * eligible
        b = eligible & ~home
        nobs = total(eligible)
        for x in [
            valid[:m] * np.log1p(count[:m]),
            nobs / np.sqrt(1 + total(np.ones(len(d)))),
            total(mass) / nobs.clip(1),
            maxval(mass),
            total(head * eligible),
            total(home),
            total(rep),
            total(rep & b),
            maxval(freq),
            total(eligible * (count[s] <= 5)),
            total(home * head),
        ]:
            add(block, x)
        bank = "groups" if name == "linked" else "coactivity"
        for filt in [eligible, rep, home]:
            for x in [win, end * low, high, low, np.log1p(days)]:
                add(bank, total(filt * x) / np.sqrt(1 + total(filt)))
        if name == "linked":
            sel2 = (src != dst) & (src >= m) & (dst >= m) & valid[src]
            right = src[sel2]
            left = dst[sel2]
            n2 = int(dst.max()) + 1
            T = sparse.csr_matrix(
                (np.ones(len(left), "f"), (left, code[right])), shape=(n2, len(pop))
            )
            obs = np.bincount(left, minlength=n2)
            self_obs = np.bincount(
                left, weights=(code[left] == code[right]), minlength=n2
            )
            dup = np.asarray(T.multiply(T > 1).sum(axis=1)).ravel()
            together = np.asarray(T[s, code[d]]).ravel() * valid[d]
            for v in [obs[s], self_obs[s], dup[s], together]:
                for w in [1, head, win, low, eligible]:
                    add(
                        "far",
                        total(v * w) / np.sqrt(1 + total(np.broadcast_to(w, len(d)))),
                    )
                    add("far", maxval(v * w))
    out = {k: np.column_stack(v) for k, v in fields.items()}
    atomic(C / "goal/signature_fields.npz", out)


def build_phase():
    check_storage()
    (C / "goal").mkdir(parents=True, exist_ok=True)
    _phase_bank(_activity_estimates())
    _canonical_fields()
    _signature_fields()

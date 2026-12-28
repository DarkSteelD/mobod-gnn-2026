import numpy as np
import pyarrow.parquet as pq

from data import C, D, arr, atomic, read_column


def _second_hop(s, d, first, rows, factor):
    u, v = d[first], s[first]
    ptr = np.searchsorted(d[rows], np.arange(d.max() + 2)).astype("i")
    deg = np.diff(ptr)[v]
    parent = np.repeat(np.arange(len(first), dtype="i"), deg)
    offset = np.arange(len(parent), dtype="i") - (np.cumsum(deg, dtype="i") - deg)[parent]
    second = rows[ptr[v[parent]] + offset]
    assert np.array_equal(d[second], v[parent])
    known = np.sort(u.astype("i8") * factor + v)
    target = u[parent].astype("i8") * factor + s[second]
    pos = np.minimum(len(first) - 1, np.searchsorted(known, target))
    keep = (s[second] != u[parent]) & (known[pos] != target)
    return u, parent[keep], second[keep]


def _pooler(nodes, u, weights, limit, dtype):
    n = len(nodes)
    features = {}

    def add(group, key, values):
        values = np.asarray(values, dtype=dtype)
        assert values.shape == (n,) and not np.isinf(values).any()
        for kind in (0, 1):
            rows = (nodes[:, 0] == kind) & np.isfinite(values)
            z = values[rows]
            if len(z) < 80 or z.std() < 1e-6:
                continue
            scaled = np.zeros(n, "f")
            scaled[rows] = np.clip((z - z.mean()) / z.std(), -limit, limit)
            features.setdefault(group, {})[f"{key}.{kind}"] = scaled

    def total(x):
        return np.bincount(u, weights=x, minlength=n)

    def pool(group, name, x, mask, methods):
        valid = mask & np.isfinite(x)
        z = np.where(valid, x, 0.0)
        for method in methods:
            if method in ("min", "max"):
                sign = 1 if method == "max" else -1
                values = np.full(n, -np.inf)
                np.maximum.at(values, u[valid], sign * x[valid])
                values[~np.isfinite(values)] = np.nan
                values *= sign
            else:
                if method == "mean":
                    num, den = total(z), total(valid)
                else:
                    w = weights[method]
                    num, den = total(z * w), total(valid * w)
                values = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
            add(group, f"{name}.{method}", values)

    return features, add, pool


def external_hops(nodes):
    n = len(nodes)
    assert np.array_equal(arr("focal_ids"), np.arange(n))
    et = pq.ParquetFile(D / "df_edges.parquet")
    nt = pq.ParquetFile(D / "df_nodes.parquet")
    s, d = [read_column(et, key).astype("i") for key in ("index1", "index2")]
    kind = read_column(nt, "node_feature_1").astype("i")
    assert np.array_equal(read_column(nt, "index"), np.arange(len(kind)))
    a = np.flatnonzero((s >= n) & (d < n)).astype("i")
    a = a[np.argsort(d[a], kind="stable")]
    b = np.flatnonzero((s != d) & (d >= n) & (s >= n) & (kind[s] == 0)).astype("i")
    b = b[np.argsort(d[b], kind="stable")]
    factor = len(kind)
    u, i, b = _second_hop(s, d, a, b, factor)
    w = s[b]
    assert (kind[w] == 0).all() and (w >= n).all()
    del s, d

    def edge(j, where):
        x = read_column(et, j)
        return np.searchsorted(np.unique(x), x[where]).astype("f")

    def terminal(j):
        x = read_column(nt, f"node_feature_{j + 1}")
        levels = np.unique(x[kind == 0])
        return np.searchsorted(levels, x[w]).astype("f"), np.searchsorted(
            levels, x[u]
        ).astype("f")

    rank = edge(7, a)
    main = np.exp(-0.45 * rank)
    r = edge(7, b)
    h = kind[u]
    bag, _, aggregate = _pooler(nodes, u, {"head": main, "top": rank < 3}, 4.5, float)

    def agg(x):
        return np.bincount(i, weights=x, minlength=len(a)).astype("f")

    def pool(group, name, x, mask, methods=("mean", "head")):
        aggregate(group, name, x, mask, methods)

    allm = ["mean", "head", "min", "max"]
    degree = agg(np.ones(len(i), "f"))
    weights = 1 / (r + 1)
    cnt, amt, dates, own = [], [], [], []
    for j in range(2):
        number = edge(33 + 5 * j, b)
        vol = edge(34 + 3 * j, b)
        last = edge(41 + j, b)
        ca, cb = terminal(173 + 8 * j)
        va, vb = terminal(179 + j)
        direct = edge(38 - 5 * j, a)
        duration = edge(37 - 3 * j, a)
        assert np.all(ca >= number) and np.all(va >= vol)
        cnt.append(number)
        amt.append(vol)
        dates.append(last)
        remaining = (cb - direct).clip(0), (vb - duration).clip(0)
        own.append((ca - number, va - vol, direct, duration, *remaining))

    independent = np.unique(b, return_index=True)[1]

    def calibrate(daily, c, v, both, outer, outerval):
        strata = np.digitize(outer, [1, 6, 25, 80, 200, 500]) * 11 + np.digitize(
            (outerval + 75) / (outer + 1), [10, 20, 35, 50, 70, 90, 120, 160, 220, 350]
        )
        strata = strata * 7 + np.digitize(c, [1, 2, 4, 8, 20, 60])
        strata = strata * 2 + both
        strata = strata * 2 + (daily >= 79)
        value = np.log((v + 5) / (c + 0.1))
        size = np.bincount(strata[independent])[strata]
        sums = np.bincount(strata[independent], weights=value[independent])[strata]
        return ((sums - value + 3 * np.log(70)) / (size + 2)).astype("f")

    old = {}
    for j in [0, 1]:
        c, q = cnt[j], amt[j]
        rest, vol, p, z, ego, egovol = own[j]
        valid = c > 0
        opposite = cnt[1 - j] > 0
        expected = calibrate(dates[j], c, q, opposite, rest, vol)
        rate = np.log((q + 5) / (c + 0.1))
        outside = np.log((vol + 75) / (rest + 1))
        size = np.log1p(rest)
        ratio = c / (c + rest + 0.1)
        outgap = rate - outside
        surprise = rate - expected
        direct = np.log((z + 5) / (p + 0.1))
        myrate = np.log((egovol + 75) / (ego + 1))
        directgap = direct - myrate
        mysize = np.log1p(ego)
        total0 = agg(valid)

        def summarize(value, eligible=valid, den=total0):
            return agg(eligible * value) / den.clip(1)

        for name, x, ownx in (
            ("outside", outside, myrate),
            ("residual", surprise, None),
            ("difference", outgap, directgap),
            ("level", size, mysize),
            ("share", ratio, p / (ego + p + 0.1)),
            ("predicted", expected, None),
            ("short", (vol < 30 * rest).astype("f"), (egovol < 30 * ego).astype("f")),
            ("alone", (rest == 0).astype("f"), (ego == 0).astype("f")),
            ("exclusive", (c > rest).astype("f"), (p > ego).astype("f")),
        ):
            tag = str(j) + name
            mean = summarize(x)
            use = total0 > 0
            pool("history", tag, mean, use, allm)
            if ownx is not None:
                eligible = (h == 0) & (p > 0) & use
                delta = ownx - mean
                pool("echo", tag, delta, eligible, allm)
                pool("echo", tag + "abs", abs(delta), eligible, allm)
            if j == 0:
                old[name] = (mean, use)
            else:
                before, avail = old[name]
                pool("contrast", name, mean - before, use & avail, allm)
                pool("contrast", name + "magnitude", abs(mean - before), use & avail, allm)
            if name in ["outside", "residual", "difference", "level", "predicted"]:
                for cohort, mask in [
                    ("fresh", dates[j] >= 79),
                    ("weak", c <= 2),
                    ("mutual", opposite),
                    ("strong", r < 4),
                ]:
                    num = agg(mask & valid)
                    val = agg((mask & valid) * x) / num.clip(1)
                    if j == 0:
                        old[name + cohort] = val, num
                    else:
                        before, prev = old[name + cohort]
                        active = (prev > 0) & (num > 0)
                        pool("cohort", name + cohort, val - before, active)
                den = agg(weights * valid)
                weighted = agg(weights * x * valid) / den.clip(1e-5)
                pool("priority", tag + "bias", weighted - mean, use)
                pool("priority", tag + "weighted", weighted, use)
                dispersion = np.sqrt((summarize(x * x) - mean**2).clip(0))
                pool("priority", tag + "sd", dispersion, total0 >= 2)
        current = (rate, outside, size, ratio, surprise, expected)
        if j == 0:
            previous = current
            continue
        both = valid & opposite
        num = agg(both)
        names = ("rate", "outside", "size", "ratio", "residual", "expected")
        for key, left, right in zip(names, previous, current, strict=True):
            gap = left - right
            for suffix, x in (("", gap), ("abs", abs(gap))):
                pool("mutual", key + suffix, agg(x * both) / num.clip(1), num > 0, allm)
            pool("unobserved", key, agg(gap) / degree.clip(1), degree > 0, allm)

    _, path_group, path_size = np.unique(
        u[i].astype("i8") * factor + w, return_inverse=True, return_counts=True
    )
    shared = path_size[path_group] > 1
    for j in [0, 1]:
        rest, vol, p, z, ego, egovol = own[j]
        c, q = cnt[j], amt[j]
        available = (h == 0) & (p > 0)
        valid = c > 0
        num = agg(valid)
        for label, a1, a2, b1, b2 in [
            ("count", c, rest, p, ego),
            ("volume", q, vol, z, egovol),
        ]:
            key = str(j) + label
            part = a1 / (a1 + a2 + 0.1)
            frac = b1 / (b1 + b2 + 0.1)
            for th in [0.1, 0.25, 0.5, 0.75, 0.95]:
                other = agg(valid & (part > th)) / num.clip(1)
                diff = (frac > th).astype("f") - other
                use = available & (num > 0)
                pool("exclusive", key + str(th), diff, use, allm)
                pool("exclusive", key + str(th) + "gap", abs(diff), use, ["mean", "max"])
            for key2, x, y in (
                ("rest", np.log1p(a2), np.log1p(b2)),
                ("fraction", part, frac),
                ("exclusion", np.log((a1 + 1) / (a2 + 1)), np.log((b1 + 1) / (b2 + 1))),
            ):
                gap = x - y[i]
                for sub, mask in [
                    ("all", valid),
                    ("reciprocal", valid & (cnt[1 - j] > 0)),
                ]:
                    den = agg(mask)
                    for name, metric in [
                        ("rank", gap > 0),
                        ("abs", abs(gap)),
                        ("tied", gap == 0),
                    ]:
                        z0 = agg(mask * metric) / den.clip(1)
                        tag = key + key2 + sub + name
                        pool("distance", tag, z0, available & (den > 0), ["mean", "top", "max"])
            extra = np.bincount(path_group, weights=a1)[path_group] - a1
            cohort = extra / (a2 + 1)
            for tag, q1 in [
                ("explain", cohort),
                ("main", cohort > 0.5),
                ("cover", extra > 0),
                ("joint", (a1 + extra) / (a1 + a2 + 1)),
                ("large", extra > a1),
            ]:
                for suffix, sel in (("every", valid), ("bridge", valid & shared)):
                    den = agg(sel)
                    stat = agg(q1 * sel) / den.clip(1)
                    pool("bridge", key + tag + suffix, stat, den > 0)
            totals = np.bincount(w[independent], weights=a1[independent], minlength=len(kind))
            remaining = (totals[w] - a1 - extra).clip(0)
            for tag, z1 in [
                ("flow", np.log1p(remaining)),
                ("frac", remaining / (a2 + 1)),
                ("elsewhere", remaining > 0),
                ("concealed", np.log1p((a2 - extra - remaining).clip(0))),
            ]:
                value = agg(z1 * valid) / num.clip(1)
                pool("depth", key + tag, value, num > 0, allm)
    bag["scarce"] = {
        k: v
        for k, v in bag["echo"].items()
        if ("exclusive" in k or "alone" in k or "share" in k)
    }
    return {k: np.column_stack(list(v.values())) for k, v in bag.items()}


def external_paths(nodes):
    n = len(nodes)
    assert np.array_equal(arr("focal_ids"), np.arange(n))
    table = pq.ParquetFile(D / "df_edges.parquet")

    s, d = [read_column(table, key).astype("i") for key in ("index1", "index2")]
    rows = np.flatnonzero(s != d).astype("i")
    rows = rows[np.argsort(d[rows], kind="stable")]
    a = rows[: np.searchsorted(d[rows], n)]
    u, parent, second = _second_hop(s, d, a, rows, int(s.max()) + 1)
    del rows, s, d

    def get(j):
        x = read_column(table, j)
        values = np.unique(x)
        return np.searchsorted(values, x[a]).astype("f"), np.searchsorted(
            values, x[second]
        ).astype("f")

    rank, rr = get(7)
    peer, far = get(2)
    centre, host = get(1)
    assert np.array_equal(centre, nodes[u, 0]) and np.array_equal(peer[parent], host)
    del host
    top = np.exp(-0.45 * rank)
    raw, add, aggregate = _pooler(nodes, u, {"top": top}, 5, "f")

    def agg(values):
        return np.bincount(parent, weights=values, minlength=len(a)).astype("f")

    def pool(group, name, x, ok, strong=False, tail=False):
        methods = ["mean", "top"] if strong else ["mean"]
        if tail:
            methods.extend(("max", "min"))
        aggregate(group, name, x, ok, methods)

    day = [get(i) for i in (41, 42)]
    days = [get(i) for i in (45, 46)]
    counts = [get(i) for i in (33, 38)]
    other = [get(i) for i in (43, 44)]
    recent = np.maximum(day[0][0], day[1][0]) >= 79
    segment = peer == centre
    profiles = {}
    clocks = {}
    previous = {}
    for j in [0, 1]:
        tag = str(j)
        date, late = day[j][0], day[1 - j][1]
        count, times = counts[j][0], counts[1 - j][1]
        active, freq = days[j][0], days[1 - j][1]
        volume = get(34 + 3 * j)[0]
        quantity = get(37 - 3 * j)[1]
        opp = day[j][1] > 0
        seen = times > 0
        strength = np.log((quantity + 45) / (times + 1))
        baseline = np.log((volume + 45) / (count + 1))
        repeat = (times - freq) / times.clip(1)
        hold = agg(seen)
        valid = (count > 0) & (hold > 0)
        hi = seen & (late >= 79)
        lo = seen & (late < 79)
        recent_count, older_count = agg(hi), agg(lo)
        both_periods = (recent_count > 0) & (older_count > 0)
        for name, z, focal in (
            ("size", strength, baseline),
            ("burst", repeat, (count - active) / count.clip(1)),
            ("repeat", np.log1p(times), np.log1p(count)),
            ("mutual", opp, (day[1 - j][0] > 0).astype("f")),
            ("flag", other[1 - j][1] > 0, (other[j][0] > 0).astype("f")),
            ("fast", quantity < 15 * times, (volume < 15 * count).astype("f")),
            ("large", quantity > 180 * times, (volume > 180 * count).astype("f")),
        ):
            key = tag + name
            ah, al = agg(hi * z), agg(lo * z)
            mean = (ah + al) / hold.clip(1)
            change = ah / recent_count.clip(1) - al / older_count.clip(1)
            delta = focal - mean
            pool("spread", key, delta, valid, True, True)
            pool("style", key, mean, hold > 0, True, True)
            pool("trend", key, change, both_periods, True, True)
            pool("trend", key + "late", change, valid & (date >= 79) & both_periods)
            pool("trend", key + "early", change, valid & (date < 79) & both_periods)
            if name in ["size", "burst", "repeat", "mutual"]:
                pool("match", key + "abs", abs(delta), valid, True)
                for k, mask in [
                    ("same", segment),
                    ("different", ~segment),
                    ("fresh", recent),
                    ("old", ~recent),
                    ("frequent", count > 1),
                ]:
                    pool("match", key + k, delta, valid & mask)
            if j == 0:
                previous[name] = (mean, hold, delta, valid)
            else:
                prior, ph, pd, pv = previous[name]
                use = (hold > 0) & (ph > 0)
                pool("direction", name + "outside", mean - prior, use, True, True)
                pool("direction", name + "diff", delta - pd, valid & pv, True, True)
                pool("direction", name + "sum", delta + pd, valid & pv, True)
        aa = active.astype("i")
        bb = freq.astype("i")
        table2 = np.bincount(93 * bb + late.astype("i"), minlength=93 * 93).reshape(
            93, 93
        )
        cdf = (table2.cumsum(1) - 0.5 * table2) / table2.sum(1, keepdims=True).clip(1)
        x = cdf[aa, date.astype("i")].astype("f")
        z = cdf[bb, late.astype("i")].astype("f")
        for key, mask in (
            ("all", seen),
            ("similar", seen & (far == centre[parent])),
            ("other", seen & (far != centre[parent])),
            ("strong", seen & (rr < 4)),
            ("mutual", seen & opp),
            ("sparse", seen & (freq <= 2)),
        ):
            num = agg(mask)
            use = (num > 0) & (count > 0)
            base = agg(z * mask) / num.clip(1)
            pool("surprise", tag + key + "gap", x - base, use, True)
            pool("surprise", tag + key + "dist", abs(x - base), use, True)
            pool("surprise", tag + key + "busy", base, (num > 0) & (x < 0.2))
            pool("surprise", tag + key + "late", base, (num > 0) & (x > 0.8))
        for key, stamp in [
            ("same", late),
            ("relay", day[j][1]),
            ("message", other[1 - j][1]),
        ]:
            good = stamp > 0
            num = agg(good)
            use = (num > 0) & (date > 0)
            dt = stamp - date[parent]
            for suffix, mask in [
                ("identical", dt == 0),
                ("later", (dt > 0) & (dt <= 3)),
                ("earlier", (dt < 0) & (dt >= -3)),
                ("even", (dt % 7 == 0) & (dt != 0)),
                ("end", dt > 0),
            ]:
                hits = agg(good & mask)
                pool("coincide", tag + key + suffix, hits / num.clip(1), use, True)
                pool("coincide", tag + key + suffix + "ever", hits > 0, use)

        rates = quantity / times.clip(1)
        for subset, flag in (
            ("all", seen),
            ("home", seen & (far == centre[parent])),
            ("away", seen & (far != centre[parent])),
            ("fresh", seen & (late >= 79)),
            ("past", seen & (late < 79)),
            ("regular", seen & (times > 1)),
            ("single", times == 1),
            ("mutual", seen & opp),
            ("lone", seen & ~opp),
        ):
            cnt = agg(flag)
            for name, val in (
                ("short", rates < 15),
                ("per", strength),
                ("raw", np.log1p(rates)),
                ("truncated", np.log1p(rates.clip(3, 120))),
                ("brief", rates < 30),
                ("blink", rates < 6),
            ):
                if subset != "all" and name not in ("short", "per", "raw"):
                    continue
                value = agg(val * flag) / cnt.clip(1)
                code = subset + name
                if j == 0:
                    profiles[code] = (value, cnt)
                else:
                    before, both = profiles[code]
                    diff = value - before
                    mask = (cnt > 0) & (both > 0)
                    if subset == "all":
                        pool("volume", name, diff, mask, True, True)
                        for cohort, sel in (
                            ("top3", rank < 3),
                            ("top1", rank == 0),
                            ("tail", rank >= 3),
                            ("fresh", recent),
                            ("either", counts[0][0] * counts[1][0] == 0),
                            ("mutual", counts[0][0] * counts[1][0] > 0),
                        ):
                            pool("volume", name + cohort, diff, mask & sel)
                        if name in ("short", "per"):
                            pool("quick", name, diff, mask, True)
                    elif subset in ("home", "away"):
                        pool("far", code, diff, mask, True, True)
                        pool("far", code + "max", diff, mask & (rank < 3))
                        if subset == "away":
                            d0, n0 = profiles["home" + name + "dif"]
                            pool("far", name + "change", diff - d0, mask & n0, True)
                        else:
                            profiles["home" + name + "dif"] = (diff, mask)
                    else:
                        pool("filtered", code, diff, mask, True)
        row_index = u[parent] * 93

        def histogram(when, weights):
            indices = row_index + when.astype("i")
            counts = np.bincount(indices, weights=weights, minlength=93 * n)
            return counts.reshape(n, 93).astype("f")

        for subset, w in (
            ("all", None),
            ("main", top[parent]),
            ("occasional", (freq <= 2).astype("f")),
        ):
            observed = histogram(late, w)[:, 1:]
            expected = histogram(freq, w) @ (
                (table2 / table2.sum(1, keepdims=True).clip(1))[:, 1:].astype("f")
            )
            diff = observed - expected
            standard = diff / np.sqrt(expected + 0.6)
            if j == 0:
                clocks[subset] = standard
            for label, arrday in (("active", date), ("other", day[1 - j][0])):
                sday = arrday.astype("i")
                val = standard[u, sday - 1]
                pool("calendar", tag + subset + label, val, sday > 0, True, True)
            for win in (1, 3, 7, 14, 28):
                score = diff[:, -win:].sum(1) / np.sqrt(1 + expected[:, -win:].sum(1))
                add("calendar", tag + subset + "end" + str(win), score)
                if j == 0:
                    clocks[subset + str(win)] = score
                else:
                    add(
                        "calendar",
                        subset + "diff" + str(win),
                        score - clocks[subset + str(win)],
                    )
            for key, z in (
                ("max", standard.max(1)),
                ("min", standard.min(1)),
                ("var", standard.std(1)),
                ("lag", (standard[:, 1:] * standard[:, :-1]).mean(1)),
                ("week", (standard[:, 7:] * standard[:, :-7]).mean(1)),
            ):
                add("calendar", tag + subset + key, z)
            if j == 1:
                add("calendar", subset + "both", (standard * clocks[subset]).mean(1))
    return {k: np.column_stack(list(v.values())) for k, v in raw.items()}


def build_hops():
    nodes = arr("mean_features")[:, :245]
    root = C / "goal"
    root.mkdir(parents=True, exist_ok=True)
    for name, builder in (("hops", external_hops), ("path", external_paths)):
        dest = root / f"{name}_design.npz"
        if not dest.is_file():
            atomic(dest, builder(nodes))

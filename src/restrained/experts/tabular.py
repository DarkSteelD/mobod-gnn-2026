import numpy as np
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from scipy.stats import rankdata

from adjustments import baseline, joint, predictors, rules
from data import C, D, arr, atomic, check_storage, edge_summary, prop, shared
from restrained.experts.aligned import build_aligned, node_feature
from tabular import fit_conditional


def build_tabular_fields():
    from restrained.experts.affinity import build_affinity
    from restrained.experts.hops import build_hops
    from restrained.experts.phase import build_phase
    from restrained.experts.profiles import inner_profiles
    from restrained.experts.tree_fields import build_tree_fields
    from restrained.experts.windows import inner_time

    check_storage()
    root = C / "goal"
    (root / "inner").mkdir(parents=True, exist_ok=True)

    def missing(*names):
        return any(not (root / f"{name}.npz").is_file() for name in names)

    if missing("affinity_map", "affinity_fields"):
        build_affinity()
    build_tree_fields()
    build_hops()
    if missing("phase_bank", "canonical_fields", "signature_fields"):
        build_phase()
    if missing("aligned_fields", "rhythm_fields"):
        build_aligned()
    if missing("inner/fields"):
        nodes = arr("mean_features")[:, :245]
        values = {**inner_time(nodes), **inner_profiles()}
        atomic(root / "inner/fields.npz", values)
    if missing("consensus_features"):
        build_consensus()


RECIPES = (
    (4, 0.082, 0.16, 6.0, (100, 165, 235)),
    (5, 0.073, 0.11, 8.0, (90, 145, 205)),
)


def contrasts(raw):
    with np.load(C / "goal/ordinal.npz") as saved:
        codes = saved["codes"]
    assert codes.shape == raw.shape
    blocks = []
    for typ in (0, 1):
        mask = raw[:, 0] == typ
        x = raw[mask]
        observed = np.flatnonzero(np.isfinite(x).all(0))
        cols = observed[x[:, observed].std(0) > 0.001]
        correlation = np.corrcoef(x[:, cols], rowvar=False)
        left, right = [cols[j] for j in np.where(np.triu(correlation > 0.68, 1))]
        z = codes[mask]
        sign = np.sign(z[:, left] - z[:, right])
        freq = np.stack([(sign == j).mean(0) for j in (-1, 0, 1)])
        keep = freq.max(0) < 0.985
        block = np.zeros((len(raw), keep.sum()), "f")
        block[mask] = sign[:, keep]
        blocks.append(block)
    return np.column_stack(blocks)


def prepare_tree(i, t):
    mean = arr("mean_features")
    own = mean[:, :245]
    assert len(i) == len(t) and len(mean) == len(np.unique(i))
    typ = own[i, 0].astype("i")
    near = np.column_stack((own, edge_summary(mean), contrasts(own)))
    graph = [prop(mean)]
    families = ("phase_bank", "cohesion_fields", "radius_fields", "gridmass_fields", "balance_fields")
    for name in families:
        with np.load(C / "goal" / f"{name}.npz") as f:
            v = f["primary"]
            assert len(v) == len(mean) and np.isfinite(v).all()
            graph.append(v)
    meta = shared(i, t)
    width = near.shape[1] + meta.shape[1]
    X = np.ascontiguousarray(
        np.column_stack((meta, near[i], np.column_stack(graph)[i])), dtype="f"
    )
    assert not np.isinf(X).any() and np.isin(typ, [0, 1]).all()
    return X, width, typ


def predict_tree(data, i, t, y, tr, ev, seed):
    X, width, typ = data
    assert y.shape == tr.shape and np.isin(y, [0, 1]).all()
    assert not np.intersect1d(i[tr], i[ev]).size
    rates = (np.bincount(t[tr], weights=y, minlength=4) + 1) / (
        np.bincount(t[tr], minlength=4) + 2
    )
    group = 2 * t + typ
    bias = logit(
        (np.bincount(group[tr], weights=y, minlength=8) + 90 * np.repeat(rates, 2))
        / (np.bincount(group[tr], minlength=8) + 90)
    )[group]
    paths = []
    for j, (depth, rate, rsm, l2, checkpoints) in enumerate(RECIPES):
        view = X[:, :width] if j == 0 else X
        pool = Pool(view[tr], label=y, baseline=bias[tr], thread_count=2)
        clf = CatBoostClassifier(
            loss_function="Logloss",
            iterations=checkpoints[-1],
            learning_rate=rate,
            depth=depth,
            rsm=rsm,
            l2_leaf_reg=l2,
            border_count=40,
            bootstrap_type="Bernoulli",
            subsample=0.84,
            random_strength=1.0,
            random_seed=int(seed + 9307 * j),
            thread_count=2,
            task_type="CPU",
            boost_from_average=False,
            allow_writing_files=False,
            verbose=False,
        )
        clf.fit(pool)
        test = Pool(view[ev], thread_count=2)
        predictions = [
            clf.predict(test, prediction_type="RawFormulaVal", ntree_end=step, thread_count=2)
            for step in checkpoints
        ]
        paths.append(np.stack(predictions))
    stages = 0.5 * (paths[0] + paths[1])
    weights = [0.25, 0.45, 0.30]
    return dict(primary=bias[ev] + np.average(stages, axis=0, weights=weights))


def prepare_linear(i, t):
    x = predictors(i, t)
    nodes = arr("mean_features")[:, :245]
    typ = nodes[i, 0].astype(int)
    return x, typ, rules(nodes, i)


def risk(x, i, t, y, tr, seed):
    known = np.full(len(i), np.nan)
    known[tr] = y
    p = np.full(len(tr), np.nan)
    ids = np.unique(i[tr], return_inverse=True)[1]
    fold = np.random.default_rng(seed).permutation(ids.max() + 1)[ids] % 3
    for j in range(3):
        a, b = tr[fold != j], tr[fold == j]
        assert not set(i[a]) & set(i[b])
        p[fold == j] = baseline(x, t, known, a, b)
    assert np.isfinite(p).all()
    return known, p, fold


def predict_linear(data, i, t, y, tr, ev, seed):
    x, typ, (A, names) = data
    known, q, _ = risk(x, i, t, y, tr, seed)
    adjustment = joint(A, names, 2 * t + typ, tr, known, q, weights={3: 0.55, 5: 0.12})[ev]
    prob = fit_conditional(x, x[:, :245], t, typ, known, tr, ev, 0.28, 0.30)
    sparse = logit(prob.clip(1e-7, 1 - 1e-7))
    plain = baseline(x, t, known, tr, ev)
    return dict(primary=0.67 * sparse + 0.33 * plain + adjustment, ordinal=adjustment)


FILES = (
    "inner/fields",
    "phase_bank",
    "hops_design",
    "path_design",
    "consensus_features",
    "affinity_fields",
    "aligned_fields",
    "rhythm_fields",
    "canonical_fields",
    "signature_fields",
)


def prepare_context(i, t):
    n = len(np.unique(i))
    groups = 2 * t + arr("mean_features")[i, 0].astype(int)
    blocks = {}
    for source in FILES:
        values = []
        with np.load(C / "goal" / (source + ".npz")) as data:
            for k in sorted(data):
                if (
                    k.startswith(("near__", "g_", "dist_", "names_"))
                    or k.endswith("_names")
                    or k == "valid"
                ):
                    continue
                v = data[k]
                if v.ndim != 2 or v.shape[0] != n or v.dtype.kind != "f":
                    continue
                a = np.asarray(v, dtype="f")
                assert np.isfinite(a).all(), (source, k)
                a = (a - a.mean(0)) / a.std(0).clip(1e-6)
                values.append(np.clip(a, -5, 5))
        key = source.split("_")[0].split("/")[0]
        blocks[key] = np.ascontiguousarray(np.column_stack(values), dtype="f")
    return predictors(i, t), groups, blocks


def screen(x, i, tr, ev, design, w, r, part):
    a = x[i[tr]]
    d = design[tr]
    proj = np.linalg.solve(
        d.T @ (w[:, None] * d) + np.eye(d.shape[1]) * 0.1,
        (d * w[:, None]).astype("f").T @ a,
    ).astype("f")
    a -= d @ proj
    h = np.einsum("ij,ij,i->j", a, a, w.astype("f"), optimize=False)
    parts = a.T @ (r[:, None] * np.eye(3)[part]).astype("f")
    rhs = parts.sum(1)
    score = abs(rhs) / np.sqrt(15 + h)
    reliability = (
        (abs(rhs) - np.max(np.sign(rhs[:, None]) * parts, 1)) / (0.4 * abs(rhs) + 0.01)
    ).clip(0, 1)
    rank = score * (0.4 + 0.6 * reliability)
    picks = []
    for _ in range(4):
        j = rank.argmax()
        picks.append(j)
        sim = a.T @ (a[:, j] * w.astype("f")) / np.sqrt(1 + h * h[j])
        rank[abs(sim) > 0.6] = 0
        rank[j] = 0
    selected = a[:, picks]
    beta = np.linalg.solve(
        selected.T @ (w[:, None] * selected) + np.eye(4) * 80, rhs[picks]
    )
    q = x[np.ix_(i[ev], picks)] - design[ev] @ proj[:, picks]
    return q @ (beta * expit((score[picks] - 3.15) * 2.5))


def predict_context(data, i, t, y, tr, ev, seed):
    x, group, blocks = data
    known, q, part = risk(x, i, t, y, tr, seed)
    z = q.copy()
    d = np.column_stack((np.eye(8)[group], np.zeros(len(i)))).astype("f")
    d[tr, -1] = q
    d[ev, -1] = baseline(x, t, known, tr, ev)
    X = d[tr]
    for _ in range(4):
        p = expit(z)
        z += X @ np.linalg.solve(
            X.T @ ((p * (1 - p))[:, None] * X) + 8 * np.eye(X.shape[1]), X.T @ (y - p)
        )
    p = expit(z)
    increments = [
        screen(v, i, tr, ev, d, p * (1 - p), y - p, part)
        for v in blocks.values()
    ]
    return dict(primary=np.sum(increments, axis=0) / np.sqrt(len(blocks)))


def topology():
    table = pq.ParquetFile(D / "df_edges.parquet")
    names = ["index1", "index2", "edge_feature_7", "edge_feature_41", "edge_feature_42"]
    cols = []
    N = len(arr("focal_ids"))
    assert np.array_equal(arr("focal_ids"), np.arange(N))
    for batch in table.iter_batches(batch_size=65536, columns=names, use_threads=False):
        tab = [v.to_numpy() for v in batch.columns]
        keep = (tab[1] < N) & (tab[0] != tab[1])
        if not np.any(keep):
            continue
        cols.append([v[keep] for v in tab])
    s, d, r, a, b = (np.concatenate(rows) for rows in zip(*cols))
    order = np.argsort(d, kind="stable")
    s, d = s[order].astype("i"), d[order].astype("i")
    r, a, b = [np.unique(z[order], return_inverse=True)[1] for z in (r, a, b)]
    assert np.bincount(d, minlength=N).min() > 0 and r.max() == 24
    return s, d, r, np.maximum(a, b)


COLUMNS = (
    (65, 17, 15, 93),
    (18, 19, 67, 94),
    (28, 104, 105, 159),
    (128, 129, 130, 150, 152),
)


def build_consensus():
    check_storage()
    cache = C / "goal/consensus_features.npz"
    m = len(arr("focal_ids"))
    nodes = pq.ParquetFile(D / "df_nodes.parquet")

    h = node_feature(nodes, 0).astype("i")
    s, d, r, last = topology()
    keep = h[s] == 1
    s, d, r, last = [x[keep] for x in (s, d, r, last)]
    n = np.bincount(d, minlength=m)
    start = np.cumsum(n) - n
    slot = np.arange(len(d)) - start[d]
    links = np.zeros((m, n.max()), "i")
    links[d, slot] = np.arange(len(d))
    mask = np.arange(n.max())[None, :] < n[:, None]
    wt = np.exp(-0.40 * r)
    early = last < 65
    recent = last > 84

    def summed(z):
        return np.bincount(d, weights=z, minlength=m)

    def mean(z, w=1):
        return summed(z * w) / summed(np.ones_like(z) * w).clip(0.001)

    row, col = np.triu_indices(n.max(), 1)
    node, which = np.nonzero(mask[:, col])
    a = links[node, row[which]]
    b = links[node, col[which]]
    assert np.all(s[a] != s[b])
    fields = {}

    def emit(fam, k, v, ok):
        for typ in (0, 1):
            use = ok & (h[:m] == typ)
            z = v[use]
            if len(z) < 50 or z.std() < 1e-7:
                continue
            u = np.zeros(m, "f")
            u[use] = ((z - z.mean()) / z.std()).clip(-4, 4)
            assert np.isfinite(u).all()
            fields.setdefault(fam, {})[str(typ) + "_" + k] = u

    def group(z):
        return np.bincount(a, weights=z, minlength=len(s)) + np.bincount(
            b, weights=z, minlength=len(s)
        )

    co_contacts = (n[d] - 1).clip(1)
    windows = (("early", early), ("recent", recent))
    for j, cols in enumerate(COLUMNS):
        angles = []
        for k in cols:
            values = node_feature(nodes, k)[s]
            assert np.isfinite(values).all()
            q = rankdata(values).astype("f") / len(s)
            angles.append(q)
            smooth = np.exp(-8 * abs(q[a] - q[b]))
            agreement = group(smooth) / co_contacts
            emit("columns", f"{k}_mean", mean(agreement), n >= 3)
            emit("columns", f"{k}_top", mean(agreement, wt), n >= 3)
        mat = np.column_stack(angles)
        gap = np.abs(mat[a] - mat[b])
        for tag, sim in [
            ("near", np.exp(-10 * gap.mean(1))),
            ("same", (gap < 0.008).mean(1)),
            ("wide", np.exp(-3 * gap.mean(1))),
        ]:
            key = str(j) + "_" + tag + "_"
            consensus = group(sim) / co_contacts
            avg = mean(consensus)
            sd = np.sqrt(np.maximum(0, mean(consensus**2) - avg**2))
            strongest = mean(consensus, wt)
            high = (consensus - avg[d]) / (sd[d] + 0.03)
            emit("agreement", key + "sd", sd, n >= 4)
            emit("agreement", key + "head", strongest - avg, n >= 4)
            emit("agreement", key + "mean", avg, n >= 3)
            for period, active in windows:
                valid = (summed(active) > 0) & (n >= 4)
                emit("timing", key + period, mean(high, active), valid)
            emit("timing", key + "late", mean((last - mean(last)[d]) * high), n >= 4)
            emit("timing", key + "rank", mean((r - mean(r)[d]) * high), n >= 4)
            emit("consistency", key + "isolated", mean(consensus < 0.15), n >= 3)
            emit("consistency", key + "relative", sd / (avg + 0.02), n >= 4)
            close = group(sim * (abs(last[a] - last[b]) < 4)) / co_contacts
            emit("consistency", key + "triangle", mean(close), n >= 4)
    atomic(cache, {k: np.column_stack(list(v.values())) for k, v in fields.items()})

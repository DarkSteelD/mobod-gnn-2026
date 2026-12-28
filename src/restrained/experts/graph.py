from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from adjustments import temporal
from data import C, D, arr, atomic, design
from diffusion import compact, embedding, nearest, task_graph
from neighbors import links
from restrained.experts.affinity import build_affinity
from restrained.experts.coarse import FIELDS, build_coarse
from restrained.experts.routes import build_routes, exclude, store_topk

FAMILIES = (
    "vocabulary",
    "vocabulary_check",
    "affinity",
    "codes",
    "horizon",
    "routes",
    "edgevalues",
    "edgeperturb",
    "singular",
    "port",
    "counterpart",
    "contactfields",
    "starpairs",
    "starcheck",
    "exchange",
)
GROUPS = {
    "rare": ["other", "other_narrow", "other_wide"],
    "dated": ["dated", "dated_narrow", "dated_wide", "dated_flat"],
    "receive": ["first_receive"],
    "supply": ["first_supply"],
}
SINGLE = ["other_part0", "other_part1", "dated_part0", "dated_part1"]


def load_relations(i, families, keys):
    m = i.max() + 1
    out = {}
    for family in families:
        with np.load(C / "goal" / (family + "_fields.npz")) as data:
            for name in (k[:-2] for k in data if k.endswith("_p") and k[:-2] in keys):
                v, j, p = [data[name + "_" + n] for n in "vip"]
                W = sparse.csr_matrix((v, j, p), shape=(m, m))[i][:, i].tocsr()
                assert (i[W.indices] != np.repeat(i, np.diff(W.indptr))).all()
                out[name] = W
    assert set(out) == set(keys)
    return out


def graphs(i):
    chosen = [key for keys in GROUPS.values() for key in keys] + SINGLE
    return load_relations(i, ("edgevalues", "port", "edgeperturb"), chosen)


def extra_graphs(i):
    keys = ("equal31", "trained2048", "draw8032_2048", "draw6175_2048", "draw1443_2048")
    return load_relations(i, ("singular", "latentcodes", "latentcodes_replicated"), keys)


def exchange():
    m = len(arr("focal_ids"))
    idx = np.arange(m)
    ex = extra_graphs(idx)
    gs = graphs(idx)
    known = exclude().astype(bool)
    for w in list(gs.values()) + list(ex.values()):
        known = known + w.astype(bool)
    levels = {
        "rare": GROUPS["rare"] + ["other_part0", "other_part1", "equal31"],
        "dated": GROUPS["dated"] + ["dated_part0", "dated_part1"],
        "roles": ["first_receive", "first_supply"],
        "coarse": [k for k in ex if k.endswith("2048")],
    }
    gs.update(ex)
    bank = {}
    for tag, keys in levels.items():
        full = sum(gs[k] for k in keys).tocsr() / len(keys)
        full.sort_indices()
        w = full.copy()
        w.data = np.sqrt(w.data.clip(0.0)).astype("f")
        reverse = w.T.tocsr()
        reverse -= reverse.multiply(known)
        reverse.eliminate_zeros()
        assert not reverse.multiply(known).nnz
        corr = w.multiply(w.T.astype(bool)).tocsr()
        frac = corr.sum() / w.sum()
        centered = corr - w * frac
        centered.eliminate_zeros()
        for name, V in [("in", reverse), ("center", centered), ("mutual", corr)]:
            V = V.tocsr()
            V.sort_indices()
            assert not V.diagonal().any()
            for k, v in zip("piv", [V.indptr, V.indices, V.data]):
                bank[tag + "_" + name + "_" + k] = v
    return bank


def contact_fields(blocked):
    with np.load(C / "goal/affinity_map.npz") as g:
        s, d, r, day = [g[k] for k in ("s", "d", "rank", "day")]
    m = int(d.max()) + 1
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    names = ["node_feature_" + str(j + 1) for j in range(245)]
    data = []
    for batch in nodes.iter_batches(batch_size=65536, columns=names, use_threads=False):
        data.append(
            np.stack(
                [batch.column(j).to_numpy(zero_copy_only=False) for j in range(245)], 1
            )
        )
        if len(data) * 65536 > s.max():
            break
    X = np.vstack(data)[s]
    del data
    assert np.isfinite(X[:, 0]).all()
    h = X[:, 0].astype("i")
    w = (0.4 + np.exp(-r * 0.25)) * (0.55 + np.exp((day - 92) * 0.08))
    bank = {}
    for typ in range(2):
        prior = {0, 37, 90, 220, *FIELDS[typ]}
        ix = np.flatnonzero(h == typ)
        codes = {}
        stats = []
        for j in range(245):
            if j in prior:
                continue
            values, code = np.unique(X[ix, j], return_inverse=True)
            if len(values) <= 2:
                continue
            codes[j] = np.where(np.isfinite(X[ix, j]), code, -1).astype("i")
            ok = codes[j] >= 0
            A = sparse.csr_matrix((np.ones(ok.sum(), "f"), (d[ix][ok], code[ok])))
            counts = np.bincount(A.indices, minlength=A.shape[1])
            support = counts[(counts >= 2) & (counts <= 10)].sum()
            stats.append((j, support))
        stats = np.asarray(stats)
        for k in stats[np.argsort(-stats[:, 1])[:12], 0]:
            c = codes[k]
            keep = c >= 0
            A = sparse.csr_matrix(
                (w[ix[keep]].astype("f"), (d[ix[keep]], c[keep])),
                shape=(m, int(c.max() + 1)),
            )
            freq = np.bincount(A.indices, minlength=A.shape[1])
            ok = (freq >= 2) & (freq <= 12)
            A = A[:, ok]
            A.data = np.sqrt(A.data) * (freq[ok][A.indices] + 1.0) ** (-0.24)
            A = sparse.diags(1.0 / np.sqrt(A.power(2).sum(1).A1 + 0.12)) @ A
            store_topk(bank, f"t{typ}n{k}", A @ A.T, blocked, 14)
    return bank


def build_fields():
    from restrained.experts.stars import blocked_graph, build_stars

    folder = C / "goal"
    folder.mkdir(parents=True, exist_ok=True)

    def missing(*names):
        return any(not (folder / (name + "_fields.npz")).is_file() for name in names)

    if missing("vocabulary", "vocabulary_check", "affinity", "codes") or not (
        folder / "affinity_map.npz"
    ).is_file():
        build_affinity()
    if missing(
        "horizon", "routes", "edgevalues", "edgeperturb", "singular", "port",
        "adjacent", "rerank"
    ):
        build_routes()
    if missing("latentcodes", "latentcodes_replicated"):
        build_coarse()
    if missing("counterpart", "starpairs", "starcheck"):
        build_stars()
    if missing("contactfields"):
        atomic(folder / "contactfields_fields.npz", contact_fields(blocked_graph()))
    if missing("exchange"):
        atomic(folder / "exchange_fields.npz", exchange())


def group(family, name):
    if family.startswith("vocabulary"):
        return "words_" + name.split("_")[1]
    if family == "contactfields":
        return family + name[:2]
    if family in ("port", "counterpart", "exchange"):
        return family + "_" + name.split("_")[-1]
    if family in ("edgeperturb", "singular"):
        return family + ("_exact" if name.startswith(("other", "equal")) else "_other")
    return family


def prepare_graph(i, t):
    build_fields()
    n = len(i)
    shape = (i.max() + 1,) * 2
    matrices = []
    groups = defaultdict(list)
    for family in FAMILIES:
        with np.load(C / "goal" / (family + "_fields.npz"), allow_pickle=False) as a:
            names = sorted(k[:-2] for k in a if k.endswith("_i"))
            assert names
            for key in names:
                if key + "_p" in a:
                    w, j, p = (a[key + "_" + v] for v in "vip")
                    A = sparse.csr_matrix((w.astype("f"), j, p), shape=shape)
                else:
                    u, j, w = (a[key + "_" + v] for v in "ijw")
                    A = sparse.csr_matrix((w.astype("f"), (u, j)), shape=shape)
                assert not A.diagonal().any() and np.isfinite(A.data).all()
                A = A[i][:, i].tocoo()
                assert np.all(i[A.row] != i[A.col])
                r = 2 * A.row + (t[A.row] != t[A.col])
                W = sparse.csr_matrix((A.data, (r, A.col)), shape=(2 * n, n))
                groups[group(family, key)].append(len(matrices))
                matrices.append(W)
    raw = arr("mean_features")
    typ = raw[i, 0].astype(int)
    assert set(typ) == {0, 1}
    x = np.column_stack((raw[i, :289], arr("structure")[i])).astype(float)
    x = np.nan_to_num(x, posinf=0.0, neginf=0.0)
    x = ((x - x.mean(0)) / x.std(0).clip(0.05)).clip(-4.0, 4.0)
    z = np.column_stack((x, 10.0 * np.eye(4)[t], 12.0 * np.eye(8)[t * 2 + typ]))
    assert np.isfinite(z).all()
    return matrices, list(groups.values()), z


def offsets(z, y, part):
    out = {}
    for k in range(3):
        for key in ((k,), tuple(j for j in range(3) if k != j)):
            keep = ~np.isin(part, key)
            X = z[keep]
            Y = y[keep]

            def risk(beta, X=X, Y=Y):
                s = X @ beta
                return np.logaddexp(0, s).sum() - s @ Y + 250 * (beta @ beta), X.T @ (
                    expit(s) - Y
                ) + 500 * beta

            fit = minimize(
                risk,
                np.zeros(z.shape[1]),
                jac=True,
                method="L-BFGS-B",
                options={"ftol": 1e-8},
            )
            assert fit.success
            out[key] = expit(z @ fit.x)
    return out


def task_deviation(tasks, y):
    rate = (1 + np.bincount(tasks, weights=y, minlength=4)) / (
        2 + np.bincount(tasks, minlength=4)
    )
    return np.sqrt(rate * (1 - rate))


def messages(matrices, t, tr, ev, y, part, offset):
    n = len(tr)
    design = np.empty((n + len(ev), len(matrices), 2), dtype="f")
    p = np.empty(n)
    for k in [0, 1, 2, 3]:
        sel = np.flatnonzero(part == k) if k < 3 else np.arange(n, n + len(ev))
        rows = tr[sel] if k < 3 else ev
        if k < 3:
            p[sel] = offset[(k,)][sel]
        sender = part != k
        denom = task_deviation(t[tr[sender]], y[sender])
        msg = np.zeros(len(t), "f")
        seen = np.zeros_like(msg)
        for j in range(3):
            if j == k:
                continue
            loc = part == j
            ij = tr[loc]
            key = (j,) if k == 3 else tuple(sorted((k, j)))
            msg[ij] = (y[loc] - offset[key][loc]) / denom[t[ij]]
            seen[ij] = 1
        assert not seen[rows].any() and int(seen.sum()) == sender.sum()
        pick = (2 * rows[:, None] + np.arange(2)).ravel()
        for j, A in enumerate(matrices):
            B = A[pick]
            v = (B @ msg).reshape(-1, 2)
            np.square(B.data, out=B.data)
            support = (B @ seen).reshape(-1, 2).sum(1)
            design[sel, j] = v * (0.10 / np.sqrt(0.55 + support))[:, None]
    assert np.isfinite(design).all()
    return design, p


def shrink(x, task, resid, var):
    n = len(var)
    a = x[:n]
    b = x[n:]
    d = a.shape[1]
    H = np.zeros((5 * d, 5 * d))
    u = np.zeros(5 * d)
    for k in range(4):
        rows = task[:n] == k
        A = a[rows]
        G = A.T @ (A * var[rows, None])
        v = A.T @ resid[rows]
        s = slice((k + 1) * d, (k + 2) * d)
        H[:d, :d] += G
        H[:d, s] = H[s, :d] = H[s, s] = G
        u[:d] += v
        u[s] = v
    pen = H.diagonal()[:d].clip(1.0)
    H.flat[:: len(H) + 1] += np.r_[2.0 * pen, np.tile(3.0 * pen, 4)]
    coef = np.linalg.solve(H, u).reshape(5, d)
    return (b * (coef[0] + coef[1:][task[n:]])).sum(1)


def predict_graph(data, i, t, y, tr, ev, seed):
    assert len(y) == len(tr) and not np.intersect1d(i[tr], i[ev]).size
    matrices, groups, z = data
    unique, inv = np.unique(i[tr], return_inverse=True)
    part = np.random.default_rng(seed).permutation(len(unique))[inv] % 3
    offset = offsets(z[tr], y, part)
    X, p = messages(matrices, t, tr, ev, y, part, offset)
    resid = y - p
    var = p * (1.0 - p)
    task = t[np.r_[tr, ev]]
    A = X[: len(y)].reshape(len(y), -1).astype(float)
    gain = ((A.T @ resid) ** 2 / ((A * A).T @ var + 2.0)).reshape(-1, 2).sum(1)
    pick = [g[np.argmax(gain[g])] for g in groups]
    avg = np.column_stack([X[:, g].mean(1) for g in groups]).astype(float)
    best = X[:, pick].reshape(len(X), -1).astype(float)
    return {
        "primary": shrink(0.65 * avg + 0.35 * best, task, resid, var),
    }


def prepare_shared(i, t):
    summary = temporal()
    graph = links()
    close, total = compact(graph)
    kind = arr("mean_features")[:, 0]
    tasks = np.zeros((len(kind), 4))
    tasks[i, t] = 1
    freq = tasks.sum(0) / tasks.sum()

    def excess(mat, target):
        exposure = mat.sign() @ tasks
        count = exposure.sum(1)
        return (exposure[i, target] - count[i] * freq[target]) / np.sqrt(2 + count[i])

    cohort = -0.075 * 0.55 * (excess(total, 3) + excess(graph["cross"], t))
    modes, mask = embedding(total)
    rows, near = nearest(modes, mask)
    channels = []
    for k in (10, 56):
        kernel = sparse.csr_matrix(
            (np.ones(len(rows) * k, "f"), (np.repeat(rows, k), near[:, :k].ravel())),
            shape=total.shape,
        )
        channels.append((0.5 * 0.075, task_graph(kernel, i, t, "near")))

    for mat, tag, scale in (
        (close, "opposite", 0.18),
        (close, "negative", 0.08),
        (graph["distant"], "negative", 0.75 * 0.08),
        (graph["cross"], "negative", 0.75 * 0.08),
        (graph["distant"], "adjacent", 0.5 * 0.08),
    ):
        channels.append((scale, task_graph(mat.power(0.5), i, t, tag, kind)))

    earlier = []
    for rel in ("direct", "via", "shared", "distant"):
        kernel = graph[rel].power(0.5)
        same = kernel[i][:, i].tocoo()
        same.data *= t[same.row] == t[same.col]
        same.eliminate_zeros()
        same = same.tocsr()
        earlier.append(((0.5 if rel == "distant" else 2.0) * 0.15, same))
    mixed = graph["distant"].power(0.5)[i][:, i].tocoo()
    assert (i[mixed.row] != i[mixed.col]).all()
    mixed.data *= np.where(t[mixed.row] == t[mixed.col], 1, 0.45)
    earlier.append((0.5 * 0.15, mixed.tocsr()))

    local = design(i, t)
    own = np.nan_to_num(arr("mean_features")[i, :245])
    return summary[i], cohort, channels, earlier, local, own


def sender_fit(x, y, part, penalty):
    p = np.empty(len(y))
    for j in range(4):
        sender = part == j
        a, b = x[~sender], y[~sender]

        def loss(w, a=a, b=b):
            s = a @ w
            val = np.logaddexp(0, s).sum() - b @ s + 0.5 * penalty * (w @ w)
            return val, a.T @ (expit(s) - b) + penalty * w

        opt = minimize(
            loss,
            np.zeros(x.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-8, "maxls": 40},
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        p[sender] = expit(x[sender] @ opt.x)
    return p


def peer_step(summary, tr, ev, local_prob, y):
    a = summary[tr]
    mu = a.mean(0)
    sigma = a.std(0).clip(0.001)
    z = ((a - mu) / sigma).clip(-3.5, 3.5)
    var = local_prob * (1 - local_prob)
    e = y - local_prob
    j = np.argmax(abs(z.T @ e) / np.sqrt(20 + (z * z).T @ var))
    feature = z[:, j].astype(float)
    slope = (feature @ e) / (800 + feature**2 @ var)
    return slope * ((summary[ev, j] - mu[j]) / sigma[j]).clip(-3.5, 3.5)


def propagate(channels, signal, tr, ev):
    out = np.zeros(len(ev))
    for scale, graph in channels:
        m = graph[ev][:, tr]
        denom = np.sqrt(3 + np.asarray(m.power(2).sum(axis=1)).ravel())
        out += scale * (m @ signal) / denom
    return out


def predict_shared(data, i, t, y, tr, ev, seed):
    assert len(y) == len(tr) and not np.intersect1d(i[tr], i[ev]).size
    summary, cohort, channels, earlier, local, own = data
    unique, inv = np.unique(i[tr], return_inverse=True)
    part = np.random.default_rng(seed).permutation(len(unique))[inv] % 4
    task = t[tr]
    a = own[tr]
    a = ((a - a.mean(0)) / a.std(0).clip(0.05)).clip(-4, 4)
    a = np.column_stack((a, 6 * np.eye(4)[task]))
    p = sender_fit(a, y, part, 500)
    q = sender_fit(local[tr].astype(float), y, part, 280)
    sd = task_deviation(task, y)[task]
    raw = (y - p) / sd
    mixed = 0.65 * (y - q) / sd + 0.35 * raw
    community = 1.5 * (cohort[ev] + propagate(channels, mixed, tr, ev))
    return {
        "primary": community + peer_step(summary, tr, ev, q, y),
        "links": propagate(earlier, raw, tr, ev),
    }

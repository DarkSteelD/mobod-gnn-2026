import os

import numpy as np

from data import D, arr, check_storage, edge_summary, read_column
from restrained.paths import packed_nodes

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_CACHE_DISABLE", "1")

SEEDS = (0, 37211, 48091)
STAGES = (3, 5, 7)
BATCH = 512


def standard(x):
    z = x.astype("f")
    z -= np.nanmean(z, axis=0)
    z /= np.nanstd(z, axis=0).clip(0.04)
    return np.nan_to_num(z.clip(-4, 4))


def edges(n):
    import pyarrow.parquet as pq

    tab = pq.ParquetFile(D / "df_edges.parquet")

    a, b = [read_column(tab, f"index{j}").astype("i") for j in (1, 2)]
    rows = np.flatnonzero((a != b) & (b < n))
    rows = rows[np.lexsort((read_column(tab, 7)[rows], b[rows]))]
    peer, d = a[rows], b[rows]
    del a, b
    deg = np.bincount(d, minlength=n)
    assert deg.min() >= 1 and deg.max() <= 25
    slot = np.arange(len(d)) - (deg.cumsum() - deg)[d]
    order = np.full((n, 25), -1, "i")
    order[d, slot] = np.arange(len(d))
    assert np.array_equal(order[order >= 0], np.arange(len(d)))

    def level(k):
        x = read_column(tab, k)
        return np.searchsorted(np.unique(x), x[rows]).astype("f")

    rank = level(7)
    assert rank.max() == 24 and np.all((np.diff(d) > 0) | (np.diff(rank) > 0))
    x, y = level(41), level(42)
    day = np.maximum(x, y)
    assert day.max() == 92
    r, s = level(45), level(46)
    fields = [2, 3, 5, 9, 12, 14, 16, 18, 20, 21, 23, 25, 27, *range(31, 47), 48]
    cols = [read_column(tab, k)[rows] for k in fields]
    extra = [
        np.log1p(rank),
        rank == 0,
        np.exp(-0.4 * rank),
        np.log1p(92 - day),
        day == 92,
        day == 91,
        day >= 86,
        np.abs(x - y),
        np.log1p(r + s),
        (r - s) / (1 + r + s),
        np.minimum(r, s) > 0,
        (r + s <= 2) & (day >= 86),
    ]
    attrs = standard(np.column_stack([*cols, *extra])).astype("f2")
    priors = np.stack(
        [
            np.zeros_like(rank),
            -0.86 * np.log1p(rank),
            -0.46 * np.log1p(92 - day),
            0.53 * np.log1p(rank),
        ],
        axis=1,
    ).astype("f")
    return peer, order, attrs, priors


def prepare(i, t):
    check_storage()
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.32, 1100 * 2**20 / total))

    def gpu(v):
        return torch.from_numpy(np.ascontiguousarray(v)).cuda()

    ids = arr("focal_ids")
    n = len(ids)
    assert np.array_equal(ids, np.arange(n))
    assert np.array_equal(np.unique(i), np.arange(n))
    peer, order, attrs, priors = edges(n)
    packed = packed_nodes()
    assert peer.min() >= 0 and peer.max() < len(packed)
    near = gpu(packed[peer])
    own = gpu(packed[:n].copy()).float() / 30
    m = arr("mean_features")
    typ = m[i, 0].astype("i")
    assert np.array_equal(typ, packed[i, 0] > 0)
    summary = edge_summary(m)
    kinds = np.eye(4, dtype="f")[t]
    requests = np.zeros((n, 4), "f")
    requests[i, t] = 1.0
    context = np.column_stack([kinds, np.eye(2, dtype="f")[typ], requests[i] - kinds])
    groups = 2 * t + typ
    return {
        "x": own,
        "near": near,
        "slot": gpu(order),
        "edge": gpu(attrs),
        "prior": gpu(priors),
        "env": gpu(standard(summary)),
        "group": groups,
        "root": gpu(i.astype("i8")),
        "task": gpu(t.astype("i8")),
        "condition": gpu(context),
    }


def make_model(data):
    import torch
    from torch import nn
    from torch.nn import functional as fn

    class Graph(nn.Module):
        def __init__(self):
            super().__init__()
            self.node = nn.Linear(245, 72, bias=False)
            self.local = nn.Sequential(
                nn.Dropout(0.20),
                nn.Linear(490, 112, bias=False),
                nn.BatchNorm1d(112),
                nn.SiLU(),
            )
            self.core = nn.Sequential(nn.BatchNorm1d(72), nn.SiLU())
            self.tie = nn.Linear(data["edge"].shape[1], 40)
            self.msg = nn.Linear(112, 64)
            self.ask = nn.Linear(82, 64)
            self.key = nn.Linear(112, 64)
            self.graph = nn.Sequential(
                nn.BatchNorm1d(128),
                nn.Dropout(0.32),
                nn.Linear(128, 64, bias=False),
                nn.BatchNorm1d(64),
                nn.SiLU(),
            )
            self.structure = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(data["env"].shape[1], 32, bias=False),
                nn.BatchNorm1d(32),
                nn.SiLU(),
            )
            self.fusion = nn.Sequential(
                nn.Dropout(0.39),
                nn.Linear(290, 96, bias=False),
                nn.BatchNorm1d(96),
                nn.SiLU(),
                nn.Dropout(0.43),
                nn.Linear(96, 5),
            )
            self.skip = nn.Sequential(nn.Dropout(0.31), nn.Linear(184, 5))

        def forward(self, b):
            v = data["root"][b]
            u = data["slot"][v]
            ctx = data["condition"][b]
            z = data["x"][v]
            home = self.core(self.node(fn.dropout(z, 0.15, self.training)))
            own = self.local(torch.cat([z, 0.32 * z.abs()], 1))
            center = torch.cat((home, own), 1)
            contact = data["near"][u].float() / 30
            near = fn.silu(self.node(fn.dropout(contact, 0.12, self.training)))
            edge = fn.silu(self.tie(data["edge"][u].float()))
            both = torch.cat([near, edge], 2)
            msg = fn.silu(self.msg(both))
            q = self.ask(torch.cat([home, ctx], 1))
            score = (q[:, None] * self.key(both)).reshape(len(b), 25, 4, 16).sum(
                -1
            ) * 0.25
            attention = data["prior"][u] + 1.4 * torch.tanh(score)
            alpha = attention.masked_fill((u < 0)[:, :, None], -1.0e4).softmax(1)
            block = msg.reshape(len(b), 25, 4, 16)
            pooled = (alpha[..., None] * block).sum(1)
            var = (alpha[..., None] * (block - pooled[:, None]).square()).sum(1)
            graph = self.graph(torch.cat([pooled, (var + 0.0001).sqrt()], 2).flatten(1))
            env = self.structure(data["env"][v])
            full = torch.cat([center, 0.76 * graph, 0.6 * env, 1.4 * ctx], 1)
            raw = self.fusion(full) + 0.56 * self.skip(center)
            return raw[:, 0] + 0.36 * raw.gather(1, data["task"][b, None] + 1).squeeze(
                1
            )

    return Graph().cuda()


def predict(data, i, t, y, tr, ev, seed):
    import torch
    from torch.nn import functional as fn

    check_storage()
    tr = np.asarray(tr, dtype=np.int64)
    ev = np.asarray(ev, dtype=np.int64)
    y = np.asarray(y, dtype=np.float64)
    assert y.shape == (len(tr),) and not np.intersect1d(i[tr], i[ev]).size
    assert np.isin(y, [0, 1]).all()
    g = data["group"]
    prob = (np.bincount(t[tr], weights=y, minlength=4) + 1) / (
        np.bincount(t[tr], minlength=4) + 2
    )
    p = (np.bincount(g[tr], weights=y, minlength=8) + 64 * np.repeat(prob, 2)) / (
        np.bincount(g[tr], minlength=8) + 64
    )
    prior = torch.tensor(np.log(p / (1 - p))[g], dtype=torch.float32, device="cuda")
    train = torch.tensor(tr, device="cuda")
    hold = torch.tensor(ev, device="cuda")
    labels = torch.tensor(y, dtype=torch.float32, device="cuda")
    stages = []
    for s in SEEDS:
        torch.manual_seed(int(seed) + s)
        model = make_model(data)
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0034, weight_decay=0.095, fused=True
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, STAGES[-1], eta_min=0.0007
        )
        saved = []
        for epoch in range(1, STAGES[-1] + 1):
            model.train()
            perm = torch.randperm(len(tr), device="cuda")
            for rows in torch.tensor_split(perm, (len(tr) + BATCH - 1) // BATCH):
                b = train[rows]
                opt.zero_grad(set_to_none=True)
                z = model(b) + prior[b]
                loss = fn.binary_cross_entropy_with_logits(z, labels[rows])
                loss.backward()
                opt.step()
            sched.step()
            if epoch in STAGES:
                model.eval()
                with torch.inference_mode():
                    saved.append(
                        torch.cat([model(ix) + prior[ix] for ix in hold.split(1024)])
                    )
        stages.append(torch.stack(saved))
    result = torch.stack(stages).cpu().numpy().astype(float)
    assert np.isfinite(result).all()
    return {"primary": result.mean((0, 1))}

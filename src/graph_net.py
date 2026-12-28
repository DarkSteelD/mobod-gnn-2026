import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as fu

from data import C, D, arr, atomic, inputs, report, scale


def node_features(count, batch_size):
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    names = [name for name in nodes.schema.names if name.startswith("node_feature_")]
    x = np.empty((count, len(names)), dtype="f")
    start = 0
    for batch in nodes.iter_batches(
        batch_size=batch_size, columns=["index", *names], use_threads=False
    ):
        stop = min(start + len(batch), count)
        ids = batch.column(0).to_numpy()[:stop-start]
        np.testing.assert_array_equal(ids, np.arange(start, stop))
        x[start:stop] = np.column_stack(
            [c.to_numpy(zero_copy_only=False)[:len(ids)] for c in batch.columns[1:]]
        )
        start = stop
        if start == count:
            break
    assert start == count
    ref = arr("mean_features")
    np.testing.assert_allclose(x[:len(ref)], ref[:, :x.shape[1]], atol=1e-5, equal_nan=True)
    return x


def load_graph(device):
    n = len(arr("focal_ids"))
    assert np.array_equal(arr("focal_ids"), np.arange(n))
    edges = pq.ParquetFile(D / "df_edges.parquet")
    batches = []
    for batch in edges.iter_batches(batch_size=65536, use_threads=False):
        df = batch.to_pandas(use_threads=False)
        if df.index2.min() >= n:
            break
        batches.append(df.loc[df.index2 < n])
    df = pd.concat(batches, ignore_index=True)
    src = df.pop("index1").to_numpy()
    dst = df.pop("index2").to_numpy()
    assert np.all(np.diff(dst) >= 0)
    counts = np.bincount(dst)
    assert counts.min() > 0 and counts.max() <= 25 and len(counts) == n
    ix = np.zeros((n, counts.max()), dtype=np.int32)
    col = np.arange(len(dst)) - np.repeat(counts.cumsum() - counts, counts)
    ix[dst, col] = np.arange(len(dst)) + 1

    def to(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    e = scale(df.to_numpy(dtype="f"))
    edge = to(np.vstack((np.zeros_like(e[:1]), e)))
    x = node_features(src.max() + 1, 32768)
    ty = x[:, 0].copy()

    for j in (0, 1):
        rows = np.flatnonzero(ty == j)
        fit = x[rows[rows < n]]
        mask = np.isfinite(fit).any(0)
        clean = fit[:, mask]
        mu = np.nanmean(clean, axis=0)
        sd = np.nanstd(clean, axis=0)
        for i in range(0, len(rows), 10000):
            target = rows[i : i + 10000]
            unit = (x[target][:, mask] - mu) / np.maximum(sd, 0.08)
            x[np.ix_(target, mask)] = np.clip(unit, -4, 4)
    x[:, 0] = ty * 2 - 1
    np.nan_to_num(x, copy=False)
    node = to(x)
    index = torch.as_tensor(ix, device=device)
    adj = torch.as_tensor(np.r_[0, src][ix].astype("int32"), device=device)
    aux = scale(
        np.column_stack(
            [arr("structure"), arr("mean_features")[:, [534, 780, 1070, 1316]]]
        )
    )
    return node, edge, index, adj, to(aux)


class Net(nn.Module):
    def __init__(self, data, prior, mode):
        super().__init__()
        self.data = data
        self.mode = mode
        x, e, _, _, z = data
        self.prior = prior
        self.rich = mode == "context"
        w = 112 if self.rich else 64
        if self.rich:
            self.tasks = nn.Embedding(4, 12)
        self.own = nn.Linear(x.size(1), w)
        self.neigh = self.own if mode != "independent" else nn.Linear(x.size(1), w)
        self.edge = nn.Linear(e.size(1), 24)
        self.bn = nn.BatchNorm1d(w)
        self.gate = nn.Linear(24 + w, 1)
        self.proj = nn.Sequential(
            nn.Linear(w + 24 + z.size(1), w),
            nn.BatchNorm1d(w),
            nn.SiLU(),
            nn.Dropout(0.4),
        )
        self.fuse = nn.Sequential(
            nn.Linear(w * 2 + (12 if self.rich else 0), 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.38),
            nn.Linear(64, 5),
        )

    def forward(self, id, t):
        x, e, m, a, z = self.data
        u = m[id]
        mask = (u > 0).unsqueeze(2)
        h = self.own(fu.dropout(x[id], 0.14, self.training))
        self_h = fu.dropout(fu.silu(self.bn(h)), 0.42, self.training)
        nx = x[a[id]]
        j = fu.silu(self.neigh(fu.dropout(nx, 0.1, self.training)))
        v = fu.silu(self.edge(e[u]))
        features = torch.cat([j, v], 2)
        if self.mode in ("uniform", "context"):
            weights = mask / mask.sum(dim=1, keepdim=True)
        else:
            attention = self.gate(features).masked_fill(~mask, -1e6)
            weights = torch.softmax(attention, 1)
        msg = (weights * features).sum(dim=1)
        g = self.proj(torch.cat([msg, z[id] * 0.08], 1))
        v = [self_h, 0.55 * g]
        if self.rich:
            v.append(0.56 * self.tasks(t))
        logits = self.fuse(torch.cat(v, 1))
        return (
            self.prior[t]
            + logits[:, 0]
            + 0.42 * logits.gather(1, t[:, None] + 1).flatten()
        )


def train_folds(y, folds, tasks, device):
    for k in range(5):
        tr = np.flatnonzero(folds != k)
        val = np.flatnonzero(folds == k)
        counts = np.bincount(tasks[tr], minlength=4)
        positives = np.bincount(tasks[tr], weights=y[tr], minlength=4)
        odds = (1 + positives) / (1 + counts - positives)
        prior = torch.as_tensor(np.log(odds), device=device, dtype=torch.float32)
        train = torch.as_tensor(tr, device=device)
        query = torch.as_tensor(np.r_[val, len(y):len(tasks)], device=device)
        yield k, train, val, query, prior


def fit_graph(model, rows, labels, target, train, query, checkpoints, lr, weight_decay):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, fused=True
    )
    mix = getattr(model, "rank_weight", 0.0)
    for epoch in range(checkpoints[-1] + 1):
        model.train()
        order = train[torch.randperm(len(train), device=train.device)]
        for batch in torch.tensor_split(order, 18):
            optimizer.zero_grad(set_to_none=True)
            z = model(rows[batch], labels[batch])
            y = target[batch]
            loss = fu.binary_cross_entropy_with_logits(z, y)
            if mix:
                winners = y[:, None] * (1 - y[None, :])
                pair = fu.softplus(z[None, :] - z[:, None])
                ranking = (winners * pair).sum() / winners.sum().clamp_min(1.0)
                loss = (1 - mix) * loss + mix * ranking
            loss.backward()
            optimizer.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                z = torch.cat([model(rows[b], labels[b]) for b in query.split(768)])
                p = z.sigmoid().cpu().numpy()
            yield checkpoints.index(epoch), p


def run():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    if device == "cuda":
        assert torch.cuda.mem_get_info()[0] > 1200 * 1024**2
        torch.cuda.set_per_process_memory_fraction(0.36)
        torch.backends.cuda.matmul.allow_tf32 = True
    y, folds, idx, tasks = inputs()
    graph = load_graph(device)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    rows = torch.as_tensor(idx, device=device)
    labels = torch.as_tensor(tasks, dtype=torch.long, device=device)
    results = {}
    for mi, mode in enumerate(("attend", "uniform", "independent", "context")):
        pred = np.zeros((4, len(rows)))
        reps = 9 if mode == "context" else 3
        steps = (1, 2, 3, 5) if mode == "context" else (2, 4, 6, 9)
        for f, train, val, query, prior in train_folds(y, folds, tasks, device):
            for r in range(reps):
                torch.manual_seed(8361 + 100 * mi + f * 10 + r)
                net = Net(graph, prior, mode).to(device)
                for stage, p in fit_graph(
                    net, rows, labels, target, train, query, steps, 0.0045, 0.045
                ):
                    pred[stage, val] += p[:len(val)] / reps
                    pred[stage, len(y):] += p[len(val):] / (5 * reps)
        stage = 2 if mode == "context" else 0
        key = f"gnn_{mode}_{stage}"
        results[key] = pred[stage:stage + 2].mean(0)
        print(key, report(y, results[key], folds), flush=True)
        atomic(C / "gnn.npz", results)


if __name__ == "__main__":
    run()

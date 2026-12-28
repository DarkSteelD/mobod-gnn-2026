import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import C, atomic, check_storage, inputs, run_stage
from graph_net import fit_graph, load_graph


def data(device, idx, task, walks):
    x, e, m, a, z = load_graph(device)
    raw = np.load(C / "message_mean.npy", mmap_mode="r")
    buf = np.empty_like(raw, subok=False)
    for j in range(0, raw.shape[1], 10):
        v = raw[:, j : j + 10].copy()
        v -= np.nanmean(v, axis=0)
        v /= np.maximum(0.03, np.nanstd(v, axis=0))
        buf[:, j : j + 10] = np.nan_to_num(np.clip(v, -4, 4))
    co = np.zeros((len(m), 4), "f")
    co[idx, task] = 1
    nb = torch.as_tensor(buf, device=device)
    graph = x, nb, e, m, a, z, torch.as_tensor(co, device=device)
    if not walks:
        return graph
    with np.load(C / "walks.npz", allow_pickle=False) as walk:
        keys = ("features", "idx", "weights")
        return graph + tuple(torch.as_tensor(walk[k], device=device) for k in keys)


def block(inputs, width, dropout):
    return nn.Sequential(
        nn.Linear(inputs, width), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(dropout)
    )


def aggregate(values, valid, features):
    mean = (values * valid).sum(1) / valid.sum(1)
    peak = values.masked_fill(~valid, -1e5).amax(1)
    return torch.cat([mean, 0.5 * peak, 0.09 * features], 1)


def classify(head, blocks, labels, tasks, prior, weight=0.38):
    emb = F.one_hot(tasks, 4).float()
    scores = head(torch.cat([*blocks, emb, labels - emb, labels], 1))
    task_score = scores[:, 1:].gather(1, tasks[:, None]).flatten()
    return prior[tasks] + scores[:, 0] + weight * task_score


class Cascade(nn.Module):
    def __init__(self, graph, prior, mode):
        super().__init__()
        self.graph = graph
        self.prior = prior
        x, nb, e, _, _, z, _ = graph
        w = 96
        self.shared = nn.Linear(x.size(1), w)
        self.second = nn.Linear(nb.size(1), w, bias=False)
        self.edge = nn.Linear(e.size(1), w)
        self.selfnorm = nn.BatchNorm1d(w)
        self.pair = nn.Linear(w, w)
        self.gate = nn.Linear(w, 1)
        self.aggr = block(2 * w + z.size(1), w, 0.38)
        self.head = nn.Sequential(block(2 * w + 12, 96, 0.47), nn.Linear(96, 5))

    def forward(self, i, t):
        x, nb, e, m, a, z, co = self.graph
        idx, ed = a[i], m[i]
        layer = self.shared(F.dropout(x[i], 0.16, self.training))
        near = self.shared(F.dropout(x[idx], 0.13, self.training))
        around = self.second(F.dropout(nb[idx], 0.18, self.training))
        v = F.relu(near + 0.43 * around + 0.24 * self.edge(e[ed]))
        h = self.selfnorm(layer + 0.22 * self.second(nb[i]))
        focal = F.dropout(F.silu(h), 0.45, self.training)
        pooled = self.aggr(aggregate(v, (ed > 0)[:, :, None], z[i]))
        return classify(self.head, [focal, 0.62 * pooled], co[i], t, self.prior)


class PinClassifier(nn.Module):
    def __init__(self, graph, prior, mode):
        super().__init__()
        self.graph = graph
        self.prior = prior
        self.mode = mode
        x, nb, e, _, _, z, *_ = graph
        w = 96
        self.own = nn.Linear(x.size(1), w)
        self.pool = self.own if mode != "solo" else nn.Linear(x.size(1), w)
        self.link = nn.Linear(e.size(1), w)
        self.message = nn.Linear(nb.size(1), w, bias=False)
        self.selfnorm = nn.BatchNorm1d(w)
        self.walknorm = nn.BatchNorm1d(w)
        self.local = block(2 * w + z.size(1), w, 0.38)
        self.project = nn.Sequential(
            nn.Linear(w * (2 if mode == "solo" else 3), 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.out = nn.Sequential(nn.Dropout(0.44), nn.Linear(128 + 12, 5))

    def forward(self, i, t):
        x, nb, e, m, a, z, co, wx, sel, weight = self.graph
        raw = self.own(F.dropout(x[i], 0.15, self.training))
        h = F.dropout(F.silu(self.selfnorm(raw)), 0.39, self.training)
        visited = self.pool(F.dropout(wx[sel[i]], 0.12, self.training))
        pooled = (F.relu(visited) * weight[i, :, None]).sum(1)
        walk = F.dropout(F.silu(self.walknorm(pooled)), 0.42, self.training)
        blocks = [h, walk * (0.28 if self.mode == "hybrid" else 0.5)]
        if self.mode != "solo":
            ed = m[i]
            v = self.own(F.dropout(x[a[i]], 0.14, self.training))
            v = v + 0.24 * self.link(e[ed])
            if self.mode == "hybrid":
                v = v + 0.43 * self.message(F.dropout(nb[a[i]], 0.18, self.training))
            local = aggregate(F.relu(v), (ed > 0)[:, :, None], z[i])
            blocks.append(0.63 * self.local(local))
        emb = F.normalize(self.project(torch.cat(blocks, 1)), dim=1)
        return classify(self.out, [emb * 8], co[i], t, self.prior)


class RankNet(nn.Module):
    rank_weight = 0.33

    def __init__(self, graph, prior, mode):
        super().__init__()
        self.graph = graph
        self.prior = prior
        x, nb, e, _, _, z, _ = graph
        w = 128
        self.own = nn.Linear(x.size(1), w)
        self.link = nn.Linear(e.size(1), w)
        self.message = nn.Linear(nb.size(1), w, bias=False)
        self.norm = nn.BatchNorm1d(w)
        self.local = block(3 * w + z.size(1), w, 0.44)
        self.final = nn.Sequential(block(2 * w + 12, 96, 0.51), nn.Linear(96, 5))

    def forward(self, i, t):
        x, nb, e, m, a, z, co = self.graph
        raw = self.own(F.dropout(x[i], 0.18, self.training)) + 0.21 * self.message(nb[i])
        h = F.dropout(F.silu(self.norm(raw)), 0.46, self.training)
        ed = m[i]
        valid = (ed > 0).unsqueeze(2)
        n = valid.sum(1)
        v = self.own(F.dropout(x[a[i]], 0.15, self.training)) + 0.33 * self.link(e[ed])
        v = v + 0.38 * self.message(F.dropout(nb[a[i]], 0.20, self.training))
        v = F.silu(v)
        mean = (v * valid).sum(1) / n
        high = v.masked_fill(~valid, -1e5).amax(1)
        sd = (((v - mean[:, None]) ** 2 * valid).sum(1) / n + 0.001).sqrt()
        pooled = self.local(torch.cat((mean, 0.4 * high, 0.65 * sd, 0.08 * z[i]), 1))
        return classify(self.final, [h, 0.63 * pooled], co[i], t, self.prior, 0.4)


def train(construct, modes, bundle, prefix, reps=5):
    check_storage()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.4)
        torch.backends.cuda.matmul.allow_tf32 = True
    y, fold, idx, task = inputs()
    n = len(y)
    graphs = data(device, idx, task, walks=construct is PinClassifier)
    ii = torch.as_tensor(idx, device=device)
    yy = torch.tensor(y, dtype=torch.float32, device=device)
    tt = torch.tensor(task, dtype=torch.long, device=device)
    out = {}
    for mode, seed in modes.items():
        pred = np.zeros((4, len(idx)))
        for k in range(5):
            it = np.flatnonzero(fold != k)
            iv = np.flatnonzero(fold == k)
            prob = np.array([y[it[task[it] == label]].mean() for label in range(4)])
            prior = torch.as_tensor(
                np.log(prob / (1 - prob)), dtype=torch.float32, device=device
            )
            tr = torch.as_tensor(it, device=device)
            ev = torch.as_tensor(np.r_[iv, n : len(idx)], device=device)
            for r in range(reps):
                torch.manual_seed(seed + 20 * k + r)
                model = construct(graphs, prior, mode).to(device)
                for s, p in fit_graph(
                    model, ii, tt, yy, tr, ev, (1, 2, 4, 7), 0.004, 0.22
                ):
                    pred[s, iv] += p[: len(iv)] / reps
                    pred[s, n:] += p[len(iv) :] / (reps * 5)
        for pos in range(3):
            out[f"{prefix}_{mode}{pos}"] = (pred[pos] + pred[pos + 1]) / 2
        atomic(C / f"{bundle}.npz", out)


if __name__ == "__main__":
    walks = {"hybrid": 1190, "solo": 2190, "direct": 3190}
    run_stage(
        hierarchy=lambda: train(Cascade, {"max": 2190}, "hierarchy", "hop"),
        walks=lambda: train(PinClassifier, walks, "pin", "pin"),
        ranking=lambda: train(RankNet, {"rank": 2190}, "rank", "rank", reps=9),
    )

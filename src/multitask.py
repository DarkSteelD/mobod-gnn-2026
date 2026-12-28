import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import C, arr, atomic, edge_summary, inputs, prop, report, scale
from graph_net import train_folds


def xfeatures(kind, i, t):
    msg = arr("mean_features")
    x = msg[:, :245]
    edge = edge_summary(msg, degrees_first=True)
    own = scale(x)
    one = scale(prop(msg))
    two = arr("two_hop").reshape(len(msg), 4, -1)
    two_mu = scale(np.nansum(two, axis=1) / np.maximum(1, np.isfinite(two).sum(axis=1)))
    if kind == "directions":
        xblocks = [
            own,
            0.45 * scale(edge),
            0.3 * one,
            0.19 * scale(msg[:, 245:]),
            0.14 * scale(arr("two_hop")),
        ]
    elif kind in ("typed", "task", "pooled"):
        by_type = []
        for u in (0, 1):
            m = msg[:, 0] == u
            b = scale(x[m])
            v = np.zeros((len(x), b.shape[1]), dtype="f")
            v[m] = b
            by_type.append(v)
        xblocks = [
            0.8 * own,
            0.43 * np.column_stack(by_type),
            0.4 * scale(edge),
            0.27 * one,
            0.21 * two_mu,
            0.19 * scale(msg[:, 245:]),
            0.13 * scale(arr("two_hop")),
        ]
        if kind == "task":
            xblocks.extend([0.38 * scale(x, True), 0.28 * np.abs(own)])
    elif kind == "wide":
        xblocks = [
            own,
            0.37 * scale(edge),
            0.27 * one,
            0.19 * two_mu,
            0.18 * scale(msg[:, 245:]),
        ]
    else:
        raise ValueError(kind)
    ids = np.eye(4, dtype="f")[t]
    mask = np.zeros((len(x), 4), dtype="f")
    mask[i, t] = 1
    other = mask[i] - ids
    context = np.column_stack(
        [ids, (t - 1.6)[:, None], t == 3, t <= 1, other, other.sum(1), msg[i, 0:1]]
    )
    return np.ascontiguousarray(
        np.column_stack([np.column_stack(xblocks)[i], context * 2.6]), dtype="f"
    )


class ParallelDense(nn.Module):
    def __init__(self, reps, size, out):
        super().__init__()
        self.w = nn.Parameter(
            torch.empty(reps, size, out).uniform_(-(size**-0.5), size**-0.5)
        )
        self.b = nn.Parameter(torch.zeros(reps, 1, out))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


class Shared(nn.Module):
    def __init__(self, reps, din, width, p):
        super().__init__()
        self.first = ParallelDense(reps, din, width)
        self.next = ParallelDense(reps, width, width // 2)
        self.final = ParallelDense(reps, width // 2, 5)
        self.drop = nn.Dropout(p)
        self.bn = nn.BatchNorm1d(reps * width)
        self.bn2 = nn.BatchNorm1d(reps * width // 2)
        self.init = nn.Dropout(0.19)

    def batchnorm(self, x, f):
        k, b, w = x.shape
        return f(x.transpose(0, 1).reshape(b, k * w)).reshape(b, k, w).transpose(0, 1)

    def forward(self, x, t, prior, dev):
        h = self.drop(F.silu(self.batchnorm(self.first(self.init(x)), self.bn)))
        h = self.drop(F.silu(self.batchnorm(self.next(h), self.bn2)))
        z = self.final(h)
        return (
            prior[t]
            + z[:, :, 0]
            + dev * z[:, :, 1:].gather(2, t[..., None]).squeeze(-1)
        )


def run():
    torch.set_num_threads(2)
    cuda = "cuda" if torch.cuda.is_available() else "cpu"
    if cuda == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.set_per_process_memory_fraction(0.34)
    y, folds, idx, tasks = inputs()
    n = len(y)
    task = torch.tensor(tasks, dtype=torch.long, device=cuda)
    yy = torch.tensor(y, dtype=torch.float32, device=cuda)
    settings = [
        (0, "directions", 10, 128, 0.48, 0.18),
        (3, "wide", 10, 192, 0.57, 0.65),
        (4, "typed", 16, 160, 0.55, 0.33),
        (5, "task", 16, 192, 0.61, 1.05),
        (6, "pooled", 16, 192, 0.55, 0.08),
    ]
    results = {}
    steps = (1, 2, 3, 5, 9)
    for j, name, reps, width, drop, dev in settings:
        X = torch.as_tensor(xfeatures(name, idx, tasks), device=cuda)
        pred = np.zeros((len(steps), len(tasks)))
        for k, tr, val, ev, prior in train_folds(y, folds, tasks, cuda):
            torch.manual_seed(99431 + j * 201 + k)
            model = Shared(reps, X.shape[1], width, drop).to(cuda)
            opt = torch.optim.AdamW(
                model.parameters(), lr=0.0038, weight_decay=0.24, fused=True
            )
            for epoch in range(10):
                model.train()
                if epoch == 6:
                    opt.param_groups[0]["lr"] = 0.00135
                order = tr[torch.rand((reps, len(tr)), device=cuda).argsort(dim=1)]
                for b in torch.tensor_split(order, 22, dim=1):
                    opt.zero_grad(set_to_none=True)
                    pred_y = model(X[b], task[b], prior, dev)
                    loss = F.binary_cross_entropy_with_logits(pred_y, yy[b]) * reps
                    loss.backward()
                    opt.step()
                if epoch in steps:
                    model.eval()
                    with torch.no_grad():
                        tmp = []
                        for e in ev.split(640):
                            z = model(
                                X[e].unsqueeze(0).expand(reps, -1, -1),
                                task[e].expand(reps, -1),
                                prior,
                                dev,
                            )
                            tmp.append(z.mean(0).sigmoid())
                        p = torch.cat(tmp).cpu().numpy()
                    h = steps.index(epoch)
                    pred[h, val] = p[: len(val)]
                    pred[h, n:] += p[len(val) :] / 5
        results[f"mlp_{name}_1"] = pred[1:4].mean(0)
        if name in ("typed", "task", "directions"):
            results[f"mlp_{name}_2"] = pred[3:].mean(0)
        print(name, report(y, results[f"mlp_{name}_1"], folds), flush=True)
        atomic(C / "multi.npz", results)
        del X, model, opt


if __name__ == "__main__":
    run()

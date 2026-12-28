import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as tf
from scipy import sparse
from torch import nn

from data import D, F, arr, atomic, check_storage, run_stage
from graph_net import node_features


def build():
    check_storage()
    dest = F.parent / "papers"
    dest.mkdir(exist_ok=True)
    edges = pq.read_table(
        D / "df_edges.parquet", columns=["index1", "index2"], use_threads=False
    )
    s, d = [np.asarray(x, dtype=np.int32) for x in edges.columns]
    n = int(d.max()) + 1
    core = s < n
    assert n == 275211
    adj = sparse.csr_matrix(
        (np.ones(core.sum(), dtype="f"), (d[core], s[core])), shape=(n, n)
    )
    adj = adj.maximum(adj.T)
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data.fill(1)
    x = node_features(n, 65536)
    ty = x[:, 0].copy()
    assert np.all(np.isin(ty, [0, 1]))
    for k in (0, 1):
        rows = np.flatnonzero(ty == k)
        block = x[rows]
        keep = np.isfinite(block).any(0)
        block = block[:, keep]
        mu = np.nanmean(block, axis=0)
        std = np.maximum(0.09, np.nanstd(block, axis=0))
        x[np.ix_(rows, keep)] = np.clip((block - mu) / std, -4, 4)
    np.nan_to_num(x, copy=False)
    x[:, 0] = ty * 2 - 1
    atomic(dest / "core.npz", dict(x=x, ptr=adj.indptr, cols=adj.indices))


class SymmetricMultiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, x):
        ctx.A = A
        return torch.sparse.mm(A, x)

    @staticmethod
    def backward(ctx, g):
        return None, torch.sparse.mm(ctx.A, g.contiguous())


def propagate(A, x):
    return SymmetricMultiply.apply(A, x)


class Encoder(nn.Module):
    def __init__(self, d, w):
        super().__init__()
        self.proj = nn.Linear(d, w, bias=False)
        self.token = nn.Parameter(torch.zeros(1, w))
        self.a = nn.Linear(w * 2, w)
        self.norm = nn.BatchNorm1d(w)
        self.b = nn.Linear(w * 2, w)
        self.norm2 = nn.BatchNorm1d(w)

    def forward(self, x, A, mask=None):
        h = self.proj(x)
        if mask is not None:
            h = torch.where(mask[:, None], self.token, h)
        a = tf.gelu(self.norm(self.a(torch.cat((h, propagate(A, h)), 1))))
        b = self.norm2(self.b(torch.cat((a, propagate(A, a)), 1)))
        return a, b


class Masked(nn.Module):
    def __init__(self, d, w):
        super().__init__()
        self.enc = Encoder(d, w)
        self.remask = nn.Parameter(torch.zeros(1, w))
        self.remap = nn.Linear(w, w, bias=False)
        self.decode = nn.Sequential(
            nn.Linear(w * 2, w), nn.LayerNorm(w), nn.GELU(), nn.Linear(w, d)
        )
        self.predict = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))

    def reconstruct(self, b, A, mask, rows):
        h = torch.where(mask[:, None], self.remask, self.remap(b))
        return self.decode(torch.cat((h[rows], propagate(A, h)[rows]), 1))


def sce(pred, target):
    return (1 - tf.cosine_similarity(pred, target, dim=1)).square().mean()


def fit_encoder():
    check_storage()
    torch.set_num_threads(2)
    torch.manual_seed(14169)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.56)
        torch.backends.cuda.matmul.allow_tf32 = True
    path = F.parent / "papers"
    with np.load(path / "core.npz") as data:
        x = torch.as_tensor(data["x"], device=device)
        ptr = data["ptr"]
        col = data["cols"]
    deg = np.diff(ptr).astype("f")
    values = 1 / np.sqrt(np.repeat(deg, np.diff(ptr)) * deg[col])
    A = torch.sparse_csr_tensor(
        torch.tensor(ptr, device=device),
        torch.tensor(col, device=device),
        torch.tensor(values, device=device),
        size=(len(x), len(x)),
    )
    nf = len(arr("focal_ids"))
    model = Masked(x.shape[1], 48).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.015, fused=(device == "cuda")
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=96, eta_min=0.00025
    )
    for step in range(96):
        optimizer.zero_grad(set_to_none=True)
        rows = torch.randperm(len(x), device=device)[: int(len(x) * 0.22)]
        mask = torch.zeros(len(x), dtype=torch.bool, device=device)
        mask[rows] = True
        a, b = model.enc(x, A, mask)
        loss = sce(model.reconstruct(b, A, mask, rows), x[rows])
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 24 == 0:
            print("mae", step + 1, float(loss.detach()), flush=True)
        del a, b, loss

    model.eval()
    with torch.no_grad():
        a, b = model.enc(x, A)
        hidden = {"local96": a, "deep96": b, "surround96": propagate(A, b)}
        out = {key: value[:nf].cpu().numpy().copy() for key, value in hidden.items()}
    atomic(path / "mae_features.npz", out)


if __name__ == "__main__":
    run_stage(graph=build, encoder=fit_encoder)

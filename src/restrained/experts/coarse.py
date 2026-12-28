import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as fn
from scipy import sparse
from torch import nn

from data import C, D, arr, atomic, read_column
from restrained.experts.routes import norm, retrieve, support

COMMON = [23, 60, 105, 118]
FIELDS = [
    COMMON + [164, 166, 184, 185, 211, 224, 236, 237, 195, 196, 203, 204],
    COMMON + [45, 98, 103, 104, 106, 130, 131, 14, 94, 134, 135, 64],
]


def contact_tokens():
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    edges = pq.ParquetFile(D / "df_edges.parquet")

    kind = read_column(nodes, "node_feature_1").astype("i1")
    n = len(arr("focal_ids"))
    assert np.array_equal(arr("focal_ids"), np.arange(n))
    assert np.array_equal(read_column(nodes, "index"), np.arange(len(kind)))
    assert np.array_equal(kind[:n], arr("mean_features")[:, 0])
    src, dst = [read_column(edges, f"index{j}").astype("i") for j in (1, 2)]
    m = int(dst.max()) + 1
    outside = (src >= n) & (dst >= n) & (src != dst)
    a, b = src[outside], dst[outside]
    held = np.zeros(len(kind), bool)
    held[n:m] = np.random.default_rng(15461).random(m - n) < 0.06
    train = ~(held[a] | held[b])
    valid = held[b] & ~held[a]
    reference = np.flatnonzero(~held[:m] & (np.arange(m) >= n))
    code = np.zeros((len(kind), 16), "i")
    offset = 1
    for h in (0, 1):
        ids = np.flatnonzero(kind == h)
        fit = (ids >= n) & ~held[ids]
        for k, j in enumerate(FIELDS[h]):
            values = read_column(nodes, f"node_feature_{j + 1}")[ids]
            assert np.isfinite(values).all()
            _, inv = np.unique(values, return_inverse=True)
            eligible = np.bincount(inv[fit], minlength=inv.max() + 1) >= 18
            levels = np.where(eligible, np.cumsum(eligible), 0)
            code[ids, k] = levels[inv] + offset
            offset += int(eligible.sum()) + 1
    assert code.min() >= 1 and code.max() == offset - 1
    pairs = np.column_stack([a, b])
    relation = kind[a] * 2 + kind[b]

    def groups(mask):
        return [
            torch.from_numpy(pairs[mask & (relation == h)]).cuda() for h in (1, 2, 3)
        ]

    return torch.from_numpy(code).cuda(), groups(train), groups(valid), reference, m


class ContactEncoder(nn.Module):
    def __init__(self, code):
        super().__init__()
        self.code = code
        self.emb = nn.Embedding(int(code.max()) + 1, 16)
        nn.init.normal_(self.emb.weight, std=0.15)
        self.mlp = nn.Sequential(
            nn.Linear(256, 160, bias=False),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 64, bias=False),
        )

    def forward(self, q):
        e = self.emb(self.code[q])
        if self.training:
            keep = torch.rand(e.shape[:-1], device=e.device) > 0.14
            e = e * keep[..., None]
        return fn.normalize(self.mlp(e.flatten(-2)), dim=-1)


def batches(groups):
    grouped = []
    for pairs in groups:
        size = len(pairs) // 128 * 128
        order = torch.randperm(len(pairs), device=pairs.device)[:size]
        grouped.append(pairs[order].view(-1, 128, 2))
    q = torch.cat(grouped)
    return q[torch.randperm(len(q), device=q.device)].split(64)


def fit_encoder(code, train, valid, m, seed):
    torch.manual_seed(seed)
    net = ContactEncoder(code).cuda()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.006, weight_decay=0.03, fused=True
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 8, eta_min=0.0006)
    batches(valid)
    net.train()
    for _ in range(8):
        for pairs in batches(train):
            optimizer.zero_grad(set_to_none=True)
            a, b = net(pairs).unbind(2)
            logits = 18 * (a @ b.transpose(1, 2))
            correct = logits.diagonal(dim1=-2, dim2=-1)
            loss = ((logits.logsumexp(1) + logits.logsumexp(2)) * 0.5 - correct).mean()
            loss.backward()
            optimizer.step()
        schedule.step()
    net.eval()
    with torch.no_grad():
        return torch.cat(
            [net(rows) for rows in torch.arange(m, device="cuda").split(8192)]
        )


def cluster(z, reference, seed):
    ids = np.random.default_rng(seed).choice(reference, size=88000, replace=False)
    train = z[ids]
    centers = train[:2048].clone()

    def nearest(x):
        return torch.cat([(b @ centers.T).argmax(1) for b in x.split(3072)])

    for _ in range(9):
        assigned = nearest(train)
        updated = torch.zeros_like(centers)
        updated.index_add_(0, assigned, train)
        active = updated.square().sum(1) > 0
        centers = torch.where(active[:, None], fn.normalize(updated, dim=1), centers)
    return nearest(z).cpu().numpy().astype("i")


def profile_graph(name, ids, contacts, forbidden, out):
    n = forbidden.shape[0]
    membership = sparse.csr_matrix(
        (np.ones(len(ids), "f"), ids, np.arange(len(ids) + 1)),
        shape=(len(ids), ids.max() + 1),
    )
    matrix = contacts @ membership
    freq = np.bincount(matrix.indices, minlength=matrix.shape[1])
    take = (freq >= 2) & (freq <= 320)
    matrix = matrix[:, take].tocsr()
    matrix.data = np.sqrt(matrix.data) * np.log1p(
        n / freq[take][matrix.indices]
    ).astype("f")
    matrix = norm(matrix)
    right = matrix.T.tocsr()
    graph = {}
    retrieve(name, lambda sl: matrix[sl] @ right, forbidden, graph)
    scores = sparse.csr_matrix(
        (graph[name + "_w"], (graph[name + "_i"], graph[name + "_j"])), shape=(n, n)
    )
    for tag, val in zip("piv", [scores.indptr, scores.indices, scores.data]):
        out[name + "_" + tag] = val


def coarse_graphs():
    root = C / "goal"
    _, forbidden = support()
    with np.load(root / "affinity_map.npz") as data:
        s, d, rank, day = [data[k] for k in ("s", "d", "rank", "day")]
    w = (0.15 + np.exp(-0.14 * (92 - day))) * (0.6 + np.exp(-0.24 * rank))
    shape = (forbidden.shape[0], s.max() + 1)
    contacts = sparse.csr_matrix((w.astype("f"), (d, s)), shape=shape)
    contacts += 2 * sparse.eye(*shape, dtype="f", format="csr")
    code, train, valid, reference, m = contact_tokens()
    original, replicas = {}, {}
    for seed in (5842, 8032, 6175, 1443):
        z = fit_encoder(code, train, valid, m, seed)
        ids = cluster(z, reference, 56332 if seed == 5842 else seed)
        del z
        if seed == 5842:
            profile_graph("trained2048", ids, contacts, forbidden, original)
        else:
            profile_graph(f"draw{seed}_2048", ids, contacts, forbidden, replicas)
    atomic(root / "latentcodes_fields.npz", original)
    atomic(root / "latentcodes_replicated_fields.npz", replicas)


def build_coarse():
    mode = torch.get_deterministic_debug_mode()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("high")
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            coarse_graphs()
    finally:
        torch.set_deterministic_debug_mode(mode)
        torch.set_float32_matmul_precision(precision)

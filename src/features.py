import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from data import C, D, F, arr, atomic, check_storage, run_stage


def id_column(batch, key):
    column = batch.column(key)
    values = column.to_numpy(zero_copy_only=False)
    if column.null_count or not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{key} must contain integer node IDs")
    return values


def numeric_matrix(batch, names, rows):
    selected = batch.select(names).take(rows)
    return np.column_stack(
        [col.to_numpy(zero_copy_only=False) for col in selected.columns]
    ).astype(np.float32, copy=False)


def divide_or_nan(total, count):
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def feature_names(table, kind):
    names = [k for k in table.schema_arrow.names if k.startswith(f"{kind}_feature_")]
    if not names:
        raise ValueError(f"No {kind} features in Parquet")
    return names


def read_edges(centers):
    edges = pq.ParquetFile(D / "df_edges.parquet")
    names = feature_names(edges, "edge")
    groups = 2 * len(centers)
    edge_sum = np.zeros((groups, len(names)), dtype=np.float64)
    edge_count = np.zeros((groups, len(names)), dtype=np.int64)
    parts_center, parts_neighbor = [], []
    for batch in edges.iter_batches(
        batch_size=16384, columns=["index1", "index2", *names], use_threads=False
    ):
        src, dst = id_column(batch, "index1"), id_column(batch, "index2")
        for direction, (at, other) in enumerate(((dst, src), (src, dst))):
            position = centers.get_indexer(at)
            rows = np.flatnonzero(position >= 0)
            if len(rows) == 0:
                continue
            group = position[rows] + direction * len(centers)
            parts_center.append(group.astype(np.int32))
            parts_neighbor.append(other[rows])
            values = numeric_matrix(batch, names, rows)
            valid = np.isfinite(values)
            np.add.at(edge_sum, group, np.where(valid, values, 0))
            np.add.at(edge_count, group, valid)
    neighbor_ids = np.concatenate(parts_neighbor) if parts_neighbor else np.empty(0, "i8")
    center_ids = np.concatenate(parts_center) if parts_center else np.empty(0, "i")
    needed = pd.Index(np.union1d(centers.values, neighbor_ids))

    relation = sparse.csr_matrix(
        (
            np.ones(len(neighbor_ids), dtype=np.float32),
            (needed.get_indexer(neighbor_ids), center_ids),
        ),
        shape=(len(needed), groups),
    )
    return needed, relation, divide_or_nan(edge_sum, edge_count).astype("f")


def read_graph(centers):
    needed, relation, edge_mean = read_edges(centers)
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    names = feature_names(nodes, "node")
    type_col = names.index("node_feature_1")
    n = len(centers)
    own = np.full((n, len(names)), np.nan, dtype=np.float32)

    total = np.zeros((2, 2 * n, len(names)), dtype=np.float32)
    count = np.zeros_like(total)
    degree = np.zeros((2, 2 * n), dtype=np.float32)
    seen = np.zeros(len(needed), dtype=bool)
    for batch in nodes.iter_batches(
        batch_size=16384, columns=["index", *names], use_threads=False
    ):
        ids = id_column(batch, "index")
        position = needed.get_indexer(ids)
        rows = np.flatnonzero(position >= 0)
        if len(rows) == 0:
            continue
        pos = position[rows]
        if seen[pos].any() or len(np.unique(pos)) != len(pos):
            raise ValueError("Duplicate node IDs in graph features")
        seen[pos] = True
        values = numeric_matrix(batch, names, rows)
        types = values[:, type_col]
        if not np.isin(types, [0, 1]).all():
            raise ValueError("Expected node_feature_1 to identify node type 0 or 1")
        focal = centers.get_indexer(ids[rows])
        own[focal[focal >= 0]] = values[focal >= 0]
        for node_type in (0, 1):
            include = types == node_type
            links = relation[pos[include]].tocoo()
            if links.nnz == 0:
                continue

            touched, local = np.unique(links.col, return_inverse=True)
            incoming = sparse.csr_matrix(
                (links.data, (local, links.row)),
                shape=(len(touched), int(include.sum())),
            )
            features = values[include]
            valid = np.isfinite(features)
            total[node_type, touched] += incoming @ np.where(valid, features, 0)
            count[node_type, touched] += incoming @ valid.astype(np.float32)
            degree[node_type, touched] += row_sums(incoming)
    if not seen.all():
        raise ValueError(
            f"{int((~seen).sum())} requested nodes or adjacent nodes lack features"
        )
    means = divide_or_nan(total, count)
    components = [own]
    for direction in (0, 1):
        span = slice(direction * n, (direction + 1) * n)
        components.append(edge_mean[span])
        for node_type in (0, 1):
            components.extend(
                [means[node_type, span], np.log1p(degree[node_type, span, None])]
            )
    features = np.column_stack(components)
    features[~np.isfinite(features)] = np.nan
    return features


def endpoints(parquet):
    for batch in parquet.iter_batches(
        batch_size=65536, columns=["index1", "index2"], use_threads=False
    ):
        yield id_column(batch, "index1"), id_column(batch, "index2")


def neighbor_relations(parquet, roots, *, structure=False):
    rows, neighbors = ([], []), ([], [])
    loops = np.zeros(len(roots), dtype=np.int64) if structure else None
    for src, dst in endpoints(parquet):
        if structure:
            same = src == dst
            pos = roots.get_indexer(src[same])
            np.add.at(loops, pos[pos >= 0], 1)
        for k, (at, other) in enumerate(((dst, src), (src, dst))):
            pos = roots.get_indexer(at)
            keep = pos >= 0
            if structure:
                keep &= ~same
            if keep.any():
                rows[k].append(pos[keep].astype(np.int32))
                neighbors[k].append(other[keep])

    parts = neighbors[0] + neighbors[1]
    if structure:
        parts.append(roots.to_numpy())
    ids = pd.Index(np.unique(np.concatenate(parts))) if parts else roots[:0]
    shape = (len(roots), len(ids))
    dtype = np.int64 if structure else np.float32
    matrices = []
    for origins, targets in zip(rows, neighbors):
        if not origins:
            matrices.append(sparse.csr_matrix(shape, dtype=dtype))
            continue
        row = np.concatenate(origins)
        col = ids.get_indexer(np.concatenate(targets))
        weights = np.ones(len(row), dtype=dtype)
        matrices.append(sparse.csr_matrix((weights, (row, col)), shape=shape))
    return ids, matrices, loops


def ratio(total, count):
    return np.divide(total, count, out=np.zeros(len(total)), where=count > 0)


def row_sums(matrix):
    return np.asarray(matrix.sum(axis=1)).ravel()


def graph_structure(focal):
    parquet = pq.ParquetFile(D / "df_edges.parquet")
    needed, relations, loops = neighbor_relations(parquet, focal, structure=True)
    global_in, global_out = np.zeros((2, len(needed)), dtype=np.int64)
    for src, dst in endpoints(parquet):
        nonloop = src != dst
        for values, counts in ((src, global_out), (dst, global_in)):
            pos = needed.get_indexer(values[nonloop])
            np.add.at(counts, pos[pos >= 0], 1)

    incoming, outgoing = relations
    mutual = incoming.sign().multiply(outgoing.sign()).getnnz(axis=1)
    union = (incoming + outgoing).getnnz(axis=1)
    columns = [np.log1p(loops), np.log1p(mutual), np.log1p(union)]
    for adjacent in relations:
        simple = adjacent.sign()
        distinct = adjacent.getnnz(axis=1)
        edges = row_sums(adjacent)
        columns.extend((np.log1p(edges), np.log1p(distinct)))
        columns.extend((ratio(edges - distinct, edges), ratio(mutual, distinct)))
        for degree, reverse in ((global_in, outgoing), (global_out, incoming)):
            log_degree = np.log1p(degree)
            average = ratio(simple @ log_degree, distinct)
            second = ratio(simple @ (log_degree**2), distinct)
            maximum = simple.multiply(degree[None, :]).max(axis=1).toarray().ravel()
            walks = adjacent @ degree - row_sums(adjacent.multiply(reverse))
            std = np.sqrt(np.maximum(second - average**2, 0))
            fraction = ratio(simple @ (degree <= 1).astype(np.int8), distinct)
            columns.extend((average, std, np.log1p(maximum), fraction))
            columns.extend((np.log1p(walks), np.log1p(ratio(walks, edges))))
    return np.column_stack(columns).astype(np.float32)


def physical_row_map(parquet, needed):
    rows = np.empty(parquet.metadata.num_rows, dtype=np.int32)
    seen = np.zeros(len(needed), dtype=bool)
    start = 0
    for batch in parquet.iter_batches(columns=["index"], batch_size=65536, use_threads=False):
        selected = needed.get_indexer(id_column(batch, "index"))
        valid = selected[selected >= 0]
        if seen[valid].any() or len(np.unique(valid)) != len(valid):
            raise ValueError("A two-hop node occurs more than once in the node table")
        seen[valid] = True
        rows[start : start + len(selected)] = selected
        start += len(selected)
    if not seen.all():
        raise ValueError(
            f"{int((~seen).sum())} two-hop nodes have no row in the node table"
        )
    return rows


def read_columns(parquet, names, row_map, node_count):
    values = np.empty((node_count, len(names)), dtype=np.float32)
    start = 0
    for batch in parquet.iter_batches(columns=names, batch_size=65536, use_threads=False):
        dest = row_map[start : start + batch.num_rows]
        start += batch.num_rows
        select = np.flatnonzero(dest >= 0)
        if len(select):
            selected = batch.take(select)
            for j, column in enumerate(selected.columns):
                values[dest[select], j] = column.to_numpy(zero_copy_only=False)
    return values


def propagate(matrix, values, present):
    totals = matrix @ values
    counts = matrix @ present

    np.divide(totals, counts, out=totals, where=counts > 0)
    return totals, (counts > 0).astype(np.float32)


def two_hop_means(focal):
    edges = pq.ParquetFile(D / "df_edges.parquet")
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    attributes = feature_names(nodes, "node")
    width = len(attributes)
    output = np.full((len(focal), 4 * width), np.nan, dtype=np.float32)
    middle, focal_to_mid, _ = neighbor_relations(edges, focal)
    if middle.empty:
        return output
    leaves, mid_to_leaf, _ = neighbor_relations(edges, middle)
    row_map = physical_row_map(nodes, leaves)
    for first in range(0, width, 4):
        columns = attributes[first : first + 4]
        values = read_columns(nodes, columns, row_map, len(leaves))
        finite = np.isfinite(values)
        values[~finite] = 0
        mask = finite.astype(np.float32)
        del finite
        for inner, second_edges in enumerate(mid_to_leaf):
            mid_mean, mid_valid = propagate(second_edges, values, mask)
            for outer, first_edges in enumerate(focal_to_mid):
                means, valid = propagate(first_edges, mid_mean, mid_valid)
                means[valid == 0] = np.nan
                offset = (2 * outer + inner) * width + first
                output[:, offset : offset + len(columns)] = means
    return output


def node_features():
    check_storage()
    indices = [
        pd.read_csv(D / name, usecols=["index"], dtype={"index": "int64"})["index"]
        for name in ("train.csv", "test.csv")
    ]
    centers = pd.Index(np.union1d(*indices))
    if centers.empty or not centers.is_unique or centers.dtype.kind not in "iu":
        raise ValueError("Expected nonempty, distinct integer focal IDs")
    check_storage()
    F.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=F) as staging:

        def save(name, array):
            check_storage()
            if len(array) != len(centers):
                raise ValueError(f"Incorrect number of rows in {name}")
            np.save(Path(staging) / name, array, allow_pickle=False)
            print(name, array.shape, array.dtype, flush=True)

        save("focal_ids.npy", centers.to_numpy())
        for name, build in (
            ("mean_features.npy", read_graph),
            ("structure.npy", graph_structure),
            ("two_hop.npy", two_hop_means),
        ):
            check_storage()
            save(name, build(centers))
        check_storage()
        for file in Path(staging).glob("*.npy"):
            file.replace(F / file.name)


def edge_ids(edges):
    table = edges.read(columns=["index1", "index2"], use_threads=False)
    return tuple(np.asarray(column, dtype=np.int32) for column in table.columns)


def summaries():
    check_storage()
    ep = pq.ParquetFile(D / "df_edges.parquet")
    hp = pq.ParquetFile(D / "df_nodes.parquet")
    src, dst = edge_ids(ep)
    n = dst.max() + 1
    assert np.all(np.diff(dst) >= 0) and n == 275211
    assert np.array_equal(
        np.asarray(hp.read(columns=["index"]).column(0)),
        np.arange(hp.metadata.num_rows),
    )
    matrix = sparse.csr_matrix(
        (np.ones(len(dst), dtype="f"), (dst, src)), shape=(n, hp.metadata.num_rows)
    )
    count = np.bincount(dst, minlength=n).astype("f")[:, None]
    names = feature_names(hp, "node")
    edges = feature_names(ep, "edge")
    path = C / "message_mean.npy"
    messages = np.lib.format.open_memmap(
        path.with_suffix(".partial"),
        mode="w+",
        dtype="f",
        shape=(n, len(names) + len(edges) + 1),
    )
    messages[:, -1:] = np.log1p(count)
    for b in range(0, len(names), 8):
        cols = names[b : b + 8]
        part = hp.read(columns=cols, use_threads=False)
        vals = np.column_stack([np.asarray(c, dtype="f") for c in part.columns])
        finite = np.isfinite(vals)
        vals[~finite] = 0.0
        denom = matrix @ finite.astype("f")
        mu = matrix @ vals
        messages[:, b : b + len(cols)] = mu / np.where(denom == 0, np.nan, denom)
        del vals, finite, part, denom, mu
    inds = np.flatnonzero(count.ravel())
    starts = count.ravel().astype(np.int64)
    offsets = starts.cumsum() - starts
    for b in range(0, len(edges), 8):
        cols = edges[b : b + 8]
        part = ep.read(columns=cols, use_threads=False)
        vals = np.column_stack([np.asarray(c, dtype="f") for c in part.columns])
        j = len(names) + b
        messages[:, j : j + len(cols)] = np.nan
        messages[inds, j : j + len(cols)] = (
            np.add.reduceat(vals, offsets[inds], axis=0) / count[inds]
        )
        del vals, part
    messages.flush()
    del messages
    path.with_suffix(".partial").replace(path)


def sample_walks(size):
    n, k = 384, 24
    a, b = edge_ids(pq.ParquetFile(D / "df_edges.parquet"))
    mat = sparse.csr_matrix((np.ones(len(a), np.uint8), (a, b)), shape=(size, size))
    adj = mat.maximum(mat.T)
    adj.setdiag(0)
    adj.eliminate_zeros()
    rng = np.random.default_rng(1954)
    ind = adj.indptr
    deg = np.diff(ind)
    f = len(arr("focal_ids"))
    if np.any(deg[:f] == 0):
        raise ValueError("Random walks require a non-isolated starting node")
    ids = np.full((f, k), -1, "i")
    hits = np.zeros_like(ids, "f")
    for j in range(0, f, 512):
        q = np.arange(j, min(j + 512, f), dtype="i")
        root = np.broadcast_to(q[:, None], (len(q), n))
        x = root
        parts = []
        for step in range(4):
            offset = (rng.random(root.shape, dtype="f") * deg[x]).astype("i")
            x = adj.indices[ind[x] + offset]
            if step == 1:
                parts.append(x)
            if step == 3:
                parts.append(x[:, : n // 2])
        for i, end in zip(q, np.column_stack(parts)):
            endpoint, counts = np.unique(end[end != i], return_counts=True)
            if len(counts) == 0:
                endpoint = adj.indices[ind[i] : ind[i + 1]]
                counts = np.ones(len(endpoint))
            rank = np.argsort(-counts + rng.random(len(counts)) * 0.1)[:k]
            ids[i, : len(rank)] = endpoint[rank]
            hits[i, : len(rank)] = counts[rank]
    assert np.all(hits.sum(axis=1) > 0) and np.all(ids != np.arange(f)[:, None])
    hits /= hits.sum(axis=1, keepdims=True)
    return ids, hits


def walk():
    check_storage()
    nodes = pq.ParquetFile(D / "df_nodes.parquet")
    ids, hits = sample_walks(nodes.metadata.num_rows)
    used, idx = np.unique(ids, return_inverse=True)
    names = feature_names(nodes, "node")
    raw = np.full((len(used), len(names)), np.nan, dtype="f")
    for batch in nodes.iter_batches(
        batch_size=32768, columns=["index", *names], use_threads=False
    ):
        key = batch.column(0).to_numpy()
        lo, hi = used.searchsorted([key[0], key[-1] + 1])
        if hi == lo:
            continue
        sel = used[lo:hi] - key[0]
        assert np.all(key[sel] == used[lo:hi])
        raw[lo:hi] = np.column_stack(
            [col.to_numpy(zero_copy_only=False)[sel] for col in batch.columns[1:]]
        )
    assert np.isfinite(raw[used >= 0, 0]).all()
    ref = arr("mean_features")[:, :245]
    features = np.zeros_like(raw)
    for t in (0, 1):
        fit = ref[ref[:, 0] == t]
        ok = np.isfinite(fit).any(0)
        fit = fit[:, ok]
        mu = np.nanmean(fit, axis=0)
        sd = np.maximum(0.08, np.nanstd(fit, axis=0))
        take = np.flatnonzero(raw[:, 0] == t)
        for s in range(0, len(take), 16384):
            block = np.ix_(take[s : s + 16384], ok)
            features[block] = np.clip(np.nan_to_num((raw[block] - mu) / sd), -4, 4)
        features[take, 0] = t * 2 - 1
    idx = idx.reshape(ids.shape).astype("i")
    atomic(C / "walks.npz", dict(features=features, idx=idx, weights=hits))


if __name__ == "__main__":
    run_stage(nodes=node_features, messages=summaries, walks=walk)

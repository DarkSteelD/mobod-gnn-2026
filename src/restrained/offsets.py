import itertools
import os
import subprocess
import sys

import numpy as np

from data import C, atomic, check_folds, inputs

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

PRIOR = np.array([0.45, 0.25, 0.30, 0.75, 0.75, 0.55, 0.55])
SEEDS = (710701, 710703)
EXPERTS = ("gnn", "tree", "linear", "shared", "graph", "context")
CACHE = C / "goal" / "offsets"


def partitions():
    for j, root in enumerate((C, C / "dec24/repeat")):
        fold = np.load(root / "folds.npy")
        check_folds(fold, j)
        yield j, fold


def schedule(n, idx):
    for j, fold in partitions():
        for width in (1, 2):
            for omitted in itertools.combinations(range(5), width):
                mask = np.isin(fold, omitted)
                tr, ev = np.flatnonzero(~mask), np.flatnonzero(mask)
                if width == 1:
                    ev = np.r_[ev, n : len(idx)]
                key = "".join(map(str, omitted))
                seed = 136741 + 1000 * j + 100 * width + int(key)
                yield f"{j}_{key}", tr, ev, seed
    for seed in SEEDS:
        yield f"test_{seed}", np.arange(n), np.arange(n, len(idx)), seed


def expert(name):
    if name == "gnn":
        from restrained.experts import gnn

        return gnn.prepare, gnn.predict
    if name in ("tree", "linear", "context"):
        from restrained.experts import tabular as module
    elif name in ("shared", "graph"):
        from restrained.experts import graph as module
    else:
        raise ValueError(name)
    return getattr(module, f"prepare_{name}"), getattr(module, f"predict_{name}")


def fit(name):
    y, _, idx, tasks = inputs()
    prepare, predict = expert(name)
    data = prepare(idx, tasks)
    outputs = {}
    for key, tr, ev, seed in schedule(len(y), idx):
        if np.intersect1d(idx[tr], idx[ev]).size:
            raise ValueError(f"Node shared across split {key}")
        result = predict(data, idx, tasks, y[tr], tr, ev, seed)
        base = np.asarray(result["primary"], dtype=float)
        if name == "linear":
            ordinal = np.asarray(result["ordinal"], dtype=float)
            base = np.column_stack([base - ordinal, ordinal])
        elif name == "shared":
            base = base + np.asarray(result["links"], dtype=float)
        if len(base) != len(ev) or not np.isfinite(base).all():
            raise ValueError(f"Invalid {name} predictions for {key}")
        outputs[key] = base
        print("Offset", name, key, flush=True)
    atomic(CACHE / f"{name}.npz", outputs)


def prepare_offsets():
    CACHE.mkdir(parents=True, exist_ok=True)
    missing = [name for name in EXPERTS if not (CACHE / f"{name}.npz").is_file()]
    if {"tree", "graph", "context"}.intersection(missing):
        missing.insert(0, "fields")
    for stage in missing:
        subprocess.run([sys.executable, "-Bu", "-m", __name__, stage], check=True)


def partition(fold, bank, excluded=None):
    tr = np.arange(len(fold)) if excluded is None else np.flatnonzero(fold != excluded)
    x = np.full((len(fold), len(PRIOR)), np.nan)
    for j in range(5):
        if j == excluded:
            continue
        key = str(j) if excluded is None else "".join(map(str, sorted((j, excluded))))
        rows, values = bank[key]
        held = np.flatnonzero(fold == j)
        loc = np.searchsorted(rows, held)
        np.testing.assert_array_equal(rows[loc], held)
        x[held] = values[loc]
    if not np.isfinite(x[tr]).all():
        raise ValueError("Missing training offsets")
    return tr, x[tr] @ PRIOR


def blocks(y, i):
    prepare_offsets()
    n = len(y)
    estimates = []
    for name in EXPERTS:
        with np.load(CACHE / f"{name}.npz", allow_pickle=False) as data:
            estimates.append(dict(data))
    packed = {}
    for key, _, ev, _ in schedule(n, i):
        values = np.column_stack([est[key] for est in estimates])
        if values.shape != (len(ev), len(PRIOR)) or not np.isfinite(values).all():
            raise ValueError(f"Invalid expert outputs for {key}")
        packed[key] = (ev, values)
    train = []
    for j, fold in partitions():
        prefix = f"{j}_"
        bank = {
            k.removeprefix(prefix): v for k, v in packed.items() if k.startswith(prefix)
        }
        train.append(partition(fold, bank)[1])
        for k in range(5):
            tr, q = partition(fold, bank, k)
            ev, scores = bank[str(k)]
            yield f"{j}{k}", tr, ev, q, scores @ PRIOR
    test = np.mean([packed[f"test_{seed}"][1] @ PRIOR for seed in SEEDS], axis=0)
    yield "full", np.arange(n), np.arange(n, len(i)), np.mean(train, axis=0), test


if __name__ == "__main__":
    if sys.argv[1] == "fields":
        from restrained.experts.tabular import build_tabular_fields
        from restrained.paths import packed_nodes

        packed_nodes()
        build_tabular_fields()
    else:
        fit(sys.argv[1])

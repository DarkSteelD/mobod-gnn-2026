import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

BASE = Path("/srv/storage") / Path.home().name
D = Path(os.environ["D"])
C = Path(os.environ["C"])
F = Path(os.getenv("F", C / "features"))


def check_storage(*additional):
    directories = (D, C, F, *additional)
    if not BASE.exists() and not any(
        p.absolute().is_relative_to(BASE) or p.resolve().is_relative_to(BASE)
        for p in directories
    ):
        return
    import json

    marker = BASE / ".storage-ready.json"
    if not marker.is_file():
        raise RuntimeError(f"Data volume is not ready: {BASE}")
    expected = json.loads(marker.read_text())["uuid"]
    for directory in (BASE, *directories):
        path = directory.resolve()
        while not path.exists():
            path = path.parent
        actual = subprocess.check_output(
            ["findmnt", "-n", "-o", "UUID", "-T", str(path)], text=True
        ).strip()
        if not expected or actual != expected:
            raise RuntimeError(f"Unexpected filesystem at {directory}")


check_storage()


def run_stage(**commands):
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(f"Choose a stage: {', '.join(commands)}")
    stage = sys.argv.pop(1)
    commands[stage]()


FOLDS = (
    "1c479ecc47c4bfda6fca63574ead9a517f4026bbfa2277128a16ac15e5816b26",
    "b31f16a20ffb297fd78ec8995d35caba417f5b9f614004f08eecda19a5949caa",
)

FILES = {
    "df_edges.parquet": "ec1d73ded7dee1bab84ae7684a4cb1f37edfa8a8b137f7f5ea04d276b9ee72e4",
    "df_nodes.parquet": "7b03293f0a9f0965587e760bc2e67f8a4e54f734612e638467cc5fd17fd6d32f",
    "sample_submission.csv": "70ef6a273f196167065b0fe3a18a9a6e404989ed403897241de637c8ab06ae1b",
    "train.csv": "b23d980186380507d82e20c499b9e05d7cd22af7cd87f0e6366c910527f245e5",
    "test.csv": "8612ede0bb974c6534a809028b368cb2e6a47f082a5ad1178df5f97903bc7ef7",
}


def check_folds(fold, split):
    if hashlib.sha256(fold.astype("i1").tobytes()).hexdigest() != FOLDS[split]:
        raise ValueError("Unexpected validation partition")


def read_column(table, key):
    if isinstance(key, (int, np.integer)):
        key = f"edge_feature_{key}"
    return table.read(columns=[key], use_threads=False).column(0).to_numpy()


def verify():
    check_storage(Path(sys.argv[1]))
    for file, digest in FILES.items():
        with (D / file).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected data in " + file)
    print("Verified all five input files.")


def inputs():
    tr, te = (pd.read_csv(D / (k + ".csv")) for k in ("train", "test"))
    df = pd.concat((tr, te), ignore_index=True)
    tasks = df.label_type.str[-1].astype("int32").to_numpy() - 3
    ids = arr("focal_ids")
    idx = np.searchsorted(ids, df["index"])
    assert (ids[idx] == df["index"]).all()
    return tr.y.to_numpy(), np.load(C / "folds.npy"), idx, tasks


def arr(name):
    return np.load(F / (name + ".npy"), mmap_mode="r")


def atomic(path, pred):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **pred)
    tmp.replace(path)


def report(y, p, folds):
    p = p[: len(y)]
    return "%.6f | " % roc_auc_score(y, p) + " ".join(
        "%.4f" % roc_auc_score(y[folds == k], p[folds == k]) for k in range(5)
    )


def shared(idx, tasks):
    labels = np.eye(4, dtype="f")[tasks]
    many = np.bincount(idx)[idx] > 1
    co = np.zeros((idx.max() + 1, 4), "f")
    co[idx, tasks] = 1
    return np.column_stack(
        (labels, tasks, tasks == 3, tasks <= 1, co[idx] - labels, many)
    ).astype("f")


def scale(x, rank=False):
    out = []
    for start in range(0, x.shape[1], 40):
        a = x[:, start : start + 40].copy()
        valid = np.isfinite(a).sum(0)
        a = a[:, valid > 100]
        if rank:
            a = ndtri(
                (rankdata(a, axis=0, nan_policy="omit") - 0.5) / valid[valid > 100]
            ).astype(np.float32)
        a -= np.nanmean(a, axis=0)
        sd = np.nanstd(a, axis=0)
        a = a[:, sd > 0.0001] / sd[sd > 0.0001]
        out.append(np.nan_to_num(np.clip(a, -4, 4)))
    return np.ascontiguousarray(np.column_stack(out), dtype="f")


def prop(x):
    vals = [x[:, j - 245 : j] for j in (534, 780, 1070, 1316)]
    w = [np.expm1(x[:, j : j + 1]) for j in (534, 780, 1070, 1316)]
    d = sum(b * np.isfinite(a) for a, b in zip(vals, w))
    total = sum(b * np.nan_to_num(a) for a, b in zip(vals, w))
    return total / np.where(d == 0, np.nan, d)


def edge_summary(m, *, degrees_first=False):
    degrees = m[:, [534, 780, 1070, 1316]]
    edges = (m[:, 245:289], m[:, 781:825])
    fields = (degrees, *edges) if degrees_first else (*edges, degrees)
    return np.column_stack((arr("structure"), *fields))


def design(idx, tasks):
    m = arr("mean_features")
    own = m[:, :245]
    edge = edge_summary(m)
    risk = 0.6 * scale(own) + 0.4 * scale(own, True)
    typ = m[idx, 0:1]
    broad = shared(idx, tasks)
    intercepts = (
        np.column_stack(
            [np.ones(len(idx)), broad[:, :4], 0.2 * typ, 0.18 * typ * broad[:, :4]]
        )
        * 9.0
    )
    top = [intercepts, broad[:, 7:] * 2.0, risk[idx]]
    top.extend([0.35 * scale(edge)[idx], 0.36 * scale(prop(m))[idx]])
    return np.ascontiguousarray(np.column_stack(top), dtype="f")


def make_folds():
    check_storage()
    train = pd.read_csv(D / "train.csv")
    test = pd.read_csv(D / "test.csv")
    ids = arr("focal_ids")
    assert np.array_equal(ids, np.union1d(train["index"], test["index"]))
    assert not set(train["index"]) & set(test["index"])
    node_types = arr("mean_features")[:, 0]
    types = node_types[np.searchsorted(ids, train["index"])]
    strata = (
        train.label_type
        + "_"
        + train.y.astype(str)
        + "_"
        + types.astype(int).astype(str)
    )
    fold = np.full(len(train), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1029)
    for i, (t, v) in enumerate(splitter.split(train, strata, train["index"])):
        assert not set(train["index"].iloc[t]) & set(train["index"].iloc[v])
        fold[v] = i
    assert (fold >= 0).all()
    np.save(C / "folds.npy", fold)


def repeat_folds():
    check_storage()
    y, original, idx, tasks = inputs()
    n = len(y)
    unique, first, mapping = np.unique(idx[:n], return_index=True, return_inverse=True)
    strata = (
        4 * tasks[first] + 2 * y[first] + arr("mean_features")[unique, 0].astype(int)
    )
    by_node = np.empty(len(unique), int)
    for k, (_, va) in enumerate(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=24122026).split(
            unique, strata
        )
    ):
        by_node[va] = k
    fold = by_node[mapping]
    assert not set(unique) & set(idx[n:])
    assert np.mean(fold == original) < 0.3
    for k in range(5):
        assert not set(idx[:n][fold == k]) & set(idx[:n][fold != k])
    repeat = C / "dec24" / "repeat"
    repeat.mkdir(parents=True, exist_ok=True)
    (repeat / "dec24").mkdir(exist_ok=True)
    target = repeat / "folds.npy"
    if target.exists():
        np.testing.assert_array_equal(fold, np.load(target))
    else:
        np.save(target, fold)
    for name in ("message_mean.npy", "walks.npz"):
        source = (C / name).resolve(strict=True)
        dest = repeat / name
        if dest.exists():
            assert dest.resolve() == source
        else:
            dest.symlink_to(os.path.relpath(source, start=dest.parent))


if __name__ == "__main__":
    run_stage(verify=verify, folds=make_folds, repeat=repeat_folds)

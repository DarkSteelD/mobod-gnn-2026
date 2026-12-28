import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from data import C, D, check_folds, inputs
from ensemble import rank_features, scores, similarity


def read(root, name, key, shape):
    path = root / f"{name}.npz"
    with np.load(path, allow_pickle=False) as archive:
        values = archive[key]
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid {key} in {path}")
    return values


def midpoint(root, split, idx, tasks):
    fold = np.load(root / "folds.npy")
    check_folds(fold, split)
    nodes = idx[: len(fold)]
    for k in range(5):
        if np.intersect1d(nodes[fold == k], nodes[fold != k]).size:
            raise ValueError("A node appears in training and validation")

    def load(name, key):
        return read(root, name, key, idx.shape)

    def normalize(x):
        return rank_features(x[None], fold)[0]

    baseline = normalize(scores(tasks, root))
    center = load("goal/center", "before_weight_search")
    original = normalize(center)
    hybrid = normalize(load("papers/ensembles", "hybrid"))
    attribute = logit(load("goal/attributes", "attributes_disjoint_hybrid_3")) - hybrid
    peer = logit(load("goal/edges", "peer_nested")) - hybrid
    community = load("goal/community", "community_joint")

    profiles, contacts = similarity(len(idx), root)
    reduced = normalize(center - 0.375 * profiles - 0.1875 * contacts)

    conservative = 0.5 * (original + attribute + peer + community + baseline) + 0.5 * (
        attribute + peer + community
    )
    adjusted = reduced + attribute + peer + community
    return 0.5 * (conservative + adjusted)


def restrained(roots, reference, tasks, n):
    paths = read(roots[0], "goal/contact_corrections", "joint", reference.shape)
    result = np.empty_like(reference)
    scale = np.where(tasks >= 2, 0.5, 1.0)
    for j, root in enumerate(roots):
        spectral = read(root, "goal/codes", "primary", tasks.shape)
        community = read(root, "goal/community", "community_joint", tasks.shape)
        delta = 0.5 * community + scale * (paths[j] + spectral)
        result[j] = reference[j] + delta
        folds = np.load(root / "folds.npy")
        group = np.r_[folds, np.full(len(tasks) - n, 5)]
        for fold in range(6):
            for label in (2, 3):
                rows = np.flatnonzero((group == fold) & (tasks == label))
                order = np.argsort(result[j, rows])
                result[j, rows[order]] = np.sort(reference[j, rows])
    return result


def write_scores(path, parts, y, sample):
    n = len(y)
    if not np.isfinite(parts).all():
        raise ValueError("Nonfinite ensemble scores")
    combined = parts.mean(axis=0)
    print(path.name, "OOF ROC AUC", f"{roc_auc_score(y, combined[:n]):.8f}")
    scores = expit(combined[n:])
    sample.assign(score=scores).to_csv(path, index=False)
    check = pd.read_csv(path, dtype={"task_id": "string"})
    if not check.task_id.equals(sample.task_id) or not check.score.between(0, 1).all():
        raise ValueError("Invalid output")
    np.testing.assert_allclose(check.score, scores, rtol=1e-12, atol=1e-15)
    print(f"Saved {len(check)} rows to {path}")
    print("SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())


def main(dest, models):
    y, _, idx, tasks = inputs()
    n = len(y)
    if np.intersect1d(idx[:n], idx[n:]).size:
        raise ValueError("Train and test nodes overlap")
    test, sample = [
        pd.read_csv(D / name, dtype={"task_id": "string"})
        for name in ("test.csv", "sample_submission.csv")
    ]
    if (
        list(sample) != ["task_id", "score"]
        or not test.task_id.is_unique
        or not sample.task_id.equals(test.task_id)
        or len(test) != len(idx) - n
    ):
        raise ValueError("The sample submission and test tasks do not match")

    roots = (C, C / "dec24/repeat")
    reference = np.stack([midpoint(root, j, idx, tasks) for j, root in enumerate(roots)])
    outputs = {"midpoint.csv": reference}
    if models == "both":
        outputs["midpoint_restrained.csv"] = restrained(roots, reference, tasks, n)
    dest.mkdir(parents=True, exist_ok=False)
    for name, parts in outputs.items():
        write_scores(dest / name, parts, y, sample)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])

import numpy as np
from scipy.special import logit, ndtri
from scipy.stats import rankdata

from data import C, F, atomic, check_folds, inputs

BASE = (
    (0.20 * 0.15, "multi", "mlp_directions_1 mlp_wide_1"),
    (0.20 * 0.40, "multi", "mlp_typed_1 mlp_task_1 mlp_pooled_1"),
    (0.20 * 0.125, "gnn", "gnn_uniform_0 gnn_attend_0 gnn_independent_0"),
    (0.20 * 0.125, "gnn", "gnn_context_2"),
    (0.20 * 0.20, "cb_self", "cb_self_5_300"),
    (0.20, "hierarchy", "hop_max0 hop_max1"),
    (0.15, "pin", "pin_solo1 pin_hybrid2 pin_direct2"),
    (0.20, "rank", "rank_rank2"),
    (0.15, "cb_self", "cb_self_5_150"),
    (0.10, "multi", "mlp_typed_2 mlp_task_2 mlp_directions_2"),
)

FAMILIES = (
    ("cb_self", "cb_self_5_150"),
    ("cb_self", "cb_self_5_300 cb_self_5_450"),
    ("gnn", "gnn_attend_0 gnn_context_2 gnn_uniform_0 gnn_independent_0"),
    ("multi", "mlp_typed_1 mlp_task_1 mlp_directions_1 mlp_pooled_1"),
    ("multi", "mlp_typed_2 mlp_task_2 mlp_directions_2"),
    ("hierarchy", "hop_max0 hop_max1"),
    ("pin", "pin_solo1"),
    ("pin", "pin_hybrid2 pin_direct2"),
    ("rank", "rank_rank2"),
    ("rank", "rank_rank0 rank_rank1"),
)
TASK_MODELS = ("tasks_clusters_sparse", "tasks_ordered_sparse")
FITTED = (
    0.19835039555661102, 0.03234055557219728, 0.0010661146273504912,
    0.003397165266159732, 0.029015165615382678, 0.21629206445919996,
    0.11751026629384362, 0.00412959365632324, 0.2382412860973552,
    0.00042277654995807, 0.15923381706215822, 7.992434603622488e-07,
)
PRIOR = (0.15, 0.04, 0.05, 0.09, 0.09, 0.16, 0.05, 0.09, 0.15, 0.03, 0.06, 0.04)


def mean_logits(root, source, keys):
    with np.load(root / f"{source}.npz") as data:
        return np.mean([logit(data[k].clip(1e-5, 1 - 1e-5)) for k in keys.split()], axis=0)


def rare_label(total, tasks, root=C):
    with np.load(root / "conditional.npz") as data:
        sparse = data["conditional_sparse"]
    assert sparse.shape == total.shape and 0 < sparse.min() < sparse.max() < 1
    return np.where(tasks == 0, 0.5 * (total + logit(sparse.clip(1e-5, 1 - 1e-5))), total)


def scores(tasks, root=C):
    z = np.zeros(len(tasks))
    for weight, source, keys in BASE:
        z += weight * mean_logits(root, source, keys)
    return rare_label(z, tasks, root)


def unpack(file, size, root=C):
    result = {}
    with np.load(root / "dec24" / f"dec24_{file}.npz") as data:
        for key, value in data.items():
            assert value.shape == (size,) and 0 <= value.min() <= value.max() <= 1
            result[key] = logit(value.clip(1e-6, 1 - 1e-6))
    return result


def similarity(size, root=C):
    s = unpack("similarity", size, root)
    profiles = 0.7 * s["sim_graph_1_20"] + 0.5 * s["sim_graph_0_4"]
    contacts = 0.5 * (s["sim_context_0_96"] + s["sim_near_0_96"])
    return profiles, contacts


def graph_terms(size):
    links = unpack("links", size)
    close = sum(links[f"link_{k}_same_resid"] for k in ("direct", "via", "shared"))
    far = (links["link_distant_same_resid"] + links["link_distant_all_resid"]) / 2
    np.testing.assert_allclose(2 * close + far, links["link_blend"], atol=1e-6)
    return close, far, *similarity(size)


def rank_features(X, fold):
    result = np.empty_like(X)
    for k in range(6):
        ids = np.flatnonzero(fold == k) if k < 5 else np.arange(len(fold), X.shape[1])
        quantiles = (rankdata(X[:, ids], axis=1) - 0.5) / len(ids)
        result[:, ids] = ndtri(quantiles) * 1.08 - 2.1
    return result


def build_reference():
    _, fold, idx, tasks = inputs()
    check_folds(fold, int(C.resolve() != F.parent.resolve()))
    base = scores(tasks)
    task_scores = unpack("tasks", len(idx))
    change = task_scores["tasks_clusters_sparse"] - base
    close, far, profiles, contacts = graph_terms(len(idx))
    full = base + 0.16 * change + 2 * close + far + 1.5 * profiles + contacts
    adjustment = full - (0.84 * base + 0.16 * (base + change))

    models = [rare_label(mean_logits(C, src, keys), tasks) for src, keys in FAMILIES]
    models.extend(task_scores[k] for k in TASK_MODELS)
    with np.load(C / "papers/diffusion.npz") as diff, np.load(C / "papers/latent.npz") as latent:
        delta = diff["hybrid_shrink"] + 0.5 * latent["mae_latent_8"]

    def blend(weights):
        assert np.isclose(sum(weights), 1)
        z = sum(w * v for w, v in zip(weights, models, strict=True)) + adjustment + delta
        if z.shape != idx.shape or not np.isfinite(z).all():
            raise ValueError("Invalid reference predictions")
        return z

    (C / "goal").mkdir(exist_ok=True)
    atomic(C / "papers/ensembles.npz", {"hybrid": blend(FITTED)})
    atomic(C / "goal/center.npz", {"before_weight_search": blend(PRIOR)})


if __name__ == "__main__":
    build_reference()

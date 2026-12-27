"""Clinical and multimodal models for 28-day ACLF prediction."""

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

from features import BACKBONES, TISSUES, components
from fusion import METHODS, risk

CLINICAL = ("sex", "age", "WBC", "HGB", "PLT", "ALT", "AST", "TBIL",
            "DBIL", "ALB", "SCR", "K", "Na", "PT", "INR")
CT = ("liver_max_cm2", "liver_HU", "spleen_max_cm2", "spleen_HU",
      "skeletal_muscle_slab_cm2", "skeletal_muscle_slab_HU",
      "subcutaneous_fat_slab_cm2", "subcutaneous_fat_slab_HU",
      "torso_fat_slab_cm2", "torso_fat_slab_HU", "axial_portal_width_mm")
C_VALUES = (0.1, 1.0)


def one_se(losses, preference):
    means = {key: np.mean(values) for key, values in losses.items()}
    best = min(means, key=means.get)
    values = losses[best]
    limit = means[best] + np.std(values, ddof=1) / np.sqrt(len(values))
    eligible = (key for key in means if means[key] <= limit)
    return min(eligible, key=lambda key: (preference(key), means[key]))


def grid(method):
    return C_VALUES if method in ("clinical", "mean", "concatenation") else (None,)


def select(clinical, combined, embeddings, y, train, outer):
    cv = StratifiedKFold(4, shuffle=True, random_state=420 + outer)
    folds = [(train[i], train[j]) for i, j in cv.split(train, y[train])]
    empty = np.empty((len(y), 0))
    reduced = {name: [components(embeddings[name], fit) for fit, _ in folds]
               for name in BACKBONES}

    def losses(x, method, c, backbone=None, count=None):
        values = []
        for i, (fit, valid) in enumerate(folds):
            z, mask = (None, None) if backbone is None else reduced[backbone][i]
            if z is not None:
                z = z[:, :, :count]
            prob = risk(x, y, fit, valid, method, c, z, mask)
            values.append(log_loss(y[valid], prob))
        return values

    architectures = {(name, k, c): losses(empty, "mean", c, name, k)
                     for name in BACKBONES for k in (4, 8) for c in C_VALUES}
    name, k, _ = one_se(architectures, lambda key: (key[1], key[0] != "inception_v3"))
    fusion = {(method, c): losses(empty, method, c, name, k)
              for method in METHODS for c in grid(method)}
    method, _ = one_se(fusion, lambda key: METHODS.index(key[0]))
    clinical_c = min(C_VALUES, key=lambda c: np.mean(losses(clinical, "clinical", c)))
    full_c = min(grid(method), key=lambda c: np.mean(losses(combined, method, c, name, k)))
    return name, k, method, clinical_c, full_c


def predict(clinical, ct, embeddings, outcome, development):
    """Aligned arrays in CLINICAL, CT and TISSUES order. Each encoder maps to [N, 5, D].

    development marks Centre 1. Missing tissue vectors are all NaN.
    Returns clinical and full risks, model choices and the two test index arrays.
    Fold 0 denotes the final fit. Training risks are out-of-fold.
    """
    y = np.asarray(outcome)
    development = np.asarray(development)
    clinical, ct = np.asarray(clinical, float), np.asarray(ct, float)
    n = len(y)
    if y.ndim != 1 or development.shape != (n,) or development.dtype != bool:
        raise ValueError("Expected one outcome and one development flag per row.")
    if clinical.shape != (n, len(CLINICAL)) or ct.shape != (n, len(CT)):
        raise ValueError("Unexpected clinical or CT dimensions.")
    if np.isinf(clinical).any() or np.isinf(ct).any() or set(y[development]) != {0, 1}:
        raise ValueError("Invalid predictors or development outcomes.")
    for name in BACKBONES:
        x = embeddings[name]
        if x.ndim != 3 or x.shape[:2] != (n, len(TISSUES)):
            raise ValueError("Unexpected embedding dimensions.")
        present = np.isfinite(x).all(axis=2)
        if not (present | np.isnan(x).all(axis=2)).all() or not present.any(axis=1).all():
            raise ValueError("Invalid tissue representation.")

    pool = np.flatnonzero(development)
    train, internal = train_test_split(pool, test_size=0.30, stratify=y[pool], random_state=42)
    outer_cv = StratifiedKFold(5, shuffle=True, random_state=42)
    fold = np.zeros(n, dtype=int)
    for i, (_, valid) in enumerate(outer_cv.split(train, y[train]), 1):
        fold[train[valid]] = i

    combined = np.column_stack((clinical, ct))
    probabilities = np.empty((n, 2))
    choices = {}
    for i in (1, 2, 3, 4, 5, 0):
        fit = np.flatnonzero((fold > 0) & (fold != i))
        test = np.flatnonzero(fold == i)
        choice = select(clinical, combined, embeddings, y, fit, i)
        choices[i] = choice
        name, k, method, clinical_c, full_c = choice
        z, present = components(embeddings[name], fit)
        probabilities[test, 0] = risk(clinical, y, fit, test, "clinical", clinical_c)
        probabilities[test, 1] = risk(combined, y, fit, test, method, full_c, z[:, :, :k], present)
    return probabilities, choices, np.sort(internal), np.flatnonzero(~development)

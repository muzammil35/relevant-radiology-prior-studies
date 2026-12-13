"""
Shared cross-validation helpers.

Every model is split by the functions in this file, so all of them see the
same folds. GroupKFold is deterministic and depends only on `groups`.
"""

import numpy as np
from sklearn.model_selection import GroupKFold

OUTER_SPLITS = 5


def group_key(case, config=None):
    """
    Group used for splitting, from config["cv"]["group"].

    Defaults to patient_id: the same prior study often appears in several cases
    of one patient, so grouping by case would leak near-duplicates across folds.
    """
    field = ((config or {}).get("cv") or {}).get("group", "patient_id")
    return getattr(case, field)


def outer_folds(groups, n_splits=OUTER_SPLITS):
    """List of (train_idx, test_idx) with no group on both sides."""
    groups = np.asarray(groups)
    placeholder = np.zeros(len(groups))
    return list(GroupKFold(n_splits=n_splits).split(placeholder, groups=groups))


def holdout_split(groups):
    """Single train/test split: the first outer fold."""
    return outer_folds(groups)[0]


def out_of_fold_probs(make_model, X, y, groups, n_splits):
    """
    Probability for every row from a model that never saw that row's group.

    Thresholds are chosen on these. Probabilities a model gives its own training
    rows are overconfident, so a threshold picked on them does not transfer.
    """
    X, y = np.asarray(X), np.asarray(y)
    probs = np.full(len(y), np.nan)

    for fit_idx, held_idx in outer_folds(groups, n_splits):
        model = make_model()
        model.fit(X[fit_idx], y[fit_idx])
        probs[held_idx] = model.predict_proba(X[held_idx])[:, 1]

    return probs

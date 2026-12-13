import numpy as np

from src.cv import out_of_fold_probs, outer_folds


def test_groups_never_cross_folds_and_every_row_is_tested_once():
    groups = np.repeat(np.arange(20), np.arange(1, 21))
    folds = outer_folds(groups)

    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])

    tested = np.sort(np.concatenate([test for _, test in folds]))
    assert np.array_equal(tested, np.arange(len(groups)))


def test_out_of_fold_probs_never_come_from_a_model_that_saw_the_row():
    X = np.arange(30).reshape(-1, 1)
    groups = np.repeat(np.arange(10), 3)

    class SeenRows:
        """Returns probability 1 for rows it was fitted on, 0 otherwise."""

        def fit(self, X, y):
            self.seen = set(X[:, 0])

        def predict_proba(self, X):
            p = np.array([float(v in self.seen) for v in X[:, 0]])
            return np.column_stack([1 - p, p])

    probs = out_of_fold_probs(SeenRows, X, np.zeros(30), groups, n_splits=3)
    assert np.array_equal(probs, np.zeros(30))

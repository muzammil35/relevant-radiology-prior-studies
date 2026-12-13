#!/usr/bin/env python3
"""
Compare all three models on the same GroupKFold folds.

For each outer fold, everything that is learned (hyperparameters, threshold,
weights) uses the training part only. The fold's test part is used once, to
score. Reports mean ± sample std over the folds.

    python compare_models.py --data relevant_priors_public.json
"""

import argparse
import json
import os

import numpy as np
import optuna
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from eval import build_truth, load_eval_data
from src import classifier, logregression_pipeline, xgboost_pipeline
from src.cv import OUTER_SPLITS, outer_folds
from src.models import Case

METRICS = {
    "accuracy": accuracy_score,
    "precision": lambda y, p: precision_score(y, p, zero_division=0),
    "recall": recall_score,
    "f1": f1_score,
}


def load_config(path, group):
    with open(path) as f:
        config = yaml.safe_load(f)
    config["cv"]["group"] = group
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--data", required=True)
    parser.add_argument("--rules-config", default="config/classifier.yaml")
    parser.add_argument("--logreg-config", default="config/logistic_regression.yaml")
    parser.add_argument("--xgb-config", default="config/decision_tree_f1_threshold.yaml")
    parser.add_argument("--group", default="patient_id", choices=["patient_id", "case_id"])
    parser.add_argument("--out", default="results/cv_results.json")
    args = parser.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    rules_cfg = load_config(args.rules_config, args.group)
    logreg_cfg = load_config(args.logreg_config, args.group)
    xgb_cfg = load_config(args.xgb_config, args.group)

    data = load_eval_data(args.data)
    truth = build_truth(data)
    cases = [Case(**c) for c in data["cases"]]

    # Same labeled rows, in the same order, for every model
    pairs, y, ids, groups = classifier.build_train_test_set(cases, truth, rules_cfg)
    X_lr, _, ids_lr, _ = logregression_pipeline.build_train_and_test_set(cases, truth, logreg_cfg)
    X_xgb, _, ids_xgb, _ = xgboost_pipeline.build_train_and_test_set(cases, truth, xgb_cfg)
    if not (ids == ids_lr == ids_xgb):
        raise ValueError("Models were not built on the same rows")

    y, groups = np.array(y, dtype=int), np.array(groups)
    X_lr = np.array(X_lr)
    rule_scores = np.array(
        [classifier.score_prior(p["current"], p["prior"])[0] for p in pairs]
    )

    def rules(train, test):
        # Fixed baseline: nothing is learned, so there is no threshold to tune
        t = rules_cfg["threshold"]
        return rule_scores[test] >= t, t

    def logreg(train, test):
        model, t, _ = logregression_pipeline.fit_logreg(
            X_lr[train], y[train], groups[train], logreg_cfg
        )
        return model.predict_proba(X_lr[test])[:, 1] >= t, t

    def xgb(train, test):
        model, t, _ = xgboost_pipeline.fit_xgboost(
            X_xgb[train], y[train], groups[train], xgb_cfg
        )
        return model.predict_proba(X_xgb[test])[:, 1] >= t, t

    models = {"Rule-Based": rules, "Logistic Regression": logreg, "XGBoost": xgb}
    folds = outer_folds(groups)
    results = {
        "group": args.group,
        "n_splits": OUTER_SPLITS,
        "n_rows": len(y),
        "n_groups": len(set(groups)),
        "fold_sizes": [len(test) for _, test in folds],
        "fold_base_rates": [float(y[test].mean()) for _, test in folds],
        "models": {},
    }

    for name, predict in models.items():
        per_fold, pooled = [], np.zeros(len(y), dtype=int)

        for i, (train, test) in enumerate(folds):
            preds, threshold = predict(train, test)
            preds = preds.astype(int)
            pooled[test] = preds
            row = {m: float(fn(y[test], preds)) for m, fn in METRICS.items()}
            row["threshold"] = float(threshold)
            per_fold.append(row)
            print(f"{name} fold {i}: " + " ".join(f"{k}={v:.4f}" for k, v in row.items()), flush=True)

        tn, fp, fn, tp = confusion_matrix(y, pooled).ravel()
        results["models"][name] = {
            "folds": per_fold,
            "mean": {m: float(np.mean([r[m] for r in per_fold])) for m in METRICS},
            "std": {m: float(np.std([r[m] for r in per_fold], ddof=1)) for m in METRICS},
            "pooled_counts": {"tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)},
        }

    print(f"\n{OUTER_SPLITS}-fold GroupKFold by {args.group}, mean ± std\n")
    print("| Model | " + " | ".join(m.capitalize() for m in METRICS) + " |")
    print("|---" * (len(METRICS) + 1) + "|")
    for name, r in results["models"].items():
        cells = [f"{r['mean'][m]:.3f} ± {r['std'][m]:.3f}" for m in METRICS]
        print(f"| {name} | " + " | ".join(cells) + " |")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()

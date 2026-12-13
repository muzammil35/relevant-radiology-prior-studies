from src.classifier import score_prior
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, precision_score

from src.cv import group_key, holdout_split, out_of_fold_probs


# =========================================================
# FEATURE BUILDING
# =========================================================

def build_train_and_test_set(cases, truth_dict, config):
    X, y, ids, groups = [], [], [], []

    score_threshold = config["features"]["score_threshold"]

    for case in cases:
        current = case.current_study
        case_id = case.case_id

        for prior in case.prior_studies:
            _, debug = score_prior(current, prior)

            features = [
                int(debug["final_score"] >= score_threshold),
                debug["final_score"],
                debug["anatomy_score"],
                debug["modality_score"],
                debug["recency_score"],
                int(debug["cur_anatomy"] == debug["pri_anatomy"]),
                int(debug["cur_modality"] == debug["pri_modality"]),
                int(debug["modality_score"] == 0),
            ]

            key = (case_id, prior.study_id)
            label = truth_dict.get(key)

            if label is None:
                continue

            X.append(features)
            y.append(label)
            ids.append(key)
            groups.append(group_key(case, config))

    print("Total candidate pairs:", sum(len(c.prior_studies) for c in cases))
    print("Labeled pairs:", len(X))

    return X, y, ids, groups


# =========================================================
# THRESHOLD SEARCH (CONFIG DRIVEN)
# =========================================================

def find_best_threshold(y_true, y_prob, config):
    cfg = config["threshold"]

    thresholds = np.linspace(
        cfg["search_range"]["min"],
        cfg["search_range"]["max"],
        cfg["search_range"]["steps"]
    )

    best_threshold = 0.5
    best_score = -1
    best_metrics = {}

    optimize_for = cfg["strategy"]

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)

        f1 = f1_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)

        if optimize_for == "recall":
            score = recall
        else:
            score = f1

        if score > best_score:
            best_score = score
            best_threshold = t
            best_metrics = {
                "f1": f1,
                "recall": recall,
                "precision": precision,
            }

    return best_threshold, best_metrics


# =========================================================
# MODEL BUILDER (CONFIG DRIVEN)
# =========================================================

def build_logreg_model(config):
    model_cfg = config["model"]

    params = {
        "max_iter": model_cfg.get("max_iter", 1000),
        "class_weight": model_cfg.get("class_weight", "balanced"),
    }

    if "solver" in model_cfg:
        params["solver"] = model_cfg["solver"]

    if "C" in model_cfg:
        params["C"] = model_cfg["C"]

    if "penalty" in model_cfg:
        params["penalty"] = model_cfg["penalty"]

    return LogisticRegression(**params)


# =========================================================
# FIT: OUT-OF-FOLD THRESHOLD + REFIT
# =========================================================

def fit_logreg(X, y, groups, config):
    """
    Uses only the rows it is given, so callers must pass training rows only.

    Returns (model, threshold, oof_metrics). The threshold is chosen on
    out-of-fold probabilities, then the model is refit on all the given rows.
    """
    n_splits = config["cv"].get("n_splits", 3)

    oof_probs = out_of_fold_probs(
        lambda: build_logreg_model(config), X, y, groups, n_splits
    )
    threshold, oof_metrics = find_best_threshold(y, oof_probs, config)

    model = build_logreg_model(config)
    model.fit(X, y)

    return model, threshold, oof_metrics


# =========================================================
# PIPELINE
# =========================================================

def run_logregression_pipeline(cases, truth_dict, config):

    # --------------------------
    # Build dataset
    # --------------------------
    X, y, ids, groups = build_train_and_test_set(cases, truth_dict, config)

    # --------------------------
    # Group split
    # --------------------------
    X, y, groups = np.array(X), np.array(y), np.array(groups)
    train_idx, test_idx = holdout_split(groups)

    ids_test = [ids[i] for i in test_idx]
    y_test = y[test_idx].tolist()

    # --------------------------
    # Train model + pick threshold (training rows only)
    # --------------------------
    model, best_threshold, oof_metrics = fit_logreg(
        X[train_idx], y[train_idx], groups[train_idx], config
    )

    print(f"Best threshold (out-of-fold): {best_threshold:.3f}")
    print(f"Out-of-fold metrics: {oof_metrics}")

    y_test_prob = model.predict_proba(X[test_idx])[:, 1]

    # --------------------------
    # Predictions helper
    # --------------------------
    def make_predictions(ids_list, probs, preds):
        return [
            {
                "case_id": cid,
                "study_id": sid,
                "predicted_is_relevant": bool(p),
                "probability": float(prob),
            }
            for (cid, sid), p, prob in zip(ids_list, preds, probs)
        ]

    # --------------------------
    # TEST SET
    # --------------------------
    y_test_pred = (y_test_prob >= best_threshold).astype(int)

    test_predictions = make_predictions(
        ids_test,
        y_test_prob,
        y_test_pred
    )

    # --------------------------
    # FULL DATA
    # --------------------------
    y_full_prob = model.predict_proba(X)[:, 1]
    y_full_pred = (y_full_prob >= best_threshold).astype(int)

    full_predictions = make_predictions(
        ids,
        y_full_prob,
        y_full_pred
    )

    # --------------------------
    # RETURN
    # --------------------------
    return {
        "model": model,
        "threshold": best_threshold,
        "metrics": oof_metrics,
        "test_predictions": test_predictions,
        "full_predictions": full_predictions,
        "test_truth": list(zip(ids_test, y_test)),
    }

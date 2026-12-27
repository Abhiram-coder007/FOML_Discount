"""Step 6: tune tree models by cross-validation on the training split only."""
import json

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from xgboost import XGBClassifier

from data import ROOT, SEED, add_features, load, preprocessor, split


# Same feature sets and CV metric as step 5.
FEATURE_SETS = {
    "main (no PageValues)": ["PageValues"],
    "no PageValues/Bounce/Exit": ["PageValues", "BounceRates", "ExitRates"],
    "with PageValues": [],
}
IMBALANCE = ["none", "weighted", "SMOTE"]

# Small grids: tune model complexity without an expensive exhaustive search.
GRIDS = {
    "Random Forest": {
        "max_depth": [12, None],
        "min_samples_leaf": [1, 5],
    },
    "XGBoost": {
        "max_depth": [3, 5],
        "n_estimators": [150, 300],
    },
}


def make_pipeline(columns, y_fit, model, imbalance, params):
    """Build a fresh pipeline using only the labels of the current fit split."""
    if model == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=-1,
            class_weight="balanced" if imbalance == "weighted" else None,
            **params,
        )
    elif model == "XGBoost":
        # Match the total weight of positives and negatives in this fold.
        weight = (y_fit == 0).sum() / (y_fit == 1).sum()
        clf = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            learning_rate=0.05, tree_method="hist", random_state=SEED,
            n_jobs=4, scale_pos_weight=float(weight) if imbalance == "weighted" else 1.0,
            **params,
        )
    else:
        raise ValueError(f"Unknown model: {model}")

    steps = [("prep", preprocessor(columns))]
    if imbalance == "SMOTE":
        # As in step 5: SMOTE operates on the transformed training data only.
        steps.append(("smote", SMOTE(random_state=SEED)))
    return Pipeline(steps + [("clf", clf)])


def evaluate(X, y, folds, model, imbalance, params):
    """Evaluate one configuration on identical, unresampled validation folds."""
    pr_auc, brier = [], []
    for fit_idx, val_idx in folds:
        X_fit, X_val = X.iloc[fit_idx], X.iloc[val_idx]
        y_fit, y_val = y.iloc[fit_idx], y.iloc[val_idx]
        pipe = make_pipeline(X.columns, y_fit, model, imbalance, params)
        pipe.fit(X_fit, y_fit)
        p = pipe.predict_proba(X_val)[:, 1]
        pr_auc.append(average_precision_score(y_val, p))
        brier.append(brier_score_loss(y_val, p))

    return {
        "pr_auc": float(pd.Series(pr_auc).mean()),
        "pr_auc_std": float(pd.Series(pr_auc).std(ddof=0)),
        "brier": float(pd.Series(brier).mean()),
    }


def main():
    # Neither the calibration nor the test data is used in this step.
    train, _, _ = split(add_features(load()))
    y = train.Revenue.astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = list(cv.split(train, y))
    rows, best_rows = [], []

    for features, drop in FEATURE_SETS.items():
        X = train.drop(columns=["Revenue"] + drop)
        for model, grid in GRIDS.items():
            for imbalance in IMBALANCE:
                candidates = []
                for params in ParameterGrid(grid):
                    scores = evaluate(X, y, folds, model, imbalance, params)
                    row = {
                        "features": features, "model": model, "imbalance": imbalance,
                        **scores, "params": json.dumps(params, sort_keys=True),
                    }
                    candidates.append(row)
                    rows.append(row)

                # Maximize PR-AUC; prefer lower Brier only if PR-AUC ties.
                best = max(candidates, key=lambda r: (r["pr_auc"], -r["brier"]))
                best_rows.append(best)
                print(f"{features} | {model} | {imbalance}: "
                      f"PR-AUC={best['pr_auc']:.4f}, Brier={best['brier']:.4f}",
                      flush=True)

    out = pd.DataFrame(best_rows)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(results / "models_search.csv", index=False)
    out.to_csv(results / "models.csv", index=False)

    print("\nBest configuration for each model and imbalance strategy:")
    print(out.round(4).to_string(index=False))

    # Choose the main tree candidate without looking at either held-out split.
    main_results = out[out.features == "main (no PageValues)"]
    winner = main_results.sort_values(["pr_auc", "brier"], ascending=[False, True]).iloc[0]
    print("\nBest main tree candidate (by CV PR-AUC):")
    print(winner.to_string())
    print("\nSaved results/models.csv and results/models_search.csv")


if __name__ == "__main__":
    main()

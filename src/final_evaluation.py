"""Step 10: frozen, held-out test evaluation. Never tune using these results."""
import hashlib
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from data import ROOT, SEED, add_features, load, preprocessor, split
from models import FEATURE_SETS, make_pipeline
from calibration import (fit_base, main_X, fit_calibrator, calibrated_predict,
                         scores, plot_reliability)
from profit import (purchase_probabilities, expected_profits, choose_discounts,
                    policy_table)
from sensitivity import matched_sweep, mismatch_sweep, plot_sensitivity
from report import write_report


PRIMARY = "Weighted RF - isotonic"
MAIN = "main (no PageValues)"
RESULTS = ROOT / "results"


def verify_selection(configs, calibration):
    """Fail rather than silently switch candidates after Step 9."""
    main = configs[configs.features == MAIN].sort_values(["pr_auc", "brier"], ascending=[False, True])
    winner = main.iloc[0]
    if (winner.model != "Random Forest" or winner.imbalance != "weighted"
            or json.loads(winner.params) != {"max_depth": None, "min_samples_leaf": 5}):
        raise ValueError("Step 6 winner does not match the frozen primary model")
    chosen = calibration[calibration.selected.astype(str).str.lower() == "true"]
    if len(chosen) != 1 or chosen.iloc[0].method != "isotonic" or chosen.iloc[0].model != "weighted RF":
        raise ValueError("Step 7 selection does not match the frozen isotonic calibrator")


def fit_reference(train, test, features, estimator):
    drop = ["Revenue"] + FEATURE_SETS[features]
    X = train.drop(columns=drop)
    pipe = Pipeline([("prep", preprocessor(X.columns)), ("clf", estimator)])
    return pipe.fit(X, train.Revenue.astype(int)).predict_proba(test.drop(columns=drop))[:, 1]


def tree_reference(train, test, features, model, imbalance, params):
    drop = ["Revenue"] + FEATURE_SETS[features]
    X, y = train.drop(columns=drop), train.Revenue.astype(int)
    pipe = make_pipeline(X.columns, y, model, imbalance, params)
    return pipe.fit(X, y).predict_proba(test.drop(columns=drop))[:, 1]


def finalize_plan(metrics, policies, metadata):
    """Only mark Step 10 done after the final files and report have been saved."""
    path = ROOT / "PROJECT_PLAN.md"
    score = metrics[metrics.primary].iloc[0]
    profit = policies.loc[policies.policy == "Personalized", "expected_total_profit"].iloc[0]
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith("- Done: steps 1 to "):
            lines[i] = "- Done: steps 1 to 10 (all planned experiments, final held-out evaluation, README and report); original conservative scenario retained."
        elif line.startswith("- Step 10:"):
            lines[i] = (f"- Step 10: completed on {metadata['test_sessions']:,} held-out test sessions. "
                        f"Frozen weighted RF/isotonic: AP {score.pr_auc:.4f}, Brier {score.brier:.4f}, ECE {score.ece:.4f}. "
                        f"Conservative simulated personalized total profit {profit:,.2f} units. "
                        "Full final tables in `results/final_*.csv`, report in `docs/report.md`.")
        elif line.startswith("- Test set:"):
            lines[i] = "- Test set: used only for final model/policy evaluation after freezing choices; initial full-dataset EDA is a documented limitation. Do not tune using test outcomes."
    if not any("Final evaluation of frozen model and scenarios" in line for line in lines):
        lines.append("| 2026-12-26 | Final evaluation of frozen model and scenarios; generate report from actual outputs | Prevent test-based selection and preserve reproducibility |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    configs = pd.read_csv(RESULTS / "models.csv")
    calibration = pd.read_csv(RESULTS / "calibration.csv")
    verify_selection(configs, calibration)
    train, cal, test = split(add_features(load()))
    indices = [set(df.index) for df in (train, cal, test)]
    if any(indices[i] & indices[j] for i in range(3) for j in range(i + 1, 3)):
        raise AssertionError("Data splits must be disjoint")
    oof_ids = pd.read_csv(RESULTS / "calibration_oof.csv", usecols=["session_index"])
    if not oof_ids.session_index.is_unique or set(oof_ids.session_index) != indices[1]:
        raise ValueError("Prior calibration OOF sessions do not match the current split")

    # Fit both RFs on train only and fit the two calibrators on all of calibration.
    weighted = fit_base(train, "weighted", configs)
    unweighted = fit_base(train, "none", configs)
    raw_cal = weighted.predict_proba(main_X(cal))[:, 1]
    y_cal = cal.Revenue.astype(int).to_numpy()
    calibrators = {method: fit_calibrator(method, raw_cal, y_cal)
                   for method in ("Platt", "isotonic")}

    # No comparisons below may alter the primary model or calibration method.
    raw_test = weighted.predict_proba(main_X(test))[:, 1]
    predictions = {
        "Weighted RF - none": raw_test,
        **{f"Weighted RF - {method}": calibrated_predict(method, calibrator, raw_test)
           for method, calibrator in calibrators.items()},
        "Unweighted RF - none": unweighted.predict_proba(main_X(test))[:, 1],
        "Majority": fit_reference(train, test, MAIN, DummyClassifier(strategy="prior")),
        "Logistic L2": fit_reference(train, test, MAIN, LogisticRegression(max_iter=5000)),
        "Logistic L1": fit_reference(train, test, MAIN, LogisticRegression(max_iter=5000, l1_ratio=1, solver="liblinear")),
        "XGBoost - none": tree_reference(train, test, MAIN, "XGBoost", "none", {"max_depth": 3, "n_estimators": 150}),
        "Weighted RF - no Bounce/Exit": tree_reference(train, test, "no PageValues/Bounce/Exit", "Random Forest", "weighted", {"max_depth": 12, "min_samples_leaf": 5}),
        "XGBoost - with PageValues": tree_reference(train, test, "with PageValues", "XGBoost", "none", {"max_depth": 3, "n_estimators": 150}),
    }
    feature_names = {"Weighted RF - no Bounce/Exit": "no PageValues/Bounce/Exit",
                     "XGBoost - with PageValues": "with PageValues"}
    y_test = test.Revenue.astype(int).to_numpy()
    rows = []
    for name, p in predictions.items():
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Invalid test probabilities: {name}")
        rows.append({"model": name, "features": feature_names.get(name, MAIN),
                     **scores(y_test, p), "mean_probability": p.mean(), "primary": name == PRIMARY})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "final_metrics.csv", index=False)
    pd.DataFrame({"session_index": test.index, "Revenue": y_test, **predictions}).to_csv(
        RESULTS / "final_predictions.csv", index=False)
    plot_reliability(y_test, {name: predictions[name] for name in (
        "Weighted RF - none", "Weighted RF - Platt", PRIMARY, "Unweighted RF - none")},
        RESULTS / "final_calibration.png", evaluation_label="held-out test")

    # Frozen primary probabilities, original scenario and previously specified grids.
    p = predictions[PRIMARY]
    q = purchase_probabilities(p)
    profits = expected_profits(q)
    policies = policy_table(q, profits, choose_discounts(profits))
    policies.to_csv(RESULTS / "final_profit.csv", index=False)
    matched, mismatch = matched_sweep(p), mismatch_sweep(p)
    matched.to_csv(RESULTS / "final_sensitivity.csv", index=False)
    mismatch.to_csv(RESULTS / "final_sensitivity_mismatch.csv", index=False)
    plot_sensitivity(matched, mismatch, RESULTS / "final_sensitivity.png")

    metadata = {
        "seed": SEED, "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "matplotlib", "xgboost")},
        "dataset_sha256": hashlib.sha256((ROOT / "data" / "online_shoppers_intention.csv").read_bytes()).hexdigest(),
        "train_sessions": len(train), "calibration_sessions": len(cal),
        "test_sessions": len(test), "test_purchases": int(y_test.sum()),
        "test_purchase_rate": float(y_test.mean()), "primary": PRIMARY,
    }
    (RESULTS / "final_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_report()
    finalize_plan(metrics, policies, metadata)
    print(f"Test sessions: {len(test)}; purchases: {y_test.sum()}; rate: {y_test.mean():.4f}")
    print("\nFINAL TEST METRICS (no further model selection):")
    print(metrics.round(4).to_string(index=False))
    print("\nFINAL CONSERVATIVE PROFIT POLICIES (simulated):")
    print(policies.round(4).to_string(index=False))
    wrong = mismatch[~mismatch.matched]
    print("\nFinal matched outcomes vs best fixed:")
    print(matched.outcome_vs_best_fixed.value_counts().to_string())
    print("\nFinal mismatched outcomes vs best fixed:")
    print(wrong.outcome_vs_best_fixed.value_counts().to_string())
    print("\nSaved final results, figures, environment metadata and docs/report.md")


if __name__ == "__main__":
    main()

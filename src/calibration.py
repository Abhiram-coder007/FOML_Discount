"""Step 7: compare probability calibrators on the calibration split only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold

from data import ROOT, SEED, add_features, load, split
from models import FEATURE_SETS, make_pipeline


METHODS = ("none", "Platt", "isotonic")
N_BINS = 10
MAIN_FEATURES = "main (no PageValues)"


def main_X(df):
    return df.drop(columns=["Revenue"] + FEATURE_SETS[MAIN_FEATURES])


def fit_base(train, imbalance, configs):
    """Fit the step-6 Random Forest configuration on the original train split."""
    row = configs[(configs.features == MAIN_FEATURES)
                  & (configs.model == "Random Forest")
                  & (configs.imbalance == imbalance)]
    if len(row) != 1:
        raise ValueError(f"Expected one main Random Forest configuration: {imbalance}")
    params = json.loads(row.iloc[0].params)
    X, y = main_X(train), train.Revenue.astype(int)
    pipe = make_pipeline(X.columns, y, "Random Forest", imbalance, params)
    return pipe.fit(X, y)


def fit_calibrator(method, raw_p, y):
    """Fit only on calibration-training predictions and labels, never resampled."""
    if method == "none":
        return None
    if method == "Platt":
        # Fit sigmoid(a * raw_probability + b); weak regularization.
        return LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000,
                                  random_state=SEED).fit(raw_p.reshape(-1, 1), y)
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(raw_p, y)
    raise ValueError(f"Unknown calibration method: {method}")


def calibrated_predict(method, calibrator, raw_p):
    if method == "none":
        return raw_p.copy()
    if method == "Platt":
        return calibrator.predict_proba(raw_p.reshape(-1, 1))[:, 1]
    if method == "isotonic":
        return calibrator.predict(raw_p)
    raise ValueError(f"Unknown calibration method: {method}")


def reliability_bins(y, p, n_bins=N_BINS):
    """Equal-width bins in [0, 1]; skip empty bins and include p=1 in the last."""
    bin_ids = np.minimum((p * n_bins).astype(int), n_bins - 1)
    counts, confidence, frequency = [], [], []
    for i in range(n_bins):
        mask = bin_ids == i
        if mask.any():
            counts.append(mask.sum())
            confidence.append(p[mask].mean())
            frequency.append(y[mask].mean())
    return np.array(counts), np.array(confidence), np.array(frequency)


def ece(y, p):
    counts, confidence, frequency = reliability_bins(y, p)
    return np.sum(counts * np.abs(confidence - frequency)) / len(y)


def scores(y, p):
    return {
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "ece": ece(y, p),
    }


def cv_calibrate(raw_p, y, folds, method):
    """Return held-out predictions for each calibration row and fold scores."""
    oof = np.full(len(y), np.nan)
    fold_scores = []
    for fit_idx, val_idx in folds:
        calibrator = fit_calibrator(method, raw_p[fit_idx], y[fit_idx])
        oof[val_idx] = calibrated_predict(method, calibrator, raw_p[val_idx])
        fold_scores.append(scores(y[val_idx], oof[val_idx]))
    if not np.isfinite(oof).all() or ((oof < 0) | (oof > 1)).any():
        raise ValueError("Missing or invalid out-of-fold probabilities")
    mean = pd.DataFrame(fold_scores).mean().to_dict()
    return oof, {**mean, "oof_ece": ece(y, oof), "mean_probability": oof.mean()}


def plot_reliability(y, predictions, path, evaluation_label="out-of-fold"):
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(12, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    edges = np.linspace(0, 1, N_BINS + 1)
    for name, p in predictions.items():
        _, confidence, frequency = reliability_bins(y, p)
        ax.plot(confidence, frequency, marker="o", label=name)
        hist.hist(p, bins=edges, histtype="step", linewidth=2, label=name)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed purchase rate",
           title=f"Reliability diagram ({evaluation_label})", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    hist.set(xlabel="Predicted probability", ylabel="Sessions", xlim=(0, 1),
             title="Prediction distribution")
    hist.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    # Test data is deliberately discarded: do not fit, predict or score on it.
    train, cal, _ = split(add_features(load()))
    configs = pd.read_csv(ROOT / "results" / "models.csv")
    X_cal = main_X(cal)
    y = cal.Revenue.astype(int).to_numpy()

    # Base estimators are trained once on train and frozen for all cal folds.
    weighted = fit_base(train, "weighted", configs)
    unweighted = fit_base(train, "none", configs)
    raw_p = weighted.predict_proba(X_cal)[:, 1]
    reference_p = unweighted.predict_proba(X_cal)[:, 1]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw_p, y))

    rows, predictions = [], {}
    for method in METHODS:
        oof, metrics = cv_calibrate(raw_p, y, folds, method)
        rows.append({"model": "weighted RF", "method": method, **metrics})
        predictions[f"Weighted RF - {method}"] = oof

    oof, metrics = cv_calibrate(reference_p, y, folds, "none")
    rows.append({"model": "unweighted RF (reference)", "method": "none", **metrics})
    predictions["Unweighted RF - none"] = oof

    out = pd.DataFrame(rows)
    # Brier is the primary criterion because the final decision uses probabilities.
    # The unweighted model is a reference, not a candidate in method selection.
    winner = out[out.model == "weighted RF"].sort_values(["brier", "ece"],
                                                          kind="stable").index[0]
    out["selected"] = out.index == winner
    results = ROOT / "results"
    out.to_csv(results / "calibration.csv", index=False)
    pd.DataFrame({"session_index": cal.index, "Revenue": y, **predictions}).to_csv(
        results / "calibration_oof.csv", index=False)
    plot_reliability(y, predictions, results / "calibration.png")

    print(f"Training sessions: {len(train)}, calibration sessions: {len(cal)}")
    print(f"Observed calibration purchase rate: {y.mean():.4f}")
    print("\nFive-fold calibration CV results (ECE uses 10 equal-width bins):")
    print(out.round(4).to_string(index=False))
    print(f"\nSelected calibration method: {out.loc[winner, 'method']}")
    print("Saved results/calibration.csv, results/calibration_oof.csv, "
          "and results/calibration.png")


if __name__ == "__main__":
    main()

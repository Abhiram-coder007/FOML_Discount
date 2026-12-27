"""Step 9: sensitivity of simulated discount policies, using calibration OOF scores."""
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import ROOT
from profit import (DISCOUNTS, LIFT, choose_discounts, expected_profits,
                    load_oof, policy_table, purchase_probabilities)


MARGINS = (0.20, 0.30, 0.40, 0.50)
ORDER_VALUES = (50.0, 100.0, 200.0)
LIFT_SCALES = {"zero": 0.0, "conservative": 1.0, "moderate": 2.0, "strong": 4.0}
SHAPES = ("quadratic", "odds")


def response(p, scenario, shape):
    """Alternative assumed purchase probabilities; neither is estimated from data."""
    k = LIFT * LIFT_SCALES[scenario]
    # Validate p and k, and preserve the exact original model for quadratic lift.
    q = purchase_probabilities(p, k)
    if shape == "quadratic":
        return q
    if shape == "odds":
        # Multiply the original odds by 1+k. This is bounded without clipping.
        p = np.asarray(p, dtype=float)[:, None]
        return p * (1 + k) / (1 + k * p)
    raise ValueError(f"Unknown response shape: {shape}")


def summarize(q_eval, profits_eval, choice, order_value):
    """Evaluate an already chosen policy against fixed policies and an oracle."""
    table = policy_table(q_eval, profits_eval, choice, order_value)
    fixed = table.iloc[:4]
    personalized = table.iloc[4]
    best_fixed = fixed.loc[fixed.expected_total_profit.idxmax()]
    best_profit = best_fixed.expected_total_profit
    personal_profit = personalized.expected_total_profit
    oracle = profits_eval.max(axis=1).sum()
    gain = personal_profit - best_profit
    # Suppress numerical noise when two policies are economically identical.
    if np.isclose(gain, 0, rtol=0, atol=1e-8):
        gain = 0.0
    return {**personalized.drop(labels="policy").to_dict(),
            "profit_no_discount": fixed.iloc[0].expected_total_profit,
            "profit_flat_5pct": fixed.iloc[1].expected_total_profit,
            "profit_flat_10pct": fixed.iloc[2].expected_total_profit,
            "profit_flat_15pct": fixed.iloc[3].expected_total_profit,
            "best_fixed_policy": best_fixed.policy,
            "best_fixed_profit": best_profit,
            "gain_vs_best_fixed": gain,
            "gain_pct_vs_best_fixed": 100 * gain / best_profit if best_profit > 0 else np.nan,
            "oracle_profit": oracle,
            "regret_vs_oracle": max(0.0, oracle - personal_profit),
            "outcome_vs_best_fixed": "win" if gain > 0 else "lose" if gain < 0 else "tie"}


def matched_sweep(p):
    """Optimize and score under the same assumed lift (optimistic upper bound)."""
    rows = []
    for margin, value, scenario, shape in product(MARGINS, ORDER_VALUES, LIFT_SCALES, SHAPES):
        q = response(p, scenario, shape)
        profit = expected_profits(q, margin, value)
        choice = choose_discounts(profit)
        row = summarize(q, profit, choice, value)
        if row["gain_vs_best_fixed"] < -1e-8:
            raise AssertionError("Matched optimizer cannot lose to a fixed policy")
        rows.append({"margin": margin, "order_value": value, "lift_scenario": scenario,
                     "lift_scale": LIFT_SCALES[scenario], "shape": shape, **row})
    return pd.DataFrame(rows)


def mismatch_sweep(p):
    """Choose using one scenario, then score without reoptimizing under another."""
    rows = []
    scenarios = list(product(LIFT_SCALES, SHAPES))
    for margin, (assumed, assumed_shape), (actual, actual_shape) in product(MARGINS, scenarios, scenarios):
        value = 100.0  # Order value only rescales profit here; no duplicate sweeps.
        q_assumed = response(p, assumed, assumed_shape)
        choice = choose_discounts(expected_profits(q_assumed, margin, value))
        q_eval = response(p, actual, actual_shape)
        profit_eval = expected_profits(q_eval, margin, value)
        rows.append({"margin": margin, "order_value": value,
                     "assumed_scenario": assumed, "assumed_shape": assumed_shape,
                     "evaluation_scenario": actual, "evaluation_shape": actual_shape,
                     "matched": assumed == actual and assumed_shape == actual_shape,
                     **summarize(q_eval, profit_eval, choice, value)})
    return pd.DataFrame(rows)


def heatmap(ax, values, xlabels, ylabels, title, xlabel, ylabel, bound=None):
    if bound is None:
        bound = max(0.01, np.nanmax(np.abs(values)))
    image = ax.imshow(values, cmap="RdYlGn", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=20, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.1f}%", ha="center", va="center", fontsize=9)
    return image


def plot_sensitivity(matched, mismatch, path):
    scenarios = list(LIFT_SCALES)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    matched_bound = max(.01, matched.gain_pct_vs_best_fixed.abs().max())
    for ax, shape in zip(axes[:2], SHAPES):
        subset = matched[(matched.order_value == 100) & (matched["shape"] == shape)]
        values = subset.pivot(index="margin", columns="lift_scenario", values="gain_pct_vs_best_fixed")
        values = values.reindex(index=MARGINS, columns=scenarios).to_numpy()
        im = heatmap(ax, values, scenarios, [f"{m:.0%}" for m in MARGINS],
                     f"Matched: {shape}", "Lift scenario", "Margin", bound=matched_bound)
        fig.colorbar(im, ax=ax, fraction=.05, pad=.03)
    subset = mismatch[(mismatch.margin == .30) & (mismatch.assumed_shape == "quadratic")
                      & (mismatch.evaluation_shape == "odds")]
    values = subset.pivot(index="assumed_scenario", columns="evaluation_scenario",
                          values="gain_pct_vs_best_fixed")
    values = values.reindex(index=scenarios, columns=scenarios).to_numpy()
    im = heatmap(axes[2], values, scenarios, scenarios, "Mismatch: quadratic to odds (30% margin)",
                 "Evaluation lift", "Assumed lift")
    fig.colorbar(im, ax=axes[2], fraction=.05, pad=.03)
    fig.suptitle("Simulated personalized profit gain vs best fixed policy (V=100)")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    _, p, method = load_oof()
    matched = matched_sweep(p)
    mismatch = mismatch_sweep(p)
    results = ROOT / "results"
    # Ensure that the original scenario reproduces Step 8 before writing results.
    original = matched[(matched.margin == .30) & (matched.order_value == 100)
                       & (matched.lift_scenario == "conservative")
                       & (matched["shape"] == "quadratic")].iloc[0]
    step8 = pd.read_csv(results / "profit.csv")
    previous = step8.loc[step8.policy == "Personalized", "expected_total_profit"].iloc[0]
    if not np.isclose(original.expected_total_profit, previous, rtol=1e-10):
        raise AssertionError("Conservative scenario does not reproduce step 8")
    matched.to_csv(results / "sensitivity.csv", index=False)
    mismatch.to_csv(results / "sensitivity_mismatch.csv", index=False)
    plot_sensitivity(matched, mismatch, results / "sensitivity.png")

    print(f"Calibration OOF sessions: {len(p)}, method: {method}")
    print(f"Matched scenarios: {len(matched)}; mismatch grid: {len(mismatch)} (includes matched cases)")
    print("\nMatched comparison: margin=30%, V=100")
    columns = ["lift_scenario", "shape", "expected_total_profit", "best_fixed_policy",
               "gain_pct_vs_best_fixed", "profit_gain_pct_vs_no_discount",
               "sessions_0pct", "sessions_5pct", "sessions_10pct", "sessions_15pct"]
    print(matched[(matched.margin == .30) & (matched.order_value == 100)][columns].round(4).to_string(index=False))

    print("\nMatched scenario outcomes vs best fixed (each V is counted):")
    print(matched.outcome_vs_best_fixed.value_counts().to_string())
    wrong = mismatch[~mismatch.matched]
    print("\nMismatched scenario outcomes vs best fixed (excluding matched cases):")
    print(wrong.outcome_vs_best_fixed.value_counts().to_string())
    columns = ["margin", "assumed_scenario", "assumed_shape", "evaluation_scenario",
               "evaluation_shape", "best_fixed_policy", "gain_pct_vs_best_fixed",
               "profit_gain_pct_vs_no_discount", "regret_vs_oracle"]
    print("\nFive worst mismatches by gain vs best fixed:")
    print(wrong.nsmallest(5, "gain_pct_vs_best_fixed")[columns].round(4).to_string(index=False))
    print("\nAll results are conditional on hypothetical lift functions, not measured causal effects.")
    print("Saved results/sensitivity.csv, results/sensitivity_mismatch.csv, results/sensitivity.png")


if __name__ == "__main__":
    main()

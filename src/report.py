"""Build the term-project report from actual experiment CSVs, not hardcoded test scores."""
import json

import pandas as pd

from data import ROOT


def table(frame, columns, digits=4):
    """Produce a Markdown table without adding a tabulate dependency."""
    frame = frame[list(columns)].rename(columns=columns)
    def cell(v):
        if pd.isna(v):
            return "—"
        if isinstance(v, float):
            return f"{v:,.{digits}f}"
        return str(v).replace("|", "\\|")
    lines = ["| " + " | ".join(frame.columns) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def sensitivity_summary(matched, mismatch):
    distinct = matched[matched.order_value == 100]
    wrong = mismatch[~mismatch.matched.astype(str).str.lower().eq("true")]
    counts = distinct.outcome_vs_best_fixed.value_counts()
    wrong_counts = wrong.outcome_vs_best_fixed.value_counts()
    max_gain = distinct.gain_pct_vs_best_fixed.max()
    worst = wrong.gain_pct_vs_best_fixed.min()
    vs_none = (wrong.profit_gain_pct_vs_no_discount < -1e-8).sum()
    return (f"At V=100, matched scenarios win {counts.get('win', 0)} and tie {counts.get('tie', 0)} "
            f"of {len(distinct)} distinct combinations against the best fixed policy. The maximum matched gain is {max_gain:.2f}%. "
            f"Among {len(wrong)} mismatched combinations, {wrong_counts.get('win', 0)} win, {wrong_counts.get('tie', 0)} tie, "
            f"and {wrong_counts.get('lose', 0)} lose against the best fixed policy. {vs_none} lose against no discount. "
            f"The worst mismatch relative to the best fixed policy is {worst:.2f}%. These counts describe the chosen scenario grid, not real-world likelihoods.")


def write_report():
    r = ROOT / "results"
    baseline = pd.read_csv(r / "baselines.csv")
    models = pd.read_csv(r / "models.csv")
    cal = pd.read_csv(r / "calibration.csv")
    profit = pd.read_csv(r / "profit.csv")
    sens = pd.read_csv(r / "sensitivity.csv")
    mismatch = pd.read_csv(r / "sensitivity_mismatch.csv")
    main = "main (no PageValues)"
    metric_cols = {"model": "Model", "pr_auc": "PR-AUC (AP)", "brier": "Brier"}
    policy_cols = {"policy": "Policy", "expected_purchase_rate": "Expected purchase rate",
                   "expected_profit_per_session": "Profit/session", "expected_total_profit": "Total profit",
                   "profit_gain_pct_vs_no_discount": "Gain vs no discount (%)"}
    scenario_cols = {"lift_scenario": "Lift", "shape": "Response", "best_fixed_policy": "Best fixed",
                     "profit_gain_pct_vs_no_discount": "Gain vs no discount (%)",
                     "gain_pct_vs_best_fixed": "Gain vs best fixed (%)"}
    leakage = models.sort_values(["pr_auc", "brier"], ascending=[False, True]).drop_duplicates("features")
    report = f"""# Calibrated Purchase Probability and Profit-Optimal Discounting in E-Commerce

**Individual Foundations of Machine Learning term project**

## Abstract

This project studies purchase-probability estimation, calibration, and simulated profit-maximizing discount decisions on online shopping sessions. Logistic Regression, Random Forest and XGBoost are compared using training-only cross-validation, with class weighting and SMOTE. A weighted Random Forest is selected by average precision and calibrated by isotonic regression on a separate calibration split. Discounting is evaluated with an assumed purchase-response function because the dataset records neither discount treatment nor order margin. The conservative scenario favors no discount, while stronger hypothetical responses can support personalization; sensitivity experiments show substantial downside when response assumptions are incorrect. The resulting policy is a simulation, not an estimate of causal discount effects or real profit.

## 1. Problem and dataset

The task is to estimate the probability that an online shopping session ends in a purchase (`Revenue`) and select a discount of 0%, 5%, 10% or 15% for each session. The intended decision is near the end of a session, although fully observed session features may not be available before an actual offer.

Dataset: [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), 12,330 sessions and 18 columns. The project removes 125 exact duplicate rows, leaving 12,205 observations, with approximately 15.6% purchases. A seed-42 stratified split contains 7,323 training, 2,441 calibration and 2,441 test sessions. The main model excludes PageValues because of potential target leakage. A stricter variant also omits BounceRates and ExitRates; a separate version includes PageValues as a sensitivity check.

![Exploratory summaries](../results/eda.png)

## 2. Methodology

Preprocessing uses log(1+x) for counts, durations and derived time-per-page ratios, standardization for continuous features and one-hot encoding for categorical features. The four integer-coded categories (OperatingSystems, Browser, Region, TrafficType) are not treated as ordinal. Scaling, encoding and SMOTE fit only on the training portion of each fold. Class weighting and SMOTE are separate treatments; SMOTE after one-hot encoding can create fractional category indicators.

Five-fold stratified training cross-validation selects each tree configuration by mean average precision (referred to as PR-AUC), with Brier as a tie-breaker. Average precision measures purchase ranking, Brier = mean((p-y)^2) measures probabilistic prediction error, and ECE is the weighted absolute difference between predicted and observed rates in ten equal-width bins. ECE depends on binning and sample size. Lower Brier and ECE are preferable, higher average precision is preferable. No hyperparameters are selected on test outcomes.

## 3. Training cross-validation

Main baseline results:

{table(baseline[baseline.features == main], metric_cols)}

Tuned main tree models (four grid combinations per model/treatment, 72 total configurations across all feature sets):

{table(models[models.features == main], {**metric_cols, "imbalance": "Treatment", "params": "Tuned parameters"})}

Random Forest uses 200 trees; its grid spans maximum depth 12/unlimited and minimum leaf size 1/5. XGBoost uses a learning rate of 0.05; its grid spans depth 3/5 and 150/300 estimators. XGBoost's positive class weight is calculated on each fit fold. The selected main weighted RF has unlimited depth, leaf size 5 and balanced weighting. Its mean CV AP is 0.3832, versus 0.3475 for the L2 logistic baseline. This is a relative comparison, not a claim of statistical significance.

Feature sensitivity (best tree per feature set by training AP):

{table(leakage, {"features": "Features", **metric_cols, "imbalance": "Treatment"})}

The higher PageValues result strengthens concern about leakage but does not prove it. The main model excludes it regardless of performance.

## 4. Probability calibration

The weighted base forest is fitted only on training data. Five stratified folds within the unresampled calibration split evaluate the raw score, Platt scaling (a fitted sigmoid) and isotonic regression (a nondecreasing fitted map). The unweighted forest is retained as a reference. The selection rule is lowest mean fold Brier, with ECE as tie-breaker.

{table(cal, {**metric_cols, "method": "Calibration", "ece": "Mean fold ECE", "oof_ece": "Pooled OOF ECE", "mean_probability": "Mean predicted p"})}

Isotonic is selected, reducing raw weighted RF Brier from 0.1627 to 0.1129 and mean fold ECE from 0.2030 to 0.0282. The observed calibration purchase rate is 0.1561. Isotonic may introduce ties and reduce ranking performance; Platt preserves the ranking. The Brier differences among isotonic, Platt and unweighted RF are small and do not establish statistically significant superiority.

![Calibration reliability and score distribution](../results/calibration.png)

## 5. Decision model

Let p be the calibrated baseline probability, d the discount fraction, V the assumed order value, m the gross margin before discount, and k_d the hypothetical lift coefficient. With fixed cost per order V(1-m), the profit per discounted order is V(m-d). Assume p_d = min(1, p + k_d p(1-p)); expected profit per session is p_d V(m-d). The rule picks the discount maximizing this quantity; ties choose the lower discount. A second response shape multiplies baseline odds by 1+k_d, giving p_d = p(1+k_d)/(1+k_d p).

The conservative parameters are V=100, m=0.30, k=(0, 0.15, 0.28, 0.38). For positive p, any discount is strictly worse than zero in this case because (m-d)k_d < d. At p=0 all options tie. The 2,441 calibration OOF scores are used for development comparisons without using test outcomes.

{table(profit, policy_cols, digits=4)}

The original conservative policy gives zero discount to everyone; it is identical to the no-discount baseline. Although simulated purchase rates increase at higher discounts, expected profit decreases.

## 6. Sensitivity and robustness

Margins 20%, 30%, 40%, 50%; order values 50, 100, 200; lift scales 0, 1, 2, 4 times the conservative coefficients; two response shapes. There are 96 matched scenarios. V only scales absolute profit, so 32 combinations are distinct in relative terms. The mismatch grid crosses assumed and evaluation lift/shape at each margin (256 combinations including 32 matched); the chosen discount is kept fixed when scoring against the hypothetical evaluation response. The comparator is the best fixed discount under the evaluation scenario, and regret is relative to the hypothetical oracle choosing under that scenario.

{table(sens[(sens.margin == .30) & (sens.order_value == 100)], scenario_cols)}

{sensitivity_summary(sens, mismatch)} Maximization under the same known assumption beats fixed policies by construction; mismatch experiments are more informative about robustness.

![Development sensitivity heatmaps](../results/sensitivity.png)

## 7. Final held-out test evaluation

"""
    final_files = [r / name for name in ("final_metrics.csv", "final_profit.csv", "final_sensitivity.csv",
                                        "final_sensitivity_mismatch.csv", "final_metadata.json")]
    if all(path.exists() for path in final_files):
        final, test_profit, fs, fm = [pd.read_csv(path) for path in final_files[:4]]
        meta = json.loads(final_files[4].read_text(encoding="utf-8"))
        primary = final[final.primary.astype(str).str.lower().eq("true")].iloc[0]
        raw = final[final.model == "Weighted RF - none"].iloc[0]
        main_final = final[final.features == main]
        best_ap = main_final.loc[main_final.pr_auc.idxmax()]
        best_brier = main_final.loc[main_final.brier.idxmin()]
        report += f"""The weighted RF and the calibration selection were frozen before final testing. The base model fits train only; the selected isotonic map fits all of calibration. The {meta['test_sessions']:,} test sessions contain {meta['test_purchases']:,} purchases (rate {meta['test_purchase_rate']:.4f}). The test result for the frozen primary model is AP **{primary.pr_auc:.4f}**, Brier **{primary.brier:.4f}** and ECE **{primary.ece:.4f}**. Additional preselected reference models and feature-sensitivity variants are reported for comparison only; no test model is selected.

{table(final, {"features": "Features", **metric_cols, "ece": "ECE", "mean_probability": "Mean p", "primary": "Primary"})}

Relative to the raw weighted RF, isotonic changes Brier by {100*(primary.brier/raw.brier-1):.2f}% and ECE by {100*(primary.ece/raw.ece-1):.2f}%. It improves probability quality rather than guaranteeing better ranking. Among the main-feature test comparisons, {best_ap.model} has the highest AP ({best_ap.pr_auc:.4f}) and {best_brier.model} has the lowest Brier ({best_brier.brier:.4f}); the frozen primary is retained and is not claimed to be the best on every metric. A constant majority prediction can have nearly zero ECE by matching the population prevalence while providing no useful ranking. Calibration should therefore be considered alongside Brier and AP, not in isolation.

![Held-out calibration](../results/final_calibration.png)

### Final simulated policy comparison

{table(test_profit, policy_cols)}

### Final sensitivity analysis (fixed grid)

{table(fs[(fs.margin == .30) & (fs.order_value == 100)], scenario_cols)}

{sensitivity_summary(fs, fm)}

![Held-out sensitivity heatmaps](../results/final_sensitivity.png)

Reproducibility metadata: Python {meta['python']}; random seed {meta['seed']}; package versions and dataset SHA-256 recorded in `results/final_metadata.json`.
"""
    else:
        report += "**Pending:** execute `python src/final_evaluation.py` to generate real held-out test results and replace this section automatically. No test result is inferred from calibration results.\n"
    report += """
## 8. Limitations and conclusion

- No treatment, actual offered discount, response to alternative discounts, order value or margin data are recorded. Baseline purchase probabilities describe the observed historical setting, not an identified no-discount counterfactual. The assumed lift functions are not causal estimates, and expected profit is not verified realized profit.
- Full-session features may be unavailable before a discount decision; excluding PageValues and checking BounceRates/ExitRates reduces but does not eliminate this concern. Early EDA summarized the entire dataset before splitting, so the held-out set was not strictly blind to exploratory summaries. It was not used for model fitting, tuning or calibration selection.
- Standard SMOTE interpolates one-hot categories; rare high-probability calibration bins have few observations. The CV scores do not establish statistically significant superiority, and the single dataset is not evidence of temporal or cross-retailer generalization.
- Matched simulation represents an optimistic benchmark because the policy and evaluator use the same assumed response. The mismatch tests expose how fragile this advantage can be. A real deployment would require randomized discount experiments or credible causal identification and prospective validation.

In summary, probability calibration is useful when a decision requires probabilities rather than rankings. The conservative example illustrates that higher purchase volume can reduce profit. Personalized discounting can outperform fixed policies under selected hypothetical response conditions, but losses under misspecified lift assumptions are a key finding. The calibrated probability is only one ingredient in a business decision: the response model and economic inputs matter as much as prediction quality.

## 9. Reproduction and source

Run the commands in the repository README in sequence. `PROJECT_PLAN.md` records the fixed decisions, `docs/assumptions.md` states the simulation assumptions, and all reported tables are built from the saved result files. The dataset source is [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset). The project uses scikit-learn, imbalanced-learn, XGBoost, pandas, NumPy and matplotlib.
"""
    (ROOT / "docs" / "report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    write_report()
    print("Saved docs/report.md")

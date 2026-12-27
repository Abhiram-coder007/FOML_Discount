# Calibrated Purchase Probability and Profit-Optimal Discounting in E-Commerce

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

| Model | PR-AUC (AP) | Brier |
| --- | --- | --- |
| majority | 0.1564 | 0.1319 |
| logreg L2 | 0.3475 | 0.1175 |
| logreg L1 | 0.3502 | 0.1173 |
| logreg weighted | 0.3413 | 0.2063 |
| logreg SMOTE | 0.3343 | 0.2028 |

Tuned main tree models (four grid combinations per model/treatment, 72 total configurations across all feature sets):

| Model | PR-AUC (AP) | Brier | Treatment | Tuned parameters |
| --- | --- | --- | --- | --- |
| Random Forest | 0.3735 | 0.1151 | none | {"max_depth": 12, "min_samples_leaf": 5} |
| Random Forest | 0.3832 | 0.1663 | weighted | {"max_depth": null, "min_samples_leaf": 5} |
| Random Forest | 0.3563 | 0.1360 | SMOTE | {"max_depth": null, "min_samples_leaf": 5} |
| XGBoost | 0.3682 | 0.1151 | none | {"max_depth": 3, "n_estimators": 150} |
| XGBoost | 0.3675 | 0.1935 | weighted | {"max_depth": 3, "n_estimators": 150} |
| XGBoost | 0.3517 | 0.1185 | SMOTE | {"max_depth": 5, "n_estimators": 300} |

Random Forest uses 200 trees; its grid spans maximum depth 12/unlimited and minimum leaf size 1/5. XGBoost uses a learning rate of 0.05; its grid spans depth 3/5 and 150/300 estimators. XGBoost's positive class weight is calculated on each fit fold. The selected main weighted RF has unlimited depth, leaf size 5 and balanced weighting. Its mean CV AP is 0.3832, versus 0.3475 for the L2 logistic baseline. This is a relative comparison, not a claim of statistical significance.

Feature sensitivity (best tree per feature set by training AP):

| Features | Model | PR-AUC (AP) | Brier | Treatment |
| --- | --- | --- | --- | --- |
| with PageValues | XGBoost | 0.7538 | 0.0684 | none |
| main (no PageValues) | Random Forest | 0.3832 | 0.1663 | weighted |
| no PageValues/Bounce/Exit | Random Forest | 0.3510 | 0.1850 | weighted |

The higher PageValues result strengthens concern about leakage but does not prove it. The main model excludes it regardless of performance.

## 4. Probability calibration

The weighted base forest is fitted only on training data. Five stratified folds within the unresampled calibration split evaluate the raw score, Platt scaling (a fitted sigmoid) and isotonic regression (a nondecreasing fitted map). The unweighted forest is retained as a reference. The selection rule is lowest mean fold Brier, with ECE as tie-breaker.

| Model | PR-AUC (AP) | Brier | Calibration | Mean fold ECE | Pooled OOF ECE | Mean predicted p |
| --- | --- | --- | --- | --- | --- | --- |
| weighted RF | 0.3932 | 0.1627 | none | 0.2030 | 0.2030 | 0.3591 |
| weighted RF | 0.3932 | 0.1133 | Platt | 0.0293 | 0.0199 | 0.1561 |
| weighted RF | 0.3725 | 0.1129 | isotonic | 0.0282 | 0.0147 | 0.1561 |
| unweighted RF (reference) | 0.3996 | 0.1132 | none | 0.0325 | 0.0186 | 0.1548 |

Isotonic is selected, reducing raw weighted RF Brier from 0.1627 to 0.1129 and mean fold ECE from 0.2030 to 0.0282. The observed calibration purchase rate is 0.1561. Isotonic may introduce ties and reduce ranking performance; Platt preserves the ranking. The Brier differences among isotonic, Platt and unweighted RF are small and do not establish statistically significant superiority.

![Calibration reliability and score distribution](../results/calibration.png)

## 5. Decision model

Let p be the calibrated baseline probability, d the discount fraction, V the assumed order value, m the gross margin before discount, and k_d the hypothetical lift coefficient. With fixed cost per order V(1-m), the profit per discounted order is V(m-d). Assume p_d = min(1, p + k_d p(1-p)); expected profit per session is p_d V(m-d). The rule picks the discount maximizing this quantity; ties choose the lower discount. A second response shape multiplies baseline odds by 1+k_d, giving p_d = p(1+k_d)/(1+k_d p).

The conservative parameters are V=100, m=0.30, k=(0, 0.15, 0.28, 0.38). For positive p, any discount is strictly worse than zero in this case because (m-d)k_d < d. At p=0 all options tie. The 2,441 calibration OOF scores are used for development comparisons without using test outcomes.

| Policy | Expected purchase rate | Profit/session | Total profit | Gain vs no discount (%) |
| --- | --- | --- | --- | --- |
| No discount | 0.1561 | 4.6834 | 11,432.1159 | 0.0000 |
| Flat 5% | 0.1727 | 4.3164 | 10,536.2143 | -7.8367 |
| Flat 10% | 0.1870 | 3.7398 | 9,128.8575 | -20.1473 |
| Flat 15% | 0.1980 | 2.9703 | 7,250.4236 | -36.5785 |
| Personalized | 0.1561 | 4.6834 | 11,432.1159 | 0.0000 |

The original conservative policy gives zero discount to everyone; it is identical to the no-discount baseline. Although simulated purchase rates increase at higher discounts, expected profit decreases.

## 6. Sensitivity and robustness

Margins 20%, 30%, 40%, 50%; order values 50, 100, 200; lift scales 0, 1, 2, 4 times the conservative coefficients; two response shapes. There are 96 matched scenarios. V only scales absolute profit, so 32 combinations are distinct in relative terms. The mismatch grid crosses assumed and evaluation lift/shape at each margin (256 combinations including 32 matched); the chosen discount is kept fixed when scoring against the hypothetical evaluation response. The comparator is the best fixed discount under the evaluation scenario, and regret is relative to the hypothetical oracle choosing under that scenario.

| Lift | Response | Best fixed | Gain vs no discount (%) | Gain vs best fixed (%) |
| --- | --- | --- | --- | --- |
| zero | quadratic | No discount | 0.0000 | 0.0000 |
| zero | odds | No discount | 0.0000 | 0.0000 |
| conservative | quadratic | No discount | 0.0000 | 0.0000 |
| conservative | odds | No discount | 0.0000 | 0.0000 |
| moderate | quadratic | Flat 5% | 2.3428 | 1.3363 |
| moderate | odds | No discount | 1.6972 | 1.6972 |
| strong | quadratic | Flat 10% | 20.9143 | 1.2590 |
| strong | odds | Flat 5% | 14.6258 | 0.4350 |

At V=100, matched scenarios win 18 and tie 14 of 32 distinct combinations against the best fixed policy. The maximum matched gain is 2.37%. Among 224 mismatched combinations, 18 win, 58 tie, and 148 lose against the best fixed policy. 71 lose against no discount. The worst mismatch relative to the best fixed policy is -31.11%. These counts describe the chosen scenario grid, not real-world likelihoods. Maximization under the same known assumption beats fixed policies by construction; mismatch experiments are more informative about robustness.

![Development sensitivity heatmaps](../results/sensitivity.png)

## 7. Final held-out test evaluation

The weighted RF and the calibration selection were frozen before final testing. The base model fits train only; the selected isotonic map fits all of calibration. The 2,441 test sessions contain 382 purchases (rate 0.1565). The test result for the frozen primary model is AP **0.3378**, Brier **0.1161** and ECE **0.0090**. Additional preselected reference models and feature-sensitivity variants are reported for comparison only; no test model is selected.

| Features | Model | PR-AUC (AP) | Brier | ECE | Mean p | Primary |
| --- | --- | --- | --- | --- | --- | --- |
| main (no PageValues) | Weighted RF - none | 0.3560 | 0.1681 | 0.2092 | 0.3657 | False |
| main (no PageValues) | Weighted RF - Platt | 0.3560 | 0.1159 | 0.0109 | 0.1569 | False |
| main (no PageValues) | Weighted RF - isotonic | 0.3378 | 0.1161 | 0.0090 | 0.1574 | True |
| main (no PageValues) | Unweighted RF - none | 0.3644 | 0.1159 | 0.0209 | 0.1574 | False |
| main (no PageValues) | Majority | 0.1565 | 0.1320 | 0.0001 | 0.1564 | False |
| main (no PageValues) | Logistic L2 | 0.3477 | 0.1186 | 0.0156 | 0.1559 | False |
| main (no PageValues) | Logistic L1 | 0.3488 | 0.1186 | 0.0168 | 0.1563 | False |
| main (no PageValues) | XGBoost - none | 0.3632 | 0.1158 | 0.0157 | 0.1564 | False |
| no PageValues/Bounce/Exit | Weighted RF - no Bounce/Exit | 0.3377 | 0.1872 | 0.2466 | 0.4031 | False |
| with PageValues | XGBoost - with PageValues | 0.7483 | 0.0695 | 0.0146 | 0.1554 | False |

Relative to the raw weighted RF, isotonic reduces test Brier by 30.94% and ECE by 95.70%. It improves probability quality rather than guaranteeing better ranking. Among the main-feature test comparisons, unweighted RF has the highest AP (0.3644) and XGBoost has the lowest Brier (0.1158); the frozen primary is retained and is not claimed to be the best on every metric. A constant majority prediction can have nearly zero ECE by matching the population prevalence while providing no useful ranking. Calibration should therefore be considered alongside Brier and AP, not in isolation.

![Held-out calibration](../results/final_calibration.png)

### Final simulated policy comparison

| Policy | Expected purchase rate | Profit/session | Total profit | Gain vs no discount (%) |
| --- | --- | --- | --- | --- |
| No discount | 0.1574 | 4.7209 | 11,523.6806 | 0.0000 |
| Flat 5% | 0.1743 | 4.3568 | 10,634.9300 | -7.7124 |
| Flat 10% | 0.1889 | 3.7785 | 9,223.3688 | -19.9616 |
| Flat 15% | 0.2002 | 3.0030 | 7,330.2718 | -36.3895 |
| Personalized | 0.1574 | 4.7209 | 11,523.6806 | 0.0000 |

### Final sensitivity analysis (fixed grid)

| Lift | Response | Best fixed | Gain vs no discount (%) | Gain vs best fixed (%) |
| --- | --- | --- | --- | --- |
| zero | quadratic | No discount | 0.0000 | 0.0000 |
| zero | odds | No discount | 0.0000 | 0.0000 |
| conservative | quadratic | No discount | 0.0000 | 0.0000 |
| conservative | odds | No discount | 0.0000 | 0.0000 |
| moderate | quadratic | Flat 5% | 2.4615 | 1.2047 |
| moderate | odds | Flat 5% | 1.7760 | 1.7459 |
| strong | quadratic | Flat 10% | 21.5474 | 1.1600 |
| strong | odds | Flat 5% | 15.1508 | 0.4117 |

At V=100, matched scenarios win 18 and tie 14 of 32 distinct combinations against the best fixed policy. The maximum matched gain is 2.13%. Among 224 mismatched combinations, 19 win, 54 tie, and 151 lose against the best fixed policy. 71 lose against no discount. The worst mismatch relative to the best fixed policy is -31.61%. These counts describe the chosen scenario grid, not real-world likelihoods.

![Held-out sensitivity heatmaps](../results/final_sensitivity.png)

Reproducibility metadata: Python 3.12.10; random seed 42; package versions and dataset SHA-256 recorded in `results/final_metadata.json`.

## 8. Limitations and conclusion

- No treatment, actual offered discount, response to alternative discounts, order value or margin data are recorded. Baseline purchase probabilities describe the observed historical setting, not an identified no-discount counterfactual. The assumed lift functions are not causal estimates, and expected profit is not verified realized profit.
- Full-session features may be unavailable before a discount decision; excluding PageValues and checking BounceRates/ExitRates reduces but does not eliminate this concern. Early EDA summarized the entire dataset before splitting, so the held-out set was not strictly blind to exploratory summaries. It was not used for model fitting, tuning or calibration selection.
- Standard SMOTE interpolates one-hot categories; rare high-probability calibration bins have few observations. The CV scores do not establish statistically significant superiority, and the single dataset is not evidence of temporal or cross-retailer generalization.
- Matched simulation represents an optimistic benchmark because the policy and evaluator use the same assumed response. The mismatch tests expose how fragile this advantage can be. A real deployment would require randomized discount experiments or credible causal identification and prospective validation.

In summary, probability calibration is useful when a decision requires probabilities rather than rankings. The conservative example illustrates that higher purchase volume can reduce profit. Personalized discounting can outperform fixed policies under selected hypothetical response conditions, but losses under misspecified lift assumptions are a key finding. The calibrated probability is only one ingredient in a business decision: the response model and economic inputs matter as much as prediction quality.

## 9. Reproduction and source

Run the commands in the repository README in sequence. `PROJECT_PLAN.md` records the fixed decisions, `docs/assumptions.md` states the simulation assumptions, and all reported tables are built from the saved result files. The dataset source is [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset). The project uses scikit-learn, imbalanced-learn, XGBoost, pandas, NumPy and matplotlib.

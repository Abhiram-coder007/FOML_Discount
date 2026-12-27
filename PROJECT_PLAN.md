# FoML Term Project: Plan and Handoff

## Handoff prompt (paste this into any LLM, then attach this whole file)

> I am doing an individual Foundations of Machine Learning term project. The attached PROJECT_PLAN.md has the problem, the dataset facts, the fixed rules, the order of work and the current status. My proposal is already written, so don't change the topic or objectives. Read the file, tell me which step is next, and help me with **only that step**. Explain the reasoning so I can defend it, give code I can run, and don't invent results: ask me to run the code and paste the output. Follow the fixed rules; if you think one is wrong, say why before changing it. When the step is finished, give me the updated "Status" and "Decision log" sections.

Also attach the files the current step needs (dataset, code, latest results). A new LLM can't see earlier chats.

## The project

**Title:** Calibrated Purchase Probability and Profit-Optimal Discounting in E-Commerce

**Goal:** predict each session's purchase probability, calibrate it, then pick a discount (0%, 5%, 10%, 15%) that maximizes expected profit, compared with no-discount and flat-discount policies.

**Objectives:**
1. Compare Logistic Regression, Random Forest and XGBoost (SVM and Naive Bayes optional), with class weighting and SMOTE.
2. Calibrate with Platt scaling and isotonic regression; evaluate with Brier score and ECE (plus PR-AUC).
3. Build an expected-profit discount rule and test how sensitive it is to the assumptions.

## Dataset facts (checked)

- UCI Online Shoppers Purchasing Intention, `online_shoppers_intention.csv`
- 12,330 rows, 18 columns, no missing values, 125 exact duplicate rows
- Target `Revenue`: 15.5% positive
- `BounceRates` and `ExitRates` correlate at 0.91
- `PageValues` > 0 in 22% of sessions: 56% of these buy, against 3.9% of the rest
- No discount, order value or margin data

## Fixed rules

- The main model excludes `PageValues` (leakage risk). Report a second version with it.
- Split 60/20/20 (train, calibration, test), stratified, with a saved random seed.
- Fit scaling, encoding and SMOTE on training folds only (use an `imblearn` pipeline).
- Treat `OperatingSystems`, `Browser`, `Region` and `TrafficType` as categories, not numbers.
- Use the test set only for final evaluation, never to choose anything.

## Order of work

| Step | Task | Done when |
|---|---|---|
| 1 | Repo setup: private GitHub repo, folders, `requirements.txt` | CSV loads from a clean clone |
| 2 | **Define the decision problem:** what is known at discount time, order value, margin, lift function | Assumptions are written down |
| 3 | EDA, duplicate decision (default: drop before splitting) | Key plots and notes saved |
| 4 | Split and preprocessing pipeline (log transform, ratio features, encoding) | Three splits saved, no leakage |
| 5 | Baselines: majority class and logistic regression | Cross-validated PR-AUC and Brier recorded |
| 6 | Random Forest and XGBoost; compare no weighting, class weights, SMOTE; tune | Models chosen by cross-validation on train |
| 7 | Calibration: none, Platt, isotonic | Method chosen by cross-validation within the calibration set |
| 8 | Profit rule and baselines (no discount, flat 5/10/15%) | Policy comparison table |
| 9 | Sensitivity: vary margin, order value, lift size and shape | Shows when the rule wins and loses |
| 10 | Final test evaluation, README, report | All results reproducible |

### Note for steps 2, 8 and 9

A starting form, to be justified or changed:

- Purchase probability with discount d: `p_d = min(1, p + k_d * p * (1 - p))`, where `k_d` grows with d
- Expected profit: `p_d * V * (m - d)`, where V is order value and m is margin

The simulated gain depends on this assumed lift, so it is **not evidence of real profit**. In step 9, also choose discounts under one lift function and score them under a different one.

**Limitation to report:** page counts and durations are full-session totals, which may not be known when a discount is offered.

## Status

- Done: steps 1 to 10 (all planned experiments, final held-out evaluation, README and report); original conservative scenario retained.
- Step 6 results: main weighted Random Forest selected by CV PR-AUC 0.3832 (SD 0.0282), Brier 0.1663; 200 trees, unlimited max depth, min_samples_leaf=5, class_weight="balanced". Main unweighted RF: PR-AUC 0.3735, Brier 0.1151.
- Leakage checks: best PR-AUC without PageValues/BounceRates/ExitRates = 0.3510 (weighted RF); with PageValues = 0.7538 (unweighted XGBoost). Keep PageValues excluded from the main model.
- Code: `src/data.py`, `src/eda.py`, `src/baselines.py`, `src/models.py`; results in `results/baselines.csv`, `results/models.csv` (18 best configurations), `results/models_search.csv` (72 configurations).
- Step 7 results: selected isotonic calibration of the main weighted Random Forest by lowest mean calibration-fold Brier (0.1129 vs 0.1627 raw and 0.1133 Platt); PR-AUC 0.3725, mean fold ECE 0.0282, pooled OOF ECE 0.0147. Raw weighted RF PR-AUC 0.3932; Platt preserves it. Unweighted RF reference PR-AUC 0.3996, Brier 0.1132. Differences between the leading probability methods are small; do not claim significant superiority.
- Calibration set: 2,441 sessions (381 purchases); used only in step 7 calibration-method selection via five-fold CV, with 2,441 unique out-of-fold predictions. Results: `results/calibration.csv`, `results/calibration_oof.csv`, `results/calibration.png` (generated by `src/calibration.py`).
- Step 8 results: `src/profit.py` executed; 2,441 calibration OOF sessions. Simulated total profit: no discount 11,432.12 units, flat 5% 10,536.21 (-7.84%), flat 10% 9,128.86 (-20.15%), flat 15% 7,250.42 (-36.58%), personalized 11,432.12 (0% gain relative to no discount). The personalized rule assigned 0% to all sessions, as predicted analytically. Results in `results/profit.csv` and `results/profit_sessions.csv`.
- Step 9 results: matched scenarios win 54/tie 42 of 96 against the best fixed policy (18 wins/14 ties of 32 distinct margin/lift/shape combinations at V=100). Maximum matched gain vs best fixed is 2.37% (20% margin, strong odds response). At a 30% margin under moderate quadratic response, gain is 2.34% vs no discount and 1.34% vs best fixed; under strong quadratic response these gains are 20.91% and 1.26%. In 224 mismatched cases: 18 wins, 58 ties, 148 losses vs best fixed; 71 lose even against no discount. Worst mismatch vs best fixed: -31.11%; worst vs no discount: -27.31%. Outputs verified: `results/sensitivity.csv`, `results/sensitivity_mismatch.csv`, `results/sensitivity.png`.
- Step 10: completed on 2,441 held-out test sessions. Frozen weighted RF/isotonic: AP 0.3378, Brier 0.1161, ECE 0.0090. Conservative simulated personalized total profit 11,523.68 units. Full final tables in `results/final_*.csv`, report in `docs/report.md`.
- Test set: used only for final model/policy evaluation after freezing choices; initial full-dataset EDA is a documented limitation. Do not tune using test outcomes.
- At m=0.30 and the original lift coefficients, zero discount dominates positive discounts for p>0; report this conservative result and test alternative lift/margin scenarios in step 9.

## Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-26 | `PageValues` excluded from main model | Leakage risk |
| 2026-12-26 | Dropped 125 duplicate rows (12,205 left) | Avoid copies across splits |
| 2026-12-26 | Seed 42, 60/20/20 stratified split | Reproducibility |
| 2026-12-26 | Step 6 uses the same three feature sets and five stratified training folds as step 5 | Fair comparison and leakage checks |
| 2026-12-26 | Compare unweighted, class-weighted and SMOTE variants separately; calculate XGBoost weights from each fit fold | Avoid mixing imbalance treatments or using validation labels |
| 2026-12-26 | Tune small grids for both tree models; select by mean CV average precision (PR-AUC), with lower Brier as a tie-breaker | Prioritize minority-class ranking while tracking probability quality |
| 2026-12-26 | Match step 5 by applying SMOTE after preprocessing | Consistent comparison; one-hot interpolation can create fractional category indicators, a limitation to report |
| 2026-12-26 | Select weighted RF without PageValues (CV PR-AUC 0.3832) for calibration; keep unweighted RF as a reference | Highest mean PR-AUC under the preselected rule; its worse raw Brier (0.1663 vs 0.1151) motivates calibration |
| 2026-12-26 | Do not choose SMOTE or the PageValues-inclusive model as the main model | SMOTE did not improve main PR-AUC over unweighted trees; PageValues remains a leakage risk despite higher scores |
| 2026-12-26 | Freeze the step-6 weighted/unweighted Random Forest configurations fitted on train; compare none, Platt and isotonic for the weighted RF using five stratified folds within calibration | Calibration is fit on original-prevalence data independent of base-model fitting; unweighted RF is a reference, not a method-selection candidate |
| 2026-12-26 | Select calibration method by lowest mean CV Brier (ECE tie-breaker); ECE uses ten equal-width bins, and plots use out-of-fold probabilities | Probability quality is essential for the downstream profit rule; avoid evaluating calibrators on their fit labels |
| 2026-12-26 | Report full-dataset exploratory summaries as a limitation; keep existing split and do not tune on the test set | Earlier EDA was not strictly holdout-blind; changing the split after model selection would not restore a pristine evaluation |
| 2026-12-26 | Flag default lift/margin combination for review before step 8; do not change the economic assumptions during step 7 | At margin 0.30, all positive discounts have (m-d)k_d < d, so no discount is optimal for every positive p |
| 2026-12-26 | Select isotonic calibration of the weighted RF by lowest mean CV Brier (0.1129); retain Platt and unweighted RF comparisons | Implements the predetermined selection rule; raw Brier 0.1627 and mean fold ECE 0.2030 improved, although PR-AUC fell from 0.3932 to 0.3725 |
| 2026-12-26 | Report uncertainty in the high-probability reliability bins; no significance claims | Only 10 of 2,441 calibration sessions have isotonic probability >= 0.6, and competing Brier scores differ by less than 0.0004 |
| 2026-12-26 | Retain the original V=100, m=0.30, k=(0, 0.15, 0.28, 0.38) as the conservative scenario | Preserve assumptions instead of adjusting them to obtain a positive result |
| 2026-12-26 | Evaluate personalized and four fixed discount policies on the selected calibration OOF scores; ties favor lower discounts | No test-set access; predictions and lift assumptions produce simulated expected profit, not causal or observed profit |
| 2026-12-26 | Conservative scenario yields no discount for all 2,441 sessions; report the zero gain honestly | Expected purchase rates increase with discounts but reduced profit per order outweighs the lift; stronger scenarios belong in sensitivity analysis, not retrospective alteration of the original assumptions |
| 2026-12-26 | Sweep 4 margins, 3 order values, 4 lift scales (0x/1x/2x/4x), and 2 response shapes (quadratic and odds multiplier) | Stress-test the conservative assumptions using specified hypothetical alternatives; order value only scales absolute profit |
| 2026-12-26 | Cross assumed and evaluation lift shapes/strengths at each margin, keeping chosen discounts fixed and scoring against the best evaluation fixed policy and oracle | Matched optimization wins by construction; mismatch analysis quantifies downside and regret when the assumed response is wrong |
| 2026-12-26 | Report both matched gains and mismatch losses; retain conservative assumptions for final primary comparison | Maximum matched advantage over best fixed was 2.37%, while 148/224 mismatched cases lost to the best fixed and 71/224 lost even to no discount; results are hypothetical stress tests, not empirical probabilities of profit |
| 2026-12-26 | Final evaluation of frozen model and scenarios; generate report from actual outputs | Prevent test-based selection and preserve reproducibility |
| 2026-12-26 | Keep the originally selected weighted RF/isotonic even though unweighted RF has higher final AP and XGBoost marginally lower Brier; report all comparisons | No selection on test outcomes. Primary Brier improved 0.1681 to 0.1161 and ECE 0.2092 to 0.0090 relative to raw weighted RF. Final matched outcomes: 54 wins/42 ties (96 scenarios); mismatches: 19 wins/54 ties/151 losses (224 scenarios) |
| 2026-12-26 | Pin XGBoost to the verified final environment version 3.5.0 | Reproduce the recorded run without changing its results |

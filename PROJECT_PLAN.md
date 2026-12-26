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

- Done: steps 1 to 5 (repo files, assumptions, EDA, split, baselines); assumptions still to be confirmed
- Next: step 6 (Random Forest, XGBoost, imbalance comparison, tuning)
- Code: `src/data.py`, `src/eda.py`, `src/baselines.py`; results in `results/baselines.csv`
- Test set: not used

## Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-26 | `PageValues` excluded from main model | Leakage risk |
| 2026-12-26 | Dropped 125 duplicate rows (12,205 left) | Avoid copies across splits |
| 2026-12-26 | Seed 42, 60/20/20 stratified split | Reproducibility |

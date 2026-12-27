# Calibrated Purchase Probability and Profit-Optimal Discounting in E-Commerce

Individual Foundations of Machine Learning term project: predict purchases, calibrate probabilities, and simulate expected-profit discount policies on the UCI Online Shoppers Purchasing Intention dataset.

## Reproduce

Use the Python environment from the earlier experiments (Python 3.12 was used for development). Place the UCI CSV at `data/online_shoppers_intention.csv`. From the project directory, run:

```bash
python -m pip install -r requirements.txt
python src/eda.py
python src/baselines.py
python src/models.py
python src/calibration.py
python src/profit.py
python src/sensitivity.py
python src/final_evaluation.py
```

The tree grid requires 360 fits and can take several minutes. If Steps 1–9 have already been executed with the saved results, run only `python src/final_evaluation.py`. Do not use its outputs to change the model, calibration method or scenarios. The final command writes the report and final status automatically. To rebuild the report without rerunning the experiment, run `python src/report.py`.

## Method

- Deduplicate; stratified 60/20/20 train/calibration/test split with seed 42.
- Fit preprocessing and SMOTE within training folds; exclude PageValues from the main model.
- Select weighted Random Forest on training CV average precision, then isotonic regression on calibration CV Brier loss.
- Simulate 0%, 5%, 10% and 15% discount decisions under explicit margin, order-value and lift assumptions. Compare with fixed policies and stress-test response misspecification.
- Evaluate frozen models and policies on the held-out test split; never choose from test results.

## Outputs

| File | Description |
|---|---|
| `results/baselines.csv`, `models.csv`, `models_search.csv` | Training CV comparisons and tuning grid |
| `results/calibration.csv`, `calibration_oof.csv`, `calibration.png` | Calibration comparison and reliability |
| `results/profit.csv`, `profit_sessions.csv` | Development policy simulations |
| `results/sensitivity.csv`, `sensitivity_mismatch.csv`, `sensitivity.png` | Development sensitivity and mismatch study |
| `results/final_metrics.csv`, `final_predictions.csv`, `final_calibration.png` | Frozen held-out classification/calibration evaluation |
| `results/final_profit.csv`, `final_sensitivity.csv`, `final_sensitivity_mismatch.csv`, `final_sensitivity.png` | Frozen test probability-based policy simulations |
| `results/final_metadata.json` | Data hash, seed, split sizes and actual package versions |
| `docs/report.md` | Report generated from saved result files |

Plan: [PROJECT_PLAN.md](PROJECT_PLAN.md). Proposal: [docs/proposal.md](docs/proposal.md). Economic assumptions: [docs/assumptions.md](docs/assumptions.md). Dataset: [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).

**Limitation:** The dataset has no observed discount treatments, order values or margins. All profit comparisons are hypothetical expected outcomes, not evidence of actual gains or causal effects. The initial EDA summarizes the full dataset; held-out test labels are not used for model or calibration selection.

"""Step 5: cross-validated baselines on the training split only."""
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from data import ROOT, SEED, add_features, load, preprocessor, split

train, _, _ = split(add_features(load()))
y = train.Revenue.astype(int)
feature_sets = {
    "main (no PageValues)": ["PageValues"],
    "no PageValues/Bounce/Exit": ["PageValues", "BounceRates", "ExitRates"],
    "with PageValues": [],
}


def logit(**kw):
    return LogisticRegression(max_iter=5000, **kw)


models = {
    "majority": (None, DummyClassifier(strategy="prior")),
    "logreg L2": (None, logit()),
    "logreg L1": (None, logit(l1_ratio=1, solver="liblinear")),
    "logreg weighted": (None, logit(class_weight="balanced")),
    "logreg SMOTE": (SMOTE(random_state=SEED), logit()),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows = []
for fs, drop in feature_sets.items():
    X = train.drop(columns=["Revenue"] + drop)
    for name, (sampler, clf) in models.items():
        steps = [("prep", preprocessor(X.columns))]
        if sampler:
            steps.append(("smote", sampler))
        s = cross_validate(Pipeline(steps + [("clf", clf)]), X, y, cv=cv,
                           scoring=["average_precision", "neg_brier_score"])
        rows.append({"features": fs, "model": name,
                     "pr_auc": s["test_average_precision"].mean(),
                     "pr_auc_std": s["test_average_precision"].std(),
                     "brier": -s["test_neg_brier_score"].mean()})
out = pd.DataFrame(rows).round(4)
out.to_csv(ROOT / "results" / "baselines.csv", index=False)
print(out.to_string(index=False))

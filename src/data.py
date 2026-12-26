"""Loading, splitting and preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL = ["Month", "VisitorType", "Weekend", "OperatingSystems",
               "Browser", "Region", "TrafficType"]
PAGE_TYPES = ["Administrative", "Informational", "ProductRelated"]


def load():
    df = pd.read_csv(ROOT / "data" / "online_shoppers_intention.csv")
    return df.drop_duplicates().reset_index(drop=True)


def add_features(df):
    df = df.copy()
    for c in PAGE_TYPES:
        df[f"{c}_TimePerPage"] = df[f"{c}_Duration"] / df[c].clip(lower=1)
    return df


def split(df):
    """60/20/20 stratified: train, calibration, test."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df.Revenue, random_state=SEED)
    cal, test = train_test_split(rest, test_size=0.5, stratify=rest.Revenue, random_state=SEED)
    return train, cal, test


def preprocessor(columns):
    cat = [c for c in columns if c in CATEGORICAL]
    skew = [c for c in columns if "Duration" in c or "TimePerPage" in c or c in PAGE_TYPES
            or c == "PageValues"]
    num = [c for c in columns if c not in cat + skew]
    from sklearn.pipeline import make_pipeline
    log = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())
    return ColumnTransformer([
        ("log", log, skew),
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])

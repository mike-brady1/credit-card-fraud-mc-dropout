"""Credit Card Fraud (ULB / Kaggle): loading, temporal split, preprocessing, synthetic shift.

Split (all deterministic, seed 0):
  Day 1 (Time < 86 400 s)  -> stratified random split: train 60 % / val 10 % / conf 20 % / test_id 10 %
  Day 2 (Time >= 86 400 s) -> test_shift: the next day, never seen in training (temporal shift)
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DAY = 86_400


def load_raw(path="data/creditcard.csv"):
    return pd.read_csv(path)


def featurize(df):
    """V1..V28 (PCA components) + log(1 + Amount) + hour of day as sin/cos."""
    hour = (df["Time"] % DAY) / 3600.0
    X = df[[f"V{i}" for i in range(1, 29)]].copy()
    X["log_amount"] = np.log1p(df["Amount"])
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return X.values.astype(np.float32)


def make_splits(df, seed=0):
    day1, day2 = df[df["Time"] < DAY], df[df["Time"] >= DAY]
    idx = np.arange(len(day1)); y1 = day1["Class"].values
    tr, rest = train_test_split(idx, test_size=0.40, stratify=y1, random_state=seed)
    va, rest = train_test_split(rest, test_size=0.75, stratify=y1[rest], random_state=seed)
    cf, te = train_test_split(rest, test_size=1 / 3, stratify=y1[rest], random_state=seed)
    X1, X2 = featurize(day1), featurize(day2)
    # standardise with training statistics only
    mu, sd = X1[tr].mean(0), X1[tr].std(0) + 1e-6
    norm = lambda X: (X - mu) / sd
    out = {name: (norm(X1[i]), y1[i].astype(np.float32), day1["Amount"].values[i])
           for name, i in [("train", tr), ("val", va), ("conf", cf), ("test_id", te)]}
    out["test_shift"] = (norm(X2), day2["Class"].values.astype(np.float32), day2["Amount"].values)
    return out


def add_noise(X, severity, seed=0):
    """Covariate shift: Gaussian noise on the standardised features (sigma = 0.25 x severity)."""
    rng = np.random.default_rng(seed)
    return (X + rng.normal(0, 0.25 * severity, X.shape)).astype(np.float32)

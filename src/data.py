"""Chargement et prétraitement du jeu Credit Card Fraud Detection (Kaggle).

Colonnes : Time (secondes depuis la 1re transaction), V1..V28 (composantes ACP
anonymisées), Amount, Class (1 = fraude, ~0,17 %).

Rôle : A (données).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SECONDS_PER_DAY = 24 * 3600


@dataclass
class Splits:
    """Jeux train / val / calib / test, plus un test « shifté » optionnel."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_calib: np.ndarray
    y_calib: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    X_shift: np.ndarray | None = None
    y_shift: np.ndarray | None = None


def load_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Téléchargez creditcard.csv depuis Kaggle "
            "(voir data/README.md) ou lancez avec --synthetic pour tester."
        )
    return pd.read_csv(path)


def make_synthetic(n: int = 20_000, fraud_rate: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Faux jeu au même format, pour tester le pipeline sans le vrai CSV."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    V = rng.normal(size=(n, 28))
    V[y == 1, :5] += rng.normal(2.0, 1.0, size=(y.sum(), 5))  # signal de fraude
    df = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 2 * SECONDS_PER_DAY, n)))
    df["Amount"] = rng.lognormal(3, 1.2, n)
    df["Class"] = y
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Transformations indépendantes du split (pas de fuite d'information)."""
    df = df.copy()
    df["log_amount"] = np.log1p(df["Amount"])
    df["hour"] = (df["Time"] % SECONDS_PER_DAY) / 3600.0
    # TODO (A) : EDA, doublons, éventuel encodage cyclique de l'heure
    return df.drop(columns=["Amount"])


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("Class", "Time")]


def make_splits(
    df: pd.DataFrame,
    strategy: str = "stratified",
    val_size: float = 0.15,
    calib_size: float = 0.15,
    test_size: float = 0.20,
    seed: int = 42,
) -> Splits:
    """Construit les splits.

    strategy = "stratified" : split aléatoire stratifié sur Class (référence i.i.d.).
    strategy = "temporal"   : entraînement/val/calib/test sur le jour 1,
                              jeu shifté = jour 2 (distribution shift naturel).
    Le StandardScaler est ajusté sur le train uniquement.
    """
    df = preprocess(df)
    cols = _feature_cols(df)

    shift_df = None
    if strategy == "temporal":
        day1 = df[df["Time"] < SECONDS_PER_DAY]
        shift_df = df[df["Time"] >= SECONDS_PER_DAY]
        df = day1
    elif strategy != "stratified":
        raise ValueError(f"strategy inconnue : {strategy}")

    X, y = df[cols].to_numpy(np.float32), df["Class"].to_numpy(np.int64)

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    rel = (val_size + calib_size) / (1 - test_size)
    X_train, X_hold, y_train, y_hold = train_test_split(
        X_tmp, y_tmp, test_size=rel, stratify=y_tmp, random_state=seed)
    X_val, X_calib, y_val, y_calib = train_test_split(
        X_hold, y_hold, test_size=calib_size / (val_size + calib_size),
        stratify=y_hold, random_state=seed)

    scaler = StandardScaler().fit(X_train)
    tr = lambda a: scaler.transform(a).astype(np.float32)  # noqa: E731

    splits = Splits(tr(X_train), y_train, tr(X_val), y_val, tr(X_calib), y_calib,
                    tr(X_test), y_test, cols)
    if shift_df is not None:
        splits.X_shift = tr(shift_df[cols].to_numpy(np.float32))
        splits.y_shift = shift_df["Class"].to_numpy(np.int64)
    return splits

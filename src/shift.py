"""Distribution shift synthétique.

Le shift naturel (jour 1 → jour 2) est géré dans data.make_splits(strategy="temporal").
Ici : perturbations contrôlées pour tracer métriques et incertitude en
fonction de l'intensité du shift.

Rôle : à attribuer (exigence OOD / shift du barème)
"""
from __future__ import annotations

import numpy as np


def gaussian_noise(X: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (X + rng.normal(0, sigma, X.shape)).astype(np.float32)


def feature_shift(X: np.ndarray, cols: list[int], delta: float) -> np.ndarray:
    """Translation de certaines features (ex. log_amount) de delta écarts-types."""
    Xs = X.copy()
    Xs[:, cols] += delta
    return Xs.astype(np.float32)


SHIFTS = {"gaussian_noise": gaussian_noise}

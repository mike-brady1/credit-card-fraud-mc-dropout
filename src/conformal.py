"""Prédiction conforme split, version Mondrian (conditionnelle à la classe).

Score de non-conformité : s(x, y) = 1 - p(y | x).
Mondrian : un quantile par classe → couverture garantie ≥ 1 - alpha pour
chaque classe, y compris la classe fraude (sinon la garantie marginale est
dominée par la classe majoritaire).

Rôle : à attribuer (bonus)
"""
from __future__ import annotations

import numpy as np


def _class_probs(p1: np.ndarray) -> np.ndarray:
    return np.stack([1 - p1, p1], axis=1)


def _quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def calibrate(p1_calib: np.ndarray, y_calib: np.ndarray, alpha: float = 0.1,
              mondrian: bool = True) -> np.ndarray:
    """Retourne les seuils q_y (shape [2])."""
    probs = _class_probs(p1_calib)
    scores = 1 - probs[np.arange(len(y_calib)), y_calib]
    if not mondrian:
        return np.full(2, _quantile(scores, alpha))
    return np.array([_quantile(scores[y_calib == k], alpha) for k in (0, 1)])


def predict_sets(p1: np.ndarray, qhat: np.ndarray) -> np.ndarray:
    """Ensembles de prédiction, matrice booléenne [N, 2] (colonne k = classe k incluse)."""
    return (1 - _class_probs(p1)) <= qhat[None, :]


def coverage_report(sets: np.ndarray, y: np.ndarray) -> dict:
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    out = {
        "coverage": float(covered.mean()),
        "avg_set_size": float(size.mean()),
        "frac_ambiguous": float((size == 2).mean()),  # {0,1} → cas ambigus
        "frac_empty": float((size == 0).mean()),
    }
    for k in (0, 1):
        m = y == k
        out[f"coverage_class{k}"] = float(covered[m].mean()) if m.any() else float("nan")
    return out

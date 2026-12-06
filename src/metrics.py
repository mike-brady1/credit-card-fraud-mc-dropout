"""Métriques prédictives et de calibration.

Avec ~0,17 % de fraudes, l'accuracy n'est pas informative : on rapporte
PR-AUC, ROC-AUC, Brier, NLL, ECE globale ET ECE par classe.

Rôle : A (métriques, calibration)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, recall_score, precision_score, roc_auc_score)

EPS = 1e-12


def nll(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15, strategy: str = "uniform") -> float:
    """Expected Calibration Error sur la probabilité de fraude.

    strategy="quantile" (bins à effectif égal) est plus fiable quand la
    plupart des p sont proches de 0, ce qui est le cas ici.
    """
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    total = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def classwise_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> dict:
    """ECE calculée séparément sur la proba de chaque classe."""
    return {"ece_class1": ece(y, p, n_bins), "ece_class0": ece(1 - y, 1 - p, n_bins)}


def reliability_curve(y, p, n_bins: int = 15):
    """Retourne (confiance moyenne, fréquence observée, effectif) par bin."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    conf, freq, count = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            conf.append(p[m].mean()); freq.append(y[m].mean()); count.append(m.sum())
    return np.array(conf), np.array(freq), np.array(count)


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    yhat = (p >= threshold).astype(int)
    out = {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "nll": nll(y, p),
        "ece": ece(y, p),
        "ece_quantile": ece(y, p, strategy="quantile"),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "accuracy": float((yhat == y).mean()),
    }
    out.update(classwise_ece(y, p))
    return out

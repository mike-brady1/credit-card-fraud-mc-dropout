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
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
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


def ece_top(y: np.ndarray, p: np.ndarray, top: float = 0.01, n_bins: int = 10) -> float:
    """ECE (bins à effectif égal) restreinte aux `top` % de scores les plus élevés.

    En binaire, l'ECE « par classe » est identique pour les deux classes : elle
    n'apporte rien. Ici, on mesure la calibration là où se prennent les
    décisions (scores élevés), au lieu de la noyer dans les ~99,8 % de
    transactions légitimes à p ≈ 0.
    """
    m = p >= np.quantile(p, 1 - top)
    return ece(y[m], p[m], n_bins, strategy="quantile")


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
    out["ece_top1pct"] = ece_top(y, p, 0.01)
    return out

"""Abstention sélective : on transmet à un analyste les cas les plus incertains.

Rôle : B (courbes de rejet)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def risk_coverage(y, p, uncertainty, threshold: float = 0.5, coverages=None) -> dict:
    """Pour chaque couverture c, garde les c % de cas les moins incertains.

    Retourne le taux d'erreur, la PR-AUC sur les cas gardés, et la part des
    fraudes envoyées à l'analyste (cas rejetés).
    """
    if coverages is None:  # taux de rejet de 0 à 10 % (zone utile en pratique)
        coverages = 1 - np.array([0, .001, .002, .005, .01, .02, .03, .05, .1])
    order = np.argsort(uncertainty)  # du plus sûr au plus incertain
    n, n_fraud = len(y), max(int(y.sum()), 1)
    out = {"coverage": [], "error": [], "pr_auc": [], "fraud_deferred": []}
    for c in coverages:
        k = max(int(round(c * n)), 1)
        keep, reject = order[:k], order[k:]
        yk, pk = y[keep], p[keep]
        out["coverage"].append(float(c))
        out["error"].append(float(((pk >= threshold).astype(int) != yk).mean()))
        out["pr_auc"].append(float(average_precision_score(yk, pk)) if yk.sum() > 0 else float("nan"))
        out["fraud_deferred"].append(float(y[reject].sum() / n_fraud))
    return out

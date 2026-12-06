"""Temperature scaling et diagrammes de fiabilité.

Rôle : A (calibration).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.special import expit  # noqa: E402

from .metrics import nll, reliability_curve  # noqa: E402
from .plots import COLORS  # noqa: E402


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Apprend T > 0 minimisant la NLL de sigmoid(logits / T) sur un jeu held-out.

    À ajuster sur le jeu de calibration (jamais sur le test).
    Pour MC Dropout : appliquer T aux logits de chaque passage.
    """
    def loss(log_t):
        return nll(y, expit(np.asarray(logits, dtype=np.float64) / np.exp(log_t)))

    res = minimize_scalar(loss, bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def plot_reliability(results: dict[str, tuple[np.ndarray, np.ndarray]], path: str,
                     n_bins: int = 8, top: float = 0.005,
                     title: str = "Diagramme de fiabilité") -> None:
    """results : {nom_méthode: (y, p)}.

    Bins à effectif égal sur les `top` % de scores les plus élevés : avec 0,17 %
    de fraudes, des bins uniformes sur [0, 1] ne contiennent presque rien entre
    0,1 et 0,9 et la courbe n'est que du bruit.
    """
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Calibration parfaite")
    for name, (y, p) in results.items():
        m = p >= np.quantile(p, 1 - top)
        yy, pp = y[m], p[m]
        order = np.argsort(pp)
        chunks = np.array_split(order, n_bins)
        conf = [pp[c].mean() for c in chunks]
        freq = [yy[c].mean() for c in chunks]
        ax.plot(conf, freq, "o-", label=name, color=COLORS.get(name))
    ax.set_xlabel("Probabilité de fraude prédite (moyenne du bin)")
    ax.set_ylabel("Fréquence de fraude observée")
    ax.set_title(f"{title}\n(top {100 * top:g} % des scores, {n_bins} bins à effectif égal)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

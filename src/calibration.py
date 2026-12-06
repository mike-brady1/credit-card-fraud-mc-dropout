"""Temperature scaling et diagrammes de fiabilité.

Rôle : A (calibration).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

from .metrics import nll, reliability_curve  # noqa: E402
from .plots import COLORS  # noqa: E402


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Apprend T > 0 minimisant la NLL de sigmoid(logits / T) sur un jeu held-out.

    À ajuster sur le jeu de calibration (jamais sur le test).
    Pour MC Dropout : appliquer T aux logits de chaque passage.
    """
    def loss(log_t):
        return nll(y, 1 / (1 + np.exp(-logits / np.exp(log_t))))

    res = minimize_scalar(loss, bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def plot_reliability(results: dict[str, tuple[np.ndarray, np.ndarray]], path: str,
                     n_bins: int = 15, title: str = "Diagramme de fiabilité") -> None:
    """results : {nom_méthode: (y, p)}."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Calibration parfaite")
    for name, (y, p) in results.items():
        conf, freq, _ = reliability_curve(y, p, n_bins)
        ax.plot(conf, freq, "o-", label=name, color=COLORS.get(name))
    ax.set_xlabel("Probabilité de fraude prédite")
    ax.set_ylabel("Fréquence de fraude observée")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

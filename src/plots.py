"""Figures du rapport (étapes 5 à 8) : incertitude, shift, rejet, cas ambigus.

Toutes les fonctions enregistrent un PNG et ne renvoient rien.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


COLORS = {"MLP": "#1f77b4", "MLP + TS": "#17becf", "MC Dropout": "#ff7f0e",
          "Deep Ensemble": "#2ca02c"}


def _c(name):
    return COLORS.get(name, None)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_risk_coverage(selective: dict, path: str) -> None:
    """Deux panneaux : erreur selon la couverture, et part des fraudes envoyées à l'analyste."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, r in selective.items():
        cov = np.array(r["coverage"])
        axes[0].plot(cov, r["pr_auc"], "o-", label=name, color=_c(name))
        axes[1].plot(1 - cov, r["fraud_deferred"], "o-", label=name, color=_c(name))
    axes[0].set(xlabel="Couverture (part des transactions décidées automatiquement)",
                ylabel="PR-AUC sur les cas conservés", title="Courbe de rejet")
    axes[1].set(xlabel="Part des transactions envoyées à l'analyste",
                ylabel="Part des fraudes envoyées à l'analyste",
                title="Fraudes captées par l'abstention")
    axes[1].plot([0, 0.5], [0, 0.5], "k--", lw=1, label="Rejet aléatoire")
    for ax in axes:
        ax.legend(); ax.grid(alpha=.3)
    _save(fig, path)


def plot_shift(shift_df: pd.DataFrame, path: str) -> None:
    """Métriques et incertitude moyenne en fonction de l'intensité du bruit."""
    df = shift_df[shift_df["shift"].str.startswith("noise=")].copy()
    df["sigma"] = df["shift"].str.replace("noise=", "").astype(float)
    cols = [("pr_auc", "PR-AUC"), ("ece", "ECE"), ("mean_entropy", "Entropie prédictive moyenne"),
            ("mean_mutual_info", "Information mutuelle moyenne (épistémique)")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (c, label) in zip(axes, cols):
        for name, g in df.groupby("method", sort=False):
            if c == "mean_mutual_info" and name == "MLP":
                continue  # un réseau déterministe n'a pas d'incertitude épistémique
            ax.plot(g["sigma"], g[c], "o-", label=name, color=_c(name))
        ax.set(xlabel="Écart-type du bruit gaussien σ", title=label); ax.grid(alpha=.3)
    axes[0].legend()
    _save(fig, path)


def plot_uncertainty_vs_error(y, p, unc, path: str, threshold: float = 0.5,
                              label: str = "Information mutuelle") -> None:
    """Distribution de l'incertitude pour les prédictions justes et fausses."""
    wrong = (p >= threshold).astype(int) != y
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.logspace(np.log10(max(unc.min(), 1e-8)), np.log10(unc.max() + 1e-12), 40)
    ax.hist(unc[~wrong], bins=bins, alpha=.6, density=True, label=f"Correctes (n={(~wrong).sum()})")
    ax.hist(unc[wrong], bins=bins, alpha=.6, density=True, label=f"Erreurs (n={wrong.sum()})")
    ax.set(xscale="log", xlabel=label, ylabel="Densité",
           title="L'incertitude signale-t-elle les erreurs ?")
    ax.legend()
    _save(fig, path)


def plot_ambiguous_cases(y, samples: np.ndarray, unc: np.ndarray, path: str, k: int = 8) -> None:
    """Boîtes à moustaches des T probabilités MC Dropout pour les k cas les plus incertains."""
    idx = np.argsort(unc)[-k:][::-1]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot([samples[:, i] for i in idx], showfliers=False)
    ax.set_xticks(range(1, k + 1), [f"#{i}\n{'fraude' if y[i] else 'légit.'}" for i in idx])
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set(ylabel="p(fraude) sur les passages MC", title=f"Les {k} transactions les plus ambiguës")
    _save(fig, path)

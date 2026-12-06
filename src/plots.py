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
    """Part des fraudes captées et taux d'erreur selon la part de cas envoyés à l'analyste."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, r in selective.items():
        rej = 1 - np.array(r["coverage"])
        m = rej > 0
        col = _c(name.split(" (")[0])
        ls = "--" if "entropie" in name else "-"
        axes[0].plot(100 * rej[m], 100 * np.array(r["fraud_deferred"])[m], "o", ls=ls, label=name, color=col)
        axes[1].plot(100 * rej, 100 * np.array(r["error"]), "o", ls=ls, label=name, color=col)
    axes[0].plot([0.1, 10], [0.1, 10], "k:", lw=1, label="Rejet aléatoire")
    axes[0].set(xscale="log", xlabel="Transactions envoyées à l'analyste (%)",
                ylabel="Fraudes envoyées à l'analyste (%)", title="Fraudes captées par l'abstention")
    axes[1].set(xlabel="Transactions envoyées à l'analyste (%)",
                ylabel="Taux d'erreur sur les cas décidés (%)", title="Erreur résiduelle (seuil 0,5)")
    for ax in axes:
        ax.legend(fontsize=8); ax.grid(alpha=.3)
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
    u = np.clip(unc, 1e-10, None)
    bins = np.logspace(np.log10(u.min()), np.log10(u.max()), 40)
    for mask, lab, col in [(~wrong, f"Correctes (n={(~wrong).sum()})", "#1f77b4"),
                           (wrong, f"Erreurs (n={wrong.sum()})", "#d62728")]:
        ax.hist(u[mask], bins=bins, weights=np.full(mask.sum(), 100 / max(mask.sum(), 1)),
                histtype="step", lw=2, label=lab, color=col)
    ax.set(xscale="log", xlabel=label, ylabel="% du groupe",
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

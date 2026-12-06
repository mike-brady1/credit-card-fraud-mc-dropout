"""All figures of the report, from results/results.json.   python plots.py --results results/results.json --out figures"""
import argparse, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = {"softmax": "#257de0", "mc_dropout": "#f47230", "ensemble": "#00b894"}
LS = {"softmax": "-", "mc_dropout": "--", "ensemble": "-."}
MK = {"softmax": "o", "mc_dropout": "s", "ensemble": "^"}
LAB = {"softmax": "MLP classique", "mc_dropout": "MC Dropout", "ensemble": "Deep Ensemble"}
M = ["softmax", "mc_dropout", "ensemble"]
GRAY, INK, INK2 = "#bdbdbd", "#191919", "#666666"
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
                     "axes.titlesize": 10, "axes.edgecolor": GRAY, "axes.grid": True, "grid.color": "#ececec",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2, "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2})


def save(fig, out, name):
    fig.savefig(os.path.join(out, name)); plt.close(fig)


def fig_reliability(R, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, suf, title in [(axes[0], "", "Avant temperature scaling"), (axes[1], "+TS", "Après temperature scaling")]:
        for m in M:
            r = R["perf"]["test_shift"][m + suf]["reliability"]
            e = r["ece_suspicious"]
            ax.plot(r["pred"], r["obs"], color=C[m], ls=LS[m], marker=MK[m], ms=5,
                    label=f"{LAB[m]} (écart moyen {100 * e:.1f} pts)")
        ax.plot([1e-3, 1], [1e-3, 1], color=INK2, lw=1, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(8e-4, 1.2); ax.set_ylim(8e-4, 1.2)
        ax.set_xlabel("Probabilité de fraude prédite (moyenne du bin)"); ax.set_title(title); ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("Taux de fraude observé")
    fig.suptitle("Fiabilité de p(fraude) sur le jour 2 (transactions avec p > 0,1 %, 10 bins de même effectif)", y=1.02)
    fig.tight_layout(); save(fig, out, "fig1_reliability.png")


def fig_uncertainty(R, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True)
    for ax, m in zip(axes, M):
        h = R["hist"][m + "+TS"]; e = np.array(h["edges"]); c = (e[:-1] + e[1:]) / 2; w = e[1] - e[0]
        for grp, col, lab in [("legit_correct", GRAY, "Légitimes bien classées"), ("fraud_correct", C[m], "Fraudes détectées"),
                              ("errors", INK, "Erreurs du modèle")]:
            v = np.array(h[grp], float); v = v / max(1, v.sum())
            ax.step(c, np.maximum(v, 1e-6), where="mid", color=col, lw=1.8 if grp != "legit_correct" else 2.5, label=lab)
        auc = R["uncertainty"][m + "+TS"]["entropy"]["auroc_error"]
        ax.set_yscale("log"); ax.set_ylim(1e-5, 1.5)
        ax.set_title(f"{LAB[m]} — erreurs repérées : AUROC {100 * auc:.1f} %")
        ax.set_xlabel("Entropie prédictive (nats)")
    axes[0].set_ylabel("Part du groupe (échelle log)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); save(fig, out, "fig2_uncertainty_hist.png")


def fig_abstention(R, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for m in M:
        name = m + "+TS"
        for ax, key, ttl in [(axes[0], "missed_frauds_left", "Fraudes encore manquées"), (axes[1], "errors_left", "Erreurs restantes (fraudes manquées + fausses alertes)")]:
            rows = R["abstention"][name]["entropy"]
            ax.plot([100 * r["budget"] for r in rows], [r[key] for r in rows], color=C[m], ls=LS[m], marker=MK[m], ms=5, label=f"{LAB[m]} (entropie)")
            if "mutual_info" in R["abstention"][name]:
                rows = R["abstention"][name]["mutual_info"]
                ax.plot([100 * r["budget"] for r in rows], [r[key] for r in rows], color=C[m], ls=":", lw=1.3, label=f"{LAB[m]} (info. mutuelle)")
            ax.set_title(ttl); ax.set_xlabel("Transactions envoyées à un analyste (% du jour 2)"); ax.set_xscale("symlog", linthresh=0.1)
            ax.set_xticks([0, 0.1, 0.25, 0.5, 1, 2, 5], ["0", "0,1", "0,25", "0,5", "1", "2", "5"]); ax.set_ylim(0, None)
    axes[0].set_ylabel("Nombre (sur 211 fraudes)"); axes[1].legend(fontsize=6.5)
    fig.suptitle("Abstention : renvoyer les cas les plus incertains vers un analyste humain (jour 2, 140 021 transactions)", y=1.02)
    fig.tight_layout(); save(fig, out, "fig3_abstention.png")


def fig_shift(R, out):
    sev = [r["severity"] for r in R["shift"]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    for m in M:
        name = m + "+TS"
        axes[0].plot(sev, [100 * r[name]["auprc"] for r in R["shift"]], color=C[m], ls=LS[m], marker=MK[m], ms=5, label=LAB[m] + " + TS")
        axes[1].plot(sev, [r[name]["mean_entropy"] for r in R["shift"]], color=C[m], ls=LS[m], marker=MK[m], ms=5)
        axes[2].plot(sev, [100 * r[name]["cov_fraud"] for r in R["shift"]], color=C[m], ls=LS[m], marker=MK[m], ms=5)
    axes[2].axhline(95, color=INK2, lw=1, ls=":")
    axes[0].set_title("AUPRC (%)"); axes[1].set_title("Entropie moyenne (nats)"); axes[2].set_title("Couverture conforme des fraudes (%)")
    for ax in axes: ax.set_xlabel("Bruit gaussien σ = 0,25 × sévérité")
    axes[0].legend(fontsize=7)
    fig.suptitle("Distribution shift : jour 2 (shift temporel) + bruit croissant sur les variables", y=1.03)
    fig.tight_layout(); save(fig, out, "fig4_shift.png")


def fig_conformal(R, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]; x = 0; ticks, labs = [], []
    for kind, kl in [("marginal", "Marginal"), ("mondrian", "Par classe")]:
        for split, sl in [("test_id", "jour 1"), ("test_shift", "jour 2")]:
            for k, m in enumerate(M):
                r = R["conformal"][m + "+TS"][kind][split]
                ax.plot(x + (k - 1) * 0.22, 100 * r["coverage_fraud"], ls="none", marker=MK[m], ms=8, color=C[m], label=LAB[m] if x == 0 else None)
                ax.plot(x + (k - 1) * 0.22, 100 * r["coverage_legit"], ls="none", marker=MK[m], ms=8, mfc="white", color=C[m])
            ticks.append(x); labs.append(f"{kl}\n{sl}"); x += 1
    ax.axhline(95, color=INK2, lw=1, ls=":"); ax.set_xticks(ticks, labs); ax.set_ylim(0, 103)
    ax.set_ylabel("Couverture (%)"); ax.set_title("Couverture : fraudes (plein) vs légitimes (creux), cible 95 %")
    ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    names = [m + "+TS" for m in M]; x = np.arange(3); w = 0.38
    for j, (kind, kl, al) in enumerate([("marginal", "Marginal (aucun cas ambigu)", 0.45), ("mondrian", "Par classe", 1.0)]):
        v = [100 * R["conformal"][n][kind]["test_shift"]["frac_ambiguous"] for n in names]
        ax.bar(x + (j - 0.5) * w, v, width=w * 0.92, color=[C[m] for m in M], alpha=al, label=kl)
        for xi, vi in zip(x + (j - 0.5) * w, v):
            ax.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [LAB[m] for m in M]); ax.set_ylabel("% de transactions"); ax.grid(axis="x", visible=False)
    ax.set_title("Ensembles {légitime, fraude} = cas ambigus (jour 2)"); ax.legend(fontsize=7)
    fig.tight_layout(); save(fig, out, "fig5_conformal.png")


def fig_cost(R, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]; names = [(m, s) for m in M for s in ["", "+TS"]]
    for i, (m, s) in enumerate(names):
        r = R["perf"]["test_shift"][m + s]; lo, hi = r["bayes_cost_ci"]
        ax.errorbar(i, r["bayes_cost"] / 1000, yerr=[[(r["bayes_cost"] - lo) / 1000], [(hi - r["bayes_cost"]) / 1000]],
                    fmt=MK[m], ms=8, color=C[m], mfc=C[m] if s else "white", capsize=4)
        ax.text(i + 0.12, r["bayes_cost"] / 1000, f"{r['bayes_cost'] / 1000:.1f}", fontsize=7, va="center")
    ax.set_xticks(range(len(names)), [f"{LAB[m].split()[0]}{chr(10)}{'+ TS' if s else 'brut'}" for m, s in names], fontsize=8)
    ax.set_ylabel("Coût total (k€), IC 95 % bootstrap"); ax.set_title("Coût de la décision bayésienne (jour 2)"); ax.grid(axis="x", visible=False)
    ax = axes[1]; rows = R["mc_T"]; T = [r["T"] for r in rows]
    ax.plot(T, [100 * r["auprc"] for r in rows], color=C["mc_dropout"], marker="s", ms=5)
    ax.set_xscale("log"); ax.set_xticks(T, [str(t) for t in T]); ax.minorticks_off()
    ax.set_xlabel("Nombre de passes T"); ax.set_ylabel("AUPRC (%)"); ax.set_title("MC Dropout + TS : effet de T (jour 2)")
    fig.tight_layout(); save(fig, out, "fig6_cost_T.png")


def main():
    a = argparse.ArgumentParser(); a.add_argument("--results", default="results/results.json"); a.add_argument("--out", default="figures")
    A = a.parse_args(); os.makedirs(A.out, exist_ok=True); R = json.load(open(A.results))
    for f in [fig_reliability, fig_uncertainty, fig_abstention, fig_shift, fig_conformal, fig_cost]:
        f(R, A.out)
    print("figures written to", A.out)


if __name__ == "__main__":
    main()

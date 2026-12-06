"""Pipeline complet : données → modèles → incertitude → calibration → shift → conforme.

Usage :
    python scripts/run_experiment.py --config configs/default.yaml
    python scripts/run_experiment.py --synthetic --fast     # test rapide sans le CSV
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import calibration, conformal, data, metrics, plots, selective, shift  # noqa: E402
from src.train import train_ensemble, train_mlp  # noqa: E402
from src.uncertainty import (predict_deterministic, predict_ensemble,  # noqa: E402
                                  predict_mc_dropout)
from src.utils import load_config, set_seed, timer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--synthetic", action="store_true", help="données synthétiques (test)")
    ap.add_argument("--fast", action="store_true", help="peu d'époques / passages (test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.fast:
        cfg["train"]["epochs"], cfg["uncertainty"]["mc_samples"] = 10, 10
        cfg["uncertainty"]["ensemble_members"] = min(cfg["uncertainty"]["ensemble_members"], 2)
    set_seed(cfg["seed"])
    out = Path(cfg["output_dir"]); (out / "figures").mkdir(parents=True, exist_ok=True)
    thr = cfg["evaluation"]["threshold"]

    # 1. Données -----------------------------------------------------------
    df = data.make_synthetic() if args.synthetic else data.load_raw(cfg["data"]["path"])
    d = cfg["data"]
    s = data.make_splits(df, d["split"], d["val_size"], d["calib_size"], d["test_size"], cfg["seed"])
    print(f"Train {len(s.y_train)} (fraudes {s.y_train.mean():.3%}) | test {len(s.y_test)}")

    train_kw = dict(X_train=s.X_train, y_train=s.y_train, X_val=s.X_val, y_val=s.y_val,
                    hidden=cfg["model"]["hidden"], dropout=cfg["model"]["dropout"],
                    **cfg["train"])

    # 2. Entraînement (coût mesuré) ----------------------------------------
    cost: dict[str, float] = {}
    print("Entraînement MLP…")
    with timer(cost, "train_mlp"):
        mlp = train_mlp(**train_kw)
    members = []
    M = cfg["uncertainty"]["ensemble_members"]
    if M > 0:
        print(f"Entraînement Deep Ensemble ({M} membres)…")
        with timer(cost, "train_ensemble"):
            members = train_ensemble(M, cfg["seed"], **{**train_kw, "verbose": False})

    # 3. Temperature scaling (sur le jeu de calibration) -------------------
    T = calibration.fit_temperature(predict_deterministic(mlp, s.X_calib)["logits"], s.y_calib)
    print(f"Température apprise : T = {T:.3f}")

    T_mc = cfg["uncertainty"]["mc_samples"]
    predictors = {
        "MLP": lambda X, t=1.0: predict_deterministic(mlp, X, t),
        "MC Dropout": lambda X, t=1.0: predict_mc_dropout(mlp, X, T_mc, t),
    }
    if members:
        predictors["Deep Ensemble"] = lambda X, t=1.0: predict_ensemble(members, X, t)
    # TODO (A/C) : apprendre une température propre à MC Dropout / ensemble

    # 4. Évaluation sur le test --------------------------------------------
    rows, rel, preds = [], {}, {}
    for name, f in predictors.items():
        with timer(cost, f"infer_{name}"):
            r = f(s.X_test)
        preds[name] = r
        rows.append({"method": name, **metrics.evaluate(s.y_test, r["proba"], thr)})
        rel[name] = (s.y_test, r["proba"])
    r_ts = predictors["MLP"](s.X_test, T)
    rows.append({"method": "MLP + TS", **metrics.evaluate(s.y_test, r_ts["proba"], thr)})
    rel["MLP + TS"] = (s.y_test, r_ts["proba"])

    res = pd.DataFrame(rows).set_index("method")
    print("\n=== Test (i.i.d.) ===\n", res.round(4).to_string())
    res.to_csv(out / "metrics_test.csv")
    calibration.plot_reliability(rel, out / "figures" / "reliability_test.png")

    # 5. Distribution shift ------------------------------------------------
    shift_rows = []
    for sigma in cfg["evaluation"]["noise_levels"]:
        Xn = shift.gaussian_noise(s.X_test, sigma, cfg["seed"])
        for name, f in predictors.items():
            r = f(Xn)
            shift_rows.append({"shift": f"noise={sigma}", "method": name,
                               "mean_entropy": float(r["entropy"].mean()),
                               "mean_mutual_info": float(r.get("mutual_info", np.zeros(1)).mean()),
                               **metrics.evaluate(s.y_test, r["proba"], thr)})
    if s.X_shift is not None:
        for name, f in predictors.items():
            r = f(s.X_shift)
            shift_rows.append({"shift": "temporal_day2", "method": name,
                               "mean_entropy": float(r["entropy"].mean()),
                               "mean_mutual_info": float(r.get("mutual_info", np.zeros(1)).mean()),
                               **metrics.evaluate(s.y_shift, r["proba"], thr)})
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(out / "metrics_shift.csv", index=False)
    plots.plot_shift(shift_df, out / "figures" / "shift_noise.png")
    if s.X_shift is not None:
        print("\n=== Shift temporel (jour 2) ===\n",
              shift_df[shift_df["shift"] == "temporal_day2"].set_index("method")
              [["pr_auc", "brier", "nll", "ece_top1pct", "mean_entropy", "mean_mutual_info"]].round(4).to_string())

    # 6. Abstention sélective ---------------------------------------------
    sel = {}
    for name, r in preds.items():
        if "mutual_info" in r:
            sel[f"{name} (info. mutuelle)"] = selective.risk_coverage(s.y_test, r["proba"], r["mutual_info"], thr)
            sel[f"{name} (entropie)"] = selective.risk_coverage(s.y_test, r["proba"], r["entropy"], thr)
        else:
            sel[f"{name} (entropie)"] = selective.risk_coverage(s.y_test, r["proba"], r["entropy"], thr)
    print("\n=== Fraudes envoyées à l'analyste selon le % de transactions rejetées ===")
    print(pd.DataFrame({k: dict(zip([f"{100 * (1 - c):.1f}%" for c in v["coverage"]], v["fraud_deferred"]))
                        for k, v in sel.items()}).T.round(3).to_string())
    plots.plot_risk_coverage(sel, out / "figures" / "risk_coverage.png")
    mc = preds["MC Dropout"]
    plots.plot_uncertainty_vs_error(s.y_test, mc["proba"], mc["mutual_info"],
                                    out / "figures" / "mi_errors_vs_correct.png", thr)
    plots.plot_ambiguous_cases(s.y_test, mc["samples"], mc["mutual_info"],
                               out / "figures" / "ambiguous_cases.png")

    # 7. Prédiction conforme Mondrian -------------------------------------
    alpha = cfg["evaluation"]["conformal_alpha"]
    conf = {}
    for name, f in predictors.items():
        q = conformal.calibrate(f(s.X_calib)["proba"], s.y_calib, alpha, mondrian=True)
        conf[name] = conformal.coverage_report(conformal.predict_sets(preds[name]["proba"], q), s.y_test)
    print("\n=== Conforme (alpha={}) ===\n".format(alpha), pd.DataFrame(conf).T.round(4).to_string())

    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"temperature": T, "cost_seconds": cost, "selective": sel, "conformal": conf}, fh, indent=2)
    print("\nCoût (s) :", {k: round(v, 2) for k, v in cost.items()})
    print(f"Résultats écrits dans {out}/")


if __name__ == "__main__":
    main()

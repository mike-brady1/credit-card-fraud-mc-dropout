"""Sujet 4 — fraud detection with uncertainty: classical MLP vs MC Dropout vs Deep Ensemble.

    python run_experiments.py                      # full run (CPU, ~10-15 min)
    python run_experiments.py --quick              # smoke test

Writes results/results.json (all numbers + data for the figures).
"""
import argparse, json, os, platform, time

import numpy as np
import sklearn
import torch

from src import uncertainty as U
from src.data import add_noise, load_raw, make_splits
from src.models import n_params
from src.train import train_model


def args_():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data/creditcard.csv")
    a.add_argument("--out", default="results")
    a.add_argument("--members", type=int, default=5)
    a.add_argument("--T", type=int, default=50)
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--dropout", type=float, default=0.2)
    a.add_argument("--alpha", type=float, default=0.05)
    a.add_argument("--boot", type=int, default=500, help="bootstrap resamples for confidence intervals")
    a.add_argument("--seed", type=int, default=0, help="graine des initialisations, des masques MC et du bootstrap")
    a.add_argument("--split_seed", type=int, default=0, help="graine du découpage (fixe pour comparer des graines d'entraînement)")
    a.add_argument("--quick", action="store_true")
    return a.parse_args()


def boot_ci(p, y, amount, B, seed=0):
    """95 % percentile bootstrap intervals for AUPRC, Bayes cost and the calibration gap on suspicious transactions."""
    rng = np.random.default_rng(seed); n = len(y); ap, cost, gap = [], [], []
    from sklearn.metrics import average_precision_score
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        ap.append(average_precision_score(y[i], p[i])); cost.append(U.bayes_cost(p[i], y[i], amount[i])["bayes_cost"])
        g = U.reliability_fraud(p[i], y[i])["ece_suspicious"]
        if g is not None:
            gap.append(g)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"auprc_ci": q(ap), "bayes_cost_ci": q(cost), "ece_suspicious_ci": q(gap)}


def main():
    A = args_()
    if A.quick:
        A.members, A.T, A.epochs, A.boot = 2, 5, 2, 20
    os.makedirs(A.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    T0 = time.time(); log = lambda *s: print(*s, flush=True)
    R = {"config": vars(A).copy(), "env": {"python": platform.python_version(), "torch": torch.__version__,
                                           "numpy": np.__version__, "sklearn": sklearn.__version__, "device": "cpu"}}
    D = make_splits(load_raw(A.data), seed=A.split_seed)
    R["data"] = {k: {"n": len(v[1]), "frauds": int(v[1].sum()), "fraud_rate": float(v[1].mean())} for k, v in D.items()}
    log("data:", R["data"])
    Xtr, ytr, _ = D["train"]; Xva, yva, _ = D["val"]

    # ---------------- training
    models, times, eps = [], [], []
    for m in range(A.members):
        model, t, ep = train_model(Xtr, ytr, Xva, yva, seed=10 * A.seed + m, epochs=A.epochs, p=A.dropout, log=log)
        models.append(model); times.append(t); eps.append(ep)
    base = models[0]
    R["cost"] = {"n_params": n_params(base), "train_time_s": times, "epochs_run": eps}

    # ---------------- predictions (logit samples)
    def pred_all(X):
        o, t = {}, {}
        o["softmax"], t["softmax"] = U.predict_det(base, X)
        o["mc_dropout"], t["mc_dropout"] = U.predict_mc(base, X, T=A.T, seed=123 + A.seed)
        o["ensemble"], t["ensemble"] = U.predict_ens(models, X)
        return o, t
    L, tm = {}, {}
    for split in ["val", "conf", "test_id", "test_shift"]:
        L[split], tm[split] = pred_all(D[split][0])
    n_sh = len(D["test_shift"][1])
    R["cost"]["inference_ms_per_1000"] = {k: 1e6 * v / n_sh for k, v in tm["test_shift"].items()}
    METHODS = ["softmax", "mc_dropout", "ensemble"]
    taus = {m: U.fit_temperature(L["val"][m], yva) for m in METHODS}
    R["temperature"] = taus; log("temperatures:", taus)
    variants = [(m + s, m, taus[m] if s else 1.0) for m in METHODS for s in ["", "+TS"]]

    # ---------------- performance, calibration, cost (ID and temporal shift)
    R["perf"], P = {}, {}
    for split in ["test_id", "test_shift", "conf"]:
        X, y, amt = D[split]
        R["perf"][split] = {}
        for name, m, tau in variants:
            ps, p = U.predictive(L[split][m], tau); P[(name, split)] = (ps, p)
            if split == "conf":
                continue
            r = U.metrics(p, y, amt)
            if split == "test_shift":
                r.update(boot_ci(p, y, amt, A.boot))
            R["perf"][split][name] = r
            log(f"{split:10s} {name:15s} AUPRC {r['auprc']:.4f}  ROC {r['roc_auc']:.4f}  ECE {r['ece']:.5f}  "
                f"Brier {r['brier']:.5f}  cost {r['bayes_cost']:.0f}")

    # ---------------- calibration gap on the same transactions for every method
    # (the default gap uses p > 0.1 % of each method, i.e. a different subset per method)
    y, amt = D["test_shift"][1], D["test_shift"][2]
    common = np.zeros(len(y), bool)
    for name, _, _ in variants:
        common |= P[(name, "test_shift")][1] > 1e-3
    R["calibration_common"] = {"n": int(common.sum()), "frauds": int(y[common].sum())}
    for name, _, _ in variants:
        p = P[(name, "test_shift")][1]
        R["calibration_common"][name] = U.reliability_fraud(p, y, mask=common)["ece_suspicious"]
    log("calibration gap, common subset:", R["calibration_common"])

    # ---------------- uncertainty on ambiguous cases (temporal test)
    y, amt = D["test_shift"][1], D["test_shift"][2]
    R["uncertainty"], R["abstention"], R["hist"] = {}, {}, {}
    for name in ["softmax+TS", "mc_dropout+TS", "ensemble+TS"]:
        ps, p = P[(name, "test_shift")]; u = U.uncertainty(ps, p)
        err = (p >= 0.5) != (y == 1)
        R["uncertainty"][name] = {
            sc: {"auroc_error": U.detection_of_errors(u[sc], p, y),
                 "mean_correct": float(u[sc][~err].mean()), "mean_error": float(u[sc][err].mean()),
                 "mean_legit": float(u[sc][y == 0].mean()), "mean_fraud": float(u[sc][y == 1].mean())}
            for sc in ["entropy", "mutual_info", "std"] if not (name.startswith("softmax") and sc != "entropy")}
        R["abstention"][name] = {sc: U.abstention(p, y, u[sc]) for sc in R["uncertainty"][name]}
        bins = np.linspace(0, np.log(2), 31)
        R["hist"][name] = {grp: np.histogram(u["entropy"][msk], bins=bins)[0].tolist()
                           for grp, msk in [("legit_correct", (y == 0) & ~err), ("fraud_correct", (y == 1) & ~err),
                                            ("errors", err)]}
        R["hist"][name]["edges"] = bins.tolist()

    # ---------------- MC Dropout: effect of T
    R["mc_T"] = []
    t1 = tm["test_shift"]["mc_dropout"] / A.T  # measured time of one stochastic pass
    for T in [t for t in [1, 2, 5, 10, 20, 30, 50] if t <= A.T]:
        _, p = U.predictive(L["test_shift"]["mc_dropout"][:T], taus["mc_dropout"])
        r = U.metrics(p, y, amt)
        R["mc_T"].append({"T": T, "auprc": r["auprc"], "ece": r["ece"], "brier": r["brier"],
                          "bayes_cost": r["bayes_cost"], "approx_inference_s": T * t1})

    # ---------------- conformal prediction (calibrated on day-1 'conf', LAC score)
    R["conformal"] = {}
    ycf = D["conf"][1]
    for name in ["softmax+TS", "mc_dropout+TS", "ensemble+TS"]:
        R["conformal"][name] = {}
        for kind in ["marginal", "mondrian"]:
            q = U.conformal_calibrate(P[(name, "conf")][1], ycf, A.alpha, mondrian=(kind == "mondrian"))
            R["conformal"][name][kind] = {"q": q, **{s: U.conformal_eval(P[(name, s)][1], D[s][1], q)
                                                    for s in ["test_id", "test_shift"]}}
            r = R["conformal"][name][kind]
            log(f"conformal {name:14s} {kind:8s} ID cov {r['test_id']['coverage']:.3f} (fraud {r['test_id']['coverage_fraud']:.3f})"
                f" | day2 cov {r['test_shift']['coverage']:.3f} (fraud {r['test_shift']['coverage_fraud']:.3f}) ambiguous {r['test_shift']['frac_ambiguous']:.4f}")

    # coverage as a function of alpha
    R["conformal_alpha"] = []
    for a_ in [0.2, 0.1, 0.05, 0.02]:
        row = {"alpha": a_}
        for name in ["softmax+TS", "ensemble+TS"]:
            for kind in ["marginal", "mondrian"]:
                q = U.conformal_calibrate(P[(name, "conf")][1], ycf, a_, mondrian=(kind == "mondrian"))
                row[f"{name}|{kind}"] = {s: U.conformal_eval(P[(name, s)][1], D[s][1], q) for s in ["test_id", "test_shift"]}
        R["conformal_alpha"].append(row)

    # ---------------- covariate shift: Gaussian noise on day 2
    R["shift"] = []
    q_m = {n: R["conformal"][n]["mondrian"]["q"] for n in R["conformal"]}
    for sev in [0, 1, 2, 3, 4, 5]:
        Xs = add_noise(D["test_shift"][0], sev, seed=sev) if sev else D["test_shift"][0]
        Ls, _ = pred_all(Xs); row = {"severity": sev}
        for name, m, tau in variants:
            if not name.endswith("+TS") and name != "softmax":
                continue
            ps, p = U.predictive(Ls[m], tau); r = U.metrics(p, y, amt); u = U.uncertainty(ps, p)
            row[name] = {k: r[k] for k in ["auprc", "roc_auc", "ece", "brier", "nll", "bayes_cost", "mean_p"]}
            row[name]["mean_entropy"] = float(u["entropy"].mean()); row[name]["mean_mi"] = float(u["mutual_info"].mean())
            row[name]["ece_suspicious"] = r["reliability"]["ece_suspicious"]
            if name in q_m:
                ev = U.conformal_eval(p, y, q_m[name])
                row[name].update({"cov_legit": ev["coverage_legit"], "cov_fraud": ev["coverage_fraud"],
                                  "frac_ambiguous": ev["frac_ambiguous"]})
        R["shift"].append(row)
        log(f"noise s{sev}: AUPRC sm {row['softmax']['auprc']:.3f} mc {row['mc_dropout+TS']['auprc']:.3f} "
            f"ens {row['ensemble+TS']['auprc']:.3f} | fraud cov ens {row['ensemble+TS']['cov_fraud']:.3f}")

    R["total_runtime_s"] = time.time() - T0
    json.dump(R, open(os.path.join(A.out, "results.json"), "w"))
    log(f"saved {A.out}/results.json ({R['total_runtime_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()

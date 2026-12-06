"""Variabilité d'entraînement et taux de dropout (même découpage que l'expérience principale).

    python run_ablations.py                 # ≈ 4 x 6 min sur CPU -> results/ablations/*/results.json + summary.json
    python run_ablations.py --quick --out /tmp/abl

Exécutions : graines d'entraînement 1 et 2 (dropout 0,2) et dropout 0,1 et 0,3 (graine 0).
L'expérience principale (graine 0, dropout 0,2) est lue dans results/results.json.
"""
import argparse, json, os, subprocess, sys

import numpy as np

RUNS = {"seed1": ["--seed", "1"], "seed2": ["--seed", "2"], "dropout0.1": ["--dropout", "0.1"], "dropout0.3": ["--dropout", "0.3"]}
METHODS = ["softmax", "softmax+TS", "mc_dropout", "mc_dropout+TS", "ensemble", "ensemble+TS"]


def row(R):
    out = {}
    for m in METHODS:
        r = R["perf"]["test_shift"][m]
        out[m] = {"auprc": r["auprc"], "roc_auc": r["roc_auc"], "nll": r["nll"], "brier": r["brier"],
                  "ece_suspicious": r["reliability"]["ece_suspicious"]}
    for m in ["softmax+TS", "mc_dropout+TS", "ensemble+TS"]:
        u = R["uncertainty"][m]
        out[m]["auroc_error_entropy"] = u["entropy"]["auroc_error"]
        if "mutual_info" in u:
            out[m]["auroc_error_mi"] = u["mutual_info"]["auroc_error"]
        out[m]["cov_fraud_mondrian"] = R["conformal"][m]["mondrian"]["test_shift"]["coverage_fraud"]
    out["temperature"] = R["temperature"]
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data/creditcard.csv")
    a.add_argument("--main", default="results/results.json")
    a.add_argument("--out", default="results/ablations")
    a.add_argument("--quick", action="store_true")
    A = a.parse_args()
    rows = {}
    if os.path.exists(A.main):
        rows["seed0_dropout0.2"] = row(json.load(open(A.main)))
    for name, extra in RUNS.items():
        out = os.path.join(A.out, name); f = os.path.join(out, "results.json")
        if not os.path.exists(f):
            cmd = [sys.executable, "run_experiments.py", "--data", A.data, "--out", out, "--boot", "100", *extra]
            if A.quick:
                cmd.append("--quick")
            print(">>", " ".join(cmd), flush=True); subprocess.run(cmd, check=True)
        rows[name] = row(json.load(open(f)))
    seeds = [k for k in ["seed0_dropout0.2", "seed1", "seed2"] if k in rows]
    agg = {}
    for m in METHODS:
        agg[m] = {}
        for k in rows[seeds[0]][m]:
            v = np.array([rows[s][m][k] for s in seeds], float)
            agg[m][k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    json.dump({"runs": rows, "seeds_used": seeds, "seed_mean_std": agg}, open(os.path.join(A.out, "summary.json"), "w"), indent=1)
    print(f"saved {A.out}/summary.json")
    for m in METHODS:
        s = agg[m]
        print(f"{m:15s} AUPRC {100*s['auprc']['mean']:.1f} ± {100*s['auprc']['std']:.1f}   "
              f"écart calib. {100*s['ece_suspicious']['mean']:.2f} ± {100*s['ece_suspicious']['std']:.2f} pts")
    for k in ["dropout0.1", "seed0_dropout0.2", "dropout0.3"]:
        if k in rows:
            r = rows[k]
            print(f"{k:18s} AUPRC MLP {100*r['softmax']['auprc']:.1f}  MC {100*r['mc_dropout']['auprc']:.1f}  "
                  f"NLL MC {1e3*r['mc_dropout']['nll']:.2f}e-3  écart calib. MC {100*r['mc_dropout']['ece_suspicious']:.2f} pts  "
                  f"AUROC erreurs (MI) {100*r['mc_dropout+TS']['auroc_error_mi']:.1f}")


if __name__ == "__main__":
    main()

"""Predictors (deterministic / MC Dropout / Deep Ensemble), uncertainty, metrics, calibration, conformal sets.

Every predictor returns logit samples L of shape (S, N); the predictive probability of fraud is
    p(y=1 | x, D) = (1/S) sum_s sigmoid(L_s / tau).
"""
import time

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-12


# ---------------------------------------------------------------- predictors
@torch.no_grad()
def _logits(model, X):
    return model(torch.from_numpy(X)).numpy()


def predict_det(model, X):
    model.eval(); t = time.time()
    return _logits(model, X)[None], time.time() - t


def predict_mc(model, X, T=50, seed=123):
    model.train()  # dropout active (no BatchNorm in this model)
    torch.manual_seed(seed); t = time.time()
    out = np.stack([_logits(model, X) for _ in range(T)])
    model.eval()
    return out, time.time() - t


def predict_ens(models, X):
    t = time.time()
    out = np.stack([(m.eval(), _logits(m, X))[1] for m in models])
    return out, time.time() - t


def predictive(L, tau=1.0):
    ps = expit(np.asarray(L, dtype=np.float64) / tau)
    return ps, ps.mean(0)


def h2(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def uncertainty(ps, p):
    """total entropy, aleatoric (expected entropy), epistemic (mutual information), std of p_s."""
    H = h2(p); A = h2(ps).mean(0)
    return {"entropy": H, "aleatoric": A, "mutual_info": np.maximum(H - A, 0), "std": ps.std(0)}


# ---------------------------------------------------------------- temperature scaling
def fit_temperature(L, y):
    def nll(lt):
        _, p = predictive(L, float(np.exp(lt)))
        return -np.mean(y * np.log(p + EPS) + (1 - y) * np.log(1 - p + EPS))
    r = minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


# ---------------------------------------------------------------- metrics
def ece_binary(p, y, n_bins=15):
    """Standard top-label ECE (equal-width bins on max(p, 1-p))."""
    conf = np.maximum(p, 1 - p); pred = (p >= 0.5).astype(float); acc = (pred == y)
    edges = np.linspace(0.5, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def reliability_fraud(p, y, n_bins=10, min_p=1e-3, mask=None):
    """Reliability of p(fraud) on the transactions the model finds suspicious: equal-mass bins over p > 0.001.
    mask: optional boolean array to evaluate every method on the same transactions."""
    m = (p > min_p) if mask is None else mask
    if m.sum() < n_bins:
        return {"pred": [], "obs": [], "n": [], "ece_suspicious": None}
    q = np.quantile(p[m], np.linspace(0, 1, n_bins + 1)); q[0] -= 1e-9
    pred, obs, n = [], [], []
    for lo, hi in zip(q[:-1], q[1:]):
        b = m & (p > lo) & (p <= hi)
        if b.any():
            pred.append(float(p[b].mean())); obs.append(float(y[b].mean())); n.append(int(b.sum()))
    w = np.array(n) / sum(n)
    return {"pred": pred, "obs": obs, "n": n,
            "ece_suspicious": float(np.sum(w * np.abs(np.array(pred) - np.array(obs))))}


def metrics(p, y, amount):
    yhat = (p >= 0.5)
    tp, fp, fn = int((yhat & (y == 1)).sum()), int((yhat & (y == 0)).sum()), int((~yhat & (y == 1)).sum())
    return {
        "auprc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
        "nll": float(-np.mean(y * np.log(p + EPS) + (1 - y) * np.log(1 - p + EPS))),
        "ece": ece_binary(p, y),
        "mean_p": float(p.mean()), "fraud_rate": float(y.mean()),
        "precision@0.5": tp / max(1, tp + fp), "recall@0.5": tp / max(1, tp + fn), "tp": tp, "fp": fp, "fn": fn,
        **bayes_cost(p, y, amount),
        "reliability": reliability_fraud(p, y),
    }


def bayes_cost(p, y, amount, c_review=5.0):
    """Bayes decision: block/review a transaction iff p * amount > (1 - p) * c_review.
    Cost = amount of every missed fraud + c_review per alert on a legitimate transaction."""
    flag = p * amount > (1 - p) * c_review
    missed = (~flag) & (y == 1); false_alarm = flag & (y == 0)
    return {"bayes_cost": float(amount[missed].sum() + c_review * false_alarm.sum()),
            "bayes_missed_frauds": int(missed.sum()), "bayes_false_alarms": int(false_alarm.sum()),
            "bayes_missed_amount": float(amount[missed].sum())}


def abstention(p, y, unc, budgets=(0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05)):
    """Send the `budget` fraction most uncertain transactions to a human analyst (assumed right).
    Remaining errors are counted at threshold 0.5 on the rest."""
    order = np.argsort(-unc); err = ((p >= 0.5) != (y == 1)); n = len(y)
    out = []
    for b in budgets:
        k = int(round(b * n)); keep = np.ones(n, bool); keep[order[:k]] = False
        out.append({"budget": b, "n_review": k, "errors_left": int(err[keep].sum()),
                    "missed_frauds_left": int((err & (y == 1) & keep).sum()),
                    "frauds_in_review": int(((y == 1) & ~keep).sum())})
    return out


def detection_of_errors(unc, p, y):
    """AUROC of the uncertainty score for flagging the model's own errors (threshold 0.5)."""
    err = ((p >= 0.5) != (y == 1)).astype(int)
    return float(roc_auc_score(err, unc)) if 0 < err.sum() < len(err) else None


# ---------------------------------------------------------------- conformal prediction (binary)
def _qhat(s, alpha):
    n = len(s); level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def conformal_calibrate(p, y, alpha, mondrian=False):
    """LAC score s(x, y) = 1 - p(y | x). Marginal: one threshold. Mondrian: one threshold per class."""
    s = np.where(y == 1, 1 - p, p)
    if not mondrian:
        q = _qhat(s, alpha); return {"q0": q, "q1": q}
    return {"q0": _qhat(s[y == 0], alpha), "q1": _qhat(s[y == 1], alpha)}


def conformal_sets(p, q):
    """Returns boolean arrays (has_0, has_1)."""
    return p <= q["q0"], (1 - p) <= q["q1"]


def conformal_eval(p, y, q):
    h0, h1 = conformal_sets(p, q); size = h0.astype(int) + h1.astype(int)
    cov = np.where(y == 1, h1, h0)
    return {"coverage": float(cov.mean()), "coverage_legit": float(cov[y == 0].mean()),
            "coverage_fraud": float(cov[y == 1].mean()), "avg_size": float(size.mean()),
            "frac_ambiguous": float((size == 2).mean()), "frac_empty": float((size == 0).mean()),
            "frac_singleton_fraud": float((h1 & ~h0).mean()),
            "frauds_in_ambiguous": float(((size == 2) & (y == 1)).sum() / max(1, (y == 1).sum()))}

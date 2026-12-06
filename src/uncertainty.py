"""Prédictions probabilistes et mesures d'incertitude.

- deterministic : un passage, Dropout désactivé (réseau classique)
- mc_dropout    : T passages avec model(x, training=True) → Dropout actif
                  à l'inférence, APRÈS l'entraînement (aucun réentraînement)
- ensemble      : moyenne des M membres (optionnel)

Décomposition (cas binaire), avec p_t les probas des passages / membres :
  entropie prédictive H[p̄]          = incertitude totale
  entropie attendue  E_t[H[p_t]]    = part aléatorique
  information mutuelle H[p̄]-E[H]   = part épistémique

Rôle : C (MC Dropout, cas ambigus).
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from scipy.special import expit

EPS = 1e-12


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoïde stable, en float64 (évite exp overflow et p arrondi à 0 ou 1)."""
    return expit(np.asarray(z, dtype=np.float64))


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def _logits(model, X: np.ndarray, training: bool, batch_size: int = 8192) -> np.ndarray:
    out = []
    for i in range(0, len(X), batch_size):
        out.append(model(tf.constant(X[i:i + batch_size]), training=training).numpy().astype(np.float64))
    return np.concatenate(out)


def predict_deterministic(model, X, temperature: float = 1.0) -> dict:
    logits = _logits(model, X, training=False)
    p = sigmoid(logits / temperature)
    return {"proba": p, "logits": logits, "entropy": binary_entropy(p)}


def _summarize(samples: np.ndarray) -> dict:
    """samples : [T, N] probabilités."""
    p_mean = samples.mean(0)
    total = binary_entropy(p_mean)
    aleatoric = binary_entropy(samples).mean(0)
    return {
        "proba": p_mean,
        "entropy": total,
        "aleatoric": aleatoric,
        "mutual_info": total - aleatoric,
        "std": samples.std(0),
        "samples": samples,
    }


def predict_mc_dropout(model, X, n_samples: int = 50, temperature: float = 1.0) -> dict:
    samples = np.stack([sigmoid(_logits(model, X, training=True) / temperature)
                        for _ in range(n_samples)])
    return _summarize(samples)


def predict_ensemble(models, X, temperature: float = 1.0) -> dict:
    samples = np.stack([predict_deterministic(m, X, temperature)["proba"] for m in models])
    return _summarize(samples)

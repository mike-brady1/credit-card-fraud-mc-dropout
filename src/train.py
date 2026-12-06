"""Entraînement avec early stopping sur la NLL de validation.

Gestion du déséquilibre : `class_weight` (ex. {0: 1, 1: 50}) ou None.
Attention : pondérer les classes fausse les probabilités prédites →
à analyser et corriger dans la partie calibration.

Rôle : B (réseau classique).
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .models import build_mlp


def train_mlp(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    hidden=(64, 32), dropout: float = 0.2, lr: float = 1e-3,
    weight_decay: float = 1e-5, epochs: int = 30, batch_size: int = 1024,
    pos_weight: float | None = None, patience: int = 5, verbose: bool = True,
) -> keras.Model:
    model = build_mlp(X_train.shape[1], hidden, dropout, l2=weight_decay)
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
    )
    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                       restore_best_weights=True)
    model.fit(
        X_train, y_train.astype("float32"),
        validation_data=(X_val, y_val.astype("float32")),
        epochs=epochs, batch_size=batch_size, callbacks=[cb],
        class_weight={0: 1.0, 1: float(pos_weight)} if pos_weight else None,
        verbose=2 if verbose else 0,
    )
    return model


def train_ensemble(n_members: int, seed: int, **kwargs) -> list[keras.Model]:
    """Deep Ensembles (optionnel) : M réseaux avec des initialisations différentes."""
    members = []
    for m in range(n_members):
        tf.random.set_seed(seed + m)
        members.append(train_mlp(**kwargs))
    return members

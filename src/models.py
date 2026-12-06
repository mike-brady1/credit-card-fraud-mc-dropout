"""Réseau dense binaire à sortie Bernoulli (logit), en Keras.

Modèle probabiliste : y | x, w ~ Bernoulli(sigmoid(f_w(x))).
La binary cross-entropy est la log-vraisemblance négative de ce modèle ;
la régularisation L2 correspond à un a priori gaussien sur w (estimation MAP).

La sortie est un LOGIT (pas de sigmoïde dans le modèle) pour pouvoir
appliquer le temperature scaling : p = sigmoid(logit / T).

Rôle : B (réseau classique).
"""
from __future__ import annotations

from tensorflow import keras


def build_mlp(in_dim: int, hidden=(64, 32), dropout: float = 0.2,
              l2: float = 1e-5) -> keras.Model:
    inputs = keras.Input(shape=(in_dim,))
    x = inputs
    for h in hidden:
        x = keras.layers.Dense(h, activation="relu",
                               kernel_regularizer=keras.regularizers.l2(l2))(x)
        x = keras.layers.Dropout(dropout)(x)
    logits = keras.layers.Dense(1)(x)
    logits = keras.layers.Reshape(())(logits)  # shape [N]
    return keras.Model(inputs, logits, name="fraud_mlp")

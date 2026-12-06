"""Utilitaires : graines aléatoires, chronométrage, chargement de config."""
from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml


def set_seed(seed: int) -> None:
    """Fixe les graines (Python, NumPy, TensorFlow) pour la reproductibilité."""
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@contextmanager
def timer(store: dict, key: str):
    """Mesure le temps d'exécution d'un bloc (exigence « coût de calcul »)."""
    start = time.perf_counter()
    yield
    store[key] = time.perf_counter() - start

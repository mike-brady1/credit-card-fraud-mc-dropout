"""Tests rapides : python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import conformal, data, metrics  # noqa: E402
from src.train import train_mlp  # noqa: E402
from src.uncertainty import predict_mc_dropout  # noqa: E402


def test_splits_no_leak():
    s = data.make_splits(data.make_synthetic(5000), "temporal")
    assert s.X_shift is not None and len(s.y_train) > 0
    assert abs(s.X_train.mean()) < 0.1  # scaler ajusté sur le train


def test_metrics_perfect():
    y = np.array([0, 0, 1, 1]); p = np.array([0.0, 0.0, 1.0, 1.0])
    assert metrics.ece(y, p) < 1e-9 and metrics.evaluate(y, p)["pr_auc"] == 1.0


def test_pipeline_runs():
    s = data.make_splits(data.make_synthetic(4000, fraud_rate=0.05))
    m = train_mlp(s.X_train, s.y_train, s.X_val, s.y_val, epochs=2, verbose=False)
    r = predict_mc_dropout(m, s.X_test, n_samples=5)
    assert r["proba"].shape == s.y_test.shape and (r["mutual_info"] >= -1e-9).all()
    q = conformal.calibrate(r["proba"], s.y_test, 0.1)
    rep = conformal.coverage_report(conformal.predict_sets(r["proba"], q), s.y_test)
    assert rep["coverage"] >= 0.85

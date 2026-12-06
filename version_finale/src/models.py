"""MLP with dropout for binary fraud classification (Bernoulli likelihood)."""
import torch
import torch.nn as nn


class FraudMLP(nn.Module):
    """x (31 features) -> 256 -> 128 -> 64 -> 1 logit, ReLU, dropout p after each hidden layer.

    Observation model: y | x, W ~ Bernoulli(sigmoid(f_W(x))).
    Keeping dropout active at test time samples W ~ q(W) (MC Dropout, Gal & Ghahramani 2016).
    """

    def __init__(self, d_in=31, hidden=(256, 128, 64), p=0.2):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(p)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())

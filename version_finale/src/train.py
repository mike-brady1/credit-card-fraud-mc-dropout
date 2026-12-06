"""Training: AdamW + weight decay (Gaussian prior -> MAP), BCE (Bernoulli NLL).
Model selection: checkpoint with the lowest validation NLL (more stable than AUPRC with ~30 validation frauds)."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from .models import FraudMLP


def train_model(Xtr, ytr, Xva, yva, seed=0, epochs=30, batch=2048, lr=1e-3, wd=1e-4, p=0.2, patience=10, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    model = FraudMLP(d_in=Xtr.shape[1], p=p)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xtr_t, ytr_t, Xva_t, yva_t = map(torch.from_numpy, (Xtr, ytr, Xva, yva))
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, t0 = np.inf, None, 0, time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        for k in range(0, len(perm), batch):
            i = perm[k:k + batch]
            loss = F.binary_cross_entropy_with_logits(model(Xtr_t[i]), ytr_t[i])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(Xva_t)
            nll = F.binary_cross_entropy_with_logits(out, yva_t).item()
        if nll < best:
            best, best_state, bad, best_ep = nll, copy.deepcopy(model.state_dict()), 0, ep + 1
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        ap = average_precision_score(yva, torch.sigmoid(model(Xva_t)).numpy())
    log(f"  [seed {seed}] best epoch {best_ep}/{ep + 1}, val NLL {best:.5f}, val AUPRC {ap:.4f} ({time.time() - t0:.0f}s)")
    return model, time.time() - t0, best_ep

"""Model zoo: LR, EBM, Factorization Machine (PyTorch), XGBoost."""
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from interpret.glassbox import ExplainableBoostingClassifier
from xgboost import XGBClassifier
from data import Prep

torch.set_num_threads(4)


class FMNet(nn.Module):
    """Second-order factorization machine: b + <w,x> + sum_{i<j} <v_i,v_j> x_i x_j."""

    def __init__(self, d, k):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(1))
        self.w = nn.Parameter(torch.zeros(d))
        self.V = nn.Parameter(torch.randn(d, k) * 0.05)

    def forward(self, x):
        s = x @ self.V
        pair = 0.5 * (s.pow(2) - (x.pow(2) @ self.V.pow(2))).sum(1)
        return self.b + x @ self.w + pair


class FM:
    def __init__(self, k=8, wd_lin=1e-2, wd_v=1e-1, epochs=200, lr=0.02, seed=0):
        self.k, self.wd_lin, self.wd_v, self.epochs, self.lr, self.seed = k, wd_lin, wd_v, epochs, lr, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        self.net = FMNet(X.shape[1], self.k)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        for _ in range(self.epochs):  # full batch
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(self.net(X), y)
            loss = loss + self.wd_lin * self.net.w.pow(2).sum() / len(y) * 10 \
                        + self.wd_v * self.net.V.pow(2).sum() / len(y) * 10
            loss.backward(); opt.step()
        return self

    def decision_function(self, X):
        with torch.no_grad():
            return self.net(torch.tensor(X, dtype=torch.float32)).numpy()

    def predict_proba1(self, X):
        return 1 / (1 + np.exp(-self.decision_function(X)))


FM_GRID = [dict(k=k, wd_lin=a, wd_v=b) for k in (2, 4, 8) for a in (1e-2, 1e-1, 1.0) for b in (1.0, 10.0)]


def tune_fm(Xtr, ytr, seed):
    """Select FM hyper-parameters by inner 3-fold CV ROC-AUC."""
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    best, best_s = None, -1
    for g in FM_GRID:
        s = np.mean([roc_auc_score(ytr[v], FM(**g, seed=seed).fit(Xtr[t], ytr[t]).decision_function(Xtr[v]))
                     for t, v in skf.split(Xtr, ytr)])
        if s > best_s: best, best_s = g, s
    return best


def fit_predict(name, Xdf_tr, ytr, Xdf_te, seed=0):
    """Fit model `name` on training frame, return scores on test frame (higher = more likely to leave)."""
    if name == "EBM":
        m = ExplainableBoostingClassifier(interactions=10, outer_bags=8, random_state=seed, n_jobs=1)
        m.fit(Xdf_tr, ytr)
        return m.predict_proba(Xdf_te)[:, 1]
    p = Prep().fit(Xdf_tr)
    Xtr, Xte = p.transform(Xdf_tr), p.transform(Xdf_te)
    if name == "LR":
        m = LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, ytr)  # fixed L2 strength
        return m.predict_proba(Xte)[:, 1]
    if name == "FM":
        g = tune_fm(Xtr, ytr, seed)
        return FM(**g, seed=seed).fit(Xtr, ytr).predict_proba1(Xte)
    if name == "XGB":
        m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                          colsample_bytree=0.8, random_state=seed, n_jobs=4, verbosity=0)
        return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    raise ValueError(name)

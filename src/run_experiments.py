"""Repeated stratified 5-fold CV for all models -> results/cv_folds.csv, metrics.csv, significance.csv."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score
import data, models

OUT = Path(__file__).resolve().parent.parent / "results"
MODELS = ["LR", "EBM", "FM", "XGB"]
REPEATS, SEED = 3, 42


def topk_metrics(y, s, frac):
    k = int(round(frac * len(y)))
    idx = np.argsort(-s)[:k]
    pred = np.zeros(len(y), int); pred[idx] = 1
    return pred, y[idx].mean(), y[idx].sum() / y.sum()


def evaluate(y, s):
    pred, _, _ = topk_metrics(y, s, y.mean())      # prevalence-matched threshold
    _, p20, r20 = topk_metrics(y, s, 0.20)           # flag top 20% as at-risk
    return dict(auc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s),
                bal_acc=balanced_accuracy_score(y, pred), f1=f1_score(y, pred),
                prec_top20=p20, rec_top20=r20)


def main():
    OUT.mkdir(exist_ok=True)
    X, y = data.load()
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED)
    for f, (tr, te) in enumerate(cv.split(X, y)):
        for m in MODELS:
            t0 = time.time()
            s = models.fit_predict(m, X.iloc[tr], y[tr], X.iloc[te], seed=SEED + f)
            rows.append(dict(fold=f, repeat=f // 5, model=m, **evaluate(y[te], s)))
            print(f"fold {f:2d} {m:4s} auc={rows[-1]['auc']:.3f} ({time.time()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "cv_folds.csv", index=False)
    mets = ["auc", "pr_auc", "bal_acc", "f1", "prec_top20", "rec_top20"]
    summ = df.groupby("model")[mets].agg(["mean", "std"]).loc[MODELS]
    summ.to_csv(OUT / "metrics.csv"); print(summ.round(3))

    # Nadeau-Bengio corrected resampled t-test on AUC differences
    n_te, n_tr = len(y) / 5, len(y) * 4 / 5
    sig = []
    for a in MODELS:
        for b in MODELS:
            if a >= b: continue
            d = df[df.model == a].auc.to_numpy() - df[df.model == b].auc.to_numpy()
            n = len(d); se = np.sqrt((1 / n + n_te / n_tr) * d.var(ddof=1))
            t = d.mean() / se; p = 2 * stats.t.sf(abs(t), n - 1)
            sig.append(dict(a=a, b=b, mean_diff=d.mean(), t=t, p=p))
    pd.DataFrame(sig).to_csv(OUT / "significance.csv", index=False)
    print(pd.DataFrame(sig).round(4))


if __name__ == "__main__":
    main()

"""Global/local explanations, FM interactions, cross-model agreement, bootstrap stability."""
import json
from pathlib import Path
import numpy as np, pandas as pd, shap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import data, models
from data import Prep

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
SEED = 42
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def group_sum(att, groups, feats):
    """att: (n, d) per-column attributions -> mean |.| per original feature."""
    return pd.Series({f: np.abs(att[:, groups == f].sum(1)).mean() for f in feats})


def fm_attributions(fm, X):
    """Exact decomposition of FM logit: a_i = w_i x_i + x_i * sum_{j!=i} <v_i,v_j> x_j / 2."""
    w, V = fm.net.w.detach().numpy(), fm.net.V.detach().numpy()
    W = V @ V.T; np.fill_diagonal(W, 0)
    return X * w + X * (X @ W) / 2, W


def fit_ebm(X, y, seed=SEED, bags=8):
    return ExplainableBoostingClassifier(interactions=10, outer_bags=bags, random_state=seed, n_jobs=1).fit(X, y)


def ebm_main_importance(ebm, feats):
    imp = pd.Series(ebm.term_importances(), index=ebm.term_names_)
    return imp.reindex(feats).fillna(0), imp


def fm_fit_full(Xp, y, seed=SEED):
    return models.FM(**models.tune_fm(Xp, y, seed), seed=seed).fit(Xp, y), models.tune_fm


def main():
    X, y = data.load(); feats = list(X.columns)
    p = Prep().fit(X); Xp = p.transform(X); g = p.groups

    # ---- EBM
    ebm = fit_ebm(X, y)
    ebm_imp_main, ebm_imp_all = ebm_main_importance(ebm, feats)
    ebm_imp_all.sort_values(ascending=False).to_csv(RES / "ebm_term_importance.csv", header=["importance"])
    inter = ebm_imp_all[[" & " in n for n in ebm_imp_all.index]].sort_values(ascending=False)

    # ---- FM
    hp = models.tune_fm(Xp, y, SEED); fm = models.FM(**hp, seed=SEED).fit(Xp, y)
    att_fm, W = fm_attributions(fm, Xp)
    fm_imp = group_sum(att_fm, g, feats)
    # pairwise interaction strength between original features: mean |<v_i,v_j> x_i x_j|
    pf = {}
    fl = sorted(set(g))
    for a in range(len(fl)):
        for b in range(a + 1, len(fl)):
            ia, ib = np.where(g == fl[a])[0], np.where(g == fl[b])[0]
            c = sum(W[i, j] * Xp[:, i] * Xp[:, j] for i in ia for j in ib)
            pf[(fl[a], fl[b])] = np.abs(c).mean()
    fm_pairs = pd.Series(pf).sort_values(ascending=False)
    fm_pairs.head(20).to_csv(RES / "fm_top_pairs.csv", header=["mean_abs_contribution"])

    # ---- LR, XGB+SHAP
    lr = LogisticRegression(C=0.1, max_iter=2000).fit(Xp, y)
    lr_imp = group_sum(Xp * lr.coef_[0], g, feats)
    xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                        colsample_bytree=0.8, random_state=SEED, n_jobs=4, verbosity=0).fit(Xp, y)
    sv = shap.TreeExplainer(xgb).shap_values(Xp)
    xgb_imp = group_sum(sv, g, feats)

    imps = pd.DataFrame({"EBM": ebm_imp_main, "FM": fm_imp, "LR": lr_imp, "XGB-SHAP": xgb_imp})
    imps = (imps / imps.sum()).sort_values("EBM", ascending=False)
    imps.to_csv(RES / "feature_importance.csv")
    rho = imps.corr(method="spearman"); rho.to_csv(RES / "importance_spearman.csv")
    top10 = {m: set(imps[m].nlargest(10).index) for m in imps}
    overlap = pd.DataFrame({a: {b: len(top10[a] & top10[b]) for b in imps} for a in imps})
    overlap.to_csv(RES / "top10_overlap.csv")

    # ---- Fig 1: importance comparison
    top = imps.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.2)); h = 0.2
    for i, m in enumerate(imps.columns):
        ax.barh(np.arange(len(top)) + (i - 1.5) * h, top[m], h, label=m)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index); ax.legend(frameon=False)
    ax.set_xlabel("Normalised global importance (mean |contribution|)")
    fig.tight_layout(); fig.savefig(FIG / "importance.pdf"); fig.savefig(FIG / "importance.png", dpi=200); plt.close(fig)

    # ---- Fig 2: EBM shape functions for top main effects
    expl = ebm.explain_global()
    names = list(expl.data()["names"])
    topf = list(ebm_imp_main.sort_values(ascending=False).index[:8])
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.2))
    for ax, f in zip(axes.ravel(), topf):
        d = expl.data(names.index(f)); sc = np.array(d["scores"], float)
        lo, hi = np.array(d.get("lower_bounds", sc), float), np.array(d.get("upper_bounds", sc), float)
        x = d["names"]
        if isinstance(x[0], str) and not _isnum(x[0]):
            ax.bar(range(len(sc)), sc, yerr=[sc - lo, hi - sc], capsize=2)
            ax.set_xticks(range(len(sc))); ax.set_xticklabels([s.replace("_"," ")[:18] for s in x], rotation=50, ha="right", fontsize=5.5)
        else:
            e = np.array(x, float)
            if len(e) == len(sc) + 1: ax.stairs(sc, e); ax.stairs(hi, e, baseline=lo, fill=True, alpha=.25)
            else: ax.step(e[:len(sc)], sc, where="post")
        ax.axhline(0, c="k", lw=.5); ax.set_title(f, fontsize=8); ax.set_ylabel("log-odds", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "ebm_shapes.pdf"); fig.savefig(FIG / "ebm_shapes.png", dpi=200); plt.close(fig)

    # ---- Fig 3: FM interaction heatmap (top features)
    tf = list(imps.sort_values("FM", ascending=False).head(12).index)
    M = np.zeros((len(tf), len(tf)))
    for (a, b), v in fm_pairs.items():
        if a in tf and b in tf: M[tf.index(a), tf.index(b)] = M[tf.index(b), tf.index(a)] = v
    fig, ax = plt.subplots(figsize=(5.2, 4.4)); im = ax.imshow(M, cmap="viridis")
    ax.set_xticks(range(len(tf))); ax.set_xticklabels(tf, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(tf))); ax.set_yticklabels(tf, fontsize=7)
    fig.colorbar(im, label="mean |pairwise contribution| (log-odds)"); fig.tight_layout()
    fig.savefig(FIG / "fm_interactions.pdf"); fig.savefig(FIG / "fm_interactions.png", dpi=200); plt.close(fig)

    # ---- Fig 4: local explanations (EBM) for highest- and lowest-risk employees
    pr = ebm.predict_proba(X)[:, 1]
    cases = {"highest-risk": int(np.argmax(pr)), "lowest-risk": int(np.argmin(pr))}
    loc = ebm.explain_local(X.iloc[list(cases.values())])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4)); localrec = {}
    for ax, (lab, idx), k in zip(axes, cases.items(), range(2)):
        d = loc.data(k); s = pd.Series(d["scores"], index=d["names"]); s = s.reindex(s.abs().sort_values(ascending=False).index)[:8][::-1]
        ax.barh(range(len(s)), s, color=["tab:red" if v > 0 else "tab:blue" for v in s])
        labs = [f"{n} = {X.iloc[idx][n]}" if n in X.columns else n for n in s.index]
        ax.set_yticks(range(len(s))); ax.set_yticklabels(labs, fontsize=7)
        ax.set_title(f"{lab} (row {idx}, P(leave)={pr[idx]:.2f}, actual={'Yes' if y[idx] else 'No'})", fontsize=8)
        ax.set_xlabel("contribution to log-odds"); localrec[lab] = dict(row=idx, p=float(pr[idx]), y=int(y[idx]))
    fig.tight_layout(); fig.savefig(FIG / "local_explanations.pdf"); fig.savefig(FIG / "local_explanations.png", dpi=200); plt.close(fig)

    # ---- Bootstrap stability of top-5 (EBM and FM)
    rng = np.random.default_rng(SEED); B = 10
    stab = {"EBM": [], "FM": []}
    for b in range(B):
        i = rng.choice(len(y), len(y), replace=True); Xb, yb = X.iloc[i].reset_index(drop=True), y[i]
        e = fit_ebm(Xb, yb, seed=b, bags=4); stab["EBM"].append(set(ebm_main_importance(e, feats)[0].nlargest(5).index))
        pb = Prep().fit(Xb); Xbp = pb.transform(Xb); fb = models.FM(**hp, seed=b).fit(Xbp, yb)
        stab["FM"].append(set(group_sum(fm_attributions(fb, Xbp)[0], pb.groups, feats).nlargest(5).index))
    freq = {m: pd.Series([f for s in stab[m] for f in s]).value_counts().div(B).round(2).to_dict() for m in stab}

    out = dict(fm_hparams=hp, ebm_top_interactions=inter.head(8).round(4).to_dict(),
               ebm_n_terms=len(ebm.term_names_), local=localrec, top5_selection_freq=freq,
               ebm_full_auc_train=float(__import__("sklearn.metrics").metrics.roc_auc_score(y, pr)))
    json.dump(out, open(RES / "explain_summary.json", "w"), indent=2)
    print(imps.head(12).round(3)); print(rho.round(2)); print(overlap); print(json.dumps(out, indent=1)); print(fm_pairs.head(10))


def _isnum(s):
    try: float(s); return True
    except ValueError: return False


if __name__ == "__main__":
    main()

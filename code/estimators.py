"""Core estimators: DiD, DR-DiD (Sant'Anna-Zhao RC), and Chang (2020) DML-DiD for repeated cross-sections."""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegressionCV, LassoCV, LogisticRegression, LinearRegression

LEARNERS = {  # (propensity classifier, outcome regressor); X is standardised beforehand
    "rf":    (lambda: RandomForestClassifier(300, min_samples_leaf=50, n_jobs=-1, random_state=0),
              lambda: RandomForestRegressor(300, min_samples_leaf=50, n_jobs=-1, random_state=0)),
    "lasso": (lambda: LogisticRegressionCV(penalty="l1", solver="saga", Cs=8, cv=3, max_iter=3000),
              lambda: LassoCV(cv=3)),
    "gbm":   (lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0),
              lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)),
}

def cluster_se(psi, w, groups):
    """SE of a weighted mean from influence values psi, summed within clusters (occupations)."""
    s = pd.Series(psi * w).groupby(np.asarray(groups)).sum()
    return np.sqrt((s ** 2).sum()) / w.sum()

def did_2x2(y, D, T, w):
    """Unadjusted DiD from weighted cell means."""
    m = lambda d, t: np.average(y[(D == d) & (T == t)], weights=w[(D == d) & (T == t)])
    return (m(1, 1) - m(1, 0)) - (m(0, 1) - m(0, 0))

def dr_did_rc(y, D, T, X, w):
    """Doubly robust DiD for repeated cross-sections (Sant'Anna & Zhao 2020, 'traditional' DR),
    parametric nuisances: logit propensity score + OLS outcome regressions on the controls."""
    ps = LogisticRegression(C=1e6, max_iter=2000).fit(X, D, sample_weight=w).predict_proba(X)[:, 1]
    ps = np.clip(ps, 0.01, 0.99)
    mu = np.zeros(len(y))
    for t in (0, 1):                                   # mu_{0,t}(X) from comparison group in period t
        k = (D == 0) & (T == t)
        mu[T == t] = LinearRegression().fit(X[k], y[k], sample_weight=w[k]).predict(X[T == t])
    hajek = lambda v: w * v / np.sum(w * v)            # normalised weights (sum to one)
    w1 = hajek(D * T) - hajek(D * (1 - T))
    o = ps / (1 - ps)
    w0 = hajek((1 - D) * T * o) - hajek((1 - D) * (1 - T) * o)
    return np.sum((w1 - w0) * (y - mu))

def _fit(model, X, y, w):
    try: return model.fit(X, y, sample_weight=w)
    except TypeError: return model.fit(X, y)

def dml_did_rc(y, D, T, X, w, groups, learner="rf", K=5, clip=0.02, seed=0):
    """Chang (2020) DML-DiD, repeated cross-sections: score (3.2) + cross-fitting by occupation.
    Orthogonal contribution: s = (D-g) / (p*lam*(1-lam)*(1-g)) * [ (T-lam)*Y - l2(X) ] ,
    where l2(X)=E[(T-lam)Y | X, D=0]. NB: Definition 3.1 in the journal prints (T-lam)(Y-l2); the
    score (3.2) and the definition of l2 imply the form used here."""
    X = (X - X.mean(0)) / X.std(0)
    g, l2 = np.zeros(len(y)), np.zeros(len(y))
    clf, reg = LEARNERS[learner]
    folds = list(GroupKFold(K).split(X, groups=groups))            # occupations never split across folds
    for tr, te in folds:
        p_k = np.average(D[tr], weights=w[tr]); lam_k = np.average(T[tr], weights=w[tr])
        g[te] = _fit(clf(), X[tr], D[tr], w[tr]).predict_proba(X[te])[:, 1]
        c = tr[D[tr] == 0]
        l2[te] = _fit(reg(), X[c], (T[c] - lam_k) * y[c], w[c]).predict(X[te])
    g = np.clip(g, clip, 1 - clip)
    p, lam = np.average(D, weights=w), np.average(T, weights=w)
    score = lambda lam_, p_: (D - g) / (p_ * lam_ * (1 - lam_) * (1 - g)) * ((T - lam_) * y - l2)
    s = score(lam, p)
    theta = np.average(s, weights=w)
    Gp = -theta / p                                                 # Theorem 3.2: dpsi/dp
    h = 1e-3                                                        # dpsi/dlam by finite difference
    Gl = np.average(score(lam + h, p) - score(lam - h, p), weights=w) / (2 * h)
    psi = (s - theta) + Gp * (D - p) + Gl * (T - lam)
    se = cluster_se(psi, w, groups) * 1.0
    return {"ATT": theta, "SE": se, "CI_low": theta - 1.96 * se, "CI_high": theta + 1.96 * se,
            "score": s, "g_hat": g, "p": p}

def subgroup_att(res, D, w, groups, mask):
    """ATT within a subgroup G from the cross-fitted orthogonal score: E[s 1_G] / P(G | D=1)."""
    s, p = res["score"], res["p"]
    den = np.sum(w * D * mask) / p
    th = np.sum(w * s * mask) / den
    se = np.sqrt((pd.Series(w * mask * (s - th * D / p)).groupby(np.asarray(groups)).sum() ** 2).sum()) / den
    return th, se

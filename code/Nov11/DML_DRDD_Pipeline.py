"""Linear DiD - DR DD  - DML pipeline, step by step.  

STEP 1  Economic model (Chang Sec. 2/5, eqs 5.1-5.2).  i = worker, t in {pre, post}, D_i = 1 if the worker's occupation has very high AI exposure,
        Post_t = 1 after the shock, X_i = confounders (age, age^2, gender, education, race, Hispanic origin, state):
   (5.1)  Y_it = mu + gamma1*(D_i x Post_t) + mu2*Post_t + b1*D_i + X_i'b2 + e_it                      gamma1 = linear-DiD effect
   (5.2)  Y_it = mu + gamma1*(D_i x Post_t) + (D_i x Post_t x (X_i - Xbar_treated))'gamma2 + mu2*Post_t + b1*D_i + X_i'b2 + e_it
          gamma1 = effect at the treated group's mean X; gamma2 != 0 signals heterogeneous effects -> treat X non-parametrically.
STEP 2  Doubly robust DiD (Sant'Anna & Zhao 2020), repeated cross-sections: logit propensity score + OLS outcome regressions; ATT and SE; the
        propensity-score logit coefficients (with SE) per variable; ATT within each category of each variable.
STEP 3  DML-DiD (Chang 2020): Neyman-orthogonal score (3.2), Logit-Lasso propensity score (3.3), Lasso (Belloni et al. 2012 penalty) for
        l2(x) = E[(T - lambda) Y | X, D=0], K-fold cross-fitting (Definition 3.1), variance estimator (Theorem 3.2).
        Also: Abadie's non-orthogonal plug-in with the same ML first step, and a numerical check of Neyman orthogonality."""

import argparse, time, warnings, numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf, matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import norm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegressionCV, Lasso, LassoCV
from sklearn.preprocessing import PolynomialFeatures
from dml_core import att_rc
from sectors import add_sector
from covid_adjust import add_vulnerability, covid_adjust_outcome, event_study_pair

warnings.filterwarnings('ignore')
CORE = ["age", "age2", "female", "edu_somecol", "edu_ba", "edu_grad", "black", "asian", "other_race", "hispanic"]

GROUPS = {"strict": "Very high AI exposure (D=1) vs Low AI exposure (D=0)", "relaxed": "Very high (D=1) vs Low (D=0), incl. ambiguous occupations", "split": "High+Very high (D=1) vs Low+Moderate (D=0)", None: "D=1 vs D=0 as stored in the data"}

def describe_groups(d, core, y, label):
    """Who are the people in each exposure group? Pre-period weighted means and standardised differences (|d| > 0.25 = clearly different groups)."""
    p = d[d.T_ == 0]; rows = []
    for v in [y] + core:
        m1, m0 = (np.average(p[p.D == g][v], weights=p[p.D == g].PWGTP) for g in (1, 0)); s1, s0 = (np.sqrt(np.average((p[p.D == g][v] - m)**2, weights=p[p.D == g].PWGTP)) for g, m in ((1, m1), (0, m0)))
        rows.append(dict(variable=v, high_exposure=m1, low_exposure=m0, std_diff=(m1 - m0) / np.sqrt((s1**2 + s0**2) / 2)))
    T0 = pd.DataFrame(rows).set_index("variable"); n = d.groupby("D").agg(persons=("PWGTP", "size"), occupations=("soc", "nunique"), weighted_share=("PWGTP", "sum")); n["weighted_share"] /= n.weighted_share.sum()
    print(f"\nGROUPS: {label}", n.rename(index={1: "high exposure (D=1)", 0: "low exposure (D=0)"}).round(3).to_string()); print("\nPre-period comparison of people in the two groups:"); print(T0.round(3).to_string()); return T0

def prepare(d):
    d = d.copy(); d["age"] = d.AGEP; d["age2"] = d.AGEP ** 2 / 100; d["female"] = (d.SEX == 2).astype(int) if "SEX" in d else d.female
    if "SCHL" in d: d["edu_somecol"] = d.SCHL.between(18, 20).astype(int); d["edu_ba"] = (d.SCHL == 21).astype(int); d["edu_grad"] = (d.SCHL >= 22).astype(int)
    else: d["edu_ba"] = d.ba
    if "RAC1P" in d: d["black"] = (d.RAC1P == 2).astype(int); d["asian"] = (d.RAC1P == 6).astype(int); d["other_race"] = (~d.RAC1P.isin([1, 2, 6])).astype(int)
    if "HISP" in d: d["hispanic"] = (d.HISP > 1).astype(int)
    return d, [c for c in CORE if c in d.columns]

def linear_did(d, y, core):
    """Equations (5.1) and (5.2); weighted by PWGTP, SE clustered by occupation. Covariates are centred at the treated post-period mean for (5.2)."""
    d = d.copy(); d["TP"] = d.D * d.T_; tm = d[(d.D == 1)][core].mean()
    for v in core: d[f"TPx_{v}"] = d.TP * (d[v] - tm[v])
    st = " + C(ST)" if "ST" in d and d.ST.nunique() > 1 else ""
    f1 = f"{y} ~ TP + D + T_ + " + " + ".join(core) + st; f2 = f1 + " + " + " + ".join(f"TPx_{v}" for v in core)
    fit = lambda f: smf.wls(f, d, weights=d.PWGTP).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.soc.astype(str))[0]})
    m1, m2 = fit(f1), fit(f2); tab = lambda m, keep: pd.DataFrame({"coef": m.params[keep], "se": m.bse[keep], "p": m.pvalues[keep]})
    return m1, m2, tab(m1, ["TP"] + core), tab(m2, ["TP"] + [f"TPx_{v}" for v in core])

def ps_logit_table(Xc, D, w, cl):
    """Propensity-score logit by variable (coef, SE clustered, odds ratio) -- the 'propensity score for each variable'."""
    wn = w / w.mean(); m = sm.GLM(D, sm.add_constant(Xc), family=sm.families.Binomial(), freq_weights=wn).fit(cov_type="cluster", cov_kwds={"groups": cl})
    t = pd.DataFrame({"coef": m.params, "se": m.bse, "z": m.tvalues, "p": m.pvalues}); t["odds_ratio"] = np.exp(t.coef); return t.drop(index="const")

def subgroup_defs(d):
    g = {"female": {"male": d.female == 0, "female": d.female == 1}, "age": {"18-34": d.age < 35, "35-49": d.age.between(35, 49), "50-64": d.age >= 50}}
    if "edu_ba" in d: g["education"] = {"HS or less": (d.get("edu_somecol", 0) + d.edu_ba + d.get("edu_grad", 0)) == 0, "some college": d.get("edu_somecol", 0) == 1, "bachelor": d.edu_ba == 1, "graduate": d.get("edu_grad", 0) == 1}
    if "black" in d: g["race"] = {"white": (d.black + d.asian + d.other_race) == 0, "black": d.black == 1, "asian": d.asian == 1, "other": d.other_race == 1}
    if "hispanic" in d: g["hispanic"] = {"non-Hispanic": d.hispanic == 0, "Hispanic": d.hispanic == 1}
    return g

def belloni_lasso(X, y, w, c=1.1, iters=2):
    """Modified Lasso of Belloni et al. (2012): penalty 2c*sqrt(n)*Phi^-1(1-gamma/2p) with data-driven loadings (refined `iters` times)."""
    n, p = X.shape; gamma = 0.1 / np.log(max(p, n)); alpha = c * norm.ppf(1 - gamma / (2 * p)) / np.sqrt(n); eps = y - np.average(y, weights=w)
    for _ in range(iters + 1):
        ups = np.maximum(np.sqrt(np.average(X ** 2 * eps[:, None] ** 2, axis=0, weights=w)), 1e-8)
        m = Lasso(alpha=alpha, max_iter=5000).fit(X / ups, y, sample_weight=w); eps = y - m.predict(X / ups)
    return m.coef_ / ups, float(m.intercept_)

def dictionary(Xcore, states):
    """q(X): core covariates, all pairwise interactions, cubic age, state dummies; standardised."""
    Q = PolynomialFeatures(2, interaction_only=True, include_bias=False).fit_transform(Xcore.to_numpy(float)); names = list(PolynomialFeatures(2, interaction_only=True, include_bias=False).fit(Xcore).get_feature_names_out(Xcore.columns))
    Q = np.column_stack([Q, (Xcore["age"] / 10).to_numpy() ** 3] + ([states.to_numpy(float)] if states is not None else [])); names += ["age^3"] + (list(states.columns) if states is not None else [])
    sd = Q.std(0); keep = sd > 0; return (Q[:, keep] - Q[:, keep].mean(0)) / sd[keep], [n for n, k in zip(names, keep) if k]

def orth_score(y, D, T, g, l2, p, lam):
    return (D - g) / (p * lam * (1 - lam) * (1 - g)) * ((T - lam) * y - l2)

def chang_dml(y, D, T, Q, w, cl, K=5, trim=0.02, seed=0, max_train=60_000, verbose=True, lasso="cv", center=False):
    n = len(y); wn = w / w.mean(); rng = np.random.default_rng(seed); cap = lambda ix: ix if len(ix) <= max_train else rng.choice(ix, max_train, replace=False)
    g, l2, pk, lamk, fold, yadj = (np.zeros(n) for _ in range(6)); coef_g, coef_l, rows = [], [], []
    for k, (tr, te) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=seed).split(Q, D, cl)):
        t0 = time.time(); p_k, lam_k = np.average(D[tr], weights=w[tr]), np.average(T[tr], weights=w[tr]); trf = cap(tr)
        lg = LogisticRegressionCV(penalty="l1", solver="liblinear", Cs=np.logspace(-4, 0, 7), cv=3, scoring="neg_log_loss", intercept_scaling=10, max_iter=300).fit(Q[trf], D[trf], sample_weight=wn[trf])
        g[te] = np.clip(lg.predict_proba(Q[te])[:, 1], trim, 1 - trim); coef_g.append(lg.coef_[0])
        ctr = cap(tr[D[tr] == 0])
        if center:      # OPTIONAL variance reduction (not in Chang 2020): subtract h(X)=E[Y|X,D=0] (T independent of X,D => E[(T-lam)h(X)|X,D]=0, identification unchanged)
            mh = LassoCV(cv=3, max_iter=3000).fit(Q[ctr], y[ctr], sample_weight=wn[ctr]); yadj[te] = y[te] - mh.predict(Q[te]); y_tr = y[ctr] - mh.predict(Q[ctr])
        else: yadj[te] = y[te]; y_tr = y[ctr]
        tgt = (T[ctr] - lam_k) * y_tr
        if lasso == "plugin": b, a0 = belloni_lasso(Q[ctr], tgt, wn[ctr])
        else: ml = LassoCV(cv=3, max_iter=3000).fit(Q[ctr], tgt, sample_weight=wn[ctr]); b, a0 = ml.coef_, float(ml.intercept_)
        l2[te] = a0 + Q[te] @ b; coef_l.append(b)
        pk[te], lamk[te], fold[te] = p_k, lam_k, k
        ll = -np.average(D[te] * np.log(g[te]) + (1 - D[te]) * np.log(1 - g[te]), weights=w[te]); c0 = te[D[te] == 0]
        rmse = np.sqrt(np.average(((T[c0] - lam_k) * yadj[c0] - l2[c0]) ** 2, weights=w[c0]))
        s_k = orth_score(yadj[te], D[te], T[te], g[te], l2[te], p_k, lam_k); rows.append(dict(fold=k, n=len(te), p_hat=p_k, lam_hat=lam_k, theta_k=np.average(s_k, weights=w[te]), n_sel_logit=int((lg.coef_ != 0).sum()),
                         n_sel_lasso=int((b != 0).sum()), logloss_out=ll, rmse_l2_out=rmse, C_cv=float(lg.C_[0])))
        if verbose: print(f"   fold {k}: theta_k={rows[-1]['theta_k']:+.4f}  logit-lasso kept {rows[-1]['n_sel_logit']}/{Q.shape[1]}, lasso kept {rows[-1]['n_sel_lasso']}  [{time.time()-t0:.0f}s]")
    y = yadj; s = orth_score(y, D, T, g, l2, pk, lamk); F = pd.DataFrame(rows); Wk = np.array([w[fold == k].sum() for k in range(len(F))])
    theta = float(np.sum(Wk * F.theta_k) / Wk.sum())                              # theta-tilde = fold-weighted mean of the fold estimates (Def. 3.1c)
    h = 1e-3; dl = np.zeros(n)                                                    # Theorem 3.2: G_p = -theta/p ; G_lambda by finite difference, by fold
    for k in range(len(F)):
        m = fold == k; f = lambda l: np.average(orth_score(y[m], D[m], T[m], g[m], l2[m], pk[m], l), weights=w[m]); dl[m] = (f(lamk[m][0] + h) - f(lamk[m][0] - h)) / (2 * h)
    psi = s - theta + (-theta / pk) * (D - pk) + dl * (T - lamk)
    W = w.sum(); se_iid = float(np.sqrt(np.sum(w ** 2 * psi ** 2)) / W); se_cl = float(np.sqrt((pd.Series(w * psi).groupby(cl).sum() ** 2).sum()) / W)
    abadie = float(np.average((T - lamk) / (lamk * (1 - lamk)) * y / pk * (D - g) / (1 - g), weights=w))        # non-orthogonal plug-in with the same ML first step
    return dict(y_used=y, theta=theta, se_iid=se_iid, se_cl=se_cl, abadie=abadie, s=s, g=g, l2=l2, p=np.average(D, weights=w), folds=F, coef_g=np.mean(coef_g, 0), sel_g=np.mean(np.array(coef_g) != 0, 0), pk=pk, lamk=lamk)

def orthogonality_check(y, D, T, w, res, Q):
    """Neyman orthogonality, numerically: perturb the nuisance estimates along a direction h(X) and watch the mean score.
    Abadie's score moves linearly in the perturbation of g; the orthogonal score is flat to first order (in g and in l2)."""
    g, l2, pk, lamk, th = res["g"], res["l2"], res["pk"], res["lamk"], res["theta"]; h = Q[:, :3].sum(1); h = (h - h.mean()) / h.std(); rs = np.linspace(-1, 1, 21)
    ab = lambda gg: np.average((T - lamk) / (lamk * (1 - lamk)) * y / pk * (D - gg) / (1 - gg), weights=w); orth = lambda gg, ll: np.average(orth_score(y, D, T, gg, ll, pk, lamk), weights=w)
    sg, sl = g.std(), l2.std(); gp = lambda r: np.clip(g + r * 0.5 * sg * h, 0.02, 0.98)
    A = np.array([ab(gp(r)) - ab(g) for r in rs]); O = np.array([orth(gp(r), l2) - orth(g, l2) for r in rs]); L = np.array([orth(g, l2 + r * 0.5 * sl * h) - orth(g, l2) for r in rs])
    return rs, A, O, L

def subgroup_dml(s, D, w, cl, p, mask):
    den = np.sum(w * D * mask) / p; th = np.sum(w * s * mask) / den; se = np.sqrt((pd.Series(w * mask * (s - th * D / p)).groupby(cl).sum() ** 2).sum()) / den; return th, se

def main(a):
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    d = pd.read_parquet(a.data) if str(a.data).endswith(".parquet") else pd.read_csv(a.data, low_memory=False)
    if a.sector: d = add_sector(d); d = d[d.sector == a.sector]
    if not a.sector and "sector" not in d and ("INDP" in d or "ind2" in d): d = add_sector(d)                    # pooled run: industry becomes a covariate
    rule = a.d_rule or ("strict" if "D_strict" in d else None)                      # default comparison: Very high (1) vs Low (0) AI exposure
    if rule: d["D"] = d[f"D_{rule}"] 
    d = d[d.D.notna()].copy(); d["D"] = d.D.astype(int)
    d = d[d.year <= a.last_year].copy(); d["T_"] = (d.year >= a.post_start).astype(int); assert d.T_.nunique() == 2, "need pre and post years"
    d, core = prepare(d); d = d.reset_index(drop=True); tag = f"PLACEBO (fake post >= {a.post_start})" if a.post_start <= 2022 else f"post >= {a.post_start}"
    out = Path(a.outdir); out.mkdir(exist_ok=True); ycol = a.outcome; cvtag = "_cvadj" if a.covid_adjust else ""
    # ---- COVID-19 specification (notebook): C_i x year terms; run BEFORE the row cap and before any split by industry
    if a.covid_adjust or a.event_study:
        assert not a.sector or a.vuln_file, "a single-industry run has constant sector-level COVID vulnerability: run pooled, or pass an occupation-level --vuln-file"
        d = add_vulnerability(d, a.vuln_file); d = d.reset_index(drop=True); ce = a.covid_end or (a.post_start - 1)
        truth0 = pd.read_csv(a.truth, index_col=0).loc["ALL", f"true_att_{a.outcome}"] if a.truth else None
        if a.event_study: event_study_pair(d, a.outcome, core, a.ref, a.covid_start, a.post_start, a.es_max_rows, truth=truth0, stem=str(out / f"{a.prefix}chang_{a.outcome}_event_study"), label=a.outcome, covid_end=ce)
        if a.covid_adjust:
            d, gam = covid_adjust_outcome(d, a.outcome, core, a.ref, a.covid_start, a.es_max_rows, covid_end=ce); gam.to_csv(out / f"{a.prefix}chang_{a.outcome}_covid_gammas.csv", index=False); ycol = f"{a.outcome}_cv"; tag += " | COVID-adjusted"
    if a.max_rows and len(d) > a.max_rows: d = d.sample(a.max_rows, random_state=0).reset_index(drop=True)
    y, D, T, w = d[ycol].to_numpy(float), d.D.to_numpy(int), d.T_.to_numpy(int), d.PWGTP.to_numpy(float); cl = pd.factorize(d.soc.astype(str))[0]
    states = pd.get_dummies(d.ST, prefix="st", drop_first=True).astype(float) if "ST" in d and d.ST.nunique() > 1 else None
    sec = pd.get_dummies(d.sector, prefix="ind", drop_first=True).astype(float) if (not a.sector and "sector" in d and d.sector.nunique() > 1) else None
    extra = pd.concat([x for x in (states, sec) if x is not None], axis=1) if (states is not None or sec is not None) else None
    Xc = pd.concat([d[core]] + ([extra] if extra is not None else []), axis=1); stem = out / f"{a.prefix}chang_{a.outcome}{cvtag}"
    GRP = GROUPS.get(rule, GROUPS[None]); describe_groups(d, core, ycol, GRP).round(4).to_csv(f"{stem}_step0_group_comparison.csv")
    print(f"n={len(d):,}  occupations={cl.max()+1}  treated share={np.average(D, weights=w):.2f}  years={sorted(int(t) for t in d.year.unique())}  [{tag}]\n")
    # STEP 1
    m1, m2, t1, t2 = linear_did(d, ycol, core); print("STEP 1  linear DiD (5.1): gamma1 =", f"{t1.coef['TP']:+.4f} (se {t1.se['TP']:.4f})", "\n        (5.2) with interactions: gamma1 =", f"{t2.coef['TP']:+.4f} (se {t2.se['TP']:.4f})")
    print(t2.round(4).to_string()); t1.to_csv(f"{stem}_step1_linear51.csv"); t2.to_csv(f"{stem}_step1_linear52.csv")
    # STEP 2
    dr = att_rc(y, D, T, Xc.to_numpy(float), w, cl, "linear", crossfit=False); pst = ps_logit_table(Xc, D, w, cl)
    print(f"\nSTEP 2  DR-DiD (Sant'Anna-Zhao):  ATT = {dr['theta']:+.4f}  SE = {dr['se']:.4f}  95% CI [{dr['lo']:+.4f}, {dr['hi']:+.4f}]   share of e-hat trimmed = {dr['share_trimmed']:.3f}")
    print("        propensity-score logit by variable:"); print(pst.loc[[c for c in core if c in pst.index]].round(4).to_string()); pst.to_csv(f"{stem}_step2_pscore_logit.csv")
    e = dr["e"]; print(f"        propensity score: treated mean {np.average(e[D==1], weights=w[D==1]):.3f}, control mean {np.average(e[D==0], weights=w[D==0]):.3f}, range [{e.min():.3f}, {e.max():.3f}]")
    grp = subgroup_defs(d); rows = []
    for var, cats in grp.items():
        for cat, m in cats.items():
            m = np.asarray(m, bool)
            if (m & (D == 1)).sum() < 300 or (m & (D == 0)).sum() < 300 or len(np.unique(cl[m])) < 12: continue
            r = att_rc(y[m], D[m], T[m], Xc.to_numpy(float)[m], w[m], cl[m], "linear", crossfit=False); rows.append(dict(variable=var, category=cat, n=int(m.sum()), att_dr=r["theta"], se_dr=r["se"]))
    sub = pd.DataFrame(rows); print("\n        DR-DiD ATT within each category:"); print(sub.round(4).to_string(index=False))
    # STEP 3
    Q, qn = dictionary(d[core], extra); print(f"\nSTEP 3  DML-DiD (Chang): dictionary q(X) has {Q.shape[1]} terms; K={a.folds} folds by occupation (stratified on D)")
    res = chang_dml(y, D, T, Q, w, cl, K=a.folds, trim=a.trim, max_train=a.max_train, lasso=a.lasso, center=bool(a.center)); F = res["folds"]; print(F.round(4).to_string(index=False)); F.to_csv(f"{stem}_step3_folds.csv", index=False)
    z = 1.96; th = res["theta"]; print(f"\n   DML-DiD theta-tilde = {th:+.4f}   SE(iid, Thm 3.2) = {res['se_iid']:.4f}   SE(cluster) = {res['se_cl']:.4f}   95% CI (cluster) [{th - z*res['se_cl']:+.4f}, {th + z*res['se_cl']:+.4f}]")
    print(f"   Abadie plug-in with the same ML first step (not orthogonal) = {res['abadie']:+.4f};  DR-DiD = {dr['theta']:+.4f};  linear DiD (5.1) = {t1.coef['TP']:+.4f}")
    rs, A, O, L = orthogonality_check(res['y_used'], D, T, w, res, Q); print(f"   orthogonality check (perturbation of g by +-0.5 sd): max |change| Abadie = {np.abs(A).max():.4f}, orthogonal = {np.abs(O).max():.5f}; perturbing l2: {np.abs(L).max():.5f}")
    sel = pd.DataFrame({"term": qn, "mean_coef_logit_lasso": res["coef_g"], "selected_in_folds": res["sel_g"]}).sort_values("selected_in_folds", ascending=False); sel.to_csv(f"{stem}_step3_logit_lasso_terms.csv", index=False)
    print("   Logit-Lasso terms kept in every fold:", ", ".join(sel[sel.selected_in_folds == 1].term.head(12)))
    rows = []
    for var, cats in grp.items():
        for cat, m in cats.items():
            m = np.asarray(m, bool)
            if (m & (D == 1)).sum() < 300 or (m & (D == 0)).sum() < 300 or len(np.unique(cl[m])) < 12: continue
            thg, seg = subgroup_dml(res["s"], D, w, cl, res["p"], m.astype(float)); rows.append(dict(variable=var, category=cat, att_dml=thg, se_dml=seg))
    sub = sub.merge(pd.DataFrame(rows), on=["variable", "category"], how="left"); sub.round(5).to_csv(f"{stem}_subgroup_atts.csv", index=False)
    summ = pd.DataFrame([dict(estimator="Linear DiD (5.1)", att=t1.coef["TP"], se=t1.se["TP"]), dict(estimator="Linear DiD + interactions (5.2)", att=t2.coef["TP"], se=t2.se["TP"]),
                         dict(estimator="DR-DiD (Sant'Anna-Zhao)", att=dr["theta"], se=dr["se"]), dict(estimator="Abadie + Logit-Lasso (non-orthogonal)", att=res["abadie"], se=np.nan),
                         dict(estimator="DML-DiD (Chang), cross-fitted" + (" + level-centering" if a.center else ""), att=th, se=res["se_cl"])]); summ["lo"], summ["hi"] = summ.att - z * summ.se, summ.att + z * summ.se; summ.round(5).to_csv(f"{stem}_summary.csv", index=False)
    truth = pd.read_csv(a.truth, index_col=0).loc["ALL", f"true_att_{a.outcome}"] if a.truth else None; lab = {"lw": "log real hourly wage", "emp": "employment probability"}[a.outcome]; syn = "SYNTHETIC DATA - " if a.truth else ""
    # figures
    fig, ax = plt.subplots(figsize=(7, 3.2)); yv = np.arange(len(summ))[::-1]
    for yi, r in zip(yv, summ.itertuples()):
        if np.isfinite(r.se): ax.errorbar(r.att, yi, xerr=z * r.se, fmt="o", color="#1A476F", capsize=3)
        else: ax.plot(r.att, yi, "^", mfc="none", mec="#90353B", ms=7)
    if truth is not None: ax.axvline(truth, color="black", ls="--", lw=1, label="true effect (simulation)"); ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.axvline(0, color="grey", lw=.7); ax.set_yticks(yv); ax.set_yticklabels(summ.estimator); ax.set_xlabel(f"ATT on {lab}"); ax.set_title(f"{syn}Estimators compared, {tag}\n{GRP}", fontsize=8.5); fig.tight_layout(); fig.savefig(f"{stem}_fig1_estimators.png", dpi=220)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2)); pc = pst.loc[[c for c in core if c in pst.index]]; yy = np.arange(len(pc))[::-1]
    axs[0].errorbar(pc.coef, yy, xerr=1.96 * pc.se, fmt="o", color="#1A476F", capsize=2.5); axs[0].axvline(0, color="grey", lw=.7); axs[0].set_yticks(yy); axs[0].set_yticklabels(pc.index); axs[0].set_title("DR-DiD propensity score: logit coefficients (95% CI)", fontsize=9)
    top = sel.head(14).iloc[::-1]; axs[1].barh(top.term, top.mean_coef_logit_lasso, color="#90353B", alpha=.8); axs[1].axvline(0, color="grey", lw=.7); axs[1].set_title("Logit-Lasso: largest terms (mean coef., standardised q)", fontsize=9)
    fig.suptitle(f"{syn}Propensity score by variable", fontsize=9); fig.tight_layout(); fig.savefig(f"{stem}_fig2_pscore_by_variable.png", dpi=220)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    axs[0].plot(rs * 0.5, A, "o-", color="#90353B", ms=3, label="Abadie score (not orthogonal)"); axs[0].plot(rs * 0.5, O, "s-", color="#1A476F", ms=3, label="orthogonal score"); axs[0].axhline(0, color="grey", lw=.6)
    axs[0].set_xlabel("perturbation of g-hat (sd units of g-hat, direction h(X))"); axs[0].set_ylabel("change in mean score"); axs[0].legend(fontsize=7, frameon=False); axs[0].set_title("Perturb propensity score", fontsize=9)
    axs[1].plot(rs * 0.5, L, "s-", color="#1A476F", ms=3); axs[1].axhline(0, color="grey", lw=.6); axs[1].set_xlabel("perturbation of l2-hat (sd units, direction h(X))"); axs[1].set_title("Perturb outcome nuisance", fontsize=9)
    fig.suptitle(f"{syn}Neyman-orthogonality check", fontsize=9); fig.tight_layout(); fig.savefig(f"{stem}_fig3_orthogonality.png", dpi=220)
    s2 = sub.dropna(subset=["att_dml"]); lbl = (s2.variable + ": " + s2.category).tolist(); yy = np.arange(len(s2))[::-1]; fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(s2) + 1.6))
    ax.errorbar(s2.att_dr, yy + .15, xerr=1.96 * s2.se_dr, fmt="s", mfc="none", color="#90353B", ms=4, capsize=2, label="DR-DiD"); ax.errorbar(s2.att_dml, yy - .15, xerr=1.96 * s2.se_dml, fmt="o", color="#1A476F", ms=4, capsize=2, label="DML-DiD (cross-fitted)")
    ax.axvline(0, color="grey", lw=.7); ax.set_yticks(yy); ax.set_yticklabels(lbl); ax.set_xlabel(f"ATT on {lab}"); ax.legend(fontsize=7, frameon=False); ax.set_title(f"{syn}ATT within categories of each variable, {tag}\n{GRP}", fontsize=8.5); fig.tight_layout(); fig.savefig(f"{stem}_fig4_att_by_variable.png", dpi=220)
    print("\nsaved tables and figures with prefix", stem)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/wage_sample.parquet"); ap.add_argument("--outcome", default="lw", choices=["lw", "emp"]); ap.add_argument("--post-start", type=int, default=2023)
    ap.add_argument("--last-year", type=int, default=2024); ap.add_argument("--sector", default=None); ap.add_argument("--d-rule", default=None, choices=["strict", "relaxed", "split"]); ap.add_argument("--max-rows", type=int, default=150_000); ap.add_argument("--max-train", type=int, default=60_000)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--trim", type=float, default=0.02); ap.add_argument("--truth", default=None); ap.add_argument("--outdir", default="chang_out"); ap.add_argument("--lasso", default="cv", choices=["cv", "plugin"], help="penalty for the l2 Lasso: CV (Chang Sec. 5) or Belloni plug-in (Sec. 3)"); ap.add_argument("--center", type=int, default=0, help="1 = optional level-centering variance reduction (NOT in the paper)"); ap.add_argument("--prefix", default="")
    ap.add_argument("--covid-adjust", type=int, default=0, help="1 = subtract the estimated COVID-vulnerability x year component from the outcome, then run DR/DML"); ap.add_argument("--event-study", type=int, default=0, help="1 = event study with and without the COVID terms (+ joint pre-trend tests)")
    ap.add_argument("--vuln-file", default=None, help="csv with columns soc|sector and vuln (default: SECTOR_VULN prior in sectors.py)"); ap.add_argument("--covid-start", type=int, default=2021); ap.add_argument("--covid-end", type=int, default=None, help="last year with a COVID term (default: year before --post-start)")
    ap.add_argument("--ref", type=int, default=2019); ap.add_argument("--es-max-rows", type=int, default=400_000)
    main(ap.parse_known_args()[0])

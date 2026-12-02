"""COVID-19 specification for worker-level repeated cross-sections (translation of AI_DiD_COVID_Adjustment_111126.ipynb).

Notebook (firm panel):   Y_it = a_i + d_t + b*(A_i x PostAI_t) + sum_{s>=2020} g_s * C_i * 1{t=s} + e_it
   C_i = PREDETERMINED COVID vulnerability.  g_s = year-specific effect of that vulnerability, so persistent differential COVID effects are
   allowed.  A single post-COVID dummy would be absorbed by the year fixed effects, which is why the notebook uses C_i x year.
Here (ACS = repeated cross-sections, no unit fixed effects) the same idea is implemented as:
   Y_it = year FE + b1*D_i + sum_{t != ref} beta_t * D_i * 1{t}  +  X_i'b2  +  sum_{s>=covid_start} g_s * C_i * 1{t=s} + e_it
   * the event-study coefficients beta_t (reference year 2019, as in the notebook) are estimated WITH the COVID terms;
   * covid_adjust_outcome() then subtracts the estimated COVID component  sum_s g_hat_s C_i 1{t=s}  from every worker's outcome, giving Y_cv, and
     the DR-DiD / DML-DiD estimators are simply re-run on Y_cv.  The AI effect is not touched because the beta_t are in the regression.
C comes from SECTOR_VULN (an assumption-based prior in sectors.py) or from your own file (--vuln-file, columns: soc|sector and vuln).
IMPORTANT: C must vary across workers.  Inside a single-industry run a sector-level C is constant and cannot be separated from the year
effects, so adjust on the POOLED data first (this module does that) and then split by industry.
Usage:  python covid_adjust.py --data data/wage_sample.parquet --outcome lw --post-start 2023 --out data/wage_sample_cv.parquet
        (writes the file with an extra column lw_cv and saves the event-study figure/tables)"""
import argparse, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import chi2
from sectors import add_sector, SECTOR_VULN

CORE = ["age", "age2", "female", "edu_somecol", "edu_ba", "edu_grad", "black", "asian", "other_race", "hispanic"]
RAW_C, ADJ_C = "#90353B", "#1A476F"

def add_vulnerability(d, vuln_file=None):
    """Adds d['covid_vuln'] rescaled to [0, 1]. From a file (soc or sector key, column 'vuln') or from SECTOR_VULN."""
    if "covid_vuln" in d.columns: return d
    if vuln_file:
        v = pd.read_csv(vuln_file); key = "soc" if "soc" in v.columns else "sector"; assert "vuln" in v.columns, "vuln file needs a column 'vuln'"
        if key == "sector": d = add_sector(d)
        v = v[[key, "vuln"]].drop_duplicates(key); v[key] = v[key].astype(str); k = d[key].astype(str)
        d = d.assign(covid_vuln=k.map(v.set_index(key).vuln)); miss = d.covid_vuln.isna().mean()
        if miss > 0: print(f"WARNING: {miss:.1%} of rows have no vulnerability in {vuln_file}; filled with the mean"); d["covid_vuln"] = d.covid_vuln.fillna(d.covid_vuln.mean())
    else:
        d = add_sector(d); d = d.assign(covid_vuln=d.sector.map(SECTOR_VULN))
    lo, hi = d.covid_vuln.min(), d.covid_vuln.max(); assert hi > lo, "covid_vuln is constant: it cannot be separated from the year effects (do not adjust inside one industry)"
    d["covid_vuln"] = (d.covid_vuln - lo) / (hi - lo); return d

def _core(d):
    """Confounders used in the regressions (same set as the pipeline); builds them from raw ACS columns when needed."""
    d = d.copy()
    if "age" not in d: d["age"] = d.AGEP; d["age2"] = d.AGEP ** 2 / 100
    if "female" not in d: d["female"] = (d.SEX == 2).astype(int)
    if "SCHL" in d and "edu_ba" not in d: d["edu_somecol"] = d.SCHL.between(18, 20).astype(int); d["edu_ba"] = (d.SCHL == 21).astype(int); d["edu_grad"] = (d.SCHL >= 22).astype(int)
    elif "edu_ba" not in d: d["edu_ba"] = d.ba
    if "RAC1P" in d and "black" not in d: d["black"] = (d.RAC1P == 2).astype(int); d["asian"] = (d.RAC1P == 6).astype(int); d["other_race"] = (~d.RAC1P.isin([1, 2, 6])).astype(int)
    if "HISP" in d and "hispanic" not in d: d["hispanic"] = (d.HISP > 1).astype(int)
    return d, [c for c in CORE if c in d.columns]

def _xmat(d, core):
    X = d[core].astype(float)
    if "ST" in d and d.ST.nunique() > 1: X = pd.concat([X, pd.get_dummies(d.ST, prefix="st", drop_first=True).astype(float)], axis=1)
    if "sector" in d and d.sector.nunique() > 1: X = pd.concat([X, pd.get_dummies(d.sector, prefix="ind", drop_first=True).astype(float)], axis=1)
    return X

def year_regression(d, ycol, core, ref, covid_start, adjust, treat="D", covid_end=9999):
    """Weighted least squares with occupation-clustered covariance.  Returns (event_study table, covariance of the D x year block, gamma table).
    adjust=True adds the COVID terms C x 1{year = s}, s >= covid_start (the notebook's covid_terms)."""
    yrs = sorted(d.year.unique()); assert ref in yrs, f"reference year {ref} not in the data ({yrs})"; evy = [t for t in yrs if t != ref]
    w = d.PWGTP.to_numpy(float); w = w / w.mean(); y = d[ycol].to_numpy(float); D = d[treat].to_numpy(float); yr = d.year.to_numpy(); cl = pd.factorize(d.soc.astype(str))[0]
    cols, names = [np.ones(len(d))], ["const"]
    for t in evy: cols.append((yr == t).astype(float)); names.append(f"yr{t}")
    cols.append(D); names.append("D")
    for t in evy: cols.append(D * (yr == t)); names.append(f"ev{t}")
    X = _xmat(d, core)
    for c in X.columns: cols.append(X[c].to_numpy()); names.append(c)
    cy = [t for t in evy if covid_start <= t <= covid_end] if adjust else []
    if adjust: C = d.covid_vuln.to_numpy(float)
    for t in cy: cols.append(C * (yr == t)); names.append(f"cv{t}")
    M = np.column_stack(cols); sd = M.std(0); keep = (sd > 0) | (np.arange(M.shape[1]) == 0); M = M[:, keep]; names = [n for n, k in zip(names, keep) if k]
    A = M.T @ (M * w[:, None]); b = M.T @ (w * y); beta = np.linalg.lstsq(A, b, rcond=None)[0]; e = y - M @ beta; Ai = np.linalg.pinv(A)
    S = M * (w * e)[:, None]; order = np.argsort(cl, kind="stable"); cs = cl[order]; start = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]; Sg = np.add.reduceat(S[order], start, axis=0)
    G = len(Sg); V = Ai @ (Sg.T @ Sg) @ Ai * G / max(G - 1, 1); idx = {n: i for i, n in enumerate(names)}
    es = pd.DataFrame({"year": evy, "coef": [beta[idx[f"ev{t}"]] for t in evy], "se": [np.sqrt(V[idx[f"ev{t}"], idx[f"ev{t}"]]) for t in evy]})
    ii = [idx[f"ev{t}"] for t in evy]; Ves = V[np.ix_(ii, ii)]
    gam = pd.DataFrame({"year": cy, "gamma": [beta[idx[f"cv{t}"]] for t in cy], "se": [np.sqrt(V[idx[f"cv{t}"], idx[f"cv{t}"]]) for t in cy]}) if cy else pd.DataFrame(columns=["year", "gamma", "se"])
    return es, Ves, gam

def wald(es, Ves, years):
    """Joint Wald test that the event-study coefficients for `years` are all zero. Returns (statistic, df, p)."""
    ix = [i for i, t in enumerate(es.year) if t in years]
    if not ix: return np.nan, 0, np.nan
    b = es.coef.to_numpy()[ix]; V = Ves[np.ix_(ix, ix)]; s = float(b @ np.linalg.pinv(V) @ b); return s, len(ix), float(chi2.sf(s, len(ix)))

def covid_adjust_outcome(d, ycol, core, ref=2019, covid_start=2021, max_rows=400_000, seed=0, covid_end=9999):
    """Returns d with column f'{ycol}_cv' = Y - sum_s g_hat_s * C * 1{year = s}, plus the gamma table (estimated on <= max_rows random rows)."""
    s = d if len(d) <= max_rows else d.sample(max_rows, random_state=seed)
    _, _, gam = year_regression(s, ycol, core, ref, covid_start, adjust=True, covid_end=covid_end); d = d.copy(); comp = np.zeros(len(d))
    for r in gam.itertuples(): comp += r.gamma * d.covid_vuln.to_numpy() * (d.year.to_numpy() == r.year)
    d[f"{ycol}_cv"] = d[ycol] - comp; print("COVID component estimated (gamma_s: effect of moving from least to most COVID-vulnerable, in outcome units):"); print(gam.round(4).to_string(index=False))
    return d, gam

def event_study_pair(d, ycol, core, ref=2019, covid_start=2021, post_start=2023, max_rows=400_000, seed=0, truth=None, stem="event_study_covid", label=None, covid_end=9999):
    """Event study with and without the COVID terms; joint pre-trend and COVID-window tests; figure + csv."""
    s = d if len(d) <= max_rows else d.sample(max_rows, random_state=seed); res = {}
    for name, adj in [("Unadjusted", False), ("COVID-adjusted", True)]:
        es, V, gam = year_regression(s, ycol, core, ref, covid_start, adj, covid_end=covid_end); es["spec"] = name; res[name] = (es, V, gam)
    pre = [t for t in sorted(s.year.unique()) if t < min(covid_start, post_start) and t != ref]; cov = [t for t in sorted(s.year.unique()) if covid_start <= t < post_start]
    tests = []
    for name, (es, V, _) in res.items():
        for what, yrs in [("pre-period (before COVID)", pre), ("COVID window, before the AI shock", cov), ("pre + COVID window", pre + cov)]:
            if not yrs: continue
            st, df, p = wald(es, V, yrs); tests.append(dict(spec=name, test=f"all D x year = 0: {what}", years=",".join(map(str, yrs)), chi2=st, df=df, p=p))
    T = pd.DataFrame(tests); ES = pd.concat([r[0] for r in res.values()]); ES["lo"], ES["hi"] = ES.coef - 1.96 * ES.se, ES.coef + 1.96 * ES.se
    ES.round(5).to_csv(f"{stem}_coefs.csv", index=False); T.round(5).to_csv(f"{stem}_pretrend_tests.csv", index=False)
    print("\nEVENT STUDY joint tests (H0: parallel trends in these years):"); print(T.round(4).to_string(index=False))
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, AX = plt.subplots(2, 2, figsize=(10, 7.4)); axs = AX[0]; axs[1].sharey(axs[0]); lab = label or ycol
    # row 2: the two GROUPS themselves (weighted mean outcome minus its reference-year value), raw vs COVID-adjusted outcome
    gam = res["COVID-adjusted"][2]; yadj = s[ycol].to_numpy(float).copy()
    for r in gam.itertuples(): yadj -= r.gamma * s.covid_vuln.to_numpy() * (s.year.to_numpy() == r.year)
    grp = {}
    for nm, yy in [("Unadjusted", s[ycol].to_numpy(float)), ("COVID-adjusted", yadj)]:
        t = pd.DataFrame({"y": yy, "w": s.PWGTP.to_numpy(float), "D": s.D.to_numpy(), "year": s.year.to_numpy()}); m = t.groupby(["D", "year"]).apply(lambda x: np.average(x.y, weights=x.w), include_groups=False).unstack(0)
        grp[nm] = m - m.loc[ref]; grp[nm].round(5).to_csv(f"{stem}_group_means_{nm.split('-')[0].lower()}.csv")
    for ax, (nm, m), col in zip(AX[1], grp.items(), (RAW_C, ADJ_C)):
        ax.axvspan(2019.5, post_start - .5, color="#F2E3A3", alpha=.45, lw=0); ax.axvspan(post_start - .5, m.index.max() + .5, color="#DCE6F1", alpha=.5, lw=0)
        ax.plot(m.index, m[1], "o-", color="#90353B", label="High AI exposure (D=1)"); ax.plot(m.index, m[0], "s--", color="#1A476F", label="Low AI exposure (D=0)")
        ax.axhline(0, color="grey", lw=.8); ax.set_xticks(sorted(s.year.unique())); ax.tick_params(axis="x", labelrotation=45); ax.set_title(f"{nm}: mean {lab} by group (relative to {ref})", fontsize=9.5); ax.set_xlabel("year"); ax.legend(fontsize=7, frameon=False)
    AX[1][0].set_ylabel(f"weighted mean {lab}\nminus {ref} value")
    for ax, (name, (es, V, _)), col in zip(axs, res.items(), (RAW_C, ADJ_C)):
        e = pd.concat([es, pd.DataFrame({"year": [ref], "coef": [0.0], "se": [0.0]})]).sort_values("year")
        ax.axvspan(2019.5, min(post_start, 2100) - .5, color="#F2E3A3", alpha=.45, lw=0); ax.axvspan(post_start - .5, e.year.max() + .5, color="#DCE6F1", alpha=.5, lw=0)
        ax.errorbar(e.year, e.coef, yerr=1.96 * e.se, fmt="o", color=col, capsize=3, ms=5); ax.plot([ref], [0], "o", mfc="white", mec=col, ms=6, zorder=4)
        ax.axhline(0, color="grey", lw=.8); ax.axvline(ref + .5, color="grey", ls=":", lw=.8); ax.set_xticks(sorted(s.year.unique())); ax.tick_params(axis="x", labelrotation=45)
        if truth is not None: ax.hlines(truth, post_start - .4, e.year.max() + .4, color="black", ls="--", lw=1, label="true effect (simulation)")
        tt = T[T.spec == name]; txt = "\n".join(f"p({r.test.split(': ')[1].replace(' (before COVID)', '').replace(', before the AI shock', '')}) = {r.p:.3f}" for r in tt.itertuples())
        ax.text(.02, .98, txt, transform=ax.transAxes, fontsize=7, va="top", bbox=dict(fc="white", ec="none", alpha=.8)); ax.set_title(name, fontsize=10, color=col); ax.set_xlabel("year (2020 has no 1-year ACS file)")
    axs[0].set_ylabel(f"high-exposure x year coefficient\n({lab}; ref. = {ref})")
    if truth is not None: axs[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.text(.5, .001, "yellow = COVID window, blue = after the AI shock; bars = 95% CI clustered by occupation", ha="center", fontsize=7); fig.suptitle("Event study before vs after the COVID-19 specification (top: high-minus-low difference; bottom: each group)", fontsize=10)
    fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(f"{stem}.png", dpi=220); print(f"saved {stem}.png, {stem}_coefs.csv, {stem}_pretrend_tests.csv"); return ES, T, res["COVID-adjusted"][2]

def load(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, low_memory=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--outcome", default="lw"); ap.add_argument("--d-rule", default=None, choices=["strict", "relaxed", "split"])
    ap.add_argument("--post-start", type=int, default=2023); ap.add_argument("--covid-start", type=int, default=2021, help="first COVID year in the data (2020 has no 1-year ACS)"); ap.add_argument("--ref", type=int, default=2019); ap.add_argument("--covid-end", type=int, default=None, help="last year with a COVID term; default = year before --post-start, so the COVID terms cannot absorb the AI effect (use 2025 to mimic the notebook, which keeps COVID terms in all years)")
    ap.add_argument("--vuln-file", default=None); ap.add_argument("--max-rows", type=int, default=400_000); ap.add_argument("--truth", type=float, default=None); ap.add_argument("--out", default=None); ap.add_argument("--stem", default="event_study_covid")
    a = ap.parse_args(); d = load(a.data); d = add_vulnerability(d, a.vuln_file); ce = a.covid_end if a.covid_end else a.post_start - 1
    if a.d_rule: d["D"] = d[f"D_{a.d_rule}"]
    elif "D_strict" in d: d["D"] = d.D_strict
    d = d[d.D.notna()].copy(); d["D"] = d.D.astype(int); d, core = _core(d)
    d, gam = covid_adjust_outcome(d, a.outcome, core, a.ref, a.covid_start, a.max_rows, covid_end=ce); event_study_pair(d, a.outcome, core, a.ref, a.covid_start, a.post_start, a.max_rows, truth=a.truth, stem=a.stem, covid_end=ce)
    if a.out: (d.to_parquet(a.out) if a.out.endswith(".parquet") else d.to_csv(a.out, index=False)); print("wrote", a.out)

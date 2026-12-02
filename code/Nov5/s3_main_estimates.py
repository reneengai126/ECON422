"""Step 3: Table 2 (wage) and Table 3 (employment): unadjusted DiD, covariate DiD, DR-DiD, DML-DiD (3 learners)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from estimators import *
XC = ["AGEP", "age2", "female", "ba", "exper"]                  # + state & 2-digit industry dummies below

def run(d, y):
    d = d.reset_index(drop=True)
    X = pd.concat([d[XC], pd.get_dummies(d.ST, prefix="st", drop_first=True),
                   pd.get_dummies(d.ind2, prefix="ind", drop_first=True)], axis=1).astype(float).to_numpy()
    yy, D, T, w, occ = d[y].to_numpy(float), d.D.to_numpy(), d.post.to_numpy(), d.PWGTP.to_numpy(float), pd.factorize(d.soc)[0]
    rows = {"Unadjusted DiD": did_2x2(yy, D, T, w), "Doubly robust DiD (parametric)": dr_did_rc(yy, D, T, X, w)}
    ols = smf.wls(f"{y} ~ D*post + AGEP + age2 + female + ba + C(ST)", d, weights=w).fit(
        cov_type="cluster", cov_kwds={"groups": occ})
    out = [{"Estimator": "Covariate-adjusted DiD (OLS)", "ATT": ols.params["D:post"], "SE": ols.bse["D:post"]}]
    out += [{"Estimator": k, "ATT": v, "SE": np.nan} for k, v in rows.items()]   # SEs: bootstrap by occupation (cluster bootstrap) or DRDID in R
    for L in ["lasso", "rf", "gbm"]:
        r = dml_did_rc(yy, D, T, X, w, occ, learner=L)
        out.append({"Estimator": f"DML-DiD ({L})", "ATT": r["ATT"], "SE": r["SE"]})
    t = pd.DataFrame(out); t["CI_low"], t["CI_high"] = t.ATT - 1.96 * t.SE, t.ATT + 1.96 * t.SE
    return t

wage = pd.read_parquet("data/raw/wage_sample.parquet");  emp = pd.read_parquet("data/raw/emp_sample.parquet")
t2 = run(wage, "lw"); t2["pct_effect"] = 100 * (np.exp(t2.ATT) - 1); print(t2.round(4))   # Table 2
t3 = run(emp, "emp"); t3["pp_effect"] = 100 * t3.ATT; print(t3.round(4))                   # Table 3 (percentage points)
t2.to_csv("table2_wage.csv"); t3.to_csv("table3_employment.csv")

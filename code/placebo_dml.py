"""Placebo test for DML-DiD: pretend the shock happened earlier, using ONLY pre-2023 data. Under conditional parallel trends the
placebo ATT should be ~0. Uses estimators.py (Chang 2020 repeated-cross-section score, cross-fitted by occupation).
Run on wage.csv (outcome 'lw') and emp.csv (outcome 'emp')."""
import time, numpy as np, pandas as pd
from scipy.stats import norm
from estimators import dml_did_rc, dr_did_rc, did_2x2

FILE, OUTCOME = "wage.csv", "lw"
LEARNERS = ["gbm"]                       # fast (~20 s per placebo at 1M+ rows); add "lasso" (~2 min each) when ready, "rf" is slowest
SAMPLE_FRAC = None                        # e.g. 0.1 for a first run on millions of rows
MAX_TRAIN = 150_000                       # learners are fitted on at most this many rows per fold (the score is still computed on every row)
XC = ["AGEP", "age2", "female", "ba"]     # + state and 2-digit industry dummies when present
# name: (last year kept, first fake-post year). 2020 is absent from the 1-year ACS, so 2019 and 2021 are adjacent in the data.
PLACEBOS = {"fake post = 2021 (pre 2017-19; 2021-22 as 'post')": (2022, 2021),
            "fake post = 2019 (pre 2017-18; drops 2021-22)":     (2019, 2019)}

d0 = pd.read_csv(FILE, low_memory=False)
if SAMPLE_FRAC: d0 = d0.sample(frac=SAMPLE_FRAC, random_state=0)

def design(d):
    X = d[XC].astype(float)
    for c, pre in [("ST", "st"), ("ind2", "ind")]:
        if c in d.columns and d[c].nunique() > 1: X = pd.concat([X, pd.get_dummies(d[c], prefix=pre, drop_first=True).astype(float)], axis=1)
    return X.loc[:, X.std() > 0]                                  # dml_did_rc standardises columns: drop constant ones

rows = []
for name, (last, cut) in PLACEBOS.items():
    d = d0[d0.year <= last].reset_index(drop=True); T = (d.year >= cut).astype(int).to_numpy()
    if T.sum() == 0 or T.sum() == len(d): print("skipping", name, ": no pre or no fake-post data"); continue
    X = design(d); y, D, w = d[OUTCOME].to_numpy(float), d.D.to_numpy(), d.PWGTP.to_numpy(float); g = pd.factorize(d.soc.astype(str))[0]
    print(f"\n{name}: n={len(d):,}, clusters={g.max()+1}, years={sorted(int(t) for t in d.year.unique())}")
    rows.append(dict(placebo=name, estimator="Unadjusted DiD", ATT=did_2x2(y, D, T, w), SE=np.nan))
    rows.append(dict(placebo=name, estimator="DR-DiD (parametric)", ATT=dr_did_rc(y, D, T, X.to_numpy(), w), SE=np.nan))
    for L in LEARNERS:
        t0 = time.time(); r = dml_did_rc(y, D, T, X.to_numpy(), w, g, learner=L, max_train=MAX_TRAIN); print(f"  DML-DiD ({L}) done in {time.time()-t0:.0f}s"); rows.append(dict(placebo=name, estimator=f"DML-DiD ({L})", ATT=r["ATT"], SE=r["SE"]))

t = pd.DataFrame(rows); t["CI_low"], t["CI_high"] = t.ATT - 1.96 * t.SE, t.ATT + 1.96 * t.SE
t["p"] = 2 * (1 - norm.cdf((t.ATT / t.SE).abs())); t["reject_5pct"] = t.p < 0.05
print("\nPlacebo ATTs (should be ~0 if conditional parallel trends is plausible):"); print(t.round(4).to_string(index=False))
t.to_csv(f"placebo_dml_{OUTCOME}.csv", index=False)

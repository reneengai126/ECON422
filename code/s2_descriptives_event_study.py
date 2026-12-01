"""Step 2: Table 1, Figures 1-2 (raw trends), event study with cluster-robust pre-trend test."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, matplotlib.pyplot as plt
d = pd.read_parquet("data/raw/wage_sample.parquet")
d["soc"] = d["soc"].astype(str)
CTRL = "AGEP + age2 + female + ba + C(ST) + C(ind2)"

# Table 1 (pre-period, weighted means by group)
pre = d[d.post == 0]
wm = lambda g, c: np.average(g[c], weights=g.PWGTP)
t1 = pd.DataFrame({k: {c: wm(g, c) for c in ["lw", "AGEP", "ba", "female", "exper"]} | {"N": len(g)}
                   for k, g in pre.groupby("D")}); t1["diff"] = t1[1] - t1[0]; print(t1.round(3))

# Figures 1-2: yearly means by group
fig, ax = plt.subplots(figsize=(5, 3))
for k, g in d.groupby("D"):
    s = g.groupby("year").apply(lambda x: np.average(x.lw, weights=x.PWGTP))
    ax.plot(s.index, s.values, marker="o", label=["Low", "Very high"][k])
ax.axvline(2022.9, ls="--", c="grey"); ax.set_ylabel("mean log real hourly wage"); ax.legend(); fig.savefig("fig1_trends.pdf")

# Event study: beta_k = D x 1(year=k), base year 2022 omitted (ChatGPT released Nov 2022)
yrs = [y for y in sorted(d.year.unique()) if y != 2022]
for y in yrs: d[f"ev{y}"] = d.D * (d.year == y)
f = "lw ~ D + C(year) + " + " + ".join(f"ev{y}" for y in yrs) + " + " + CTRL
m = smf.wls(f, d, weights=d.PWGTP).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.soc)[0]})
b = m.params[[f"ev{y}" for y in yrs]]; ci = m.conf_int().loc[b.index]
leads = [f"ev{y}" for y in yrs if y < 2022]
print("Joint test, all pre-period betas = 0:", m.wald_test(", ".join(f"{l} = 0" for l in leads), scalar=True))
fig, ax = plt.subplots(figsize=(5, 3))
ax.errorbar(yrs, b.values, yerr=[b - ci[0], ci[1] - b], fmt="o", capsize=3); ax.axhline(0, c="k", lw=.8)
ax.axvline(2022.5, ls="--", c="grey"); ax.set_xlabel("year"); ax.set_ylabel("beta_k (vs 2022)"); fig.savefig("fig3_event_study.pdf")

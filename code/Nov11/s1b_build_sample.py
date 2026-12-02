"""Step 1b: ACS PUMS (your files) + occ_exposure.csv + CPI -> data/wage_sample.parquet, data/emp_sample.parquet
Put your PUMS person files (csv or parquet; any names containing the 4-digit year, e.g. psam_pus_2019.csv) in data/acs/."""
import re, glob, numpy as np, pandas as pd
from pathlib import Path
ACS_DIR, OUT, BASE_YEAR, POST_START = Path("data/acs"), Path("data"), 2022, 2023   # post = 2023+ (ChatGPT, Nov 2022)
D_RULE = "D_strict"      # "D_strict" (Very high vs Low) | "D_relaxed" (adds ambiguous wildcard occupations) | "D_split" (High+Very high vs Low+Moderate: two groups, nothing dropped)
NEED = ["AGEP", "SEX", "SCHL", "ESR", "COW", "OCCP", "INDP", "WAGP", "WKHP", "ADJINC", "PWGTP", "ST"]
OPT = ["RAC1P", "HISP", "WKW", "WKWN"]   # weeks worked: WKW (bands, all years) and/or WKWN (numeric, newer releases only); at least one is needed
WEEKS_MODE = "wkw"       # "wkw": midpoints of the WKW bands in EVERY year (consistent measurement); "wkwn": exact WKWN where available, else WKW midpoints
WKW_MID = {1: 51.0, 2: 48.5, 3: 43.5, 4: 33.0, 5: 20.0, 6: 7.0}   # WKW 1=50-52, 2=48-49, 3=40-47, 4=27-39, 5=14-26, 6=<14 weeks
# Fallback CPI-U annual averages (1982-84=100), typed from memory: verify against BLS or run s0_download.download_cpi()
CPI_FALLBACK = {2017: 245.120, 2018: 251.107, 2019: 255.657, 2020: 258.811, 2021: 270.970, 2022: 292.655, 2023: 304.702, 2024: 313.689}

ALIASES = {"ST": ["ST", "STATE", "STATEFIP", "STATEFIPS", "STATEFP", "STATE_FIPS"], "COW": ["COW", "CLASS_OF_WORKER"],
           "YEAR": ["YEAR", "ACS_YEAR", "DATAYEAR", "SURVEY_YEAR", "SRVYEAR"]}
FALLBACK_OK = ["COW", "ST"]      # if absent: COW restriction is skipped, ST set to 0 (no state controls / state map); a warning is printed

def read_pums():
    parts = []
    for f in sorted(glob.glob(str(ACS_DIR / "*"))):
        if not f.lower().endswith((".csv", ".csv.gz", ".parquet")): continue
        head = pd.read_parquet(f).head(1) if f.endswith(".parquet") else pd.read_csv(f, nrows=1, dtype=str, encoding_errors="replace")
        if not {"AGEP", "OCCP", "PWGTP"} <= set(head.columns.str.strip().str.upper()):    # not a PUMS person file
            print(f"skipping {Path(f).name} (no AGEP/OCCP/PWGTP columns: not a PUMS person file)"); continue
        d = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f, dtype=str, low_memory=False, encoding_errors="replace")
        d.columns = d.columns.str.strip().str.upper()
        print(f"\n{Path(f).name}: {len(d):,} rows. Columns found: {list(d.columns)}")
        for std, alts in ALIASES.items():                                            # rename alternative column names
            hit = [a for a in alts if a in d.columns]
            if hit and std not in d.columns: d = d.rename(columns={hit[0]: std}); print(f"  using {hit[0]} as {std}")
        if "YEAR" in d.columns: d["year"] = pd.to_numeric(d.YEAR, errors="coerce")  # multi-year file: use the YEAR column
        else:
            yrs = set(re.findall(r"(20\d\d)", Path(f).name))
            if len(yrs) != 1: raise KeyError(f"{Path(f).name} has no YEAR column and its name does not give exactly one year")
            d["year"] = int(yrs.pop())
        miss = [c for c in NEED if c not in d.columns and c not in FALLBACK_OK]
        if miss: raise KeyError(f"{Path(f).name} lacks {miss}. Rename them via ALIASES or re-export from the PUMS file")
        for c in FALLBACK_OK:
            if c not in d.columns: print(f"  WARNING: {c} missing -> fallback (see FALLBACK_OK)"); d[c] = np.nan
        parts.append(d[[c for c in NEED + OPT + ["year"] if c in d.columns]])
    if not parts: raise FileNotFoundError(f"no PUMS person files found in {ACS_DIR.resolve()} (set ACS_DIR at the top of the script)")
    d = pd.concat(parts, ignore_index=True)
    print("rows per year:", d.year.value_counts().sort_index().to_dict())
    for c in ["WKW", "WKWN"]:
        if c not in d.columns: d[c] = np.nan
    wkwn = pd.to_numeric(d.WKWN, errors="coerce")                                   # derive WKW bands from WKWN where WKW is absent
    band = pd.cut(wkwn, [0, 13, 26, 39, 47, 49, 52], labels=[6, 5, 4, 3, 2, 1]).astype(float)
    d["WKW"] = pd.to_numeric(d.WKW, errors="coerce").fillna(band)
    nowk = d.groupby("year").WKW.apply(lambda x: x.notna().mean()); print("share with a weeks-worked value, by year:", nowk.round(3).to_dict())
    if (nowk == 0).any(): raise KeyError(f"no WKW or WKWN values for years {list(nowk[nowk == 0].index)}: re-download with s0_download (it requests both)")
    occp = pd.to_numeric(d.OCCP, errors="coerce")                                   # keep OCCP as a zero-padded 4-digit string
    d["occ"] = occp.dropna().astype(int).astype(str).str.zfill(4).reindex(d.index)
    for c in d.columns.difference(["occ"]): d[c] = pd.to_numeric(d[c], errors="coerce")
    d["vintage"] = np.where(d.year <= 2017, "2013-2017", "2018+")                   # ACS changed occupation codes in 2018
    assert d.year.min() >= 2013, "pre-2013 ACS uses other occupation codes"
    return d.drop(columns="OCCP")

def get_cpi():
    f = Path("data/raw/cpiu_annual.csv")
    if f.exists(): return pd.read_csv(f, index_col="year")["cpi"]
    print("WARNING: data/raw/cpiu_annual.csv not found, using hard-coded fallback CPI-U"); return pd.Series(CPI_FALLBACK)

def build(d, occ, cpi):
    d = d[d.AGEP.between(18, 64) & d.ESR.isin([1, 2, 3, 6])].copy()
    d["weeks_wkw"] = d.WKW.map(WKW_MID)
    d["weeks"] = d.weeks_wkw if WEEKS_MODE == "wkw" else (d.WKWN.where(d.WKWN > 0).fillna(d.weeks_wkw) if "WKWN" in d else d.weeks_wkw)               # civilians 18-64 (drops armed forces, ESR 4/5)
    d = d.merge(occ[["vintage", "occ", "occsoc", "occ_id", "category", "match_type", "sh_vh", "D_strict", "D_relaxed", "D_split"]], on=["vintage", "occ"], how="left")
    d["has_occ"] = d.occ.notna(); d["matched"] = d.category.notna()
    print("\nWeighted share of persons 18-64 by merge outcome:")
    print(d.assign(o=np.where(~d.has_occ, "no occupation (never/long ago worked)", d.match_type.fillna("occ code not in crosswalk")))
           .groupby("o").PWGTP.sum().div(d.PWGTP.sum()).round(3).to_string())
    x = d[d.has_occ].assign(ba=lambda t: (t.SCHL >= 21).astype(int))
    print("\nMatched vs unmatched (persons with an occupation), unweighted means:")
    print(x.groupby("matched")[["AGEP", "ba", "WAGP"]].mean().round(2).to_string())
    d = d[d[["D_strict", "D_relaxed", "D_split"]].notna().any(axis=1)].copy()        # keep every row that has a group under ANY rule (robustness file)
    miss = sorted(set(d.year.unique()) - set(cpi.index))
    if miss: raise KeyError(f"no CPI for years {miss}: run s0_download.download_cpi(y1=max year) or extend data/raw/cpiu_annual.csv")
    d["D"] = d[D_RULE]; d["post"] = (d.year >= POST_START).astype(int)
    d["emp"] = d.ESR.isin([1, 2]).astype(int)
    d["female"] = (d.SEX == 2).astype(int); d["ba"] = (d.SCHL >= 21).astype(int)
    d["exper"] = (d.AGEP - 18).clip(lower=0); d["age2"] = d.AGEP ** 2 / 100
    d["ind2"] = d.INDP.fillna(0).astype(int).astype(str).str.zfill(4).str[:2]       # crude; INDP codes were revised in 2018 and 2022
    d["soc"] = d.occ_id                                                              # cluster id used by s2-s5
    d["ST"] = d.ST.fillna(0).astype(int); d["PWGTP"] = d.PWGTP.astype(float)
    if "PUMA" in d:   # PUMA codes are only unique within a state, and the PUMA boundaries changed in 2022 (2010 PUMAs for 2012-2021, 2020 PUMAs from 2022)
        d["puma_vintage"] = np.where(d.year >= 2022, 2020, 2010); d["puma_id"] = d.ST * 100000 + pd.to_numeric(d.PUMA, errors="coerce").fillna(0).astype(int)
    cow_ok = d.COW.isin([1, 2, 3, 4, 5]) if d.COW.notna().any() else pd.Series(True, index=d.index)   # skipped if COW absent
    steps = [("employed (ESR 1,2)", d.emp == 1), ("wage/salary worker (COW)", cow_ok), ("WAGP > 0", d.WAGP > 0),
             ("WKHP > 0", d.WKHP > 0), ("weeks worked > 0", d.weeks > 0), ("ADJINC present", d.ADJINC > 0)]
    m, rows = pd.Series(True, index=d.index), []
    for name, c in steps: m &= c; rows.append((name, int(m.sum())))
    print("\nWage-sample filter waterfall (rows remaining):"); [print(f"  {n:28s}{k:>12,}") for n, k in rows]
    w = d[m].copy()
    scale = 1e6 if w.ADJINC.median() > 100 else 1.0                                 # ADJINC: 1,013,097 (6 implied decimals) or 1.013097
    print(f"ADJINC median {w.ADJINC.median():,.4f} -> divisor {scale:,.0f}")
    hourly = w.WAGP * (w.ADJINC / scale) / (w.weeks * w.WKHP)
    w["lw"] = np.log(hourly * cpi[BASE_YEAR] / w.year.map(cpi))                     # constant BASE_YEAR dollars
    print("hourly wage quantiles ($):", hourly.quantile([.01, .1, .5, .9, .99]).round(2).to_dict())
    keep = w.lw.between(np.log(3), np.log(500)); print(f"trimmed {1 - keep.mean():.2%} of wage records outside $3-$500/hour (real, {BASE_YEAR} dollars)")
    return w[keep], d      # both still contain D_strict / D_relaxed / D_split; main() writes the chosen-rule and the all-rules files

if __name__ == "__main__":
    occ = pd.read_csv(OUT / "occ_exposure.csv", dtype={"occ": str})
    wage, emp = build(read_pums(), occ, get_cpi())
    print("\nPost years present:", sorted(wage[wage.post == 1].year.unique()) or "NONE -> only pre-period checks (event study leads, placebo DiD) are possible")
    print("\nWage sample, persons by year x group:"); print(wage.groupby(["year", "D"]).size().unstack().to_string())
    print("clusters (occupations):", wage.soc.nunique(), "| share of clusters with mixed D:", round((wage.groupby("soc").D.nunique() > 1).mean(), 3))
    wage.to_parquet(OUT / "wage_allrules.parquet"); emp.to_parquet(OUT / "emp_allrules.parquet")      # input of chang_robustness.py
    wage, emp = wage[wage.D.notna()].assign(D=lambda t: t.D.astype(int)), emp[emp.D.notna()].assign(D=lambda t: t.D.astype(int))
    wage.to_parquet(OUT / "wage_sample.parquet"); emp.to_parquet(OUT / "emp_sample.parquet")
    print("saved:", wage.shape, emp.shape)

"""Step 1a: BLS AI-exposure CSV + Census occupation crosswalk -> data/occ_exposure.csv
One row per (ACS occupation-code vintage, OCCP code) with the BLS exposure category and an audit trail.
Inputs (put in data/raw/): ai-exposure-categories.csv, crosswalk_data.csv"""
import re, numpy as np, pandas as pd
from pathlib import Path
RAW, OUT = Path("data/raw"), Path("data")
CATS = ["Low", "Moderate", "High", "Very high"]

# Excel turned 35 management SOC codes into dates ("11-2011" -> "Nov-11"; only major group 11 is affected). Repaired by title,
# then verified below (last two digits agree with the damaged value and codes are strictly increasing in file order).
FIX = {"advertising and promotions managers": "11-2011", "marketing managers": "11-2021", "sales managers": "11-2022",
 "public relations managers": "11-2032", "fundraising managers": "11-2033", "administrative services managers": "11-3012",
 "facilities managers": "11-3013", "computer and information systems managers": "11-3021", "financial managers": "11-3031",
 "industrial production managers": "11-3051", "purchasing managers": "11-3061",
 "transportation, storage, and distribution managers": "11-3071", "compensation and benefits managers": "11-3111",
 "human resources managers": "11-3121", "training and development managers": "11-3131",
 "farmers, ranchers, and other agricultural managers": "11-9013", "construction managers": "11-9021",
 "education and childcare administrators, preschool and daycare": "11-9031",
 "education administrators, kindergarten through secondary": "11-9032", "education administrators, postsecondary": "11-9033",
 "education administrators, all other": "11-9039", "architectural and engineering managers": "11-9041",
 "food service managers": "11-9051", "gambling managers": "11-9071",
 "entertainment and recreation managers, except gambling": "11-9072", "lodging managers": "11-9081",
 "medical and health services managers": "11-9111", "natural sciences managers": "11-9121",
 "postmasters and mail superintendents": "11-9131", "property, real estate, and community association managers": "11-9141",
 "social and community service managers": "11-9151", "emergency management directors": "11-9161",
 "funeral home managers": "11-9171", "personal service managers, all other": "11-9179", "managers, all other": "11-9199"}

def load_bls():
    b = pd.read_csv(RAW / "ai-exposure-categories.csv", dtype=str, encoding="utf-8-sig")
    b = b.rename(columns={"Occupation": "title", "2025 National Employment Matrix code": "raw_code",
                          "Employment, 2025": "emp25", "Relative AI exposure": "cat"})
    b = b[b.cat.isin(CATS)].reset_index(drop=True)                         # drops the footnote rows at the bottom
    b["emp25"] = pd.to_numeric(b.emp25.str.replace(",", ""), errors="coerce")  # thousands of jobs
    bad = ~b.raw_code.str.fullmatch(r"\d\d-\d{4}")
    b["code"] = b.raw_code.where(~bad, b.title.str.lower().map(FIX))
    assert b.code.notna().all(), b[b.code.isna()].title.tolist()
    assert (b.raw_code[bad].str[-2:] == b.code[bad].str[-2:]).all(), "repair disagrees with damaged value"
    b["code6"] = b.code.str.replace("-", "")
    assert b.code6.is_monotonic_increasing and not b.code6.duplicated().any(), "codes out of order or duplicated"
    print(f"BLS: {len(b)} occupations; repaired {bad.sum()} Excel-damaged codes;", b.cat.value_counts().to_dict())
    return b

def load_crosswalk():
    try: x = pd.read_csv(RAW / "crosswalk_data.csv", dtype=str)
    except UnicodeDecodeError: x = pd.read_csv(RAW / "crosswalk_data.csv", dtype=str, encoding="latin-1")
    x.columns = ["hdr", "c2000_1", "c2000_5", "c2000_04", "c2005_09", "c2010_12", "c1317", "c18",
                 "s2000_1", "s2000_5", "s2000_04", "s2005_09", "s2010_12", "s1317", "s18", "title"]
    def vint(occ, soc, label):
        v = x[[occ, soc, "title"]].dropna(subset=[occ, soc]).copy(); v.columns = ["occ", "occsoc", "title"]
        v["occ"] = v.occ.str.strip().str.zfill(4); v["occsoc"] = v.occsoc.str.strip().str.upper(); v["vintage"] = label
        return v[v.occsoc.str.fullmatch(r"[0-9XY]{6}")]                    # drops 'not applicable' placeholder rows
    return pd.concat([vint("c1317", "s1317", "2013-2017"), vint("c18", "s18", "2018+")], ignore_index=True)

def match(s, b):
    """BLS candidates for a Census OCCSOC code (may contain X/Y wildcards). Tiered: exact, then shared 5- or 4-digit prefix
    (covers SOC 2010 codes that were split or merged in SOC 2018 and BLS aggregate codes such as 13-1020)."""
    w = re.search("[XY]", s)
    if w:   hit, mt = (b[b.code6.str.startswith(s[:w.start()])], "wildcard") if w.start() >= 2 else (b.iloc[0:0], "wildcard")
    else:
        hit, mt = b[b.code6 == s], "exact"
        if hit.empty: hit, mt = b[b.code6.str[:5] == s[:5]], "prefix5"
        if hit.empty: hit, mt = b[b.code6.str[:4] == s[:4]], "prefix4"
    cats = hit.cat.unique()
    if hit.empty: return dict(category=None, match_type="unmatched", n_codes=0, sh_vh=np.nan, sh_low=np.nan, sh_hi=np.nan, side=np.nan, emp=0.0)
    e = hit.emp25.fillna(hit.emp25.mean()); hi = hit.cat.isin(["High", "Very high"]); sides = hi.unique()
    return dict(category=cats[0] if len(cats) == 1 else None, match_type=mt if len(cats) == 1 else "ambiguous_" + mt,
                n_codes=len(hit), sh_vh=e[hit.cat == "Very high"].sum() / e.sum(), sh_low=e[hit.cat == "Low"].sum() / e.sum(), sh_hi=e[hi].sum() / e.sum(), side=float(sides[0]) if len(sides) == 1 else np.nan, emp=e.sum())

if __name__ == "__main__":
    b, xw = load_bls(), load_crosswalk()
    m = pd.DataFrame([match(s, b) for s in xw.occsoc])
    occ = pd.concat([xw, m], axis=1)
    occ["occ_id"] = occ.occsoc.str.replace(r"[XY].*", "", regex=True).str[:5]   # harmonised occupation cluster id across vintages
    occ = occ.drop_duplicates(["vintage", "occ"])
    # Treatment rules. strict: only occupations whose BLS candidates all share one category (Very high=1, Low=0).
    # relaxed: also assign when >= SHARE of the candidates' 2025 employment is Very high (1) or Low (0).
    SHARE = 0.8
    occ["D_strict"] = occ.category.map({"Very high": 1, "Low": 0})
    occ["D_relaxed"] = np.where(occ.sh_vh >= SHARE, 1, np.where(occ.sh_low >= SHARE, 0, np.nan))
    occ["D_relaxed"] = occ.D_relaxed.where(occ.D_relaxed.notna(), occ.D_strict)
    # D_split: TWO groups only - high exposure (High + Very high) = 1 vs the rest (Low + Moderate) = 0; keeps the middle categories instead of dropping them.
    # An occupation gets a side when all its BLS candidates are on one side, or >= SHARE of their employment is.
    occ["D_split"] = np.where(occ.side.notna(), occ.side, np.where(occ.sh_hi >= SHARE, 1, np.where(occ.sh_hi <= 1 - SHARE, 0, np.nan)))
    for v, g in occ.groupby("vintage"):
        print(f"\n{v}: {len(g)} ACS occupation codes"); print((g.groupby("match_type").emp.sum() / g.emp.sum()).round(3).rename("share of BLS employment"))
        print(g.match_type.value_counts().rename("n codes").to_string()); print(g.category.value_counts(dropna=False).to_string())
    for v, g in occ.groupby("vintage"):
        tot = g.emp.sum()
        for r in ["D_strict", "D_relaxed", "D_split"]:
            print(f"{v} {r}: share of employment with D defined = {g.emp[g[r].notna()].sum() / tot:.2f}; D=1: {g.emp[g[r] == 1].sum() / tot:.2f}; D=0: {g.emp[g[r] == 0].sum() / tot:.2f}")
    occ.to_csv(OUT / "occ_exposure.csv", index=False)
    print("\nlargest ambiguous occupations (inspect; relax later with sh_vh/sh_low if you want):")
    print(occ[occ.match_type.str.startswith("ambig")].sort_values("emp", ascending=False)[["vintage", "occ", "occsoc", "title", "n_codes", "sh_vh"]].head(12).to_string())

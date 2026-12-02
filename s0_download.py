"""Step 0: download raw data. Run once:  export CENSUS_API_KEY=...   (never hard-code or share the key)
 - ACS 1-year PUMS via the Census API, one request per (year, state), cached as parquet in data/raw/
 - BLS AI exposure categories (xlsx) and BLS occupational coverage crosswalk (xlsx)
 - CPI-U (BLS public API v1, no key needed for <=10 years) for the real-wage deflator
Not run in the authoring sandbox (it cannot reach census.gov/bls.gov): test with ONE year/state first."""
import os, time, requests, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
KEY = os.environ["CENSUS_API_KEY"]
RAW = Path("data/raw"); RAW.mkdir(parents=True, exist_ok=True)
YEARS = [2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]          # no standard 2020 1-year file. 2025 PUMS: release date was still TBD in Nov 2026; skipped automatically while unavailable
STATES = [1,2,4,5,6,8,9,10,11,12,13,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
          41,42,44,45,46,47,48,49,50,51,53,54,55,56]            # 50 states + DC (FIPS)
WANT = ["AGEP","SEX","SCHL","ESR","COW","OCCP","INDP","WAGP","WKHP","WKW","WKWN","ADJINC","PWGTP","RAC1P","HISP","ST","PUMA"]   # PUMA = finest geography in the public ACS microdata (no ZIP code exists in PUMS)
UA = {"User-Agent": "research-project (your_email@university.edu)"}   # bls.gov rejects anonymous clients

def get_json(url, params=None, tries=5):
    for i in range(tries):
        r = requests.get(url, params=params, headers=UA, timeout=120)
        if r.status_code == 200: return r.json()
        if r.status_code == 204: return []
        if r.status_code == 404: raise FileNotFoundError(url)
        print("HTTP", r.status_code, r.text[:200]); time.sleep(2 ** i)
    raise RuntimeError(f"failed: {url}")

def pums_vars(year):
    """Variables available that year; the SOC variable is named differently across releases (SOCP, SOCP12, SOCP18 ...)."""
    v = get_json(f"https://api.census.gov/data/{year}/acs/acs1/pums/variables.json")["variables"]
    soc = [k for k in v if k.startswith("SOCP")]
    miss = [k for k in WANT if k not in v]
    if miss: print(f"  {year}: not available -> {miss}")
    return [k for k in WANT if k in v] + soc

def download_pums(years=YEARS, states=STATES):
    for y in years:
        try: cols = pums_vars(y)
        except FileNotFoundError: print(f"{y}: PUMS not available from the Census API yet - skipped"); continue
        print(y, "variables:", cols)
        for st in states:
            f = RAW / f"pums_{y}_{st:02d}.parquet"
            if f.exists() and set(cols) - {"state"} <= set(pq.read_schema(f).names): continue   # cached AND has every requested column
            rows = get_json(f"https://api.census.gov/data/{y}/acs/acs1/pums",
                            {"get": ",".join(cols), "for": f"state:{st:02d}", "key": KEY})
            if not rows: continue
            df = pd.DataFrame(rows[1:], columns=rows[0]).drop(columns=["state"], errors="ignore")
            df.to_parquet(f); time.sleep(0.3)
        print("done", y)

def download_bls():
    for url, name in [("https://www.bls.gov/emp/ind-occ-matrix/ai-exposure-categories.xlsx", "bls_ai_exposure.xlsx"),
                      ("https://www.bls.gov/emp/classifications-crosswalks/nem-occupational-coverage.xlsx", "bls_occ_coverage.xlsx")]:
        r = requests.get(url, headers=UA, timeout=120); r.raise_for_status(); (RAW / name).write_bytes(r.content)

def download_cpi(y0=2017, y1=2025):
    r = requests.post("https://api.bls.gov/publicAPI/v1/timeseries/data/", headers=UA, timeout=120,
                      json={"seriesid": ["CUUR0000SA0"], "startyear": str(y0), "endyear": str(y1)}).json()
    d = pd.DataFrame(r["Results"]["series"][0]["data"]); d = d[d.period.str.match(r"M(0[1-9]|1[0-2])")]
    cpi = d.assign(value=d.value.astype(float), year=d.year.astype(int)).groupby("year").value.agg(["mean", "count"])
    assert (cpi["count"] == 12).all(), "incomplete year in CPI"
    cpi["mean"].rename("cpi").to_csv(RAW / "cpiu_annual.csv")

if __name__ == "__main__":
    # smoke test first:  download_pums(years=[2023], states=[13])   # Georgia only
    download_bls(); download_cpi(); download_pums()

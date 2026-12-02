"""Make reduced COPIES of wage_sample.parquet and emp_sample.parquet without the weak-overlap sectors, then re-run chang_pipeline.py on them.
Originals are only read; the copies go to --out-dir (default data/reduced) and the script refuses to write over an input.
 python drop_industries_rerun.py --wage data/wage_sample.parquet --emp data/emp_sample.parquet
 options: --drop FIN_RE,CONSTR,... (default: FIN_RE,CONSTR,PROF_ADMIN,PUBADMIN,AGR_MIN,MANUF)  --post-start 2023 --last-year 2025  --covid-adjust 1 --event-study 1  --also-full 1
 --also-full 1 additionally runs the SAME pipeline on the unreduced files (outputs in <outdir>/full) so the two can be compared.  --skip-run 1 only writes the copies.
Outputs: <out-dir>/wage_sample_reduced.parquet, emp_sample_reduced.parquet, sector_counts_before_after.csv, and chang_pipeline results in <out-dir>/chang_reduced (and /chang_full)."""
import argparse, subprocess, sys, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sectors import add_sector
HERE = Path(__file__).parent

def reduce_copy(src, dst, drop):
    src, dst = Path(src).resolve(), Path(dst).resolve(); assert src != dst, "refusing to overwrite the input file"
    d = pd.read_parquet(src); d = add_sector(d) if "sector" not in d else d; before = d.sector.value_counts().rename("rows_before")
    bad = [s for s in drop if s not in set(d.sector)]; assert not bad, f"sector(s) not found in {src.name}: {bad}; available: {sorted(d.sector.dropna().unique())}"
    r = d[~d.sector.isin(drop)].copy(); r.to_parquet(dst, index=False); after = r.sector.value_counts().rename("rows_after"); T = pd.concat([before, after], axis=1).fillna(0).astype(int); T["dropped"] = T.rows_after == 0
    print(f"{src.name}: {len(d):,} -> {len(r):,} rows ({1 - len(r) / len(d):.0%} removed); sectors kept: {sorted(r.sector.unique())}"); return T

def main(a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); drop = [s.strip() for s in a.drop.split(",") if s.strip()]; tabs = {}
    for k, src in (("wage", a.wage), ("emp", a.emp)):
        if src: tabs[k] = reduce_copy(src, out / f"{k}_sample_reduced.parquet", drop)
    pd.concat(tabs, axis=1).to_csv(out / "sector_counts_before_after.csv")
    if a.skip_run: return
    runs = [("reduced", lambda k, s: out / f"{k}_sample_reduced.parquet")] + ([("full", lambda k, s: Path(s))] if a.also_full else [])
    for tag, path in runs:
        for k, outcome, src in (("wage", "lw", a.wage), ("emp", "emp", a.emp)):
            if not src: continue
            cmd = [sys.executable, str(HERE / "chang_pipeline.py"), "--data", str(path(k, src)), "--outcome", outcome, "--post-start", str(a.post_start), "--last-year", str(a.last_year), "--outdir", str(out / f"chang_{tag}"),
                   "--covid-adjust", str(a.covid_adjust), "--event-study", str(a.event_study)] + (["--d-rule", a.d_rule] if a.d_rule else []) + (["--max-rows", str(a.max_rows)] if a.max_rows else [])
            print("\n>>", " ".join(cmd), flush=True); subprocess.run(cmd, check=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--wage", default="data/wage_sample.parquet"); ap.add_argument("--emp", default="data/emp_sample.parquet"); ap.add_argument("--out-dir", default="data/reduced")
    ap.add_argument("--drop", default="FIN_RE,CONSTR,PROF_ADMIN,PUBADMIN,AGR_MIN,MANUF"); ap.add_argument("--post-start", type=int, default=2023); ap.add_argument("--last-year", type=int, default=2025)
    ap.add_argument("--covid-adjust", type=int, default=1); ap.add_argument("--event-study", type=int, default=1); ap.add_argument("--d-rule", default=None); ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--also-full", type=int, default=0); ap.add_argument("--skip-run", type=int, default=0); main(ap.parse_args())

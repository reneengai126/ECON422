ECON 422 - COVID-19 specification, event study, CI markers and geography  (v7, builds on v4_robust)
===========================================================================================

NEW / CHANGED FILES
  covid_adjust.py       NEW   notebook's COVID specification for worker-level repeated cross-sections + event study (raw vs adjusted) + joint pre-trend tests
  covid_compare.py      NEW   before/after forest plot of every estimator (reads the two chang_pipeline summary files)
  geo.py                NEW   state/region/division metadata + shapefile-free US tile map
  geo_analysis.py       NEW   maps of wages/employment/exposure + DR and DML ATT by state, region, division (+ PUMA descriptive)
  chang_pipeline.py     EDIT  new flags --covid-adjust --event-study --vuln-file --covid-start --covid-end --ref --es-max-rows
  industry_dr_dml.py    EDIT  95% CIs on the DR squares and the no-cross-fit triangles; --d-rule (default Very high vs Low); --covid-adjust
  sectors.py            EDIT  SECTOR_VULN prior (COVID vulnerability by sector)  <- ASSUMPTION; replace with an occupation-level file
  synthetic_data.py     EDIT  covid_vuln_w/_e (sector COVID shock), all_states, state_het, PUMA columns, truth_by()
  s0_download.py / s1b_build_sample.py  EDIT  request PUMA; build puma_id and puma_vintage
  (dml_core.py, s1a, chang_robustness.py, honest_did_synthetic.py unchanged)

1. COVID-19 SPECIFICATION  (task 1)
  Notebook:  Y_it = a_i + d_t + b*(A_i x PostAI_t) + sum_{s>=2020} g_s C_i 1{t=s} + e_it ; C_i = predetermined COVID vulnerability.
  A single post-COVID dummy is absorbed by year effects, so the notebook uses C_i x year.  ACS has no unit FE, so here:
     Y = year FE + D + sum_t beta_t D 1{t} + X'b + sum_{s in COVID window} g_s C 1{t=s};  reference year 2019 (as in the notebook).
  The estimated COVID component sum_s g_hat_s C 1{t=s} is subtracted from every worker's outcome (column lw_cv / emp_cv), then DR-DiD and
  DML-DiD are re-run on it.  C = SECTOR_VULN by default; BETTER: --vuln-file with columns soc,vuln (occupation-level, varies within industry).
  Default COVID window = covid_start (2021; no 2020 1-year ACS) .. post_start-1, so that the COVID terms cannot absorb the AI effect.
  --covid-end 2025 mimics the notebook (COVID terms in every year) but the g_s of the AI years are then partly identified from
  sector-differences in AI effects: use it only as a robustness check.
  Commands
    python chang_pipeline.py --data data/wage_sample.parquet --outcome lw --post-start 2023 --last-year 2025 --outdir out --covid-adjust 0
    python chang_pipeline.py --data data/wage_sample.parquet --outcome lw --post-start 2023 --last-year 2025 --outdir out --covid-adjust 1 --event-study 1
    python covid_compare.py out/chang_lw_summary.csv out/chang_lw_cvadj_summary.csv --label "log wage"
    python covid_adjust.py --data data/wage_sample.parquet --outcome lw --post-start 2023 --out data/wage_sample_cv.parquet   # adjusted file for split_by_industry
  Event study outputs: <prefix>chang_lw_event_study.png (left: unadjusted, right: COVID-adjusted), *_coefs.csv, *_pretrend_tests.csv
  (joint Wald tests: pre-period, COVID window, both).  READ THE TESTS, NOT JUST THE PICTURE: a failure to reject with wide CIs is weak evidence.
  If the real data end in 2022 use --post-start 2021 (placebo): then 2021-22 are 'post' and the pre-trend test covers 2017-18 only.
  Industry runs: adjust on the POOLED data first.  python industry_dr_dml.py --data wage.parquet --covid-adjust 1 ...   (single file), or
  covid_adjust.py --out, then split_by_industry.py, then industry_dr_dml.py --industry-dir ... --outcome lw_cv.

2. CIs ON THE INDUSTRY FOREST PLOTS  (task 2)
  Fig 1 of industry_dr_dml.py now draws 95% CIs for all three estimators: DML cross-fitted (circle), DR-DiD (square), DML without
  cross-fitting (triangle).  The CSV has lo_dr/hi_dr/lo_naive/hi_naive.  The triangle's SE does not account for in-sample overfitting, so its
  interval is optimistic; it is shown to make that visible.  Groups: Very high exposure (D=1) vs Low (D=0) via D_strict (--d-rule to change).

3. GEOGRAPHY  (task 3)
  * ZIP codes are NOT in the public ACS microdata.  The finest geography is PUMA (>=100k people, inside states).  PUMA boundaries changed
    in 2022 (2010 vintage for 2012-2021, 2020 vintage from 2022), so a 2017-2025 PUMA panel needs a PUMA-to-PUMA crosswalk (Census/MCDC
    Geocorr).  Hence the DiD subgroup analysis uses state, Census region and division (stable); PUMA is only used descriptively (one vintage).
  * s0_download.py now requests PUMA; s1b_build_sample.py creates puma_id and puma_vintage.  Re-run both to use it.
  * python geo_analysis.py --data data/wage_sample.parquet --outcome lw --post-start 2023 --last-year 2025 --covid-adjust 1
    DML is fitted ONCE on the pooled sample; subgroup ATT = aggregated orthogonal score within the geography (clustered by occupation).
    DR-DiD is re-estimated within each geography.  Tile maps need no shapefile; a choropleth would need the Census state/PUMA shapefile.
  * State cells are small: --min-cell / --min-occ control which states are reported; grey tiles = not estimable.  The heterogeneity
    chi-square treats estimates as independent (they share occupations) and is only a rough guide.

TESTED ON SYNTHETIC DATA ONLY (sector COVID shock + state-specific effects).  No real ACS data were available in the sandbox, so the real-data runs have
not been executed.  Synthetic results validate the code, they are not findings.

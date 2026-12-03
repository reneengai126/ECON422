# Effect of AI Exposure on Wages and Employment: A Double/Debiased Machine Learning Difference-in-Differences (DML-DiD) Approach 

ECON 422 - Fall 2026

Renee Ngai

## Introduction
Previous research from a paper by Brynjolfsson, Chandar, and Chen that analyzed payroll records from ADP that looked at employment of 22-25 year olds in high AI exposure jobs is dropping, but experienced workers showed no gap.  A paper by Hosseini and Lichtinger analyzed resume data on 65 million workers and found that junior employment at AI adopting firms that posted roles on AI integration showed a fall of employment at 9% compared to non-adopters for junior roles. Previous research both established a drop in employment for junior roles in firms with high AI exposure but not a drop in employment in senior roles. 
While research from the ADP payroll records analysis found that employment from 22-25 years old junior have declined, Yale’s budget lab research found no economy wide disruption through July 2025 from CPS data. The paper from Hosseini and Lichtinger looked at resume and job posting data to define A integration, while the research by Brnnjolffson, Chlandar, and Chen, looked at ADP payroll records while doing their analysis. The disagreement may be partly apparent because  studies looked at different variables. They looked at mplyoment stocks, vacancies, hours or earnings and compared occupations or adopting firms. Therefore, since they looked at different datasets and hav different targets, the results are a bit different. 
Previous research have established that higher AI exposure resulted in lower employment rates for junior workers, there has not been any research to establish a casual inference through differenc in differences methods/ In addition, previous research only looked at high vs. low AI exposure in different age groups, there has not been any articles I found comparing AI exposure levels effect on employment in different industries, because different industries have different levels and styles of AI integration. The information technology industry is one of the most interesting industries to study because they are the first ones to adopt AI technologies.

In addition, no study has ever done a DML - DR DD analysis on AI exposure on employment and wages levels stratified across industries. This is a very robust analysis that will help solidify the robust effects of AI exposure high vs. low on a differences in differences comparison approach across multiple demographics.

## How to Use/Run

RUN ORDER (run from inside this folder; pip install pandas numpy scipy scikit-learn matplotlib pyarrow)

Industry specific run (After  downloading the data through running s0_download.py and crosswalk)
```bash
 1. python split_by_industry.py data/wage_sample.parquet      one file per industry in data/by_industry/  (also run on emp_sample.parquet)
 2.      python industry_dr_dml.py --industry-dir data/by_industry --stem wage_sample --outcome lw  --post-start 2021 --last-year 2022
      python industry_dr_dml.py --industry-dir data/by_industry --stem emp_sample  --outcome emp --post-start 2021 --last-year 2022
    Once 2023-2024 are added: --post-start 2023 --last-year 2024.   Add --learner lasso|rf, --max-rows 150000 for speed.
```

Running the Whole Linear DiD, DR DD and DML DiD Pipeline:

 ``` bash
 3.   python chang_pipeline.py --data SYNTHETIC_parallel.csv --outcome lw --post-start 2023 --truth SYNTHETIC_parallel_truth.csv  
py drop_industries_rerun.py --wage data/wage_sample.parquet --emp data/emp_sample.parquet --also-full
```

Running the AI Exposure Event Study 
```
4. py ai_exposure_event_study.py --acs-file "C:\Users\ngair\Downloads\acs_pums_2017_2022.csv" --exposure-file "C:\Users\ngair\Downloads\overleaf_project\code\data\raw\bls_ai_exposure.xlsx" --occp-crosswalk-2010 "C:\path\2010_crosswalk.xlsx" --occp-crosswalk-2018 "C:\path\2018_crosswalk.xlsx" --outdir results_continuous
 ```

## Results

Results can be found in the graphs section of the repository.

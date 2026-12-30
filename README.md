# Emergency department time intervals

Python 3.13. Install dependencies with `python -m pip install -r requirements.txt`.

## Inputs

- [NHAMCS](https://www.cdc.gov/nchs/nhamcs/documentation/index.html) emergency department public-use ASCII archives, ED2018.zip through ED2022.zip.
- [MC-MED 1.0.1](https://physionet.org/content/mc-med/1.0.1/) `visits.csv` and `orders.csv` in original row order. Individual authorization and a PhysioNet data use agreement are required.

Keep inputs and outputs in authorized storage outside the repository.

## Run

```sh
python -B run.py --nhamcs /path/to/archives --mcmed /path/to/data --out /path/to/results
```

Use a new output directory. Omit either input for a single source. Group comparisons and plots require both sources.

## Outputs

- `overall.csv`, `minutes.csv`, `older_difference.csv` — classification, time course and paired threshold differences.
- `calibration.csv`, `fixed_cutoffs.csv` — count matching and fixed-cutoff estimates.
- `survey_*.csv`, `mc_*.csv` — cohort summaries, timing checks and sensitivity analyses.
- `groups/` — aggregate group estimates, contrasts and multiplicity adjustments.
- `coverage.png`, `older_adults.png` — time course and threshold comparisons.

Times are in minutes. Counts are unweighted unless annualized. NHAMCS estimates use survey weights. Stanford resampling uses patients.

In the interval summaries, `e` counts boarding above the cutoff, `l` counts total stays over 480 minutes and `m` counts the former without the latter. At a given minute, `h` counts visits still boarding and `g` counts those still boarding without exceeding 480 minutes. `fix` and `cond` report 100 × g/e and 100 × g/h. The default time point is 60 minutes. Suffixes `_lo` and `_hi` denote 95% limits.

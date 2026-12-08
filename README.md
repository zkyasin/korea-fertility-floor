# Does fertility have a floor? South Korea and the UN's Bayesian projections

Code for our project in Forecasting and Predictive Analytics (CentraleSupélec). Since 2010, every
edition of the UN World Population Prospects has projected that South Korean fertility would
rebound, while it fell to 0.72 children per woman in 2023. We test the UN's past forecasts against
what happened, find where the rebound comes from in the UN model, and re-run a re-implementation of
that model without it.

## Reproduce

Python 3.12.

    pip install -r requirements.txt
    python src/download_data.py      # public UN data, about 40 MB, into data/
    python src/minitfr.py            # three fits of the re-implemented UN model, about a minute
    python src/experiments.py        # experiments with the model, numbers in results/results.json
    python src/hindcast_vs_realtime.py  # our model on the footing of the UN's 2019 edition, about a minute

    python src/vintage_paths.py      # analyses of the UN's past editions, numbers printed
    python src/interval_misses.py
    python src/coverage.py
    python src/unit_root_power.py
    python src/stakes_2100.py

Charts go to `figures/`. Add `--slides` to get the slide version in `figures/slides/`.

The report is `report/report.tex`, built from the charts in `figures/` with
[Tectonic](https://tectonic-typesetting.github.io): `cd report && tectonic -X compile report.tex`.

## Contents

The talk rests on four experiments: (1) a real-time test of the UN's past intervals, (2) our
re-implementation of the UN model, tested in hindcast, (3) a Monte Carlo power study of the
Dickey-Fuller test, (4) Korea without the rebound.

| Script | Experiment | Slides | Result |
|---|---|---|---|
| `vintage_paths.py` | | 2 | Every UN edition since 2010 projected a Korean rebound. |
| `interval_misses.py` | 1 | 7 | Korea's 2020-25 fertility (0.77) fell below the 95% interval of all four editions from 2012 to 2019. |
| `coverage.py` | 1 | 8, 9, 10 | 26-37% of below-replacement countries ended 2020-25 below the UN's 95% interval, against 2.5% expected. |
| `minitfr.py` | 2, 4 | 9, 10, 12 | Re-implementation of the UN fertility model (Alkema et al. 2011; Raftery et al. 2014) in NumPyro. |
| `experiments.py` | 2, 4 | 9, 10, 12, backup | Hindcast coverage, prior sensitivity, Korea without the rebound, fertility and world population to 2100. |
| `hindcast_vs_realtime.py` | 2 | 9 | With the UN's 2019 data as published, our model covers 68% of 2020-25 outcomes, like the UN (63%); with today's revised data, 92%. |
| `unit_root_power.py` | 3 | 11 | At the pace of the UN path for Korea, a Dickey-Fuller test detects the pull back to the mean 5% of the time with 35 years of data. |
| `stakes_2100.py` | 4 | 12 | Without the rebound, the 26 lowest-fertility countries have 145 million fewer people in 2100 (UN variants). |

`common.py` holds the paths, the UN data readers and the chart style.

## Data

All public: the UN World Population Prospects 2010 to 2024, from the official `wpp` data packages
of the UN Population Division (CRAN and github.com/PPgp) and the WPP 2024 CSV files, and the total
fertility rate published by Statistics Korea.

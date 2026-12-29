# Did California's Tobacco Tax Work? A Causal Impact Study

[![CI](https://github.com/teozkose/policy-impact-synthetic-control/actions/workflows/ci.yml/badge.svg)](https://github.com/teozkose/policy-impact-synthetic-control/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## TL;DR

- **Question:** California's Proposition 99 raised the cigarette tax by 25 cents a pack in January 1989. Sales were already falling, so how much of the later drop did the policy cause?
- **Headline:** a synthetic control built from 5 other states puts the effect at **19.0 fewer packs per person a year** on average over 1989-2000 (24% below the no-tax estimate; 90% placebo band -33.3 to -4.1), growing to 25.7 packs (38%) by 2000. No other state out of 39 shows a break this large (permutation p = 0.026).
- **Decision:** the policy worked, and a state weighing a similar measure can plan on per-person sales falling by roughly a quarter within a decade. It should not plan on the 48% drop a before/after comparison shows, or the 31% a standard difference-in-differences gives: both credit the tax with a decline that was already under way.

## Problem and decision

A state health department or budget office that proposes a tobacco tax has to forecast two things: how far cigarette sales will fall (the health case) and how much revenue the tax will raise (the fiscal case). Both depend on the same number, the causal effect of the policy on sales per person. The raw data cannot give it directly. California's sales fell from 90.1 packs per person in 1988 to 41.6 in 2000, but they had been falling since the mid-1970s, and faster than in most other states.

The question is what California would have looked like without Proposition 99. This study estimates that missing path five ways, checks each method on years where the right answer is known to be zero, and reports how much of the estimate could be chance. The deciding metric is the average gap between actual and counterfactual sales in 1989-2000, in packs per person per year, with a placebo-based p-value.

## Data

- **Source:** the state-by-year panel assembled by Abadie, Diamond and Hainmueller (2010) for their study of Proposition 99, as distributed with the [SyntheticControlMethods](https://github.com/OscarEngelbrektson/SyntheticControlMethods) package (Apache 2.0). One CSV, downloaded by `make data` and never committed.
- **Size and range:** 1,209 rows, one per state and year: 39 states over 1970-2000. California plus 38 comparison states. The other 11 states and the District of Columbia were left out by the original authors because they ran large tobacco programmes or raised cigarette taxes by 50 cents or more during the period, so they are not clean comparisons.
- **Fields:** `cigsale` (cigarette sales in packs per person, the outcome), `retprice` (average retail price in cents), `lnincome` (log of personal income per person), `beer` (gallons per person), `age15to24` (share of the population aged 15 to 24).
- **Validation** (`src/prop99/validate.py`): required columns and numeric types; exactly one row per state and year; every state present in every year; California present; no nulls in sales or price; every value inside a plausible range (sales 20-400 packs, price 20-500 cents, and so on); every state has data for each covariate inside its averaging window. All failures are collected and raised together, and the run stops.
- **Missing covariates** are by design, not by accident: each one is published for a limited span of years.

| Column | Missing values | Years with every state |
|---|---|---|
| `lnincome` | 195 (16%) | 1972-1997 |
| `beer` | 664 (55%) | 1984-1996 |
| `age15to24` | 390 (32%) | 1970-1990 |
| `retprice` | 0 (0%) | 1970-2000 |

- **Cleaning** (counts from the last run):

| Step | Rows after | Rows or values changed |
|---|---|---|
| Rows as downloaded | 1,209 | 0 |
| Trim whitespace in state names | 1,209 | 0 |
| Cast year from float to integer (drop fractional years) | 1,209 | 0 |
| Keep 1970-2000 | 1,209 | 0 |
| Drop repeated state-year rows | 1,209 | 0 |
| Blank covariate values outside their plausible range (Vermont 1997 beer=2.5) | 1,209 | 1 |
| Add treated and post flags | 1,209 | 0 |

The one changed value is a recording error: Vermont's beer consumption is between 22 and 28 gallons in every other year. It sits outside the years used for matching, so it does not affect any estimate; it is blanked rather than guessed.

## Approach

```mermaid
flowchart LR
    A[download CSV] --> B[clean: year type, range check]
    B --> C[validate: balanced panel, ranges, nulls, duplicates]
    C --> D[before/after baseline]
    C --> E[difference-in-differences + event study]
    C --> F[DiD with own pre-trend]
    C --> G[synthetic control: covariates + lagged sales]
    C --> H[synthetic control: sales only]
    C --> I[hold-out: fit 1970-80, score 1981-88, all 39 states]
    E & F --> J[placebo: every other state as if treated]
    G & H --> K[placebo runs, RMSPE-ratio permutation test]
    G --> L[leave-one-donor-out, fake 1980 start]
    D & I & J & K & L --> M[metrics.json, figures]
    M --> N[README + report page]
```

- **Baseline:** California's own average after the tax minus its average before. It assumes nothing else changed.
- **Difference-in-differences (DiD):** California's change minus the average change in the 38 other states, estimated as a two-way fixed effects regression with `statsmodels`. It assumes California would have moved in parallel with the average state. The event-study version shows the gap year by year so that assumption can be inspected.
- **DiD with California's own trend:** the same comparison, but California's pre-1989 drift away from the other states is fitted as a straight line and assumed to continue.
- **Synthetic control:** a weighted average of other states, with weights that are non-negative and sum to one, chosen so the average matches California before 1989. Written from scratch in `src/prop99/synth.py` with `scipy`: an inner constrained least-squares problem finds the state weights for a given set of predictor importances, and an outer search picks the importances that give the best fit to pre-1989 sales. The outer problem is not convex, so it runs from 16 starting points. Predictors follow the original study: income, price and age share averaged over 1980-1988, beer over 1984-1988, and sales in 1975, 1980 and 1988.
- **Synthetic control, sales only:** the same weights problem matched directly on all 19 pre-period years of sales, with no covariates and no importance search. A simpler specification used as a check.
- **Validation that fits the data:** the truth is never observed, so the methods are compared where it is known. Each of the 39 states is fitted on 1970-1980 and scored on 1981-1988, years before any policy, when a good counterfactual should predict the state's actual sales. The split is by time, never random.
- **Uncertainty:** with one treated state, classical standard errors are not trustworthy (see below). Inference is by placebo: every other state is treated as if it had passed the tax, the same estimator is run, and California is compared with that distribution. The headline p-value uses the ratio of post-1988 to pre-1988 prediction error; the "placebo band" is the estimate minus the 5th and 95th percentile of placebo effects. The hold-out comparison uses a bootstrap over states (2,000 resamples).
- **Sensitivity checks:** each donor with real weight is removed in turn; the tax is moved to a fake start in 1980; poorly fitted placebo states are filtered out at three thresholds.

## Results

### The raw picture

California's sales averaged 116.2 packs per person before the tax and 60.3 after, a drop of 55.9 packs. The other states also fell, from 130.6 to 102.1. Most of the naive drop is the national decline.

![California against the average of the other states and its synthetic control, 1970-2000](results/trends.png)

### Why difference-in-differences is not enough

DiD gives -27.3 packs (31%). The regression reports a standard error of 2.8 and a 95% interval of -32.9 to -21.8, which looks decisive. It is not: with a single treated state, clustered standard errors are known to be far too small. Run the same DiD on each of the other 38 states as if it had been treated, and the middle 90% of those fake effects spans almost 60 packs. California's estimate is not unusual against that spread (placebo p = 0.10; band -48.8 to 9.0).

The event study shows why. Before 1989, California was already falling relative to the other states by 1.23 packs a year, 22.2 packs over the pre-period, so the parallel-trends assumption fails and DiD counts that drift as a policy effect. Letting the drift continue as a straight line swings the estimate the other way, to -8.3 packs (placebo p = 0.44): that assumes a 19-year trend would have gone on unchanged for 12 more. The two DiD answers sit on either side of the synthetic control estimate below, and neither can be told apart from noise.

![Event study: California's gap to the other states by year, against the range for untreated states](results/event_study.png)

### Which method predicts best when the answer is known

Each state fitted on 1970-1980, scored on 1981-1988:

| Method | Mean RMSPE (packs) | 95% CI | Median | California |
|---|---|---|---|---|
| Last value carried forward (naive baseline) | 15.3 | 12.8 to 17.7 | 13.3 | 17.7 |
| Difference-in-differences | 11.0 | 8.0 to 14.6 | 8.0 | 11.1 |
| DiD with the state's own trend | 11.4 | 8.5 to 15.0 | 8.7 | 7.5 |
| Synthetic control, covariates + lagged sales | 7.9 | 5.8 to 10.7 | 5.9 | 4.5 |
| Synthetic control, pre-period sales only | 8.1 | 5.8 to 11.1 | 5.8 | 4.8 |

Synthetic control has the lowest error. Against DiD it is 3.1 packs better on average (95% CI -5.7 to -0.5) and better in 67% of states. For California itself the hold-out error is 4.5 packs, less than half of DiD's. This is the reason the synthetic control estimate is the headline.

### Synthetic control

Synthetic California is Utah 33%, Nevada 24%, Montana 20%, Colorado 16%, Connecticut 7%. Every other state gets a weight below 1%. It tracks California closely before the tax: pre-period RMSPE 1.76 packs, against 116.2 average sales.

| Predictor | California | Synthetic California | Average of 38 states |
|---|---|---|---|
| Log income per person, 1980-1988 | 10.077 | 9.858 | 9.829 |
| Retail price (cents per pack), 1980-1988 | 89.4 | 89.4 | 87.3 |
| Share aged 15-24, 1980-1988 | 0.174 | 0.174 | 0.173 |
| Beer (gallons per person), 1984-1988 | 24.3 | 24.2 | 23.7 |
| Cigarette sales (packs per person), 1975 | 127.1 | 127.1 | 136.9 |
| Cigarette sales (packs per person), 1980 | 120.2 | 120.5 | 138.1 |
| Cigarette sales (packs per person), 1988 | 90.1 | 91.6 | 113.8 |

After 1988 the two paths separate, and the gap keeps widening:

| Period | Synthetic control (covariates) | Synthetic control (sales only) | Difference-in-differences |
|---|---|---|---|
| 1989-1992 | -11.2 (13%) | -11.0 (13%) | -17.3 (19%) |
| 1993-1996 | -21.2 (27%) | -21.6 (27%) | -29.7 (34%) |
| 1997-2000 | -24.5 (33%) | -25.9 (35%) | -35.0 (42%) |

By 2000 California sold 41.6 packs per person against 67.3 for its synthetic control. Summed over the 12 years, that is about 228 packs per person.

![Gap between actual and synthetic sales for California and for placebo states](results/placebo_gaps.png)

**Is it chance?** California's prediction error is 11.4 times larger after 1988 than before, the largest ratio of all 39 states (next: Georgia at 10.4). If the tax had been assigned to a state at random, the chance of California ranking first is 1 in 39, p = 0.026. Comparing average gaps instead, after dropping placebo states that could not be fitted before 1989 (within 2x: 23 states kept, p = 0.042; within 5x: 34 states kept, p = 0.057; within 20x: 37 states kept, p = 0.053), gives the same reading. The 90% placebo band on the average effect, from 34 well-fitted states, is -33.3 to -4.1 packs.

![Post/pre RMSPE ratio for every state](results/rmspe_ratios.png)

### Robustness

- **Sales-only specification:** -19.5 packs (24%), with donors Utah 39%, Montana 23%, Nevada 20%, Connecticut 11%, New Hampshire 5%, Colorado 1%. The effect is the same to within a pack. Its ratio test is weaker (rank 3 of 39, p = 0.077) because two placebo states are fitted even more tightly than California before 1989, and a small denominator inflates the ratio; among the 28 states with comparable pre-period fit, none has a gap as negative (p = 0.034).
- **Leave one donor out:** removing each of the 5 donors in turn moves the estimate only between -17.5 and -19.4 packs. No single state drives the result.
- **Fake start in 1980:** fitting on 1970-1979 and pretending the tax began in 1980 gives a gap of -2.8 packs (2.6%) over 1980-1988, with a ratio of 4.8 against 11.4 for the real date. That is not zero: the method runs about 15% of the headline effect "hot" when extrapolating nine years, so a cautious reader should shade the estimate toward a smaller effect.

![Leave-one-out synthetic controls and the in-time placebo](results/robustness.png)

### All estimators side by side

| Estimator | Average effect 1989-2000 (packs per person a year) | Share of the no-tax level | Effect in 2000 | 90% placebo band | Placebo p-value |
|---|---|---|---|---|---|
| Before / after, California only (naive baseline) | -55.9 | 48% | n/a | n/a | n/a |
| Difference-in-differences (two-way fixed effects) | -27.3 | 31% | -36.2 | -48.8 to 9.0 | 0.103 |
| DiD with California's own pre-period trend | -8.3 | 12% | -10.3 | -26.8 to 8.8 | 0.436 |
| Synthetic control, covariates + lagged sales | **-19.0** | 24% | -25.7 | -33.3 to -4.1 | 0.026 |
| Synthetic control, pre-period sales only | -19.5 | 24% | -26.6 | -30.1 to -4.9 | 0.077 |

![Average effect by estimator with placebo bands, and hold-out error by method](results/estimates.png)

## What drives it / error analysis

- **Which states matter.** The synthetic control leans on western, low-smoking states (Utah, Nevada, Montana, Colorado) plus Connecticut. A plain average of all 38 states sat 23.7 packs above California in 1988; the weighted one sits 1.5 above.
- **What the importance search does.** The search puts 100% of the importance on cigarette sales (packs per person) in 1975 and almost none on the covariates. That is a known property of this nested problem: lagged sales already carry what income, price and age explain. The covariates still end up balanced (table above), and the sales-only specification, which has no importances at all, lands on nearly the same donors and the same effect.
- **Where the method fails.** States at the edge of the data cannot be built from the others: the worst pre-period fits among placebos are New Hampshire (58.6), Utah (24.4), Kentucky (20.4) packs RMSPE, against a median of 2.66. In the hold-out test the largest errors are New Hampshire (52.3), Utah (23.0), Kentucky (22.0). California is not one of these; it sits inside the range of the donor states.
- **Timing.** The effect is small at first and roughly doubles after 1992, which fits a price effect followed by the slower effect of the anti-smoking programmes the tax paid for.

## Plain-language memo

California's 1988 tobacco tax cut cigarette sales by about 19.0 packs per person a year over its first twelve years, around a quarter of what would otherwise have been sold, and by more than a third by 2000. The estimate comes from comparing California with a blend of five states that had tracked it closely for nineteen years. The break after 1988 is the largest of any state, and it survives removing any one comparison state.

What would make this wrong: (1) something else specific to California that began around 1989 and also reduced smoking; the method cannot separate it from the tax. (2) Smokers buying across state lines or untaxed, which would lower recorded sales without lowering smoking. (3) The comparison states drifting for their own reasons; the fake-start test suggests this could account for up to about 3 of the 19.0 packs.

## Limitations and next steps

- **One treated state.** The smallest possible p-value is 1/39 = 0.026, and the placebo band is a statement about how much untreated states move, not a confidence interval in the usual sense.
- **Sales are not consumption.** The outcome is tax-paid sales per person. Cross-border purchases and smuggling rise when a tax rises, so the effect on smoking itself is smaller than the effect on sales.
- **A bundle, not a tax alone.** Proposition 99 also funded media campaigns and health education, and local clean-air rules followed. The estimate is for the whole package.
- **The importance search is not unique.** Different starting points can reach different importances with similar fit. The run uses 16 starts and reports a second specification that does not depend on it.
- **Small, old panel.** 1,209 rows ending in 2000, with covariates published for only part of the period. The conclusions are about this policy in this era.
- **Next steps:** add an augmented (bias-corrected) synthetic control and synthetic difference-in-differences as further estimators; replace the placebo band with conformal prediction intervals; apply the same pipeline to a more recent tax change with border-county sales data to measure cross-border leakage.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
make all        # download, validate, estimate, placebo tests, figures, README, report page, notebook
make test       # tests on generated panels (no download)
make lint
```

`make all` takes about two minutes on a laptop; the estimates and placebo runs take 72 seconds of it. `run_all.sh` runs the same steps. All numbers in this file are filled in from `results/metrics.json` by `src/prop99/report.py`; parameters live in `config.yaml`.

## Project structure

```
├── config.yaml              paths, treatment year, predictor windows, search settings
├── Makefile, run_all.sh     data -> run -> report -> notebook
├── data/download.py         fetches the CSV (data files are not committed)
├── src/prop99/
│   ├── data.py              download, load, clean with step counts
│   ├── validate.py          schema, balanced panel, ranges, nulls, duplicates
│   ├── features.py          outcome and predictor matrices
│   ├── did.py               before/after, DiD, trend-adjusted DiD, placebo inference
│   ├── synth.py             synthetic control solver, placebo and leave-one-out runs
│   ├── evaluate.py          effect summaries, permutation tests, hold-out comparison
│   ├── figures.py           six figures
│   ├── report.py            README.md and docs/index.html from metrics.json
│   └── pipeline.py          command-line stages
├── tests/                   pytest on generated panels with a planted effect
├── notebooks/01_analysis.ipynb
├── results/                 metrics.json, tables and figures from the last run
└── docs/index.html          the report page
```

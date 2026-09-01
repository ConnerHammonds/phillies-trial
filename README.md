# Predicting Pitcher Strikeout Rate (K%)

Phillies Research & Information — Quantitative Analyst Associate trial project.

Predicts each pitcher's strikeout rate for the target season using a **binomial
regression on the logit scale**, validated with a rolling-origin backtest against
real, known results.

## The problem in one paragraph

K% is a rate measured over wildly unequal sample sizes — TBF ranges from a single
batter to over 900 in one season. A 40% K% over 15 batters is mostly luck; a 28% K%
over 700 batters is mostly skill. The model treats K% as *strikeouts out of batters
faced* (a binomial process) rather than as a continuous percentage, so sample size
governs how much each observation is trusted, automatically and by construction.

## Reproducing the analysis

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the notebooks in order. No data pull is required: the aggregated
# Statcast table the model reads is committed to data/processed/.
jupyter lab notebooks/

# Optional -- re-downloads five seasons of pitch-level Statcast (hours) and
# rebuilds that table from scratch. Only needed to verify the raw pull.
# python -m src.acquire
```

All external data is cached under `data/`, and the random seed is fixed in
`src/config.py`, so re-running reproduces every number exactly.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/01_training.ipynb` | Data assembly, filtering, shrinkage, model fitting, diagnostics |
| `notebooks/02_validation.ipynb` | Rolling-origin backtest, baselines, calibration, 2026 extension |
| `src/config.py` | Paths, seasons, backtest folds, constants |
| `src/acquire.py` | External data pulls (Statcast pitch-level, MLB StatsAPI positions) |
| `src/features.py` | Empirical-Bayes shrinkage, lagged feature construction |
| `src/baselines.py` | The model plus four reference baselines, including the published xK% formula |
| `src/validation.py` | Backtest driver and accuracy metrics |
| `tests/test_core.py` | 24 tests over the shrinkage estimator, feature construction, GLM and metrics |
| `outputs/` | Predictions, figures, backtest metrics, fitted coefficients |

## Data sources

| Source | Used for |
|---|---|
| `data/k_2026.csv` (provided; FanGraphs) | Season, player, K%, TBF, Stuff+, Age |
| [Baseball Savant](https://baseballsavant.mlb.com/) pitch-level Statcast | Called-strike and first-pitch-strike rates, velocity, expected K% |
| [MLB StatsAPI](https://statsapi.mlb.com/api/v1/people) | Primary position, to exclude position players |

All external data respects the prompt's no-in-season-data constraint: nothing from
Opening Day of the predicted season onward is used as a predictor.

## Method summary

1. **Filter to real pitchers.** A meaningful share of low-TBF rows are position
   players pitching in blowouts (the provided data contains Stuff+ values as low as
   −46). They are excluded via MLB primary position, keeping codes `1` (Pitcher) and
   `Y` (Two-Way Player). Shrinkage cannot fix these rows — they aren't noisy pitcher
   observations, they're a different data-generating process.
2. **Empirical-Bayes shrinkage.** A Beta–Binomial talent prior is fit by maximum
   likelihood on training seasons only, yielding a shrinkage constant of ~70 TBF —
   independently matching the published stabilization point for pitcher K%.
3. **Binomial regression.** `logit(p) = mu + X·beta`, fit by IRLS with strikeouts
   modelled as successes out of batters faced, so sample size governs influence by
   construction. A Bayesian hierarchical version and gradient-boosted trees were both
   built and evaluated; both lost on held-out data and were removed.
4. **Shrink toward expected K%, not just the league mean.** A pitcher with 30
   batters faced still threw ~120 pitches, so their strike mix is far better
   resolved than their strikeout rate. Alongside the league-anchored prior the
   model carries one anchored on the pitcher's own expected K%; the gap between
   what a pitcher did and what their pitch mix implies is itself informative.
5. **Rolling-origin validation.** Three folds, each training only on earlier
   seasons. Every learned quantity — shrinkage prior, imputation fills, feature
   scaling — is refit inside each fold.

Accuracy is reported as **TBF-weighted MAE** (primary) alongside unweighted MAE, and
uncertainty intervals are checked for calibration against nominal 90% coverage.

## Citations

External resources and tools are cited inline in the code. Principal references:

- CSW% definition — [FanGraphs, Alex Chamberlain](https://blogs.fangraphs.com/introducing-csw-a-new-plate-discipline-metric/)
- Expected K% from strike composition — [FanGraphs, Mike Podhorzer](https://fantasy.fangraphs.com/the-definitive-pitcher-expected-k-formula/)
- Weighted multi-year rates, regression to the mean — [Mastersball projection process](https://mastersball.com/index.php?option=com_content&view=article&id=5573)
- Marcel recency weighting — [Tom Tango](https://www.tangotiger.net/marcel/)
- Beta–Binomial shrinkage for baseball rates — [Tom Tango](https://www.tangotiger.net/archives/stud0098.shtml)
- Stabilization points for rate stats — [Baseball Prospectus, Russell Carleton](https://www.baseballprospectus.com/news/article/17659/baseball-therapy-it-all-samples-out-in-the-wash/)

Note: LLMs were used to help in the creation of this project

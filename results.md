# Predicting Pitcher Strikeout Rate (K%)

## Overview

This project predicts every pitcher's strikeout rate for the **2025 season**, using
only information available before Opening Day 2025.

On average the model is off by **3.1 percentage points** of K% when weighted by how much
each pitcher threw, or 4.3 points treating every pitcher equally — if a pitcher truly
finishes at 25%, a typical prediction lands between about 22% and 28%. For pitchers
with a full season's workload, the average miss drops to **2.3 percentage points**.

Realistically, no model could drive that number to zero. A single season is a relatively
small sample, so a pitcher's strikeout rate is partially skill and partially luck — and
luck is not predictable.

## Data

| Source | What it provided |
|---|---|
| `k_2026.csv` (provided, from FanGraphs) | Season, player, K%, batters faced, Stuff+, age, 2021–2025 |
| [Baseball Savant](https://baseballsavant.mlb.com/) | Every pitch thrown, 2021–2025 (~3.6 million), used to measure swing-and-miss, called strikes, velocity and role |
| [MLB StatsAPI](https://statsapi.mlb.com/api/v1/people) | Each player's listed position |

Everything respects the no-in-season rule. When predicting 2025, only 2021–2024 data
was used.

## Methodology

### Data cleaning

Some rows in the provided file are not really pitchers. They are position players
sent to the mound in blowout games — one had a Stuff+ of −46, which is nonsensical.

They were removed using each player's official listed position. That dropped **305
of 4,371 player-seasons**, leaving **4,066
pitcher-seasons from 1,530 pitchers**.

### Feature construction

Each pitcher's history is boiled down to **one row of numbers**, all built from
seasons *before* the one being predicted. The model sees:

| Group | Inputs |
|---|---|
| What he has done | Past strikeout rate; the gap between his results and what his pitches implied |
| His raw stuff | Stuff+; fastball velocity |
| What his pitches do | Called-strike rate; first-pitch strike rate |
| Context | Age |

Two of the inputs are worth explaining, because they are not simply averages.

**Past strikeout rate is weighted and pulled toward average.** A pitcher's recent
seasons count more than older ones. The combined figure is then pulled toward the
league average by an amount that depends on how many batters he faced — a lot for
someone with 30 batters faced, barely at all for someone with 700.

Importantly, all of a pitcher's seasons are combined *first*, and the pull is applied
to that total. So a veteran who missed most of a year to injury is still anchored on
his own career, not dragged to league average. The league average only really governs
pitchers who have no meaningful record of their own.

How hard to pull is not a setting I chose. It was worked out from the data, by
comparing how much pitchers genuinely differ against how much a season varies by
chance. The answer came out at **68–73 batters faced**.

**The gap between results and pitches.** A pitcher who faced 30 batters still threw
about 120 pitches. His *pitch* results — how often batters swung and missed, took
strikes, fouled off — are far better measured than his strikeout rate. So the model
also sees an expected strikeout rate built from pitch outcomes, and the difference
between it and what actually happened. This shifts the estimate by about 3 percentage
points for pitchers with thin records, and almost nothing for established ones.

### Model family

A **regression that predicts strikeouts as a count out of batters faced**, rather
than treating K% as a plain percentage.

That choice does the heavy lifting. Because batters faced enters the math directly,
a 700-batter season automatically carries far more weight than a 20-batter one, and
predictions cannot fall outside 0–100%.

A more complex Bayesian model, which additionally learns a personal adjustment for
each individual pitcher, was also built and tested. It did not do better, so the
simpler model was kept. Gradient-boosted trees were also tested and did worse on top
of being less interpretable.

### Uncertainty

Every prediction comes with a range, not just a single number, because a single
number implies more confidence than anyone should have about one season.

Two ranges are produced: one for a pitcher's underlying *ability*, and a wider one
for what he will actually *post*, which adds the luck of facing a limited number of
batters. The second is the one to judge, because even a pitcher with perfectly known
ability posts a different number every year.

### Validation

Predictions were made on several seasons to measure accuracy
across several different time periods. Accuracy was measured by
repeatedly pretending not to know the future — training only
on earlier seasons, then predicting the next one:

| Trained on | Predicts |
|---|---|
| 2021–2022 | 2023 |
| 2021–2023 | 2024 |
| 2021–2024 | **2025 — the deliverable** |

Everything the model learns is re-learned inside each round, so a season never
influences its own prediction.

**How it compares.** Averaged over all three rounds:

| Model | Average miss (pct. points) | Weighted by workload (pct. points) |
|---|---|---|
| **This model** | **4.3%** | **3.1%** |
| Standard "regress to the mean" benchmark | 4.6% | 3.4% |
| Just use last season's rate | 4.9% | 3.6% |
| League average for everyone | 5.1% | 4.1% |

The model beats the standard benchmark by 8% and a no-model approach by 13%, in every
round. That benchmark is deliberately simple and famously hard to improve on.

**Accuracy depends heavily on workload**, which is why a single headline number
misleads:

| Batters faced | Pitchers | Average miss (pct. points) | R² |
|---|---|---|---|
| All | 1,937 | 4.3% | 0.21 |
| 100+ | 1,355 | 3.3% | 0.38 |
| 300+ | 516 | 2.7% | 0.43 |
| 650+ (roughly a full season) | 185 | **2.3%** | **0.51** |

Every prediction also comes with a range rather than a single number, and those ranges
hold up when checked against the real results.

No model working from historical data will ever capture everything, because pitchers make
genuine changes from one season to the next. A new pitch, a drop in velocity, a move to the
bullpen — none of it is visible in advance.

That difficulty is what the R² figures above reflect, and it is worth putting in scale.
Used to *describe* a season already played rather than forecast one, this kind of model
reaches an R² of about **0.89**. The drop to 0.21–0.51 is not the model getting worse; it
is the difference between explaining a season you can see and predicting one you cannot.

Since stuff+ is a metric that stabilizes very quickly, a pitcher's stuff+ could be
measured early in the season and used as an input in the model to measure changes
in arsenal quality. This could allow the model to potentially be a little more accurate.
I did not implement this since it would be considered using data from 2025 and violate
the rules of the prompt.

**2026 projections.** As an extension, the same method was retrained on everything
through 2025 to project 2026, applying the same rule one year forward. It produced
projections for **1,338 pitchers**. The highest, among those with a real track
record:

| Pitcher | Age | Projected 2026 K% | Range |
|---|---|---|---|
| Mason Miller | 27 | 42.8% | 39–46% |
| Edwin Díaz | 32 | 38.7% | 36–42% |
| Félix Bautista | 31 | 37.3% | 34–41% |
| Devin Williams | 31 | 35.3% | 33–38% |

The list is entirely elite relievers, which is the expected shape. Unlike the 2025
results, **these cannot be scored yet.**

## Limitations

- **Only five seasons of history.** This limits how well aging patterns can be
  measured and prevents the model from learning league-wide trends.
- **A known small bias.** League-wide strikeout rate drifted down from 23.2% to 22.3%
  over the period. The model anchors on the average of the years it trained on, so it
  runs about half a point high. A correction was tested and made results worse on this
  sample, so it was left in place and disclosed rather than patched.
- **Weakest on pitchers who barely pitched.** Under 50 batters faced, the average miss
  is about 8 points and predictions run high — pitchers with tiny samples are often
  injured or struggling, so treating them as average is too generous.
- **No in-season information.** Role changes, opponent quality and injuries all affect
  strikeout rate and are off-limits under the no-leakage rule.
- **No minor-league data**, which is what established systems rely on for pitchers
  without much major-league record.

## Reproducing this analysis

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

jupyter lab notebooks/     # run 01_training then 02_validation
pytest tests/              # 24 tests covering the statistical core
```

All external data is cached and the random seed is fixed, so re-running reproduces
every number in this document exactly.

## References

- Expected K% from pitch outcomes — [Podhorzer, FanGraphs](https://fantasy.fangraphs.com/the-definitive-pitcher-expected-k-formula/)
- Weighted multi-year averages and regression — [Mastersball](https://mastersball.com/index.php?option=com_content&view=article&id=5573)
- Recency weighting (Marcel) — [Tom Tango](https://www.tangotiger.net/marcel/)
- Regression to the mean for baseball rates — [Tom Tango](https://www.tangotiger.net/archives/stud0098.shtml)
- Data from [Baseball Savant](https://baseballsavant.mlb.com/) and [MLB StatsAPI](https://statsapi.mlb.com/)

Note: LLMs were used to help in the creation of this project

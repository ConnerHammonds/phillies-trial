"""Tests for the statistical core.

These cover the pieces where a silent error would be invisible in the final numbers
but would quietly corrupt every prediction: the shrinkage estimator, the recency
weighting, and the accuracy metrics. All tests are offline -- no network, no cached
data required.

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import acquire, config as cfg, features as ft, validation as val
from src.baselines import PooledBinomialGLM


# --------------------------------------------------------------------------
# Empirical-Bayes shrinkage
# --------------------------------------------------------------------------
def test_beta_binomial_recovers_known_parameters():
    """Simulating from a known Beta prior should recover roughly that prior.

    This is the load-bearing test for the whole shrinkage story: if the estimator
    is biased, every prior-K% feature is subtly wrong.
    """
    rng = np.random.default_rng(0)
    a_true, b_true = 22.0, 78.0  # mean 0.22, k = 100
    n_pitchers = 4000

    p = rng.beta(a_true, b_true, size=n_pitchers)
    tbf = rng.integers(20, 800, size=n_pitchers)
    k = rng.binomial(tbf, p)

    a_hat, b_hat = ft.fit_beta_binomial(k, tbf)

    assert a_hat / (a_hat + b_hat) == pytest.approx(a_true / (a_true + b_true), abs=0.01)
    assert (a_hat + b_hat) == pytest.approx(a_true + b_true, rel=0.25)


def test_shrinkage_pulls_small_samples_hardest():
    """A small sample must move further toward the mean than a large one."""
    a, b = 15.0, 55.0
    prior_mean = a / (a + b)

    tiny = ft.shrink_rate([5], [5], a, b)[0]      # 5-for-5: a 100% rate on 5 batters
    large = ft.shrink_rate([500], [500], a, b)[0]  # 100% on 500 batters (impossible, but)

    assert abs(tiny - prior_mean) < abs(large - prior_mean)
    assert prior_mean < tiny < 1.0
    assert 0.0 < tiny < large


def test_shrinkage_is_bounded_and_monotone():
    """Shrunk rates stay in (0, 1) and increase with observed strikeouts."""
    a, b = 15.0, 55.0
    n = 100
    rates = [ft.shrink_rate([k], [n], a, b)[0] for k in range(0, n + 1, 10)]

    assert all(0.0 < r < 1.0 for r in rates)
    assert rates == sorted(rates)


def test_zero_tbf_rows_do_not_break_the_fit():
    """Rows with no batters faced carry no information and must be ignored."""
    k = np.array([10, 20, 0])
    n = np.array([50, 100, 0])
    a, b = ft.fit_beta_binomial(k, n)
    assert np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0


# --------------------------------------------------------------------------
# Lagged feature construction
# --------------------------------------------------------------------------
def _toy_seasons() -> pd.DataFrame:
    """One pitcher, three seasons, with a deliberate jump in the most recent year."""
    return pd.DataFrame(
        {
            "player_id": [1, 1, 1],
            "name": ["Test Pitcher"] * 3,
            "season": [2021, 2022, 2023],
            "age": [25, 26, 27],
            "tbf": [100, 100, 100],
            "strikeouts": [10, 10, 40],  # 10%, 10%, then 40%
            "k_pct": [0.10, 0.10, 0.40],
        }
    )


def test_priors_use_only_earlier_seasons():
    """Features for season S must not see season S or later."""
    df = _toy_seasons()
    priors = ft.build_priors(df, target_season=2022, a=15.0, b=55.0)

    # Only 2021 is visible, so prior TBF is one season's worth.
    assert priors.loc[0, "prior_tbf"] == 100
    assert priors.loc[0, "prior_seasons"] == 1
    assert priors.loc[0, "prior_k_raw"] == pytest.approx(0.10)


def test_recency_weighting_favors_the_most_recent_season():
    """The 5/4/3/2 weights must pull the estimate toward the latest season."""
    df = _toy_seasons()
    priors = ft.build_priors(df, target_season=2024, a=15.0, b=55.0)

    # Seasons seen: 2021 (10%, weight 3), 2022 (10%, weight 4), 2023 (40%, weight 5).
    unweighted = (0.10 + 0.10 + 0.40) / 3
    assert priors.loc[0, "prior_k_raw"] > unweighted


def test_supervised_table_excludes_pitchers_without_history():
    """A pitcher's debut season cannot be a training row -- there is no lag to use."""
    df = _toy_seasons()
    table = ft.build_supervised_table(df, target_season=2021, a=15.0, b=55.0)
    assert len(table) == 0


def test_supervised_table_has_a_contiguous_index():
    """Regression test: filtering used to leave index gaps.

    Model output is reindexed 0..N-1 internally, so a gappy index here silently
    misaligns predictions onto the wrong pitchers whenever a caller joins on index
    instead of position. That bug produced a real corrupted prediction file.
    """
    df = pd.concat([_toy_seasons(),
                    pd.DataFrame({"player_id": [2], "name": ["Debut"], "season": [2023],
                                  "age": [24], "tbf": [50], "strikeouts": [5],
                                  "k_pct": [0.10]})], ignore_index=True)
    # Player 2 debuts in 2023 and has no prior history, so it gets filtered out.
    table = ft.build_supervised_table(df, target_season=2023, a=15.0, b=55.0)

    assert len(table) == 1
    assert list(table.index) == list(range(len(table)))


def test_stack_training_rows_skips_the_first_season():
    """2021 contributes history but never an outcome row."""
    df = _toy_seasons()
    rows = ft.stack_training_rows(df, [2021, 2022, 2023], a=15.0, b=55.0)
    assert set(rows["season"]) == {2022, 2023}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def test_evaluate_matches_hand_computed_values():
    y = np.array([0.20, 0.30])
    p = np.array([0.25, 0.25])
    stats = val.evaluate(y, p)

    assert stats["mae"] == pytest.approx(0.05)
    assert stats["rmse"] == pytest.approx(0.05)
    assert stats["bias"] == pytest.approx(0.0)


def test_weighting_shifts_error_toward_high_tbf_pitchers():
    """The weighted metric must track the pitcher who actually threw."""
    y = np.array([0.20, 0.30])
    p = np.array([0.20, 0.10])  # perfect on the first, badly wrong on the second
    heavy_on_accurate = val.evaluate(y, p, weights=np.array([1000.0, 1.0]))
    heavy_on_wrong = val.evaluate(y, p, weights=np.array([1.0, 1000.0]))

    assert heavy_on_accurate["w_mae"] < heavy_on_wrong["w_mae"]
    assert heavy_on_accurate["w_mae"] < stats_unweighted(y, p)


def stats_unweighted(y, p):
    return val.evaluate(y, p)["mae"]


def test_coverage_counts_actuals_inside_the_interval():
    y = np.array([0.20, 0.30, 0.40])
    lo = np.array([0.10, 0.10, 0.50])  # third actual falls below its interval
    hi = np.array([0.30, 0.50, 0.60])
    assert val.coverage(y, lo, hi) == pytest.approx(2 / 3)


# --------------------------------------------------------------------------
# Strike-outcome decomposition (published xK% inputs)
# --------------------------------------------------------------------------
def _toy_pitches() -> pd.DataFrame:
    """A hand-built pitch log with one of each outcome, for one pitcher-season."""
    descriptions = [
        "called_strike", "called_strike",
        "swinging_strike", "foul_tip",
        "foul", "foul", "foul_bunt",
        "hit_into_play",
        "ball", "ball", "blocked_ball", "hit_by_pitch",
    ]
    n = len(descriptions)
    return pd.DataFrame(
        {
            "game_pk": [1] * n,
            "game_year": [2023] * n,
            "pitcher": [100] * n,
            "description": descriptions,
            "events": [None] * n,
            "pitch_type": ["FF"] * n,
            "release_speed": [95.0] * n,
            "release_spin_rate": [2200.0] * n,
            "release_extension": [6.5] * n,
            "zone": [5] * n,
            # Alternate first pitches so first-pitch-strike rate is well defined:
            # 6 PAs starting on indices 0, 2, 4, 6, 8, 10.
            "balls": [0 if i % 2 == 0 else 1 for i in range(n)],
            "strikes": [0] * n,
            "inning": [1] * n,
            "inning_topbot": ["Top"] * n,
            "at_bat_number": [i // 2 + 1 for i in range(n)],
            "pitch_number": [i % 2 + 1 for i in range(n)],
        }
    )


def test_strike_shares_are_a_valid_composition():
    """L/Str + S/Str + F/Str + I/Str must sum to exactly 1 -- they partition strikes."""
    agg = acquire.aggregate_pitcher_seasons(_toy_pitches())
    row = agg.iloc[0]

    # 2 called + 2 whiffs (swinging_strike, foul_tip) + 3 fouls + 1 in play = 8.
    assert row["total_strikes"] == 8
    shares = float(row["l_str"] + row["s_str"] + row["f_str"] + row["i_str"])
    assert shares == pytest.approx(1.0)
    assert row["l_str"] == pytest.approx(2 / 8)
    assert row["s_str"] == pytest.approx(2 / 8)
    assert row["f_str"] == pytest.approx(3 / 8)


def test_first_pitch_strike_rate_counts_only_0_0_counts():
    """F-Strike% denominator is plate appearances, not pitches."""
    agg = acquire.aggregate_pitcher_seasons(_toy_pitches())
    row = agg.iloc[0]

    # Six 0-0 pitches (even indices): called_strike, swinging_strike, foul,
    # foul_bunt, ball, blocked_ball -> 4 of 6 are strikes.
    assert row["first_pitches"] == 6
    assert row["f_strike_pct"] == pytest.approx(4 / 6)


def test_published_xk_formula_matches_its_coefficients():
    """`xk_pub` must be the published linear combination, not a re-derivation."""
    agg = acquire.aggregate_pitcher_seasons(_toy_pitches())
    row = agg.iloc[0]
    c = cfg.XK_PUBLISHED_COEFS
    expected = (
        c["intercept"]
        + c["l_str"] * row["l_str"]
        + c["s_str"] * row["s_str"]
        + c["f_str"] * row["f_str"]
    )
    assert row["xk_pub"] == pytest.approx(expected)


def test_strike_and_ball_descriptions_are_disjoint():
    """A pitch cannot be both a strike and a ball; guards a vocabulary typo."""
    balls = {"ball", "blocked_ball", "automatic_ball", "hit_by_pitch", "pitchout"}
    assert cfg.STRIKE_DESCRIPTIONS & balls == set()
    # The four xK% components must not overlap either.
    comps = [cfg.CALLED_STRIKE_DESCRIPTIONS, cfg.WHIFF_DESCRIPTIONS,
             cfg.FOUL_DESCRIPTIONS, cfg.IN_PLAY_DESCRIPTIONS]
    for i, left in enumerate(comps):
        for right in comps[i + 1:]:
            assert left & right == set()


# --------------------------------------------------------------------------
# Shrinking toward expected K% instead of the league mean
# --------------------------------------------------------------------------
def test_xk_shrinkage_targets_the_pitchers_own_expectation():
    """A thin sample must be pulled toward its own xK%, not toward the league rate."""
    df = pd.DataFrame(
        {
            "player_id": [1, 1],
            "name": ["Test"] * 2,
            "season": [2021, 2022],
            "age": [25, 26],
            "tbf": [30, 30],          # deliberately tiny
            "strikeouts": [3, 3],     # observed 10%
            "k_pct": [0.10, 0.10],
            "xk_pub": [0.30, 0.30],   # but the strike mix implies 30%
        }
    )
    a, b = 15.0, 55.0                  # league prior mean = 0.214
    priors = ft.build_priors(df, target_season=2023, a=a, b=b)

    league_shrunk = priors.loc[0, "prior_k_shrunk"]
    xk_shrunk = priors.loc[0, "prior_k_xb_shrunk"]

    # Both pull the 10% observation upward, but the xK% version pulls further,
    # because it is aiming at 0.30 rather than at 0.214.
    assert 0.10 < league_shrunk < xk_shrunk
    assert xk_shrunk < 0.30


# --------------------------------------------------------------------------
# Pooled binomial GLM
# --------------------------------------------------------------------------
def test_glm_recovers_a_known_coefficient():
    """IRLS must recover the generating slope on simulated binomial data."""
    rng = np.random.default_rng(3)
    n_rows = 4000
    x = rng.normal(size=n_rows)
    tbf = rng.integers(100, 700, size=n_rows)
    true_beta, true_mu = 0.5, np.log(0.22 / 0.78)
    p = 1.0 / (1.0 + np.exp(-(true_mu + true_beta * x)))
    k = rng.binomial(tbf, p)

    df = pd.DataFrame({"player_id": np.arange(n_rows), "tbf": tbf,
                       "strikeouts": k, "feat": x})
    glm = PooledBinomialGLM(features=["feat"]).fit(df)

    # Features are standardised internally, so the fitted slope is per-SD.
    assert glm.beta_[1] / x.std() == pytest.approx(true_beta, abs=0.02)
    assert glm.beta_[0] == pytest.approx(true_mu, abs=0.02)


def test_glm_predictions_are_valid_probabilities():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"player_id": np.arange(200), "tbf": rng.integers(1, 800, 200),
                       "strikeouts": rng.integers(0, 100, 200),
                       "feat": rng.normal(size=200)})
    glm = PooledBinomialGLM(features=["feat"]).fit(df)
    pred = glm.predict(df)["pred_k_pct"].to_numpy()
    assert np.all((pred > 0) & (pred < 1))


def test_glm_recovers_dispersion_and_covers_at_the_nominal_rate():
    """Simulated data with known extra-binomial spread must be covered ~90%.

    Pitchers are given a true rate that deviates from what the feature predicts by
    a known logit-scale SD. The model cannot see that deviation, so its intervals
    must widen to absorb it -- which is exactly what `sigma_extra_` is for.
    """
    rng = np.random.default_rng(11)
    n_rows = 3000
    x = rng.normal(size=n_rows)
    tbf = rng.integers(100, 700, size=n_rows)
    true_sigma = 0.25
    eta = np.log(0.22 / 0.78) + 0.5 * x + rng.normal(0, true_sigma, n_rows)
    p = 1 / (1 + np.exp(-eta))
    k = rng.binomial(tbf, p)

    df = pd.DataFrame({"player_id": np.arange(n_rows), "tbf": tbf,
                       "strikeouts": k, "feat": x})
    glm = PooledBinomialGLM(features=["feat"]).fit(df)

    assert glm.sigma_extra_ == pytest.approx(true_sigma, abs=0.05)

    pred = glm.predict(df)
    cov = val.coverage(k / tbf, pred["pred_obs_lo"], pred["pred_obs_hi"])
    assert 0.85 < cov < 0.95


def test_glm_intervals_are_ordered_and_bounded():
    rng = np.random.default_rng(5)
    n_rows = 400
    tbf = rng.integers(20, 800, n_rows)
    df = pd.DataFrame({"player_id": np.arange(n_rows), "tbf": tbf,
                       "strikeouts": rng.binomial(tbf, 0.22),
                       "feat": rng.normal(size=n_rows)})
    p = PooledBinomialGLM(features=["feat"]).fit(df).predict(df)

    assert (p.pred_lo <= p.pred_k_pct).all() and (p.pred_k_pct <= p.pred_hi).all()
    assert (p.pred_obs_lo <= p.pred_obs_hi).all()
    assert ((p.pred_lo > 0) & (p.pred_hi < 1)).all()
    # The observation interval carries binomial noise on top of talent uncertainty,
    # so it must be the wider of the two.
    assert ((p.pred_obs_hi - p.pred_obs_lo) >= (p.pred_hi - p.pred_lo) - 1e-9).all()


def test_glm_coefficient_table_reports_uncertainty():
    rng = np.random.default_rng(6)
    n_rows = 2000
    x = rng.normal(size=n_rows)
    tbf = rng.integers(200, 700, n_rows)
    p = 1 / (1 + np.exp(-(np.log(0.22 / 0.78) + 0.5 * x)))
    df = pd.DataFrame({"player_id": np.arange(n_rows), "tbf": tbf,
                       "strikeouts": rng.binomial(tbf, p), "feat": x})
    tbl = PooledBinomialGLM(features=["feat"]).fit(df).coefficient_table()

    assert {"coef", "se", "ci_5%", "ci_95%", "p_positive"} <= set(tbl.columns)
    row = tbl[tbl.feature == "feat"].iloc[0]
    assert row["se"] > 0
    assert row["ci_5%"] < row["coef"] < row["ci_95%"]
    assert row["p_positive"] > 0.99   # a real positive effect


# --------------------------------------------------------------------------
# Configuration integrity
# --------------------------------------------------------------------------
def test_backtest_folds_never_train_on_the_future():
    """The core guarantee of the validation scheme."""
    for train_seasons, test_season in cfg.BACKTEST_FOLDS:
        assert max(train_seasons) < test_season


def test_pitcher_codes_include_two_way_players():
    """Ohtani (code 'Y') must not be filtered out with the position players."""
    assert "1" in cfg.PITCHER_POSITION_CODES
    assert "Y" in cfg.PITCHER_POSITION_CODES

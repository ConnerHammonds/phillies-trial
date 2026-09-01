"""Feature engineering: builds the supervised modeling table.

Design principle: every row is "what we knew going into season S" paired with "what
actually happened in season S". Features are built strictly from seasons < S, so a
row can never see its own outcome or any later season. This is what makes the
rolling-origin backtest in `validation.py` leakage-free.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln

try:  # pragma: no cover
    from . import acquire, config as cfg
except ImportError:  # pragma: no cover
    import acquire
    import config as cfg


# Continuous skill covariates carried forward from a pitcher's prior seasons.
# Each is averaged with recency x sample-size weighting (see `build_priors`).
PRIOR_RATE_COLS = [
    "stuff_plus",
    "csw_pct",
    "swstr_pct",
    "cstr_pct",
    "o_swing_pct",
    "z_contact_pct",
    "zone_pct",
    "fb_velo",
    "fb_spin",
    "avg_extension",
    "n_pitch_types",
    "breaking_pct",
    "gs_share",
    # Strike-outcome decomposition and first-pitch strike rate, added after
    # reviewing the published xK% and Mastersball projection write-ups. Only some
    # of these earned a place in MODEL_FEATURES; the rest are kept because the
    # notebooks display them.
    "l_str",
    "s_str",
    "f_str",
    "foul_pct",
    "strike_pct",
    "f_strike_pct",
    "xk_pub",
]

# Feature columns handed to the model, in order.
#
# This is the reduced set adopted after a leave-one-out ablation across all three
# backtest folds; the removals are documented immediately below. It is slightly
# *better* than the 11-feature version it replaces (w_MAE 0.03094 vs 0.03113,
# R2 0.212 vs 0.205), so the simplification costs no accuracy.
#
# On CSW%: an earlier version carried called strikes and whiffs separately, on the
# finding that CSW% bundles a strong predictor with a null one. That finding still
# holds marginally, but whiff rate turned out to be redundant *given prior K%*
# (r = 0.73 with it), so only the called-strike half survives. Both facts are true
# and they are not in conflict: the first is about raw association with K%, the
# second about incremental value once prior K% is already in the model.
#
# Chase rate (o_swing_pct) and in-zone contact (z_contact_pct) remain excluded:
# both are severely collinear with the whiff metrics (z_contact vs swstr, r = -0.81),
# which flipped their signs and made held-out accuracy worse.
#
# `prior_k_gap` is a second prior-K% anchor built on the pitcher's own expected K%,
# expressed as a difference from the league-anchored prior so its coefficient is
# readable rather than fighting a 0.90 correlation with its twin.
MODEL_FEATURES = [
    "prior_k_logit",
    "prior_k_gap",
    "age_c",
    "prior_stuff_plus",
    "prior_cstr_pct",
    "prior_fb_velo",
    "prior_f_strike_pct",
]

# Four candidates were removed after a leave-one-out ablation across all three
# backtest folds showed they cost nothing:
#
#   prior_swstr_pct  removing it *improved* every metric -- it correlates 0.73 with
#                    prior_k_logit, so once past strikeout rate is in the model the
#                    whiff rate is almost entirely redundant.
#   log_prior_tbf    real signal (r = -0.21 against the residual of a prior-K-only
#   prior_gs_share   model, r = -0.19) but fully covered by the surviving features.
#   age_c_sq         the quadratic bend is not identifiable here; linear age is kept
#                    because the aging effect is real *within* a pitcher's career
#                    (r = -0.27) even though it is invisible cross-sectionally
#                    (r = +0.02) thanks to survivorship among older pitchers.
#
# "Redundant" is the accurate word, not "uninformative": every dropped feature
# carries information about what prior K% misses, but nothing the kept features do
# not already supply.

AGE_CENTER = 28.0


# --------------------------------------------------------------------------
# Base table
# --------------------------------------------------------------------------
def build_player_seasons(force: bool = False) -> pd.DataFrame:
    """Merge the seed file with Statcast features and filter to real pitchers."""
    seed = acquire.load_seed()
    statcast = acquire.build_statcast_features(force=force)
    positions = acquire.fetch_primary_positions(sorted(set(seed["player_id"])))

    df = seed.merge(statcast, on=["player_id", "season"], how="left")
    df = df.merge(
        positions[["player_id", "position_code", "position_abbr", "position_type"]],
        on="player_id",
        how="left",
    )

    # Keep only pitchers ("1") and two-way players ("Y"). Position players who
    # pitched in blowouts are a different data-generating process, not merely
    # small-sample pitchers, so filtering beats down-weighting them.
    df["is_pitcher"] = df["position_code"].isin(cfg.PITCHER_POSITION_CODES)
    return df


def filter_to_pitchers(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["is_pitcher"]].copy()


# --------------------------------------------------------------------------
# Empirical-Bayes beta-binomial shrinkage
# --------------------------------------------------------------------------
def fit_beta_binomial(strikeouts: np.ndarray, tbf: np.ndarray) -> tuple[float, float]:
    """Fit Beta(a, b) talent prior to observed (K, TBF) pairs by maximum likelihood.

    Returns (a, b). The implied shrinkage constant is a + b: the number of
    "league-average batters faced" every pitcher's rate is pulled toward. This is
    the empirical-Bayes formalization of the sabermetric "stabilization point".

    Reference (beta-binomial shrinkage applied to baseball rate stats):
    https://www.tangotiger.net/archives/stud0098.shtml
    """
    k = np.asarray(strikeouts, dtype=float)
    n = np.asarray(tbf, dtype=float)
    mask = n > 0
    k, n = k[mask], n[mask]

    # Method-of-moments starting point.
    p_bar = k.sum() / n.sum()
    rates = k / n
    var_obs = np.average((rates - p_bar) ** 2, weights=n)
    var_samp = np.average(p_bar * (1 - p_bar) / n, weights=n)
    var_true = max(var_obs - var_samp, 1e-6)
    k0 = max(p_bar * (1 - p_bar) / var_true, 1.0)

    def nll(log_params):
        a, b = np.exp(log_params)
        # Binomial coefficient omitted: constant w.r.t. (a, b).
        return -np.sum(betaln(k + a, n - k + b) - betaln(a, b))

    start = np.log([max(p_bar * k0, 1e-3), max((1 - p_bar) * k0, 1e-3)])
    res = minimize(nll, start, method="Nelder-Mead",
                   options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
    a, b = np.exp(res.x)
    return float(a), float(b)


def shrink_rate(strikeouts, tbf, a: float, b: float) -> np.ndarray:
    """Posterior-mean K rate under the fitted Beta(a, b) prior."""
    return (np.asarray(strikeouts, float) + a) / (np.asarray(tbf, float) + a + b)


# --------------------------------------------------------------------------
# Prior-season aggregation
# --------------------------------------------------------------------------
def _prior_columns(player_seasons: pd.DataFrame) -> list[str]:
    """Column schema produced by `build_priors`, used to shape empty results."""
    base = [
        "player_id", "prior_k_raw", "prior_k_shrunk", "prior_tbf",
        "prior_tbf_weighted", "prior_seasons", "last_season", "last_age",
    ]
    rates = [f"prior_{c}" for c in PRIOR_RATE_COLS if c in player_seasons.columns]
    xb = (
        ["prior_k_xb_shrunk", "prior_k_xb_logit", "prior_k_gap"]
        if "xk_pub" in player_seasons.columns
        else []
    )
    return base + rates + ["prior_k_logit", "log_prior_tbf"] + xb


def build_priors(
    player_seasons: pd.DataFrame,
    target_season: int,
    a: float,
    b: float,
) -> pd.DataFrame:
    """Aggregate each pitcher's pre-`target_season` history into one feature row.

    Prior seasons are weighted by recency (Marcel-style 5/4/3/2 weights). Rate
    covariates are additionally weighted by TBF so a 200-batter season counts more
    than a 20-batter one. The prior K rate is then empirical-Bayes shrunk toward the
    league mean using the fitted Beta(a, b), so pitchers with thin histories are
    pulled toward average rather than trusted at face value.
    """
    hist = player_seasons[player_seasons["season"] < target_season].copy()
    hist["lag"] = target_season - hist["season"]
    hist = hist[hist["lag"] <= len(cfg.RECENCY_WEIGHTS)]
    if hist.empty:
        # Return the full column schema even when empty, so callers can merge and
        # index consistently (e.g. the first season in the dataset, which has no
        # prior history to look back on).
        return pd.DataFrame(columns=_prior_columns(player_seasons))

    hist["w"] = hist["lag"].map(lambda l: cfg.RECENCY_WEIGHTS[int(l) - 1])
    hist["wt"] = hist["w"] * hist["tbf"]  # recency x sample size

    rows = []
    for pid, grp in hist.groupby("player_id", sort=False):
        rec = {"player_id": pid}

        # Recency-weighted strikeout counts -> EB-shrunk rate.
        k_num = float((grp["w"] * grp["strikeouts"]).sum())
        n_den = float((grp["w"] * grp["tbf"]).sum())
        rec["prior_k_raw"] = k_num / n_den if n_den > 0 else np.nan
        rec["prior_k_shrunk"] = (k_num + a) / (n_den + a + b)
        rec["prior_tbf"] = float(grp["tbf"].sum())
        rec["prior_tbf_weighted"] = n_den
        rec["prior_seasons"] = int(len(grp))
        rec["last_season"] = int(grp["season"].max())
        rec["last_age"] = int(grp.loc[grp["season"].idxmax(), "age"])

        # Weighted means for continuous covariates, skipping missing values.
        # (prior_xk_pub, computed here, is used just below.)
        for col in PRIOR_RATE_COLS:
            if col not in grp.columns:
                continue
            vals = pd.to_numeric(grp[col], errors="coerce")
            wts = grp["wt"].where(vals.notna())
            total = wts.sum()
            rec[f"prior_{col}"] = (
                float((vals.fillna(0) * wts.fillna(0)).sum() / total)
                if total and total > 0
                else np.nan
            )

        # Shrink toward the pitcher's own expected K% rather than the league mean.
        #
        # Standard empirical Bayes pulls a thin sample toward league average, which
        # throws away everything we know about *that* pitcher. But xK% is built from
        # pitch outcomes, not plate-appearance outcomes: a pitcher with 30 batters
        # faced still threw ~120 pitches, so their strike mix is far better resolved
        # than their strikeout rate. Using it as the prior mean means a small sample
        # regresses toward what its own stuff implies instead of toward the league.
        #
        # This is the "expected metrics inform the projection before regression"
        # step both source articles describe.
        xk = rec.get("prior_xk_pub")
        if xk is not None and np.isfinite(xk):
            target = float(np.clip(xk, 0.01, 0.99))
            kappa = a + b  # same strength as the league-mean prior, for comparability
            rec["prior_k_xb_shrunk"] = (k_num + kappa * target) / (n_den + kappa)
        rows.append(rec)

    priors = pd.DataFrame(rows)
    # Logit of the shrunk prior rate: the model is on the logit scale, so feeding
    # the prior in on that scale keeps the relationship close to linear.
    eps = 1e-6
    p = priors["prior_k_shrunk"].clip(eps, 1 - eps)
    priors["prior_k_logit"] = np.log(p / (1 - p))
    if "prior_k_xb_shrunk" in priors.columns:
        xb = priors["prior_k_xb_shrunk"].clip(eps, 1 - eps)
        priors["prior_k_xb_logit"] = np.log(xb / (1 - xb))
        # Carried as a *gap* rather than as a second correlated level term.
        #
        # {prior_k_logit, prior_k_xb_logit} and {prior_k_logit, prior_k_gap} span
        # the same space, so the fit is equivalent -- but the two level terms
        # correlate at r = 0.90, which leaves their individual coefficients poorly
        # identified and signed in a way that cannot be read honestly. The gap is
        # near-orthogonal to the level and has a directly interpretable meaning:
        # how far a pitcher's pitch mix disagrees with their strikeout results,
        # positive when the mix implies more strikeouts than they actually got.
        priors["prior_k_gap"] = priors["prior_k_xb_logit"] - priors["prior_k_logit"]
    priors["log_prior_tbf"] = np.log1p(priors["prior_tbf"])
    return priors


def build_supervised_table(
    player_seasons: pd.DataFrame,
    target_season: int,
    a: float,
    b: float,
    require_prior: bool = True,
) -> pd.DataFrame:
    """Rows for `target_season` outcomes joined to pre-season features."""
    outcomes = player_seasons[player_seasons["season"] == target_season][
        ["player_id", "name", "season", "age", "tbf", "strikeouts", "k_pct"]
    ].copy()
    priors = build_priors(player_seasons, target_season, a, b)

    df = outcomes.merge(priors, on="player_id", how="left")
    df["has_prior"] = df["prior_tbf"].notna()
    if require_prior:
        df = df[df["has_prior"]].copy()

    df["age_c"] = (df["age"] - AGE_CENTER) / 5.0
    df["age_c_sq"] = df["age_c"] ** 2
    # Reset the index: filtering above leaves gaps, and callers that align model
    # output back onto this table by index (rather than positionally) would
    # silently pair each pitcher with a different pitcher's prediction.
    return df.reset_index(drop=True)


def build_projection_table(
    player_seasons: pd.DataFrame,
    target_season: int,
    a: float,
    b: float,
    min_recent_tbf: int = 1,
) -> pd.DataFrame:
    """Feature rows for a season with no observed outcome yet (the 2026 extension).

    The candidate pool is every pitcher with history in the recency window; age is
    advanced from each pitcher's most recent observed season.
    """
    priors = build_priors(player_seasons, target_season, a, b)
    priors = priors[priors["prior_tbf"] >= min_recent_tbf].copy()

    names = (
        player_seasons.sort_values("season")
        .groupby("player_id")["name"]
        .last()
        .rename("name")
    )
    priors = priors.merge(names, on="player_id", how="left")
    priors["season"] = target_season
    priors["age"] = priors["last_age"] + (target_season - priors["last_season"])
    priors["age_c"] = (priors["age"] - AGE_CENTER) / 5.0
    priors["age_c_sq"] = priors["age_c"] ** 2
    return priors.reset_index(drop=True)


def stack_training_rows(
    player_seasons: pd.DataFrame,
    train_seasons: list[int],
    a: float,
    b: float,
) -> pd.DataFrame:
    """Build training rows for every season in `train_seasons` that has a usable lag.

    A season can only be a training row if at least one prior season exists, so the
    earliest season in the dataset contributes history but never an outcome row.
    """
    frames = []
    for season in sorted(train_seasons):
        if season <= min(player_seasons["season"]):
            continue
        frames.append(build_supervised_table(player_seasons, season, a, b))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def impute_features(
    df: pd.DataFrame, features: list[str], fill_values: pd.Series | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Median-impute missing covariates, returning the fill values used.

    Fill values must be computed on training data and reused on test data, so the
    test set never influences its own preprocessing.
    """
    X = df[features].apply(pd.to_numeric, errors="coerce")
    if fill_values is None:
        fill_values = X.median()
    return X.fillna(fill_values), fill_values

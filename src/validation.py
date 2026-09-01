"""Rolling-origin backtesting and accuracy metrics.

The validation contract: every fold trains only on seasons strictly
earlier than its test season, and every quantity learned from data -- the
beta-binomial shrinkage constant, imputation fills, feature scaling -- is fit inside
the fold on training rows only. Nothing about the test season is allowed to
influence its own prediction.

On metrics: both TBF-weighted and unweighted errors are reported. Unweighted MAE
treats a 15-batter pitcher the same as a 700-batter ace, which lets a handful of
tiny-sample pitchers dominate the headline number and contradicts the premise the
model is built on. TBF-weighted error is the honest primary metric; the unweighted
version is reported alongside it for transparency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:  # pragma: no cover
    from . import config as cfg, features as ft
except ImportError:  # pragma: no cover
    import config as cfg
    import features as ft


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def evaluate(
    y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray | None = None
) -> dict:
    """Accuracy summary for one set of predictions (rates on the 0-1 scale)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true

    ss_tot_u = float(((y_true - y_true.mean()) ** 2).sum())
    out = {
        "n": len(y_true),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r2": float(1 - (err ** 2).sum() / ss_tot_u) if ss_tot_u > 0 else np.nan,
        "bias": float(err.mean()),
        # Correlation is undefined when either side is constant -- which is exactly
        # what the league-mean baseline produces, so guard rather than warn.
        "corr": (
            float(np.corrcoef(y_true, y_pred)[0, 1])
            if len(y_true) > 1 and y_true.std() > 0 and y_pred.std() > 0
            else np.nan
        ),
    }

    if weights is not None:
        w = np.asarray(weights, float)
        w = w / w.sum()
        out["w_mae"] = float(np.sum(w * np.abs(err)))
        out["w_rmse"] = float(np.sqrt(np.sum(w * err ** 2)))
        out["w_bias"] = float(np.sum(w * err))
        # Weighted R^2 against the weighted mean of the actuals.
        mu = np.sum(w * y_true)
        ss_res = np.sum(w * err ** 2)
        ss_tot = np.sum(w * (y_true - mu) ** 2)
        out["w_r2"] = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return out


def coverage(y_true, lo, hi) -> float:
    """Share of actuals falling inside the predicted interval.

    A calibrated 90% interval should cover ~90%. Materially lower means the model is
    overconfident; materially higher means it is hedging.
    """
    y_true = np.asarray(y_true, float)
    return float(((y_true >= np.asarray(lo, float)) & (y_true <= np.asarray(hi, float))).mean())


# --------------------------------------------------------------------------
# Fold construction
# --------------------------------------------------------------------------
def prepare_fold(
    player_seasons: pd.DataFrame, train_seasons: list[int], test_season: int
) -> dict:
    """Build train/test tables for one fold, fitting the shrinkage prior in-fold.

    The Beta(a, b) talent prior is estimated from training seasons only -- fitting it
    on all seasons would leak the test season's league-wide distribution into the
    features.
    """
    train_hist = player_seasons[player_seasons["season"].isin(train_seasons)]
    a, b = ft.fit_beta_binomial(train_hist["strikeouts"], train_hist["tbf"])

    train_df = ft.stack_training_rows(
        player_seasons[player_seasons["season"].isin(train_seasons)],
        train_seasons,
        a,
        b,
    )
    # Test features may look back across all training seasons, but never at or
    # beyond the test season itself.
    history = player_seasons[player_seasons["season"] < test_season]
    test_pool = pd.concat(
        [history, player_seasons[player_seasons["season"] == test_season]],
        ignore_index=True,
    )
    test_df = ft.build_supervised_table(test_pool, test_season, a, b)

    return {
        "train": train_df,
        "test": test_df,
        "a": a,
        "b": b,
        "shrinkage_constant": a + b,
        "league_rate": a / (a + b),
        "train_seasons": train_seasons,
        "test_season": test_season,
    }


# --------------------------------------------------------------------------
# Backtest driver
# --------------------------------------------------------------------------
def run_backtest(
    player_seasons: pd.DataFrame,
    model_factories: dict,
    folds: list | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model across every rolling-origin fold.

    `model_factories` maps a display name to a zero-argument callable returning a
    fresh, unfitted model exposing `.fit(train_df)` and `.predict(test_df)`.

    Returns (metrics, predictions) -- metrics is one row per (fold, model);
    predictions is tidy per-pitcher output for plotting and error analysis.
    """
    folds = folds or cfg.BACKTEST_FOLDS
    metric_rows, pred_frames = [], []

    for train_seasons, test_season in folds:
        fold = prepare_fold(player_seasons, train_seasons, test_season)
        train_df, test_df = fold["train"], fold["test"]
        if verbose:
            print(
                f"\nFold: train {train_seasons} -> test {test_season} | "
                f"{len(train_df):,} train rows, {len(test_df):,} test rows | "
                f"shrinkage k={fold['shrinkage_constant']:.1f} TBF",
                flush=True,
            )

        y_true = test_df["k_pct"].to_numpy(float)
        w = test_df["tbf"].to_numpy(float)

        for name, factory in model_factories.items():
            model = factory()
            model.fit(train_df)
            preds = model.predict(test_df)

            stats = evaluate(y_true, preds["pred_k_pct"].to_numpy(float), weights=w)
            # Calibration is judged against the observation-level interval, which
            # includes binomial sampling noise; the talent-level interval describes
            # a latent quantity that is never directly observed.
            if {"pred_obs_lo", "pred_obs_hi"} <= set(preds.columns):
                stats["coverage_90"] = coverage(y_true, preds["pred_obs_lo"], preds["pred_obs_hi"])
                stats["coverage_90_talent"] = coverage(y_true, preds["pred_lo"], preds["pred_hi"])
            elif {"pred_lo", "pred_hi"} <= set(preds.columns):
                stats["coverage_90_talent"] = coverage(y_true, preds["pred_lo"], preds["pred_hi"])

            metric_rows.append(
                {"test_season": test_season, "model": name,
                 "shrinkage_constant": fold["shrinkage_constant"], **stats}
            )

            frame = test_df[["player_id", "name", "season", "age", "tbf", "k_pct",
                             "prior_tbf", "prior_k_shrunk"]].copy()
            frame["model"] = name
            frame["pred_k_pct"] = preds["pred_k_pct"].to_numpy(float)
            for col in ("pred_lo", "pred_hi", "pred_sd", "pred_obs_lo", "pred_obs_hi",
                        "seen_in_training"):
                if col in preds.columns:
                    frame[col] = preds[col].to_numpy()
            frame["error"] = frame["pred_k_pct"] - frame["k_pct"]
            pred_frames.append(frame)

            if verbose:
                print(
                    f"  {name:<22} w_mae={stats['w_mae']:.4f}  "
                    f"mae={stats['mae']:.4f}  w_r2={stats.get('w_r2', float('nan')):.3f}",
                    flush=True,
                )

    return pd.DataFrame(metric_rows), pd.concat(pred_frames, ignore_index=True)


def summarize_backtest(metrics: pd.DataFrame) -> pd.DataFrame:
    """Average each model's metrics across folds (the headline comparison)."""
    cols = [c for c in ["w_mae", "w_rmse", "mae", "rmse", "w_r2", "r2", "corr", "bias",
                        "coverage_90"] if c in metrics.columns]
    return (
        metrics.groupby("model")[cols]
        .mean()
        .sort_values("w_mae")
        .reset_index()
    )


def error_by_bucket(
    predictions: pd.DataFrame, column: str = "tbf", bins=(0, 50, 150, 400, 10_000)
) -> pd.DataFrame:
    """Break error down by sample size (or any column) to expose where a model fails.

    The key diagnostic for this project: if shrinkage is working, low-TBF pitchers
    should show large raw error but no systematic bias.
    """
    df = predictions.copy()
    df["bucket"] = pd.cut(df[column], bins=bins, include_lowest=True)
    return (
        df.groupby(["model", "bucket"], observed=True)
        .apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "mae": g["error"].abs().mean(),
                    "bias": g["error"].mean(),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )

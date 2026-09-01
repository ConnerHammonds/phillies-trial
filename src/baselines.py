"""The selected model, and the reference points it must beat to justify itself.

Reference points, in increasing order of what they assume:

1. `LeagueMeanBaseline`   -- predict the league rate for everyone. Floor.
2. `NaiveLagBaseline`     -- predict last season's raw K%. What "no model" looks like.
3. `ShrunkPriorBaseline`  -- EB-shrunk prior K%, no covariates. A Marcel-style
                             projection; isolates how much the shrinkage alone buys.
4. `PublishedXKBaseline`  -- the published xK% formula with its original coefficients.
                             What an off-the-shelf public formula gets you.
5. `PooledBinomialGLM`    -- the selected model. Binomial regression on the logit
                             scale, fit by IRLS, reporting calibrated intervals.

Comparing against (3) matters most: it separates "shrinkage is doing the work" from
"the covariates are doing the work".

Two more complex alternatives were built and evaluated during model selection: a
Bayesian hierarchical version of (5) adding a per-pitcher random intercept, and
gradient-boosted trees. Both lost to (5) on held-out data, so the simpler model was
kept and their code removed. Their absence here is the result of that comparison,
not an omission; see `results.md` for the numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

try:  # pragma: no cover
    from . import config as cfg
    from .features import MODEL_FEATURES, impute_features
except ImportError:  # pragma: no cover
    import config as cfg
    from features import MODEL_FEATURES, impute_features


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class LeagueMeanBaseline:
    """Predict the training-set league K% for every pitcher."""

    def fit(self, df: pd.DataFrame) -> "LeagueMeanBaseline":
        self.rate_ = df["strikeouts"].sum() / max(df["tbf"].sum(), 1)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"player_id": df["player_id"].to_numpy(),
             "pred_k_pct": np.full(len(df), self.rate_)}
        )


class NaiveLagBaseline:
    """Predict each pitcher's recency-weighted raw prior K%, unshrunk."""

    def fit(self, df: pd.DataFrame) -> "NaiveLagBaseline":
        self.fallback_ = df["strikeouts"].sum() / max(df["tbf"].sum(), 1)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        pred = pd.to_numeric(df["prior_k_raw"], errors="coerce").fillna(self.fallback_)
        return pd.DataFrame(
            {"player_id": df["player_id"].to_numpy(), "pred_k_pct": pred.to_numpy()}
        )


class ShrunkPriorBaseline:
    """Predict the empirical-Bayes shrunk prior K% (Marcel-like, no covariates)."""

    def fit(self, df: pd.DataFrame) -> "ShrunkPriorBaseline":
        self.fallback_ = df["strikeouts"].sum() / max(df["tbf"].sum(), 1)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        pred = pd.to_numeric(df["prior_k_shrunk"], errors="coerce").fillna(self.fallback_)
        return pd.DataFrame(
            {"player_id": df["player_id"].to_numpy(), "pred_k_pct": pred.to_numpy()}
        )


class PooledBinomialGLM:
    """The selected model. Binomial GLM on the logit scale, fit by IRLS.

    Strikeouts are modelled as successes out of batters faced, so TBF enters the
    likelihood directly: a 700-batter season carries far more weight than a
    20-batter one by construction, and predictions cannot leave 0-100%. A single
    shared intercept is used rather than a per-pitcher one -- the hierarchical
    version with a random intercept was fit and did not improve held-out accuracy,
    while costing minutes per fit instead of milliseconds.

    That speed is also what makes it practical for feature screening, since every
    learned quantity has to be refit inside each backtest fold.

    A small ridge penalty keeps the fit stable when candidate features are strongly
    collinear (the per-strike rates are compositional, so they nearly are).

    Uncertainty
    -----------
    Two intervals are reported, and the same calibration check applies to both:

    * a **talent** interval -- uncertainty about a pitcher's true rate, combining
      coefficient uncertainty (from the IRLS information matrix) with an
      extra-binomial dispersion term `sigma_extra_`;
    * an **observation** interval -- the talent interval plus binomial sampling
      noise from facing only TBF batters.

    `sigma_extra_` is what carries the pitcher-to-pitcher spread that a random
    intercept would otherwise absorb. Without it the intervals would only express
    "how well are the coefficients pinned down", which with ~1,800 training rows is
    almost nothing, and would be badly overconfident. Pitchers genuinely deviate
    from what the features predict, and that spread is estimated from the training
    residuals.
    """

    def __init__(
        self,
        features: list[str] | None = None,
        ridge: float = 1e-3,
        max_iter: int = 100,
        tol: float = 1e-9,
        seed: int = cfg.RANDOM_SEED,
    ):
        self.features = list(features or MODEL_FEATURES)
        self.ridge = ridge
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.fill_values_ = None
        self.cov_ = None
        self.sigma_extra_ = 0.0

    def _design(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        X, fills = impute_features(df, self.features, None if fit else self.fill_values_)
        if fit:
            self.fill_values_ = fills
        Xv = X.to_numpy(float)
        if fit:
            self.mean_ = Xv.mean(axis=0)
            self.std_ = np.where(Xv.std(axis=0) > 0, Xv.std(axis=0), 1.0)
        Xs = (Xv - self.mean_) / self.std_
        return np.column_stack([np.ones(len(Xs)), Xs])  # leading intercept column

    def fit(self, df: pd.DataFrame) -> "PooledBinomialGLM":
        X = self._design(df, fit=True)
        n = df["tbf"].to_numpy(float)
        k = df["strikeouts"].to_numpy(float)

        beta = np.zeros(X.shape[1])
        beta[0] = np.log(k.sum() / max(n.sum() - k.sum(), 1.0))

        # Penalise every coefficient except the intercept.
        pen = np.full(X.shape[1], self.ridge)
        pen[0] = 0.0

        for _ in range(self.max_iter):
            eta = X @ beta
            p = _sigmoid(eta)
            w = n * p * (1 - p)
            w = np.clip(w, 1e-10, None)          # keep the weight matrix invertible
            z = eta + (k - n * p) / w            # IRLS working response
            XtW = X.T * w
            beta_new = np.linalg.solve(XtW @ X + np.diag(pen), XtW @ z)
            if np.max(np.abs(beta_new - beta)) < self.tol:
                beta = beta_new
                break
            beta = beta_new

        self.beta_ = beta

        # --- coefficient covariance -------------------------------------------
        # IRLS already computes the Fisher information X'WX at convergence. With a
        # ridge penalty the penalised Hessian is H = X'WX + P, and the covariance
        # is the sandwich H^-1 (X'WX) H^-1 -- which collapses to the usual (X'WX)^-1
        # as the penalty goes to zero.
        eta = X @ beta
        p = _sigmoid(eta)
        w = np.clip(n * p * (1 - p), 1e-10, None)
        XtWX = (X.T * w) @ X
        H_inv = np.linalg.pinv(XtWX + np.diag(pen))
        self.cov_ = H_inv @ XtWX @ H_inv

        # --- extra-binomial dispersion ----------------------------------------
        self.sigma_extra_ = self._estimate_dispersion(k, n, p)
        return self

    def _estimate_dispersion(self, k, n, p, min_tbf: float = 50.0) -> float:
        """Logit-scale SD of pitcher deviation beyond binomial sampling noise.

        Moment-matching: the observed spread of logit residuals is the sum of true
        pitcher-to-pitcher spread and sampling noise, so subtract the latter. The
        delta-method sampling variance of a logit rate is 1 / (n p (1-p)).

        Restricted to pitchers with a usable sample -- below ~50 batters faced the
        sampling term dominates so heavily that the subtraction is mostly noise.
        """
        mask = n >= min_tbf
        if mask.sum() < 20:                      # too little to estimate; stay honest
            mask = n > 0
        kk, nn, pp = k[mask], n[mask], p[mask]

        # Continuity correction keeps 0-for-n and n-for-n finite on the logit scale.
        # The clip additionally guards malformed input (k > n would otherwise put
        # phat outside (0, 1) and turn the whole estimate into NaN).
        phat = np.clip((kk + 0.5) / (nn + 1.0), 1e-6, 1 - 1e-6)
        pp = np.clip(pp, 1e-6, 1 - 1e-6)
        resid = np.log(phat / (1 - phat)) - np.log(pp / (1 - pp))
        samp_var = 1.0 / (nn * phat * (1 - phat))

        extra = np.average(resid ** 2 - samp_var, weights=nn)
        if not np.isfinite(extra):
            return 0.0
        return float(np.sqrt(max(extra, 0.0)))

    def predict(
        self, df: pd.DataFrame, hdi_prob: float = 0.9, n_sim: int = 4000
    ) -> pd.DataFrame:
        """Point prediction plus talent and observation intervals."""
        X = self._design(df, fit=False)
        eta = X @ self.beta_
        p = _sigmoid(eta)

        out = pd.DataFrame(
            {"player_id": df["player_id"].to_numpy(), "pred_k_pct": p}
        )
        if self.cov_ is None:
            return out

        # Var(eta_i) = x_i' Cov x_i, then widen by the pitcher-level spread.
        var_eta = np.einsum("ij,jk,ik->i", X, self.cov_, X)
        var_eta = np.nan_to_num(var_eta, nan=0.0, posinf=0.0, neginf=0.0)
        total_sd = np.sqrt(np.maximum(var_eta, 0.0) + self.sigma_extra_ ** 2)

        z = norm.ppf(1 - (1 - hdi_prob) / 2)
        out["pred_lo"] = _sigmoid(eta - z * total_sd)
        out["pred_hi"] = _sigmoid(eta + z * total_sd)
        out["pred_sd"] = p * (1 - p) * total_sd      # delta method onto the rate scale

        # Observation interval: draw a talent rate, then the season it produces.
        if "tbf" in df.columns:
            n = df["tbf"].to_numpy(float)
            n_int = np.maximum(n, 1).astype(int)   # 0-TBF rows would divide by zero
            rng = np.random.default_rng(self.seed)
            eta_draws = eta[None, :] + rng.standard_normal((n_sim, len(eta))) * total_sd[None, :]
            obs = rng.binomial(n_int[None, :], _sigmoid(eta_draws)) / n_int[None, :]
            lo = (1 - hdi_prob) / 2
            out["pred_obs_lo"] = np.quantile(obs, lo, axis=0)
            out["pred_obs_hi"] = np.quantile(obs, 1 - lo, axis=0)
            out["pred_obs_sd"] = obs.std(axis=0)
        return out

    def coefficient_table(self) -> pd.DataFrame:
        """Coefficients with standard errors, on the logit scale (standardised X).

        `p_positive` is the normal-approximation probability that a coefficient is
        above zero -- the frequentist analogue of a posterior tail probability,
        reported because it reads more directly than a p-value against a two-sided
        null nobody believes.
        """
        names = ["intercept"] + self.features
        if self.cov_ is None:
            return pd.DataFrame({"feature": names, "coef": self.beta_})

        se = np.sqrt(np.clip(np.diag(self.cov_), 0.0, None))
        z_crit = norm.ppf(0.95)
        return (
            pd.DataFrame(
                {
                    "feature": names,
                    "coef": self.beta_,
                    "se": se,
                    "ci_5%": self.beta_ - z_crit * se,
                    "ci_95%": self.beta_ + z_crit * se,
                    "p_positive": norm.cdf(np.divide(self.beta_, np.where(se > 0, se, np.inf))),
                }
            )
            .sort_values("coef", key=np.abs, ascending=False)
            .reset_index(drop=True)
        )


class PublishedXKBaseline:
    """Podhorzer's published xK% formula applied to a pitcher's prior seasons.

    Uses the article's original 2008-2012 coefficients verbatim (no refitting), so
    it measures how much of the job an off-the-shelf public formula already does.
    It is a *descriptive* formula -- built to explain a season's K% from that same
    season's strike mix -- so using it as a forecast means feeding it the recency-
    weighted prior-season mix and accepting whatever year-to-year decay follows.

    Source: https://fantasy.fangraphs.com/the-definitive-pitcher-expected-k-formula/
    """

    def fit(self, df: pd.DataFrame) -> "PublishedXKBaseline":
        self.fallback_ = df["strikeouts"].sum() / max(df["tbf"].sum(), 1)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        pred = pd.to_numeric(df["prior_xk_pub"], errors="coerce").fillna(self.fallback_)
        return pd.DataFrame(
            {"player_id": df["player_id"].to_numpy(),
             "pred_k_pct": np.clip(pred.to_numpy(), 0.0, 1.0)}
        )

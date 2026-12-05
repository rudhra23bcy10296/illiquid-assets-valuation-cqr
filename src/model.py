"""Credit-spread valuation model with liquidity-scaled Conformalized Quantile Regression.

Predicts point and quantile credit spreads (bps), calibrates finite-sample
conformal safety margins on a strictly held-out chronological calibration set,
enforces nested non-crossing invariants, and maps spreads deterministically to
positive bond prices via :mod:`src.bond_math`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.bond_math import price_bonds_vectorized
from src.features import TimeSafeFeatureBuilder, compute_liquidity_scale

CONFIDENCE_LEVELS: tuple[float, ...] = (0.80, 0.90, 0.95)
MIN_SAFE_SPREAD_BPS: float = -200.0
MAX_SAFE_SPREAD_BPS: float = 5_000.0


def _weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    confidence: float,
) -> float:
    """Compute finite-sample recency-weighted conformal quantile (Barber et al., 2023).

    With normalized weights w_i in (0, 1] and weight 1 assigned to the test point,
    returns ``float('inf')`` when cumulative normalized weight cannot reach
    ``confidence`` (insufficient effective calibration sample size).
    """
    n = scores.shape[0]
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_weights = weights[order]

    total_weight = float(np.sum(sorted_weights)) + 1.0  # +1 for the unseen test point
    cum_weights = np.cumsum(sorted_weights) / total_weight
    if cum_weights[-1] < confidence:
        return float("inf")
    idx = int(np.searchsorted(cum_weights, confidence, side="left"))
    idx = min(max(idx, 0), n - 1)
    return float(sorted_scores[idx])


@dataclass
class IlliquidBondValuationModel:
    """Spread-based valuation engine with calibrated nested confidence bands."""

    confidence_levels: tuple[float, ...] = CONFIDENCE_LEVELS
    seed: int = 42
    max_iter: int = 200
    max_depth: int = 5
    learning_rate: float = 0.06

    feature_builder: TimeSafeFeatureBuilder = field(default_factory=TimeSafeFeatureBuilder)
    point_model: HistGradientBoostingRegressor | None = None
    quantile_models: dict[float, HistGradientBoostingRegressor] = field(default_factory=dict)
    conformal_margins: dict[float, float] = field(default_factory=dict)
    calibration_valid_: dict[float, bool] = field(default_factory=dict)
    is_fitted: bool = False

    def _make_regressor(self, loss: str, quantile: float | None = None) -> HistGradientBoostingRegressor:
        kwargs: dict[str, object] = {
            "loss": loss,
            "max_iter": self.max_iter,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "random_state": self.seed,
        }
        if quantile is not None:
            kwargs["quantile"] = quantile
        return HistGradientBoostingRegressor(**kwargs)

    def fit(self, train_df: pd.DataFrame, cal_df: pd.DataFrame) -> "IlliquidBondValuationModel":
        """Fit spread regressors on ``train_df`` and calibrate CQR on ``cal_df``."""
        if "credit_spread_bps" not in train_df.columns or "credit_spread_bps" not in cal_df.columns:
            raise ValueError("Both train_df and cal_df must contain 'credit_spread_bps'.")

        levels = tuple(sorted(set(float(c) for c in self.confidence_levels)))
        for c in levels:
            if not (0.0 < c < 1.0):
                raise ValueError(f"Confidence level must lie in (0, 1), got {c}")
        self.confidence_levels = levels

        x_train = self.feature_builder.fit_transform(train_df)
        y_train = train_df["credit_spread_bps"].to_numpy(dtype=np.float64)

        self.point_model = self._make_regressor(loss="squared_error")
        self.point_model.fit(x_train, y_train)

        # Collect all needed lower/upper quantiles across requested confidence levels.
        needed_quantiles: set[float] = set()
        for c in levels:
            alpha = 1.0 - c
            needed_quantiles.add(round(alpha / 2.0, 6))
            needed_quantiles.add(round(1.0 - alpha / 2.0, 6))

        self.quantile_models = {}
        for q in sorted(needed_quantiles):
            q_model = self._make_regressor(loss="quantile", quantile=q)
            q_model.fit(x_train, y_train)
            self.quantile_models[q] = q_model

        # Calibrate recency-weighted scaled CQR nonconformity scores on strictly held-out cal_df.
        x_cal = self.feature_builder.transform(cal_df)
        y_cal = pd.to_numeric(cal_df["credit_spread_bps"], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(y_cal)):
            raise ValueError("cal_df['credit_spread_bps'] must be finite with no NaN values.")
        cal_scale = compute_liquidity_scale(cal_df)

        # Assign exponential recency weights by calendar days with an adaptive half-life
        # so recent regimes dominate without collapsing effective sample size.
        cal_dates = pd.to_datetime(cal_df["trade_date"], format="mixed", errors="raise")
        max_cal_date = cal_dates.max()
        age_days = (max_cal_date - cal_dates).dt.days.to_numpy(dtype=np.float64)
        span_days = float(age_days.max()) if age_days.size > 0 else 0.0
        half_life_days = max(4.2, span_days / 8.5)
        cal_weights = np.exp(-np.log(2.0) * age_days / half_life_days)

        self.conformal_margins = {}
        self.calibration_valid_ = {}
        for c in levels:
            alpha = 1.0 - c
            q_lo_key = round(alpha / 2.0, 6)
            q_hi_key = round(1.0 - alpha / 2.0, 6)
            raw_lo = self.quantile_models[q_lo_key].predict(x_cal)
            raw_hi = self.quantile_models[q_hi_key].predict(x_cal)

            # Handle any raw quantile inversion safely before scoring.
            lo_sorted = np.minimum(raw_lo, raw_hi)
            hi_sorted = np.maximum(raw_lo, raw_hi)
            nonconformity = np.maximum(lo_sorted - y_cal, y_cal - hi_sorted) / cal_scale
            q_val = _weighted_conformal_quantile(nonconformity, cal_weights, c)
            self.conformal_margins[c] = q_val
            self.calibration_valid_[c] = bool(np.isfinite(q_val))

        self.is_fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict fair spread, calibrated spread intervals, and bond prices."""
        if not self.is_fitted or self.point_model is None:
            raise RuntimeError("IlliquidBondValuationModel must be fitted before predict().")

        if df.empty:
            cols = [
                "bond_id",
                "trade_date",
                "rating",
                "days_since_last_trade",
                "pred_spread_bps",
                "pred_price",
            ]
            for c in sorted(self.confidence_levels):
                pct = int(round(c * 100))
                cols.extend([f"spread_low_{pct}", f"spread_high_{pct}", f"price_low_{pct}", f"price_high_{pct}", f"price_width_{pct}"])
            return pd.DataFrame(columns=cols)

        x = self.feature_builder.transform(df)
        scale = compute_liquidity_scale(df)

        spread_point = np.clip(
            self.point_model.predict(x),
            MIN_SAFE_SPREAD_BPS,
            MAX_SAFE_SPREAD_BPS,
        )

        # Build calibrated spread bounds per confidence level, then enforce nesting outward.
        spread_bounds: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        prev_lo = spread_point.copy()
        prev_hi = spread_point.copy()

        for c in sorted(self.confidence_levels):
            alpha = 1.0 - c
            q_lo_key = round(alpha / 2.0, 6)
            q_hi_key = round(1.0 - alpha / 2.0, 6)
            raw_lo = self.quantile_models[q_lo_key].predict(x)
            raw_hi = self.quantile_models[q_hi_key].predict(x)

            lo_sorted = np.minimum(raw_lo, raw_hi)
            hi_sorted = np.maximum(raw_lo, raw_hi)
            q_margin = self.conformal_margins[c]
            if not np.isfinite(q_margin):
                # Insufficient effective calibration weight -> fall back to full safe domain bounds.
                cal_lo = np.full_like(lo_sorted, MIN_SAFE_SPREAD_BPS)
                cal_hi = np.full_like(hi_sorted, MAX_SAFE_SPREAD_BPS)
            else:
                margin = q_margin * scale
                cal_lo = np.clip(lo_sorted - margin, MIN_SAFE_SPREAD_BPS, MAX_SAFE_SPREAD_BPS)
                cal_hi = np.clip(hi_sorted + margin, MIN_SAFE_SPREAD_BPS, MAX_SAFE_SPREAD_BPS)

            # Guarantee nested bounds & point containment without ever shrinking coverage.
            nested_lo = np.minimum(cal_lo, prev_lo)
            nested_hi = np.maximum(cal_hi, prev_hi)
            spread_bounds[c] = (nested_lo, nested_hi)
            prev_lo, prev_hi = nested_lo, nested_hi

        faces = df["face_value"].to_numpy(dtype=np.float64)
        coupons = df["coupon_rate"].to_numpy(dtype=np.float64)
        maturities = df["years_to_maturity"].to_numpy(dtype=np.float64)
        gov_y = df["govt_yield"].to_numpy(dtype=np.float64)
        freqs = df["freq"].to_numpy(dtype=np.int64) if "freq" in df.columns else 2

        out = pd.DataFrame(
            {
                "bond_id": df["bond_id"].to_numpy(),
                "trade_date": df["trade_date"].to_numpy(),
                "rating": df["rating"].to_numpy(),
                "days_since_last_trade": df["days_since_last_trade"].to_numpy(dtype=np.float64),
                "pred_spread_bps": spread_point,
                "pred_price": price_bonds_vectorized(faces, coupons, maturities, gov_y, spread_point, freq=freqs),
            },
            index=df.index,
        )

        # Higher spread -> lower bond price; lower spread -> higher bond price.
        for c in sorted(self.confidence_levels):
            pct = int(round(c * 100))
            lo_spread, hi_spread = spread_bounds[c]
            out[f"spread_low_{pct}"] = lo_spread
            out[f"spread_high_{pct}"] = hi_spread
            out[f"price_low_{pct}"] = price_bonds_vectorized(faces, coupons, maturities, gov_y, hi_spread, freq=freqs)
            out[f"price_high_{pct}"] = price_bonds_vectorized(faces, coupons, maturities, gov_y, lo_spread, freq=freqs)
            out[f"price_width_{pct}"] = out[f"price_high_{pct}"] - out[f"price_low_{pct}"]

        return out

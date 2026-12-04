"""Strictly time-safe feature engineering for illiquid bond spread modeling.

All peer-comparison statistics during training are computed causally using only
observations from strictly earlier ``trade_date`` values (``date < t``).
Inference on calibration, test, or unseen CSV data never reads target labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data import RATING_BASE_SPREAD_BPS, RATING_ORDER, SECTOR_PREMIUM_BPS

FEATURE_COLUMNS: tuple[str, ...] = (
    "rating_rank",
    "rating_base_prior_bps",
    "sector_premium_prior_bps",
    "coupon_rate",
    "years_to_maturity",
    "sqrt_maturity",
    "govt_yield",
    "coupon_minus_govt",
    "days_since_last_trade",
    "log_staleness",
    "log_issue_size",
    "log_avg_volume",
    "bid_ask_bps",
    "illiquidity_score",
    "peer_rating_mean_bps",
    "peer_rating_std_bps",
    "peer_sector_mean_bps",
    "peer_market_mean_bps",
)

_RATING_TO_RANK: dict[str, float] = {r: float(i) for i, r in enumerate(RATING_ORDER)}


def _encode_rating_rank(ratings: pd.Series) -> np.ndarray:
    return np.array([_RATING_TO_RANK.get(str(r), 6.0) for r in ratings], dtype=np.float64)


def _prior_rating_spread(ratings: pd.Series) -> np.ndarray:
    return np.array(
        [RATING_BASE_SPREAD_BPS.get(str(r), RATING_BASE_SPREAD_BPS["UNKNOWN"]) for r in ratings],
        dtype=np.float64,
    )


def _prior_sector_spread(sectors: pd.Series) -> np.ndarray:
    return np.array(
        [SECTOR_PREMIUM_BPS.get(str(s), SECTOR_PREMIUM_BPS["UNKNOWN"]) for s in sectors],
        dtype=np.float64,
    )


def compute_liquidity_scale(df: pd.DataFrame) -> np.ndarray:
    """Compute a deterministic positive scaling factor >= 1.0 for conformal intervals.

    Stale bonds (more days since last trade, wider bid-ask spread, lower volume)
    receive proportionally larger scale factors so uncertainty widens honestly.
    """
    days = np.clip(df["days_since_last_trade"].to_numpy(dtype=np.float64), 0.0, 365.0)
    bid_ask = np.clip(df["bid_ask_bps"].to_numpy(dtype=np.float64), 0.0, 500.0)
    vol = np.clip(df["avg_daily_volume_lakhs"].to_numpy(dtype=np.float64), 0.01, 1000.0)
    scale = 1.0 + 0.020 * days + 0.015 * np.maximum(bid_ask - 5.0, 0.0) + 0.12 / np.sqrt(vol)
    return np.maximum(scale, 1.0)


@dataclass
class TimeSafeFeatureBuilder:
    """Causal peer-spread aggregator and deterministic feature transformer."""

    rating_stats_: dict[str, tuple[float, float]] = field(default_factory=dict)
    sector_stats_: dict[str, float] = field(default_factory=dict)
    market_mean_bps_: float = 180.0
    market_std_bps_: float = 35.0
    is_fitted_: bool = False

    def _base_observable_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute purely contemporaneous market & contract features (no targets)."""
        days = df["days_since_last_trade"].to_numpy(dtype=np.float64)
        issue = df["issue_size_cr"].to_numpy(dtype=np.float64)
        vol = df["avg_daily_volume_lakhs"].to_numpy(dtype=np.float64)
        bid_ask = df["bid_ask_bps"].to_numpy(dtype=np.float64)
        maturity = df["years_to_maturity"].to_numpy(dtype=np.float64)
        coupon = df["coupon_rate"].to_numpy(dtype=np.float64)
        govt = df["govt_yield"].to_numpy(dtype=np.float64)

        return pd.DataFrame(
            {
                "rating_rank": _encode_rating_rank(df["rating"]),
                "rating_base_prior_bps": _prior_rating_spread(df["rating"]),
                "sector_premium_prior_bps": _prior_sector_spread(df["sector"]),
                "coupon_rate": coupon,
                "years_to_maturity": maturity,
                "sqrt_maturity": np.sqrt(np.maximum(maturity, 0.0)),
                "govt_yield": govt,
                "coupon_minus_govt": coupon - govt,
                "days_since_last_trade": days,
                "log_staleness": np.log1p(np.maximum(days, 0.0)),
                "log_issue_size": np.log1p(np.maximum(issue, 0.0)),
                "log_avg_volume": np.log1p(np.maximum(vol, 0.0)),
                "bid_ask_bps": bid_ask,
                "illiquidity_score": compute_liquidity_scale(df),
            },
            index=df.index,
        )

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Build strictly causal (date < t) peer features on training data and freeze priors."""
        if "credit_spread_bps" not in train_df.columns:
            raise ValueError("train_df must contain 'credit_spread_bps' to fit causal peer stats.")

        ordered = train_df.sort_values(["trade_date", "bond_id"], kind="mergesort")
        feats = self._base_observable_features(ordered)

        n = len(ordered)
        peer_rating_mean = np.empty(n, dtype=np.float64)
        peer_rating_std = np.empty(n, dtype=np.float64)
        peer_sector_mean = np.empty(n, dtype=np.float64)
        peer_market_mean = np.empty(n, dtype=np.float64)

        # Running accumulators updated strictly AFTER each unique trade_date completes.
        rating_sum: dict[str, float] = {}
        rating_sq_sum: dict[str, float] = {}
        rating_count: dict[str, int] = {}
        sector_sum: dict[str, float] = {}
        sector_count: dict[str, int] = {}
        total_sum = 0.0
        total_sq_sum = 0.0
        total_count = 0

        dates = ordered["trade_date"].to_numpy()
        ratings = ordered["rating"].astype(str).to_numpy()
        sectors = ordered["sector"].astype(str).to_numpy()
        spreads = ordered["credit_spread_bps"].to_numpy(dtype=np.float64)

        # Iterate day-by-day slices so every row on date d only sees dates < d.
        idx = 0
        while idx < n:
            current_date = dates[idx]
            end = idx + 1
            while end < n and dates[end] == current_date:
                end += 1

            mkt_mean = total_sum / total_count if total_count > 0 else 180.0
            mkt_var = (
                max(total_sq_sum / total_count - mkt_mean * mkt_mean, 1.0)
                if total_count > 1
                else 35.0**2
            )
            mkt_std = float(np.sqrt(mkt_var))

            for pos in range(idx, end):
                r = ratings[pos]
                s = sectors[pos]
                r_cnt = rating_count.get(r, 0)
                if r_cnt > 0:
                    r_mean = rating_sum[r] / r_cnt
                    r_var = max(rating_sq_sum[r] / r_cnt - r_mean * r_mean, 1.0) if r_cnt > 1 else mkt_std**2
                    r_std = float(np.sqrt(r_var))
                else:
                    r_mean = RATING_BASE_SPREAD_BPS.get(r, mkt_mean)
                    r_std = mkt_std

                s_cnt = sector_count.get(s, 0)
                s_mean = sector_sum[s] / s_cnt if s_cnt > 0 else mkt_mean

                peer_rating_mean[pos] = r_mean
                peer_rating_std[pos] = r_std
                peer_sector_mean[pos] = s_mean
                peer_market_mean[pos] = mkt_mean

            # Update accumulators only after all rows on current_date have been transformed.
            for pos in range(idx, end):
                val = float(spreads[pos])
                r = ratings[pos]
                s = sectors[pos]
                rating_sum[r] = rating_sum.get(r, 0.0) + val
                rating_sq_sum[r] = rating_sq_sum.get(r, 0.0) + val * val
                rating_count[r] = rating_count.get(r, 0) + 1
                sector_sum[s] = sector_sum.get(s, 0.0) + val
                sector_count[s] = sector_count.get(s, 0) + 1
                total_sum += val
                total_sq_sum += val * val
                total_count += 1

            idx = end

        feats["peer_rating_mean_bps"] = peer_rating_mean
        feats["peer_rating_std_bps"] = peer_rating_std
        feats["peer_sector_mean_bps"] = peer_sector_mean
        feats["peer_market_mean_bps"] = peer_market_mean

        # Freeze end-of-training lookup tables for zero-leakage calibration/test inference.
        self.market_mean_bps_ = total_sum / total_count if total_count > 0 else 180.0
        mkt_var_final = (
            max(total_sq_sum / total_count - self.market_mean_bps_**2, 1.0)
            if total_count > 1
            else 35.0**2
        )
        self.market_std_bps_ = float(np.sqrt(mkt_var_final))

        self.rating_stats_ = {}
        for r, cnt in rating_count.items():
            mean_r = rating_sum[r] / cnt
            var_r = max(rating_sq_sum[r] / cnt - mean_r * mean_r, 1.0) if cnt > 1 else mkt_var_final
            self.rating_stats_[r] = (mean_r, float(np.sqrt(var_r)))

        self.sector_stats_ = {s: sector_sum[s] / cnt for s, cnt in sector_count.items()}
        self.is_fitted_ = True

        # Return aligned with original input index.
        return feats.loc[train_df.index, list(FEATURE_COLUMNS)]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform calibration, test, or unseen CSV rows using ONLY frozen training priors.

        Never reads ``credit_spread_bps`` or ``true_price`` from ``df``.
        """
        if not self.is_fitted_:
            raise RuntimeError("TimeSafeFeatureBuilder must be fitted before calling transform().")

        feats = self._base_observable_features(df)
        ratings = df["rating"].astype(str)
        sectors = df["sector"].astype(str)

        feats["peer_rating_mean_bps"] = [
            self.rating_stats_.get(r, (RATING_BASE_SPREAD_BPS.get(r, self.market_mean_bps_), self.market_std_bps_))[0]
            for r in ratings
        ]
        feats["peer_rating_std_bps"] = [
            self.rating_stats_.get(r, (self.market_mean_bps_, self.market_std_bps_))[1]
            for r in ratings
        ]
        feats["peer_sector_mean_bps"] = [
            self.sector_stats_.get(s, self.market_mean_bps_) for s in sectors
        ]
        feats["peer_market_mean_bps"] = self.market_mean_bps_
        return feats[list(FEATURE_COLUMNS)]

"""Market data generator and unseen CSV loader for illiquid corporate bonds.

Generates reproducible, multi-regime fixed-income datasets where illiquid/stale
bonds exhibit realistic spread widening and heteroskedastic dispersion, and
validates arbitrary external CSV inputs against the expected bond schema.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src.bond_math import price_bonds_vectorized

RATING_ORDER: Final[tuple[str, ...]] = (
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BBB-",
    "BB",
    "B",
)

RATING_BASE_SPREAD_BPS: Final[dict[str, float]] = {
    "AAA": 45.0,
    "AA+": 65.0,
    "AA": 85.0,
    "AA-": 105.0,
    "A+": 135.0,
    "A": 165.0,
    "A-": 195.0,
    "BBB+": 240.0,
    "BBB": 290.0,
    "BBB-": 350.0,
    "BB": 480.0,
    "B": 650.0,
    "UNKNOWN": 260.0,
}

SECTOR_PREMIUM_BPS: Final[dict[str, float]] = {
    "Banking": -10.0,
    "Energy": 10.0,
    "Telecom": 18.0,
    "Manufacturing": 22.0,
    "NBFC": 35.0,
    "Infrastructure": 48.0,
    "RealEstate": 75.0,
    "UNKNOWN": 30.0,
}

REQUIRED_INFERENCE_COLUMNS: Final[tuple[str, ...]] = (
    "bond_id",
    "trade_date",
    "rating",
    "sector",
    "coupon_rate",
    "years_to_maturity",
    "govt_yield",
    "days_since_last_trade",
)


def _government_yield_curve(
    maturities: np.ndarray,
    day_idx: np.ndarray,
    n_days: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute realistic upward-sloping government benchmark yields over time."""
    # Smooth macro rate drift + a late-sample tightening regime shift.
    day_fraction = day_idx / max(n_days - 1, 1)
    daily_shock = np.cumsum(rng.normal(0.0, 0.00025, size=n_days))
    macro_level = 0.062 + 0.006 * np.sin(2.0 * np.pi * day_fraction) + daily_shock[day_idx]
    regime_bump = np.where(day_fraction > 0.72, 0.0045, 0.0)

    # Term structure slope: short end ~0% add-on, 10Y+ ~0.95% add-on.
    term_slope = 0.0095 * (1.0 - np.exp(-0.28 * maturities))
    return np.clip(macro_level + regime_bump + term_slope, 0.015, 0.15)


def generate_synthetic_bond_market(
    n_days: int = 180,
    bonds_per_day: int = 30,
    n_issuers: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a chronological corporate bond valuation dataset.

    Parameters
    ----------
    n_days:
        Number of consecutive trading days to simulate.
    bonds_per_day:
        Number of bond observations per trading day.
    n_issuers:
        Size of the underlying issuer universe (shared across days).
    seed:
        Random seed guaranteeing bit-for-bit reproducible datasets.
    """
    if n_days < 10 or bonds_per_day < 5 or n_issuers < 5:
        raise ValueError("n_days >= 10, bonds_per_day >= 5, n_issuers >= 5 required.")

    rng = np.random.default_rng(seed)
    n_rows = n_days * bonds_per_day

    # Build a persistent issuer universe so peer & issuer histories behave realistically.
    issuer_ratings = rng.choice(
        RATING_ORDER,
        size=n_issuers,
        p=[0.10, 0.08, 0.12, 0.10, 0.12, 0.12, 0.09, 0.08, 0.07, 0.05, 0.04, 0.03],
    )
    sectors = np.array(
        ["Banking", "Energy", "Telecom", "Manufacturing", "NBFC", "Infrastructure", "RealEstate"]
    )
    issuer_sectors = rng.choice(sectors, size=n_issuers, p=[0.18, 0.14, 0.12, 0.16, 0.18, 0.14, 0.08])
    issuer_idiosyncratic_bps = rng.normal(0.0, 12.0, size=n_issuers)
    issuer_base_liquidity = rng.uniform(0.15, 1.0, size=n_issuers)

    # Assign multiple bonds per issuer.
    n_bonds = n_issuers * 3
    bond_issuer = np.arange(n_bonds) % n_issuers
    bond_base_maturity = rng.uniform(1.5, 11.5, size=n_bonds)
    bond_coupon = np.clip(
        0.058
        + np.array([RATING_BASE_SPREAD_BPS[issuer_ratings[i]] for i in bond_issuer]) / 10_000.0
        + rng.normal(0.0, 0.004, size=n_bonds),
        0.04,
        0.16,
    )
    bond_issue_size_cr = rng.lognormal(mean=5.8, sigma=0.75, size=n_bonds)

    day_idx = np.repeat(np.arange(n_days), bonds_per_day)
    trade_dates = pd.to_datetime("2025-01-02") + pd.to_timedelta(day_idx, unit="D")
    chosen_bonds = rng.integers(0, n_bonds, size=n_rows)
    chosen_issuers = bond_issuer[chosen_bonds]

    ratings = issuer_ratings[chosen_issuers]
    bond_sectors = issuer_sectors[chosen_issuers]
    years_to_maturity = np.maximum(bond_base_maturity[chosen_bonds] - day_idx / 252.0, 0.35)
    coupon_rate = bond_coupon[chosen_bonds]
    issue_size_cr = np.round(bond_issue_size_cr[chosen_bonds], 2)
    face_value = np.full(n_rows, 100.0, dtype=np.float64)
    freq = 2

    govt_yield = _government_yield_curve(years_to_maturity, day_idx, n_days, rng)

    # Illiquidity depends on rating quality & issuer depth.
    rating_rank = np.array([RATING_ORDER.index(r) for r in ratings], dtype=np.float64)
    illiquidity_propensity = (
        0.35
        + 0.14 * rating_rank
        + 1.1 * (1.0 - issuer_base_liquidity[chosen_issuers])
        + np.where(np.isin(bond_sectors, ["Infrastructure", "RealEstate"]), 0.8, 0.0)
    )
    days_since_last_trade = np.clip(
        np.round(rng.exponential(scale=np.exp(illiquidity_propensity))),
        0.0,
        120.0,
    ).astype(int)

    avg_daily_volume_lakhs = np.round(
        np.clip(
            issue_size_cr * 0.45 / (1.0 + 0.25 * days_since_last_trade) * rng.lognormal(0.0, 0.3, n_rows),
            0.25,
            500.0,
        ),
        2,
    )
    bid_ask_bps = np.round(
        3.5 + 1.4 * rating_rank + 0.55 * days_since_last_trade + rng.uniform(0.0, 4.0, n_rows),
        2,
    )

    # Structural credit spread + macro stress regime + heteroskedastic illiquidity noise.
    base_spread = np.array([RATING_BASE_SPREAD_BPS[r] for r in ratings], dtype=np.float64)
    sector_spread = np.array([SECTOR_PREMIUM_BPS[s] for s in bond_sectors], dtype=np.float64)
    maturity_spread = 7.5 * np.sqrt(years_to_maturity)
    staleness_premium = 0.42 * days_since_last_trade

    day_fraction = day_idx / max(n_days - 1, 1)
    macro_credit_factor = 1.0 + 0.10 * np.sin(2.0 * np.pi * day_fraction) + np.where(
        day_fraction > 0.72, 0.16, 0.0
    )

    # Noise grows with staleness and weaker credit rating (realistic heteroskedasticity).
    noise_scale = (6.0 + 0.65 * days_since_last_trade + 2.2 * rating_rank) * (
        1.0 + np.where(day_fraction > 0.72, 0.20, 0.0)
    )
    spread_noise = rng.normal(0.0, noise_scale)

    credit_spread_bps = np.clip(
        (base_spread + sector_spread + maturity_spread + issuer_idiosyncratic_bps[chosen_issuers])
        * macro_credit_factor
        + staleness_premium
        + spread_noise,
        10.0,
        2_500.0,
    )

    true_price = price_bonds_vectorized(
        face_value=face_value,
        coupon_rate=coupon_rate,
        years_to_maturity=years_to_maturity,
        govt_yield=govt_yield,
        credit_spread_bps=credit_spread_bps,
        freq=freq,
    )

    df = pd.DataFrame(
        {
            "bond_id": [f"BOND_{b:04d}" for b in chosen_bonds],
            "issuer_id": [f"ISS_{i:03d}" for i in chosen_issuers],
            "trade_date": trade_dates.strftime("%Y-%m-%d"),
            "rating": ratings,
            "sector": bond_sectors,
            "face_value": face_value,
            "coupon_rate": np.round(coupon_rate, 6),
            "years_to_maturity": np.round(years_to_maturity, 4),
            "freq": freq,
            "govt_yield": np.round(govt_yield, 6),
            "days_since_last_trade": days_since_last_trade,
            "issue_size_cr": issue_size_cr,
            "avg_daily_volume_lakhs": avg_daily_volume_lakhs,
            "bid_ask_bps": bid_ask_bps,
            "credit_spread_bps": np.round(credit_spread_bps, 4),
            "true_price": np.round(true_price, 6),
        }
    )
    return df.sort_values(["trade_date", "bond_id"], kind="mergesort").reset_index(drop=True)


def validate_and_prepare_bond_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and sanitize an incoming bond DataFrame (synthetic or unseen CSV).

    Handles missing categorical ratings/sectors, missing liquidity proxies, and
    enforces chronological ordering without silent data corruption.
    """
    missing_cols = [c for c in REQUIRED_INFERENCE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input bond table is missing required columns: {missing_cols}")

    out = df.copy()
    out["bond_id"] = out["bond_id"].fillna("BOND_UNKNOWN").astype(str).str.strip()
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="raise").dt.strftime("%Y-%m-%d")

    out["rating"] = out["rating"].fillna("UNKNOWN").astype(str).str.strip()
    out.loc[out["rating"] == "", "rating"] = "UNKNOWN"

    out["sector"] = out["sector"].fillna("UNKNOWN").astype(str).str.strip()
    out.loc[out["sector"] == "", "sector"] = "UNKNOWN"

    if "issuer_id" not in out.columns:
        out["issuer_id"] = "ISS_UNKNOWN"
    else:
        out["issuer_id"] = out["issuer_id"].fillna("ISS_UNKNOWN").astype(str)

    if "face_value" not in out.columns:
        out["face_value"] = 100.0
    out["face_value"] = pd.to_numeric(out["face_value"], errors="raise").fillna(100.0).clip(lower=1e-6)

    if "freq" not in out.columns:
        out["freq"] = 2
    out["freq"] = pd.to_numeric(out["freq"], errors="raise").fillna(2).astype(int)

    out["coupon_rate"] = pd.to_numeric(out["coupon_rate"], errors="raise").clip(lower=0.0)
    out["years_to_maturity"] = pd.to_numeric(out["years_to_maturity"], errors="raise").clip(lower=1e-3)
    out["govt_yield"] = pd.to_numeric(out["govt_yield"], errors="raise").clip(lower=-0.05, upper=0.50)

    # Conservative defaults for missing liquidity proxies -> treated as stale/illiquid.
    out["days_since_last_trade"] = (
        pd.to_numeric(out["days_since_last_trade"], errors="coerce").fillna(60.0).clip(lower=0.0, upper=365.0)
    )
    if "issue_size_cr" not in out.columns:
        out["issue_size_cr"] = 250.0
    else:
        out["issue_size_cr"] = pd.to_numeric(out["issue_size_cr"], errors="coerce").fillna(250.0).clip(lower=1.0)

    if "avg_daily_volume_lakhs" not in out.columns:
        out["avg_daily_volume_lakhs"] = 5.0
    else:
        out["avg_daily_volume_lakhs"] = (
            pd.to_numeric(out["avg_daily_volume_lakhs"], errors="coerce").fillna(5.0).clip(lower=0.01)
        )

    if "bid_ask_bps" not in out.columns:
        out["bid_ask_bps"] = 5.0 + 0.5 * out["days_since_last_trade"]
    else:
        fallback_ba = 5.0 + 0.5 * out["days_since_last_trade"]
        out["bid_ask_bps"] = pd.to_numeric(out["bid_ask_bps"], errors="coerce").fillna(fallback_ba).clip(lower=0.5)

    return out.sort_values(["trade_date", "bond_id"], kind="mergesort").reset_index(drop=True)


def load_bond_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load an external CSV file of bond observations and validate its schema."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Bond CSV not found: {path}")
    raw_df = pd.read_csv(path)
    return validate_and_prepare_bond_df(raw_df)

"""Unit tests for Phase 2: deterministic bond math and synthetic/CSV data loading."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.bond_math import (
    accrued_interest,
    implied_spread_bps,
    price_bond,
    price_bonds_vectorized,
)
from src.data import (
    generate_synthetic_bond_market,
    load_bond_csv,
    validate_and_prepare_bond_df,
)


def test_par_bond_price_at_coupon_equals_yield() -> None:
    """A semi-annual bond whose total yield equals its coupon rate prices at par (100)."""
    price = price_bond(
        face_value=100.0,
        coupon_rate=0.08,
        years_to_maturity=5.0,
        govt_yield=0.065,
        credit_spread_bps=150.0,  # 6.5% + 1.5% = 8.0% == coupon_rate
        freq=2,
    )
    assert np.isclose(price, 100.0, atol=1e-9)


def test_scalar_and_vectorized_pricer_parity() -> None:
    """Vectorized pricer must match the scalar reference across fractional maturities."""
    df = generate_synthetic_bond_market(n_days=20, bonds_per_day=10, n_issuers=12, seed=7)
    vec_prices = price_bonds_vectorized(
        face_value=df["face_value"].to_numpy(),
        coupon_rate=df["coupon_rate"].to_numpy(),
        years_to_maturity=df["years_to_maturity"].to_numpy(),
        govt_yield=df["govt_yield"].to_numpy(),
        credit_spread_bps=df["credit_spread_bps"].to_numpy(),
        freq=2,
    )
    scalar_prices = np.array(
        [
            price_bond(
                row.face_value,
                row.coupon_rate,
                row.years_to_maturity,
                row.govt_yield,
                row.credit_spread_bps,
                row.freq,
            )
            for row in df.itertuples(index=False)
        ]
    )
    assert np.allclose(vec_prices, scalar_prices, atol=1e-9)


def test_price_monotonically_decreases_with_spread_and_stays_positive() -> None:
    """Higher credit spread must always produce a strictly lower, still positive price."""
    spreads = np.array([10.0, 100.0, 300.0, 800.0, 2500.0, 10000.0])
    prices = price_bonds_vectorized(
        face_value=100.0,
        coupon_rate=np.full_like(spreads, 0.085),
        years_to_maturity=np.full_like(spreads, 4.35),
        govt_yield=np.full_like(spreads, 0.068),
        credit_spread_bps=spreads,
    )
    assert np.all(prices > 0.0)
    assert np.all(np.diff(prices) < 0.0)


def test_implied_spread_round_trip() -> None:
    """Solving implied spread from price and repricing must round-trip accurately."""
    target = price_bond(100.0, 0.078, 3.7, 0.066, 215.5, freq=2)
    solved_bps = implied_spread_bps(target, 100.0, 0.078, 3.7, 0.066, freq=2)
    assert np.isclose(solved_bps, 215.5, atol=1e-4)


def test_accrued_interest_zero_on_coupon_date() -> None:
    """Accrued interest is 0 when remaining maturity is an exact semi-annual multiple."""
    assert np.isclose(accrued_interest(100.0, 0.08, 3.5, freq=2), 0.0, atol=1e-9)
    assert accrued_interest(100.0, 0.08, 3.25, freq=2) > 0.0


def test_synthetic_data_reproducibility_and_illiquidity_dispersion() -> None:
    """Same seed produces identical DataFrames; illiquid bonds have wider spread variance."""
    df1 = generate_synthetic_bond_market(n_days=60, bonds_per_day=25, seed=123)
    df2 = generate_synthetic_bond_market(n_days=60, bonds_per_day=25, seed=123)
    pd.testing.assert_frame_equal(df1, df2)
    assert df1["true_price"].min() > 0.0

    # Check chronological sort order and that stale bonds exhibit wider spread dispersion.
    assert df1["trade_date"].is_monotonic_increasing
    liquid_std = df1.loc[df1["days_since_last_trade"] <= 3, "credit_spread_bps"].std()
    stale_std = df1.loc[df1["days_since_last_trade"] >= 30, "credit_spread_bps"].std()
    assert stale_std > liquid_std


def test_csv_loader_sanitizes_missing_fields(tmp_path: Path) -> None:
    """External CSV with missing ratings/liquidity proxies loads cleanly with safe defaults."""
    raw = pd.DataFrame(
        {
            "bond_id": ["EXT_2", "EXT_1"],
            "trade_date": ["2026-01-10", "2026-01-05"],
            "rating": [None, "AA"],
            "sector": ["", "Banking"],
            "coupon_rate": [0.085, 0.075],
            "years_to_maturity": [4.0, 2.5],
            "govt_yield": [0.068, 0.065],
            "days_since_last_trade": [None, 2],
        }
    )
    csv_file = tmp_path / "unseen_bonds.csv"
    raw.to_csv(csv_file, index=False)

    loaded = load_bond_csv(csv_file)
    assert list(loaded["bond_id"]) == ["EXT_1", "EXT_2"]  # Sorted chronologically
    assert loaded.loc[1, "rating"] == "UNKNOWN"
    assert loaded.loc[1, "sector"] == "UNKNOWN"
    assert loaded.loc[1, "days_since_last_trade"] == 60.0  # Conservative stale fallback


def test_validate_rejects_missing_required_column() -> None:
    """Missing mandatory columns must raise an explicit ValueError."""
    bad = pd.DataFrame({"bond_id": ["B1"], "trade_date": ["2026-01-01"]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_and_prepare_bond_df(bad)

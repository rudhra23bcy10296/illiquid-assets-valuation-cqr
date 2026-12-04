"""Deterministic fixed-income pricing and spread-conversion math.

All functions in this module are pure, deterministic, and strictly separate from
ML logic. Predicting credit spread (bps) and mapping to price via discounted
cash flows guarantees positivity and monotonic sensitivity to yield changes.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def _validate_scalar_inputs(
    face_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    govt_yield: float,
    credit_spread_bps: float,
    freq: int,
) -> None:
    """Validate scalar bond inputs so invalid parameters fail loudly."""
    values = (face_value, coupon_rate, years_to_maturity, govt_yield, credit_spread_bps)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("All numeric bond inputs must be finite (not NaN or inf).")
    if face_value <= 0.0:
        raise ValueError(f"face_value must be > 0, got {face_value}")
    if coupon_rate < 0.0:
        raise ValueError(f"coupon_rate must be >= 0, got {coupon_rate}")
    if years_to_maturity <= 0.0:
        raise ValueError(f"years_to_maturity must be > 0, got {years_to_maturity}")
    if freq not in (1, 2, 4):
        raise ValueError(f"freq must be 1, 2, or 4, got {freq}")


def total_yield_decimal(govt_yield: float, credit_spread_bps: float, freq: int = 2) -> float:
    """Convert benchmark yield (decimal) + spread (bps) into a safe periodic yield."""
    raw_yield = float(govt_yield) + float(credit_spread_bps) / 10_000.0
    # Prevent 1 + y/freq <= 0, which would make discount factors undefined.
    min_safe_yield = -0.95 * float(freq)
    return max(raw_yield, min_safe_yield)


def price_bond(
    face_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    govt_yield: float,
    credit_spread_bps: float,
    freq: int = 2,
) -> float:
    """Compute exact full present value (dirty/invoice price) of a fixed-coupon bond.

    Uses periodic compounding at frequency ``freq`` over exact cash-flow times
    stepped backward from maturity. Because all cash flows and discount factors
    are strictly positive, the returned price is strictly > 0 and strictly
    monotonically decreasing in ``credit_spread_bps``.
    """
    _validate_scalar_inputs(
        face_value=face_value,
        coupon_rate=coupon_rate,
        years_to_maturity=years_to_maturity,
        govt_yield=govt_yield,
        credit_spread_bps=credit_spread_bps,
        freq=freq,
    )

    y = total_yield_decimal(govt_yield, credit_spread_bps, freq=freq)
    step = 1.0 / float(freq)
    n_payments = int(np.ceil(years_to_maturity * freq - 1e-12))
    n_payments = max(n_payments, 1)

    # Payment times counting backward from maturity: T, T - 1/freq, ... > 0
    k = np.arange(n_payments, dtype=np.float64)
    payment_times = years_to_maturity - k * step
    payment_times = payment_times[payment_times > 1e-12]
    if payment_times.size == 0:
        payment_times = np.array([years_to_maturity], dtype=np.float64)

    coupon_cf = face_value * coupon_rate * step
    base = 1.0 + y / float(freq)
    discount_factors = np.power(base, -float(freq) * payment_times)

    pv_coupons = float(np.sum(coupon_cf * discount_factors))
    pv_principal = float(face_value * np.power(base, -float(freq) * years_to_maturity))
    return pv_coupons + pv_principal


def accrued_interest(
    face_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    freq: int = 2,
) -> float:
    """Compute linear accrued interest since the last coupon date."""
    if face_value <= 0.0 or coupon_rate < 0.0 or years_to_maturity <= 0.0:
        raise ValueError("face_value > 0, coupon_rate >= 0, years_to_maturity > 0 required.")
    if freq not in (1, 2, 4):
        raise ValueError(f"freq must be 1, 2, or 4, got {freq}")

    total_periods = years_to_maturity * float(freq)
    rem = total_periods % 1.0
    if rem < 1e-12 or abs(rem - 1.0) < 1e-12:
        elapsed_frac = 0.0
    else:
        elapsed_frac = 1.0 - rem
    coupon_cf = face_value * coupon_rate / float(freq)
    return float(coupon_cf * elapsed_frac)


def price_bonds_vectorized(
    face_value: np.ndarray | float,
    coupon_rate: np.ndarray,
    years_to_maturity: np.ndarray,
    govt_yield: np.ndarray,
    credit_spread_bps: np.ndarray,
    freq: int = 2,
) -> np.ndarray:
    """Vectorized full DCF bond pricer for fast batch inference.

    Matches :func:`price_bond` to machine precision while pricing thousands of
    bonds in milliseconds.
    """
    if freq not in (1, 2, 4):
        raise ValueError(f"freq must be 1, 2, or 4, got {freq}")

    coupons = np.asarray(coupon_rate, dtype=np.float64)
    maturities = np.asarray(years_to_maturity, dtype=np.float64)
    gov_y = np.asarray(govt_yield, dtype=np.float64)
    spreads = np.asarray(credit_spread_bps, dtype=np.float64)
    faces = np.broadcast_to(np.asarray(face_value, dtype=np.float64), maturities.shape)

    if not (
        np.all(np.isfinite(faces))
        and np.all(np.isfinite(coupons))
        and np.all(np.isfinite(maturities))
        and np.all(np.isfinite(gov_y))
        and np.all(np.isfinite(spreads))
    ):
        raise ValueError("Vectorized bond inputs contain NaN or infinite values.")
    if np.any(faces <= 0.0) or np.any(coupons < 0.0) or np.any(maturities <= 0.0):
        raise ValueError("Vectorized bond inputs violate face > 0, coupon >= 0, maturity > 0.")

    y = np.maximum(gov_y + spreads / 10_000.0, -0.95 * float(freq))
    base = 1.0 + y / float(freq)

    max_n = int(np.max(np.ceil(maturities * freq - 1e-12)))
    max_n = max(max_n, 1)

    # Shape: (N, max_n) — each row counts backward from that bond's maturity.
    k = np.arange(max_n, dtype=np.float64)[None, :]
    step = 1.0 / float(freq)
    payment_times = maturities[:, None] - k * step
    valid_mask = payment_times > 1e-12

    safe_times = np.where(valid_mask, payment_times, 0.0)
    discount_factors = np.power(base[:, None], -float(freq) * safe_times)
    discount_factors = np.where(valid_mask, discount_factors, 0.0)

    coupon_cf = (faces * coupons * step)[:, None]
    pv_coupons = np.sum(coupon_cf * discount_factors, axis=1)
    pv_principal = faces * np.power(base, -float(freq) * maturities)
    return pv_coupons + pv_principal


def implied_spread_bps(
    target_price: float,
    face_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    govt_yield: float,
    freq: int = 2,
    low_bps: float = -500.0,
    high_bps: float = 10_000.0,
) -> float:
    """Solve for the credit spread (bps) that reproduces ``target_price``.

    Raises ValueError if ``target_price`` lies outside the bracketed yield domain
    instead of silently returning a bogus default.
    """
    if not np.isfinite(target_price) or target_price <= 0.0:
        raise ValueError(f"target_price must be finite and > 0, got {target_price}")

    def residual(spread_bps: float) -> float:
        return (
            price_bond(
                face_value=face_value,
                coupon_rate=coupon_rate,
                years_to_maturity=years_to_maturity,
                govt_yield=govt_yield,
                credit_spread_bps=spread_bps,
                freq=freq,
            )
            - target_price
        )

    f_low = residual(low_bps)
    f_high = residual(high_bps)
    if f_low * f_high > 0.0:
        raise ValueError(
            f"target_price={target_price:.4f} is outside bracket [{low_bps}, {high_bps}] bps "
            f"(bracket prices: {f_high + target_price:.4f} to {f_low + target_price:.4f})."
        )
    return float(brentq(residual, low_bps, high_bps, xtol=1e-6))

"""Deterministic fixed-income pricing and spread-conversion math.

All functions in this module are pure, deterministic, and strictly separate from
ML logic. Predicting credit spread (bps) and mapping to price via discounted
cash flows guarantees positivity and monotonic sensitivity to yield changes.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

VALID_FREQUENCIES: tuple[int, ...] = (0, 1, 2, 4, 12)
MAX_COUPON_PERIODS: int = 1200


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
    if isinstance(freq, bool) or (isinstance(freq, float) and not freq.is_integer()) or freq not in VALID_FREQUENCIES:
        raise ValueError(f"freq must be an integer in {VALID_FREQUENCIES}, got {freq}")


def total_yield_decimal(govt_yield: float, credit_spread_bps: float, freq: int = 2) -> float:
    """Convert benchmark yield (decimal) + spread (bps) into a safe periodic yield."""
    eff_freq = max(int(freq), 1)
    raw_yield = float(govt_yield) + float(credit_spread_bps) / 10_000.0
    # Prevent 1 + y/freq <= 0, which would make discount factors undefined.
    min_safe_yield = -0.95 * float(eff_freq)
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

    Supports annual (1), semi-annual (2), quarterly (4), monthly (12), and
    zero-coupon (0, annualized discounting) conventions. Returned price is
    always strictly > 0 and strictly monotonically decreasing in credit_spread_bps.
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
    if freq == 0:
        pv = float(face_value * np.power(1.0 + y, -years_to_maturity))
        return max(pv, 1e-300)

    step = 1.0 / float(freq)
    n_payments = int(np.ceil(years_to_maturity * freq - 1e-12))
    n_payments = max(n_payments, 1)
    if n_payments > MAX_COUPON_PERIODS:
        raise ValueError(
            f"years_to_maturity * freq ({n_payments}) exceeds safe period cap ({MAX_COUPON_PERIODS})."
        )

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
    return max(pv_coupons + pv_principal, 1e-300)


def _validate_and_cast_freqs(freq: np.ndarray | int, target_shape: tuple[int, ...]) -> np.ndarray:
    """Validate finite integer frequencies in VALID_FREQUENCIES before int64 casting."""
    freq_arr = np.asarray(freq)
    if freq_arr.dtype == np.bool_:
        raise ValueError(f"freq must be an integer in {VALID_FREQUENCIES}, got boolean.")
    freq_float = np.atleast_1d(freq_arr.astype(np.float64))
    if not np.all(np.isfinite(freq_float)):
        raise ValueError("freq contains NaN or infinite values.")
    if not np.all(np.isclose(freq_float, np.round(freq_float), atol=1e-12)):
        raise ValueError(f"freq values must be exact integers in {VALID_FREQUENCIES}, got {freq}.")
    freq_int = np.round(freq_float).astype(np.int64)
    for val in np.unique(freq_int):
        if int(val) not in VALID_FREQUENCIES:
            raise ValueError(f"freq must be an integer in {VALID_FREQUENCIES}, got {int(val)}")
    return np.broadcast_to(freq_int, target_shape)


def accrued_interest(
    face_value: float,
    coupon_rate: float,
    years_to_maturity: float,
    freq: int = 2,
) -> float:
    """Compute linear accrued interest since the last coupon date."""
    if face_value <= 0.0 or coupon_rate < 0.0 or years_to_maturity <= 0.0:
        raise ValueError("face_value > 0, coupon_rate >= 0, years_to_maturity > 0 required.")
    if isinstance(freq, bool) or (isinstance(freq, float) and not freq.is_integer()) or freq not in VALID_FREQUENCIES:
        raise ValueError(f"freq must be an integer in {VALID_FREQUENCIES}, got {freq}")
    return float(accrued_interest_vectorized(face_value, coupon_rate, years_to_maturity, freq=freq)[0])


def accrued_interest_vectorized(
    face_value: np.ndarray | float,
    coupon_rate: np.ndarray | float,
    years_to_maturity: np.ndarray | float,
    freq: np.ndarray | int = 2,
) -> np.ndarray:
    """Vectorized linear accrued interest since the previous coupon date."""
    coupons = np.atleast_1d(np.asarray(coupon_rate, dtype=np.float64))
    maturities = np.atleast_1d(np.asarray(years_to_maturity, dtype=np.float64))
    if maturities.size == 0:
        return np.empty(0, dtype=np.float64)

    target_shape = np.broadcast_shapes(coupons.shape, maturities.shape)
    coupons = np.broadcast_to(coupons, target_shape)
    maturities = np.broadcast_to(maturities, target_shape)
    faces = np.broadcast_to(np.asarray(face_value, dtype=np.float64), target_shape)
    freqs = _validate_and_cast_freqs(freq, target_shape)

    eff_freqs = np.where(freqs > 0, freqs.astype(np.float64), 1.0)
    rem = (maturities * eff_freqs) % 1.0
    on_coupon = (rem < 1e-12) | (np.abs(rem - 1.0) < 1e-12)
    elapsed_frac = np.where((freqs == 0) | on_coupon, 0.0, 1.0 - rem)
    coupon_cf = np.where(freqs > 0, faces * coupons / eff_freqs, 0.0)
    return coupon_cf * elapsed_frac


def _price_uniform_freq(
    faces: np.ndarray,
    coupons: np.ndarray,
    maturities: np.ndarray,
    gov_y: np.ndarray,
    spreads: np.ndarray,
    freq: int,
) -> np.ndarray:
    """Vectorized pricer for a batch sharing a single valid coupon frequency."""
    if isinstance(freq, bool) or (isinstance(freq, float) and not freq.is_integer()) or freq not in VALID_FREQUENCIES:
        raise ValueError(f"freq must be an integer in {VALID_FREQUENCIES}, got {freq}")

    if freq == 0:
        y = np.maximum(gov_y + spreads / 10_000.0, -0.95)
        return np.maximum(faces * np.power(1.0 + y, -maturities), 1e-300)

    y = np.maximum(gov_y + spreads / 10_000.0, -0.95 * float(freq))
    base = 1.0 + y / float(freq)

    max_n = int(np.max(np.ceil(maturities * freq - 1e-12)))
    max_n = max(max_n, 1)
    if max_n > MAX_COUPON_PERIODS:
        raise ValueError(
            f"years_to_maturity * freq ({max_n}) exceeds safe period cap ({MAX_COUPON_PERIODS})."
        )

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
    return np.maximum(pv_coupons + pv_principal, 1e-300)


def price_bonds_vectorized(
    face_value: np.ndarray | float,
    coupon_rate: np.ndarray | float,
    years_to_maturity: np.ndarray | float,
    govt_yield: np.ndarray | float,
    credit_spread_bps: np.ndarray | float,
    freq: np.ndarray | int = 2,
) -> np.ndarray:
    """Vectorized full DCF bond pricer supporting empty arrays, scalars, and per-row frequencies.

    Matches :func:`price_bond` to machine precision while pricing thousands of
    bonds in milliseconds.
    """
    coupons = np.atleast_1d(np.asarray(coupon_rate, dtype=np.float64))
    maturities = np.atleast_1d(np.asarray(years_to_maturity, dtype=np.float64))
    gov_y = np.atleast_1d(np.asarray(govt_yield, dtype=np.float64))
    spreads = np.atleast_1d(np.asarray(credit_spread_bps, dtype=np.float64))

    if maturities.size == 0 or coupons.size == 0:
        return np.empty(0, dtype=np.float64)

    target_shape = np.broadcast_shapes(coupons.shape, maturities.shape, gov_y.shape, spreads.shape)
    coupons = np.broadcast_to(coupons, target_shape)
    maturities = np.broadcast_to(maturities, target_shape)
    gov_y = np.broadcast_to(gov_y, target_shape)
    spreads = np.broadcast_to(spreads, target_shape)
    faces = np.broadcast_to(np.asarray(face_value, dtype=np.float64), target_shape)
    freqs = _validate_and_cast_freqs(freq, target_shape)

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

    unique_freqs = np.unique(freqs)
    if unique_freqs.size == 1:
        return _price_uniform_freq(faces, coupons, maturities, gov_y, spreads, int(unique_freqs[0]))

    out = np.empty_like(maturities, dtype=np.float64)
    for f_val in unique_freqs:
        mask = freqs == f_val
        out[mask] = _price_uniform_freq(
            faces[mask], coupons[mask], maturities[mask], gov_y[mask], spreads[mask], int(f_val)
        )
    return out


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

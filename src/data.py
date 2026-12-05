"""Market data generator and unseen CSV loader for illiquid corporate bonds.

Generates reproducible, multi-regime fixed-income datasets where illiquid/stale
bonds exhibit realistic spread widening and heteroskedastic dispersion, and
normalizes arbitrary external CSV schemas, date formats, percent units, and
missing metadata without crashing or silently corrupting prices.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src.bond_math import (
    VALID_FREQUENCIES,
    accrued_interest_vectorized,
    price_bonds_vectorized,
)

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
    "coupon_rate",
    "years_to_maturity",
)

COLUMN_ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "bond_id": ("assetid", "bondid", "isin", "cusip", "ric", "ticker", "assetname", "bondname", "symbol", "id"),
    "trade_date": ("tradedate", "date", "asofdate", "pricingdate", "valuationdate", "dateweek"),
    "rating": ("rating", "creditrating", "assetrating", "bondrating", "rrating"),
    "sector": ("sector", "assetclass", "industry", "issuersector", "sectorname"),
    "coupon_rate": ("couponrate", "coupon", "couponpct", "couponratepct"),
    "years_to_maturity": (
        "yearstomaturity",
        "ttm",
        "tenor",
        "maturityyears",
        "remainingmaturity",
        "resmatr",
    ),
    "govt_yield": ("govtyield", "gsecyield", "benchmarkyield", "treasuryyield", "riskfreerate", "rfrate"),
    "days_since_last_trade": ("dayssincelasttrade", "staleness", "dayssincetrade", "agedays", "illiquiditydays"),
    "face_value": ("facevalue", "parvalue", "face"),
    "freq": ("freq", "frequency", "couponfreq"),
    "credit_spread_bps": ("creditspreadbps", "observedspreadbps", "spreadbps", "spread"),
    "clean_price": ("cleanprice",),
    "true_price": ("trueprice", "dirtyprice", "marketprice", "weeklyprice"),
}

_NULL_STRINGS: Final[set[str]] = {"", "na", "n/a", "nan", "<na>", "null", "none", "--", "-"}


def _government_yield_curve(
    maturities: np.ndarray,
    day_idx: np.ndarray,
    n_days: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute realistic upward-sloping government benchmark yields over time."""
    day_fraction = day_idx / max(n_days - 1, 1)
    daily_shock = np.cumsum(rng.normal(0.0, 0.00025, size=n_days))
    macro_level = 0.062 + 0.006 * np.sin(2.0 * np.pi * day_fraction) + daily_shock[day_idx]
    regime_bump = np.where(day_fraction > 0.72, 0.0045, 0.0)
    term_slope = 0.0095 * (1.0 - np.exp(-0.28 * maturities))
    return np.clip(macro_level + regime_bump + term_slope, 0.015, 0.15)


def generate_synthetic_bond_market(
    n_days: int = 180,
    bonds_per_day: int = 30,
    n_issuers: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a chronological corporate bond valuation dataset."""
    if n_days < 10 or bonds_per_day < 5 or n_issuers < 5:
        raise ValueError("n_days >= 10, bonds_per_day >= 5, n_issuers >= 5 required.")

    rng = np.random.default_rng(seed)
    n_rows = n_days * bonds_per_day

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

    # Create a bimodal liquidity profile: ~35% thinly traded illiquid issues (20-110+ days stale)
    # and ~65% actively traded issues (0-12 days stale), driven by rating, sector, and issue size.
    rating_rank = np.array([RATING_ORDER.index(r) for r in ratings], dtype=np.float64)
    thin_prob = np.clip(
        0.18
        + 0.035 * rating_rank
        + 0.25 * (1.0 - issuer_base_liquidity[chosen_issuers])
        + np.where(np.isin(bond_sectors, ["Infrastructure", "RealEstate", "NBFC"]), 0.14, 0.0),
        0.10,
        0.85,
    )
    is_thin_trade = rng.random(n_rows) < thin_prob
    thin_scale = 28.0 + 2.5 * rating_rank + 18.0 * (1.0 - issuer_base_liquidity[chosen_issuers])
    liq_scale = 2.0 + 0.55 * rating_rank
    days_since_last_trade = np.clip(
        np.round(rng.exponential(scale=np.where(is_thin_trade, thin_scale, liq_scale))),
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

    base_spread = np.array([RATING_BASE_SPREAD_BPS[r] for r in ratings], dtype=np.float64)
    sector_spread = np.array([SECTOR_PREMIUM_BPS[s] for s in bond_sectors], dtype=np.float64)
    maturity_spread = 7.5 * np.sqrt(years_to_maturity)
    staleness_premium = 0.42 * days_since_last_trade

    day_fraction = day_idx / max(n_days - 1, 1)
    macro_credit_factor = 1.0 + 0.10 * np.sin(2.0 * np.pi * day_fraction) + np.where(
        day_fraction > 0.72, 0.16, 0.0
    )

    noise_scale = (5.0 + 0.40 * days_since_last_trade + 2.0 * rating_rank) * (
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


def _norm_col_key(name: object) -> str:
    """Normalize a column name by stripping spaces, underscores, and case."""
    return re.sub(r"[_\s-]+", "", str(name).strip().lower())


def _apply_column_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Rename recognized external fixed-income column aliases to canonical names."""
    norm_to_orig = {_norm_col_key(c): c for c in df.columns}
    rename_map: dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            if alias in norm_to_orig and norm_to_orig[alias] not in rename_map:
                rename_map[norm_to_orig[alias]] = canonical
                break

    out = df.rename(columns=rename_map).copy()

    # Derive years_to_maturity from maturity_date / MaturityDate if present.
    if "years_to_maturity" not in out.columns and "maturitydate" in norm_to_orig:
        mat_col = norm_to_orig["maturitydate"]
        if "trade_date" in out.columns:
            td = _coerce_date_series(out["trade_date"], errors="coerce")
            md = _coerce_date_series(out[mat_col], errors="coerce")
            out["years_to_maturity"] = (md - td).dt.days / 365.25

    return out


def _parse_numeric_with_pct_mask(series: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """Parse numeric strings cleanly and return (float_series, explicit_pct_mask)."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(np.float64), np.zeros(len(series), dtype=bool)
    normalized = series.where(series.notna(), "")
    raw_str = normalized.astype(str).str.strip()
    has_pct = raw_str.str.endswith("%").to_numpy(dtype=bool)
    cleaned = raw_str.str.rstrip("%").str.replace(",", "", regex=False)
    cleaned = cleaned.mask(cleaned.str.lower().isin(_NULL_STRINGS), np.nan)
    return pd.to_numeric(cleaned, errors="raise").astype(np.float64), has_pct


def _parse_numeric_series(series: pd.Series) -> pd.Series:
    """Parse numeric strings cleanly (handles '8.5%', 'N/A', '--', pd.NA) while rejecting invalid text."""
    parsed, _ = _parse_numeric_with_pct_mask(series)
    return parsed


def _normalize_rate_units(
    values: pd.Series,
    pct_threshold: float,
    explicit_pct_mask: np.ndarray | None = None,
) -> pd.Series:
    """Convert percentage-scale rates to decimals (checking column scale before '%' conversion)."""
    raw_arr = values.to_numpy(dtype=np.float64)
    raw_positive = raw_arr[np.isfinite(raw_arr) & (raw_arr > 0.0)]
    is_pct_column = raw_positive.size > 0 and float(np.median(raw_positive)) > pct_threshold

    if is_pct_column:
        return pd.Series(raw_arr / 100.0, index=values.index)

    arr = raw_arr.copy()
    if explicit_pct_mask is not None and np.any(explicit_pct_mask):
        arr = np.where(explicit_pct_mask, arr / 100.0, arr)
    unmarked = ~explicit_pct_mask if explicit_pct_mask is not None else np.ones_like(arr, dtype=bool)
    arr = np.where(unmarked & (arr > pct_threshold), arr / 100.0, arr)
    return pd.Series(arr, index=values.index)


def _coerce_date_series(series: pd.Series, errors: str = "raise") -> pd.Series:
    """Parse string, mixed, or YYYYMMDD numeric dates into Timestamps without epoch-ns bugs."""
    if series.empty:
        return pd.to_datetime(series, errors=errors)

    valid_mask = series.notna()
    str_vals = pd.Series("", index=series.index, dtype="object")
    if valid_mask.any():
        cleaned = (
            series[valid_mask]
            .astype(str)
            .str.strip()
            .str.replace(r"^(\d{8})\.0+$", r"\1", regex=True)
        )
        cleaned = cleaned.mask(cleaned.str.lower().isin(_NULL_STRINGS), "")
        str_vals.loc[valid_mask] = cleaned

    non_empty = str_vals != ""
    if not non_empty.any():
        if errors == "raise":
            raise ValueError("trade_date contains missing/NaN values and cannot be ordered chronologically.")
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    ymd_mask = non_empty & str_vals.str.fullmatch(r"\d{8}")
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if ymd_mask.any():
        parsed.loc[ymd_mask] = pd.to_datetime(str_vals.loc[ymd_mask], format="%Y%m%d", errors=errors)
    other_mask = non_empty & ~ymd_mask
    if other_mask.any():
        parsed.loc[other_mask] = pd.to_datetime(str_vals.loc[other_mask], format="mixed", errors=errors)
    if errors == "raise" and parsed.isna().any():
        raise ValueError("trade_date contains missing/NaN values and cannot be ordered chronologically.")
    return parsed


def _parse_trade_dates(series: pd.Series) -> pd.Series:
    """Parse string/mixed/YYYYMMDD-integer dates safely without epoch-ns bugs."""
    parsed = _coerce_date_series(series, errors="raise")
    if parsed.isna().any():
        raise ValueError("trade_date contains missing/NaN values and cannot be ordered chronologically.")
    return parsed.dt.strftime("%Y-%m-%d")


def _normalize_rating_labels(series: pd.Series) -> pd.Series:
    """Normalize rating strings (uppercase valid ratings, map blanks/NR to 'UNKNOWN')."""
    cleaned = series.where(series.notna(), "").astype(str).str.strip()
    is_unknown = cleaned.str.lower().isin(_NULL_STRINGS | {"nr", "unknown"})
    return cleaned.str.upper().where(~is_unknown, "UNKNOWN")


def validate_and_prepare_bond_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and sanitize an incoming bond DataFrame (synthetic or unseen CSV).

    Supports column aliases, percentage-to-decimal rate normalization, empty
    0-row DataFrames, mixed date formats, and conservative missing-value defaults.
    """
    out = _apply_column_aliases(df)
    missing_cols = [c for c in REQUIRED_INFERENCE_COLUMNS if c not in out.columns]
    if missing_cols:
        raise ValueError(f"Input bond table is missing required columns: {missing_cols}")

    if out.empty:
        return out.copy()

    out["bond_id"] = out["bond_id"].where(out["bond_id"].notna(), "BOND_UNKNOWN").astype(str).str.strip()
    out.loc[out["bond_id"].str.lower().isin(_NULL_STRINGS), "bond_id"] = "BOND_UNKNOWN"

    out["trade_date"] = _parse_trade_dates(out["trade_date"])

    if "rating" not in out.columns:
        out["rating"] = "UNKNOWN"
    else:
        out["rating"] = _normalize_rating_labels(out["rating"])

    if "sector" not in out.columns:
        out["sector"] = "UNKNOWN"
    else:
        out["sector"] = out["sector"].where(out["sector"].notna(), "").astype(str).str.strip()
        out.loc[out["sector"].str.lower().isin(_NULL_STRINGS), "sector"] = "UNKNOWN"

    if "issuer_id" not in out.columns:
        out["issuer_id"] = "ISS_UNKNOWN"
    else:
        out["issuer_id"] = out["issuer_id"].where(out["issuer_id"].notna(), "ISS_UNKNOWN").astype(str)

    if "face_value" not in out.columns:
        out["face_value"] = 100.0
    out["face_value"] = _parse_numeric_series(out["face_value"]).replace([np.inf, -np.inf], np.nan)
    out["face_value"] = out["face_value"].fillna(100.0).clip(lower=1e-6)

    if "freq" not in out.columns:
        out["freq"] = 2
    freq_raw = _parse_numeric_series(out["freq"]).replace([np.inf, -np.inf], np.nan)
    is_int_freq = freq_raw.notna() & np.isclose(freq_raw, np.round(freq_raw), atol=1e-9)
    freq_int = freq_raw.where(is_int_freq, 2).round().astype(int)
    out["freq"] = freq_int.where(freq_int.isin(VALID_FREQUENCIES), 2)

    coupon_num, coupon_pct_mask = _parse_numeric_with_pct_mask(out["coupon_rate"])
    coupon_num = coupon_num.replace([np.inf, -np.inf], np.nan)
    out["coupon_rate"] = (
        _normalize_rate_units(coupon_num, pct_threshold=1.0, explicit_pct_mask=coupon_pct_mask)
        .fillna(0.0)
        .clip(lower=0.0, upper=1.0)
    )

    ttm_num = _parse_numeric_series(out["years_to_maturity"]).replace([np.inf, -np.inf], np.nan)
    ttm_fallback = float(ttm_num.median()) if ttm_num.notna().any() else 5.0
    out["years_to_maturity"] = ttm_num.fillna(ttm_fallback).clip(lower=1e-3, upper=100.0)

    if "govt_yield" not in out.columns:
        out["govt_yield"] = 0.065
    else:
        govt_num, govt_pct_mask = _parse_numeric_with_pct_mask(out["govt_yield"])
        govt_num = govt_num.replace([np.inf, -np.inf], np.nan)
        govt_norm = _normalize_rate_units(govt_num, pct_threshold=0.50, explicit_pct_mask=govt_pct_mask)
        govt_fallback = float(govt_norm.median()) if govt_norm.notna().any() else 0.065
        out["govt_yield"] = govt_norm.fillna(govt_fallback).clip(lower=-0.05, upper=0.50)

    # Conservative defaults for missing liquidity proxies -> treated as stale/illiquid.
    if "days_since_last_trade" not in out.columns:
        out["days_since_last_trade"] = 60.0
    else:
        days_num = _parse_numeric_series(out["days_since_last_trade"]).replace([np.inf, -np.inf], np.nan)
        out["days_since_last_trade"] = days_num.fillna(60.0).clip(lower=0.0, upper=365.0)

    if "issue_size_cr" not in out.columns:
        out["issue_size_cr"] = 250.0
    else:
        issue_num = _parse_numeric_series(out["issue_size_cr"]).replace([np.inf, -np.inf], np.nan)
        out["issue_size_cr"] = issue_num.fillna(250.0).clip(lower=1.0)

    if "avg_daily_volume_lakhs" not in out.columns:
        out["avg_daily_volume_lakhs"] = 5.0
    else:
        vol_num = _parse_numeric_series(out["avg_daily_volume_lakhs"]).replace([np.inf, -np.inf], np.nan)
        out["avg_daily_volume_lakhs"] = vol_num.fillna(5.0).clip(lower=0.01)

    if "bid_ask_bps" not in out.columns:
        out["bid_ask_bps"] = 5.0 + 0.5 * out["days_since_last_trade"]
    else:
        fallback_ba = 5.0 + 0.5 * out["days_since_last_trade"]
        ba_num = _parse_numeric_series(out["bid_ask_bps"]).replace([np.inf, -np.inf], np.nan)
        out["bid_ask_bps"] = ba_num.fillna(fallback_ba).clip(lower=0.5)

    if "credit_spread_bps" in out.columns:
        out["credit_spread_bps"] = _parse_numeric_series(out["credit_spread_bps"]).replace([np.inf, -np.inf], np.nan)
    if "clean_price" in out.columns:
        out["clean_price"] = _parse_numeric_series(out["clean_price"]).replace([np.inf, -np.inf], np.nan)
    if "true_price" in out.columns:
        out["true_price"] = _parse_numeric_series(out["true_price"]).replace([np.inf, -np.inf], np.nan)
    elif "clean_price" in out.columns:
        accrued = accrued_interest_vectorized(
            face_value=out["face_value"].to_numpy(dtype=np.float64),
            coupon_rate=out["coupon_rate"].to_numpy(dtype=np.float64),
            years_to_maturity=out["years_to_maturity"].to_numpy(dtype=np.float64),
            freq=out["freq"].to_numpy(dtype=np.int64),
        )
        out["true_price"] = out["clean_price"] + accrued

    return out.sort_values(["trade_date", "bond_id"], kind="mergesort").reset_index(drop=True)


def load_bond_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load an external CSV file or HTTPS URL of bond observations and validate its schema."""
    source = str(csv_path)
    if not source.startswith(("http://", "https://")):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Bond CSV not found: {path}")
    raw_df = pd.read_csv(source)
    return validate_and_prepare_bond_df(raw_df)

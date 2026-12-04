"""Automated invariant, zero-leakage, and adversarial stress tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import generate_synthetic_bond_market, validate_and_prepare_bond_df
from src.evaluate import evaluate_predictions
from src.features import TimeSafeFeatureBuilder
from src.main import run_pipeline, split_chronological
from src.model import IlliquidBondValuationModel


def _fit_reference_model(seed: int = 42) -> tuple[IlliquidBondValuationModel, pd.DataFrame, pd.DataFrame]:
    df = generate_synthetic_bond_market(n_days=90, bonds_per_day=20, n_issuers=40, seed=seed)
    train_df, cal_df, test_df = split_chronological(df)
    model = IlliquidBondValuationModel(seed=seed, max_iter=120).fit(train_df, cal_df)
    return model, train_df, test_df


def test_invariant_positivity_and_finiteness() -> None:
    """Invariant 1: All predicted prices and confidence bounds must be finite and > 0."""
    model, _, test_df = _fit_reference_model(seed=42)
    preds = model.predict(test_df)

    price_cols = [c for c in preds.columns if c.startswith("price_") or c == "pred_price"]
    for col in price_cols:
        vals = preds[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals)), f"Non-finite values in {col}"
        if not col.startswith("price_width_"):
            assert np.all(vals > 0.0), f"Non-positive price in {col}"


def test_invariant_bound_ordering_and_nested_confidence() -> None:
    """Invariants 2 & 3: lower_95 <= lower_90 <= lower_80 <= point <= upper_80 <= upper_90 <= upper_95."""
    model, _, test_df = _fit_reference_model(seed=42)
    preds = model.predict(test_df)

    assert np.all(preds["price_low_95"] <= preds["price_low_90"] + 1e-12)
    assert np.all(preds["price_low_90"] <= preds["price_low_80"] + 1e-12)
    assert np.all(preds["price_low_80"] <= preds["pred_price"] + 1e-12)
    assert np.all(preds["pred_price"] <= preds["price_high_80"] + 1e-12)
    assert np.all(preds["price_high_80"] <= preds["price_high_90"] + 1e-12)
    assert np.all(preds["price_high_90"] <= preds["price_high_95"] + 1e-12)

    assert np.all(preds["price_width_95"] + 1e-12 >= preds["price_width_90"])
    assert np.all(preds["price_width_90"] + 1e-12 >= preds["price_width_80"])


def test_invariant_zero_time_leakage_in_features_and_predictions() -> None:
    """Invariant 4: Future dates cannot influence earlier training features or test predictions."""
    df = generate_synthetic_bond_market(n_days=60, bonds_per_day=15, n_issuers=25, seed=11)
    train_df, cal_df, test_df = split_chronological(df)

    # 4a. Corrupting future dates inside train_df must not alter earlier training features.
    fb_clean = TimeSafeFeatureBuilder()
    feats_clean = fb_clean.fit_transform(train_df)

    train_poisoned = train_df.copy()
    cutoff_date = sorted(train_poisoned["trade_date"].unique())[len(train_poisoned["trade_date"].unique()) // 2]
    train_poisoned.loc[train_poisoned["trade_date"] >= cutoff_date, "credit_spread_bps"] = 2400.0

    fb_poisoned = TimeSafeFeatureBuilder()
    feats_poisoned = fb_poisoned.fit_transform(train_poisoned)

    early_mask = train_df["trade_date"] < cutoff_date
    pd.testing.assert_frame_equal(
        feats_clean.loc[early_mask],
        feats_poisoned.loc[early_mask],
    )

    # 4b. Test inference must be completely blind to target columns in test_df.
    model = IlliquidBondValuationModel(seed=11, max_iter=100).fit(train_df, cal_df)
    preds_with_targets = model.predict(test_df)

    test_unlabeled = test_df.drop(columns=["credit_spread_bps", "true_price"])
    preds_unlabeled = model.predict(test_unlabeled)
    pd.testing.assert_frame_equal(preds_with_targets, preds_unlabeled)


def test_invariant_reproducibility() -> None:
    """Invariant 5: Same seed and inputs yield bit-for-bit identical predictions."""
    model1, _, test1 = _fit_reference_model(seed=99)
    model2, _, test2 = _fit_reference_model(seed=99)
    pd.testing.assert_frame_equal(model1.predict(test1), model2.predict(test2))


def test_adversarial_unseen_categories_missing_values_and_extreme_rates() -> None:
    """Adversarial stress: unseen rating/sector, NaNs, 0-day & 120-day staleness, extreme yields."""
    model, _, _ = _fit_reference_model(seed=42)

    stress_raw = pd.DataFrame(
        {
            "bond_id": ["LIQ_AAA", "ILLIQ_UNKNOWN", "EXTREME_ZERO_COUPON"],
            "trade_date": ["2026-06-01", "2026-06-01", "2026-06-02"],
            "rating": ["AAA", None, "CC_UNSEEN"],
            "sector": ["Banking", "SpaceTech_Unseen", None],
            "coupon_rate": [0.072, 0.115, 0.0],
            "years_to_maturity": [3.0, 8.5, 0.25],
            "govt_yield": [0.065, 0.18, 0.005],
            "days_since_last_trade": [0, 110, None],
            "bid_ask_bps": [3.0, 95.0, None],
            "avg_daily_volume_lakhs": [200.0, 0.3, None],
        }
    )
    stress_df = validate_and_prepare_bond_df(stress_raw)
    preds = model.predict(stress_df)

    assert len(preds) == 3
    assert np.all(np.isfinite(preds["pred_price"]))
    assert np.all(preds["price_low_95"] > 0.0)
    assert np.all(preds["price_low_95"] <= preds["pred_price"])
    assert np.all(preds["pred_price"] <= preds["price_high_95"])

    # The stale illiquid bond must receive a wider 90% price interval than the liquid AAA bond.
    liq_width = float(preds.loc[preds["bond_id"] == "LIQ_AAA", "price_width_90"].iloc[0])
    illiq_width = float(preds.loc[preds["bond_id"] == "ILLIQ_UNKNOWN", "price_width_90"].iloc[0])
    assert illiq_width > liq_width


def test_calibration_quality_and_liquidity_widening() -> None:
    """Verify empirical 90% coverage and wider intervals for stale bonds on full synthetic run."""
    df = generate_synthetic_bond_market(n_days=180, bonds_per_day=30, seed=42)
    train_df, cal_df, test_df = split_chronological(df)
    model = IlliquidBondValuationModel(seed=42).fit(train_df, cal_df)
    preds = model.predict(test_df)
    metrics = evaluate_predictions(test_df, preds, model.confidence_levels)

    cov_90 = metrics["coverage"][90]["empirical_coverage"]
    assert 0.85 <= cov_90 <= 0.97, f"Expected 90% coverage near 0.90, got {cov_90:.3f}"
    assert metrics["coverage"][90]["illiquid_avg_width"] > metrics["coverage"][90]["liquid_avg_width"]


def test_end_to_end_external_unlabeled_csv_pipeline(tmp_path: Path) -> None:
    """End-to-end CLI pipeline must score an unseen unlabeled CSV cleanly."""
    unseen = pd.DataFrame(
        {
            "bond_id": ["CSV_BOND_1", "CSV_BOND_2"],
            "trade_date": ["2026-07-01", "2026-07-02"],
            "rating": ["AA+", "BBB"],
            "sector": ["Banking", "Infrastructure"],
            "coupon_rate": [0.075, 0.098],
            "years_to_maturity": [4.5, 7.0],
            "govt_yield": [0.068, 0.071],
            "days_since_last_trade": [1, 45],
        }
    )
    csv_path = tmp_path / "unseen_eval.csv"
    out_dir = tmp_path / "out"
    unseen.to_csv(csv_path, index=False)

    run_pipeline(csv_path=str(csv_path), n_days=60, bonds_per_day=15, seed=42, output_dir=out_dir)
    preds_out = pd.read_csv(out_dir / "predictions.csv")
    assert len(preds_out) == 2
    assert np.all(preds_out["price_low_95"] > 0.0)
    assert np.all(preds_out["price_low_90"] <= preds_out["pred_price"])
    assert np.all(preds_out["pred_price"] <= preds_out["price_high_90"])


def test_single_date_labeled_csv_and_missing_metadata_edge_case(tmp_path: Path) -> None:
    """A 1-date labeled CSV with missing face_value/freq/bond_id must score without crashing."""
    small_labeled = pd.DataFrame(
        {
            "bond_id": [None, "SINGLE_2"],
            "trade_date": ["2026-08-15", "2026-08-15"],
            "rating": ["AA", "B"],
            "sector": ["Banking", "RealEstate"],
            "face_value": [None, 100.0],
            "freq": [None, 2],
            "coupon_rate": [0.075, 0.105],
            "years_to_maturity": [3.0, 5.0],
            "govt_yield": [0.067, 0.069],
            "days_since_last_trade": [1, 90],
            "credit_spread_bps": [90.0, 620.0],
            "true_price": [99.6, 86.4],
        }
    )
    csv_path = tmp_path / "single_date_labeled.csv"
    out_dir = tmp_path / "out_single"
    small_labeled.to_csv(csv_path, index=False)

    result = run_pipeline(csv_path=str(csv_path), n_days=60, bonds_per_day=15, seed=42, output_dir=out_dir)
    preds_out = pd.read_csv(out_dir / "predictions.csv")
    assert len(preds_out) == 2
    assert np.all(preds_out["price_low_95"] > 0.0)
    assert "price_mae" in result["metrics"]

"""Automated invariant, zero-leakage, and adversarial stress tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.bond_math import accrued_interest, price_bond, price_bonds_vectorized
from src.data import generate_synthetic_bond_market, validate_and_prepare_bond_df
from src.evaluate import evaluate_predictions, save_structured_outputs
from src.features import TimeSafeFeatureBuilder
from src.main import resolve_input_csvs, run_pipeline, split_chronological
from src.model import IlliquidBondValuationModel, _weighted_conformal_quantile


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
    """Verify empirical 90% coverage, Mondrian bucket coverage, and wider illiquid bands."""
    df = generate_synthetic_bond_market(n_days=180, bonds_per_day=30, seed=42)
    train_df, cal_df, test_df = split_chronological(df)
    model = IlliquidBondValuationModel(seed=42).fit(train_df, cal_df)
    preds = model.predict(test_df)
    metrics = evaluate_predictions(test_df, preds, model.confidence_levels)

    cov_90 = metrics["coverage"][90]["empirical_coverage"]
    assert 0.85 <= cov_90 <= 0.97, f"Expected 90% coverage near 0.90, got {cov_90:.3f}"
    assert metrics["coverage"][90]["illiquid_avg_width"] > metrics["coverage"][90]["liquid_avg_width"]
    # Mondrian calibration must keep the illiquid (>20d) bucket well-covered too.
    assert metrics["bucket_coverage"][90]["illiquid"]["coverage"] >= 0.85
    assert "liquidity_bucket" in preds.columns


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
    preds_out = pd.read_csv(out_dir / "valuations.csv")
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
    preds_out = pd.read_csv(out_dir / "valuations.csv")
    assert len(preds_out) == 2
    assert np.all(preds_out["price_low_95"] > 0.0)
    assert "price_mae" in result["metrics"]


def test_stress_empty_csv_percent_units_aliases_and_mixed_frequencies(tmp_path: Path) -> None:
    """Stress test: 0-row CSV, percent rates, string '%'/'N/A', aliases, maturity_date, freq=0/12."""
    # 1. Empty 0-row CSV must return empty valuations without ValueError.
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(
        columns=[
            "bond_id",
            "trade_date",
            "rating",
            "sector",
            "coupon_rate",
            "years_to_maturity",
            "govt_yield",
            "days_since_last_trade",
        ]
    ).to_csv(empty_csv, index=False)
    out_empty = tmp_path / "out_empty"
    run_pipeline(csv_path=str(empty_csv), n_days=40, bonds_per_day=15, seed=42, output_dir=out_empty)
    assert len(pd.read_csv(out_empty / "valuations.csv")) == 0

    # 2. Messy CSV with aliases, percent-scale rates, 'N/A', '%', DD-MM-YYYY dates, freq=0/12, price-only eval.
    messy_csv = tmp_path / "messy.csv"
    pd.DataFrame(
        {
            "isin": ["IN001", "IN002", "IN003"],
            "date": ["15-08-2026", "2026-08-16", "08/17/2026"],
            "credit_rating": ["AAA", "NR", "BBB"],
            "industry": ["Banking", "NBFC", "Infrastructure"],
            "coupon": ["8.5%", "N/A", "7.25"],
            "maturity_date": ["2031-08-15", "2029-08-16", "2030-08-17"],
            "gsec_yield": [7.0, None, "6.85%"],
            "staleness": [1, None, 45],
            "freq": [12, 0, 2],
            "market_price": [103.5, 81.0, 96.2],
        }
    ).to_csv(messy_csv, index=False)

    out_messy = tmp_path / "out_messy"
    res = run_pipeline(csv_path=str(messy_csv), n_days=40, bonds_per_day=15, seed=42, output_dir=out_messy)
    preds_messy = pd.read_csv(out_messy / "valuations.csv")
    assert len(preds_messy) == 3
    assert np.all(preds_messy["price_low_95"] > 0.0)
    assert np.all(preds_messy["price_low_90"] <= preds_messy["pred_price"])
    assert np.all(preds_messy["pred_price"] <= preds_messy["price_high_90"])
    # Percent units normalized properly -> price stays near par (~75-115), never ~1500+.
    assert preds_messy["pred_price"].max() < 150.0
    assert "price_mae" in res["metrics"]


def test_mixed_freq_vectorized_matches_scalar_and_handles_empty() -> None:
    """Mixed frequency array (0, 1, 2, 4, 12) matches scalar reference; empty returns empty."""
    assert price_bonds_vectorized(100.0, np.array([]), np.array([]), np.array([]), np.array([])).size == 0

    freqs = np.array([0, 1, 2, 4, 12])
    coupons = np.array([0.0, 0.075, 0.08, 0.085, 0.09])
    mats = np.array([3.5, 4.0, 5.25, 2.75, 6.1])
    govs = np.full(5, 0.065)
    spreads = np.array([100.0, 150.0, 200.0, 250.0, 300.0])
    vec = price_bonds_vectorized(100.0, coupons, mats, govs, spreads, freq=freqs)
    sca = np.array(
        [price_bond(100.0, c, m, g, s, freq=int(f)) for c, m, g, s, f in zip(coupons, mats, govs, spreads, freqs)]
    )
    assert np.allclose(vec, sca, atol=1e-9)


def test_input_folder_resolution_flags(tmp_path: Path) -> None:
    """Verify --use-input, --synthetic, and --csv resolution without blocking."""
    in_dir = tmp_path / "input"
    in_dir.mkdir()
    sample = in_dir / "custom.csv"
    sample.write_text("bond_id\nB1\n", encoding="utf-8")

    assert resolve_input_csvs(None, in_dir, use_input=True, synthetic=False) == [str(sample)]
    assert resolve_input_csvs(None, in_dir, use_input=True, synthetic=True) == []
    assert resolve_input_csvs(None, in_dir, use_input=False, synthetic=False, auto_input=True) == [str(sample)]
    assert resolve_input_csvs("explicit.csv", in_dir, use_input=True, synthetic=False) == ["explicit.csv"]


def test_auditor_edge_cases_dates_na_duplicates_and_full_csv_scoring(tmp_path: Path) -> None:
    """Verify every edge case uncovered during the independent adversarial audit."""
    # 1. Missing trade_date must fail loudly rather than leaking float NaN into sorting.
    bad_date_df = pd.DataFrame(
        {
            "bond_id": ["B1", "B2"],
            "trade_date": ["2026-01-01", None],
            "rating": ["AA", "A"],
            "sector": ["Banking", "NBFC"],
            "coupon_rate": [0.08, 0.09],
            "years_to_maturity": [3.0, 4.0],
            "govt_yield": [0.065, 0.066],
            "days_since_last_trade": [2, 10],
        }
    )
    with pytest.raises(ValueError, match="trade_date"):
        validate_and_prepare_bond_df(bad_date_df)

    # 2. Sub-1% rates inside a percentage-scale CSV + lowercase ratings + pd.NA string dtype.
    mixed_pct_df = pd.DataFrame(
        {
            "bond_id": ["B1", "B2", "B3"],
            "trade_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "rating": ["aaa", "bbb+", "nr"],
            "sector": ["Banking", "NBFC", "Energy"],
            "coupon_rate": pd.Series(["8.5%", pd.NA, "0.75"], dtype="string"),
            "years_to_maturity": [3.0, 4.0, 5.0],
            "govt_yield": [6.5, 6.8, 0.45],
            "days_since_last_trade": [1, 5, 10],
        }
    )
    cleaned = validate_and_prepare_bond_df(mixed_pct_df)
    assert list(cleaned["rating"]) == ["AAA", "BBB+", "UNKNOWN"]
    assert np.isclose(cleaned.loc[2, "coupon_rate"], 0.0075)
    assert np.isclose(cleaned.loc[2, "govt_yield"], 0.0045)

    # 3. Duplicate DataFrame indices in fit_transform must not duplicate feature rows.
    df = generate_synthetic_bond_market(n_days=20, bonds_per_day=10, n_issuers=12, seed=5)
    dup_train = df.iloc[:20].copy()
    dup_train.index = [0] * 10 + [1] * 10
    feats = TimeSafeFeatureBuilder().fit_transform(dup_train)
    assert len(feats) == 20

    # 4. NaN credit_spread_bps in train or cal must raise explicit ValueError.
    tr, cal, _ = split_chronological(df)
    bad_cal = cal.copy()
    bad_cal.iloc[0, bad_cal.columns.get_loc("credit_spread_bps")] = np.nan
    with pytest.raises(ValueError, match="credit_spread_bps"):
        IlliquidBondValuationModel(seed=5, max_iter=30).fit(tr, bad_cal)

    # 5. Labeled external CSV with >= 60 rows & >= 15 dates must still score ALL rows.
    ext_csv = tmp_path / "ext_100.csv"
    df.iloc[:100].to_csv(ext_csv, index=False)
    out_ext = tmp_path / "out_ext"
    run_pipeline(csv_path=str(ext_csv), n_days=40, bonds_per_day=15, seed=42, output_dir=out_ext)
    assert len(pd.read_csv(out_ext / "valuations.csv")) == 100

    # 6. Custom confidence levels export cleanly + extreme freq=0 bond never underflows to 0.0.
    model_custom = IlliquidBondValuationModel(confidence_levels=(0.75, 0.95), seed=5, max_iter=40).fit(tr, cal)
    preds_custom = model_custom.predict(cal)
    ev_custom = evaluate_predictions(cal, preds_custom, model_custom.confidence_levels)
    saved = save_structured_outputs(
        cal,
        preds_custom,
        ev_custom,
        None,
        {"n_scored": len(cal)},
        tmp_path / "custom_out",
    )
    assert saved["report"].exists() and saved["metrics"].exists()
    assert not list((tmp_path / "custom_out").glob("*.png"))
    assert price_bond(100.0, 0.0, 5000.0, 0.50, 5000.0, freq=0) > 0.0


def test_second_auditor_round_pct_suffix_yyyymmdd_scalar_and_distressed(tmp_path: Path) -> None:
    """Verify explicit '%' suffix, YYYYMMDD int dates, 0-D scalar pricer, distressed ratings, --train-csv."""
    # 1. Explicit '%' suffix on sub-1% rates + integer YYYYMMDD dates.
    df_pct = pd.DataFrame(
        {
            "bond_id": ["B1", "B2"],
            "trade_date": [20260115, 20260116],
            "rating": ["CCC", "D"],
            "sector": ["RealEstate", "NBFC"],
            "coupon_rate": ["0.50%", "0.75%"],
            "years_to_maturity": [3.0, 4.0],
            "govt_yield": ["0.25%", "0.40%"],
            "days_since_last_trade": [5, 20],
        }
    )
    cleaned = validate_and_prepare_bond_df(df_pct)
    assert list(cleaned["trade_date"]) == ["2026-01-15", "2026-01-16"]
    assert np.allclose(cleaned["coupon_rate"], [0.005, 0.0075])
    assert np.allclose(cleaned["govt_yield"], [0.0025, 0.0040])

    # 2. Distressed ratings rank strictly riskier than B (11.0).
    from src.features import _encode_rating_rank

    ranks = _encode_rating_rank(cleaned["rating"])
    assert np.all(ranks >= 12.0)

    # 3. 0-D scalar inputs to price_bonds_vectorized & freq>0 underflow guard.
    vec_scalar = price_bonds_vectorized(100.0, 0.08, 5.0, 0.065, 150.0, freq=2)
    assert vec_scalar.shape == (1,) and np.isclose(vec_scalar[0], 100.0)
    assert price_bond(100.0, 0.0, 100.0, 10.0, 5000.0, freq=12) > 0.0

    # 4. Empty coverage dict exports cleanly without IndexError.
    empty_saved = save_structured_outputs(cleaned, cleaned, {"coverage": {}}, None, {}, tmp_path / "empty_out")
    assert empty_saved["report"].exists()

    # 5. --train-csv trains on external historical CSV and scores target CSV.
    hist_df = generate_synthetic_bond_market(n_days=20, bonds_per_day=10, n_issuers=12, seed=8)
    train_csv = tmp_path / "hist_train.csv"
    eval_csv = tmp_path / "ext_eval.csv"
    hist_df.iloc[:150].to_csv(train_csv, index=False)
    hist_df.iloc[150:170].drop(columns=["credit_spread_bps", "true_price"]).to_csv(eval_csv, index=False)
    out_train = tmp_path / "out_train_csv"
    run_pipeline(csv_path=str(eval_csv), train_csv_path=str(train_csv), seed=8, output_dir=out_train)
    assert len(pd.read_csv(out_train / "valuations.csv")) == 20


def test_gpt_auditor_conformal_inf_clean_dirty_single_date_and_freq(tmp_path: Path) -> None:
    """Verify insufficient calibration weight, clean-vs-dirty price, single-date train-csv, invalid freq."""
    # 1. Insufficient calibration weight must return +inf rather than silent finite guarantee.
    q_inf = _weighted_conformal_quantile(np.array([12.0]), np.array([1.0]), confidence=0.95)
    assert np.isinf(q_inf)

    df = generate_synthetic_bond_market(n_days=20, bonds_per_day=10, n_issuers=12, seed=42)
    tr, _, te = split_chronological(df)
    tiny_cal = df.iloc[100:101].copy()
    m_tiny = IlliquidBondValuationModel(seed=42, max_iter=30).fit(tr, tiny_cal)
    assert not m_tiny.calibration_valid_[0.95]
    preds_tiny = m_tiny.predict(te.iloc[:5])
    assert np.all(np.isfinite(preds_tiny["price_low_95"])) and np.all(preds_tiny["price_low_95"] > 0.0)

    # 2. Clean price vs dirty price conversion where accrued_interest > 0 (maturity 3.25 -> elapsed 0.5).
    dirty_ref = price_bond(100.0, 0.08, 3.25, 0.065, 150.0, freq=2)
    accrued_ref = accrued_interest(100.0, 0.08, 3.25, freq=2)
    assert accrued_ref > 0.0
    clean_df = validate_and_prepare_bond_df(
        pd.DataFrame(
            {
                "bond_id": ["CLEAN_1"],
                "trade_date": ["2026-06-01"],
                "rating": ["AA"],
                "sector": ["Banking"],
                "coupon_rate": [0.08],
                "years_to_maturity": [3.25],
                "govt_yield": [0.065],
                "days_since_last_trade": [2],
                "clean_price": [dirty_ref - accrued_ref],
            }
        )
    )
    assert np.isclose(clean_df.loc[0, "true_price"], dirty_ref, atol=1e-9)

    # 3. Single-date --train-csv: < 10 rows raises ValueError; >= 10 rows splits disjointly.
    single_small = df.iloc[:6].copy()
    single_small["trade_date"] = "2026-01-01"
    small_train_csv = tmp_path / "small_single_train.csv"
    eval_csv = tmp_path / "eval_one.csv"
    single_small.to_csv(small_train_csv, index=False)
    df.iloc[:3].drop(columns=["credit_spread_bps", "true_price"]).to_csv(eval_csv, index=False)
    with pytest.raises(ValueError, match="at least 10 rows"):
        run_pipeline(csv_path=str(eval_csv), train_csv_path=str(small_train_csv), output_dir=tmp_path / "o1")

    single_ok = df.iloc[:16].copy()
    single_ok["trade_date"] = "2026-01-01"
    ok_train_csv = tmp_path / "ok_single_train.csv"
    single_ok.to_csv(ok_train_csv, index=False)
    run_pipeline(csv_path=str(eval_csv), train_csv_path=str(ok_train_csv), seed=42, output_dir=tmp_path / "o2")
    assert len(pd.read_csv(tmp_path / "o2" / "valuations.csv")) == 3

    # 4. Invalid / non-integer frequency inputs: numeric invalid -> safe fallback 2; text -> ValueError.
    freq_df = validate_and_prepare_bond_df(
        pd.DataFrame(
            {
                "bond_id": ["F1", "F2", "F3", "F4"],
                "trade_date": ["2026-01-01"] * 4,
                "rating": ["AA"] * 4,
                "sector": ["Banking"] * 4,
                "coupon_rate": [0.08] * 4,
                "years_to_maturity": [3.0] * 4,
                "govt_yield": [0.065] * 4,
                "days_since_last_trade": [2] * 4,
                "freq": [2.5, -1, 7, np.nan],
            }
        )
    )
    assert list(freq_df["freq"]) == [2, 2, 2, 2]
    with pytest.raises(ValueError):
        validate_and_prepare_bond_df(
            pd.DataFrame(
                {
                    "bond_id": ["F_BAD"],
                    "trade_date": ["2026-01-01"],
                    "rating": ["AA"],
                    "sector": ["Banking"],
                    "coupon_rate": [0.08],
                    "years_to_maturity": [3.0],
                    "govt_yield": [0.065],
                    "days_since_last_trade": [2],
                    "freq": ["monthly_bad"],
                }
            )
        )


def test_overlap_rejection_semantic_aliases_and_vectorized_freq_parity(tmp_path: Path) -> None:
    """Verify train/eval overlap rejection, strict semantic aliases, and vectorized freq validation."""
    # 1. Passing overlapping or identical --train-csv and --csv must raise ValueError.
    df = generate_synthetic_bond_market(n_days=20, bonds_per_day=10, n_issuers=12, seed=17)
    same_csv = tmp_path / "same_overlap.csv"
    df.iloc[:40].to_csv(same_csv, index=False)
    with pytest.raises(ValueError, match="overlaps evaluation CSV"):
        run_pipeline(csv_path=str(same_csv), train_csv_path=str(same_csv), output_dir=tmp_path / "ov1")

    # Partial 1-row overlap must also be rejected.
    train_csv = tmp_path / "train_part.csv"
    eval_csv = tmp_path / "eval_part.csv"
    df.iloc[:30].to_csv(train_csv, index=False)
    df.iloc[29:45].drop(columns=["credit_spread_bps", "true_price"]).to_csv(eval_csv, index=False)
    with pytest.raises(ValueError, match="overlaps evaluation CSV"):
        run_pipeline(csv_path=str(eval_csv), train_csv_path=str(train_csv), output_dir=tmp_path / "ov2")

    # 2. Vectorized pricer rejects non-integer / out-of-set frequencies identically to scalar pricer.
    for bad_freq in (0.5, 1.9, 2.5, 4.8, 7, -1, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            price_bonds_vectorized(100.0, 0.08, 3.0, 0.065, 150.0, freq=bad_freq)
        with pytest.raises(ValueError):
            price_bond(100.0, 0.08, 3.0, 0.065, 150.0, freq=bad_freq)

    # 3. IssueDate and Duration must NOT be silently misclassified as trade_date / years_to_maturity.
    muni_style = pd.DataFrame(
        {
            "BondID": ["M1"],
            "IssueDate": ["2020-01-01"],
            "Coupon": [4.0],
            "Duration": [5.2],
        }
    )
    with pytest.raises(ValueError, match="missing required columns"):
        validate_and_prepare_bond_df(muni_style)

    # Bare ambiguous 'Price' column without convention is not silently assumed to be dirty true_price.
    bare_price_df = validate_and_prepare_bond_df(
        pd.DataFrame(
            {
                "bond_id": ["P1"],
                "trade_date": ["2026-01-01"],
                "coupon_rate": [0.08],
                "years_to_maturity": [3.0],
                "Price": [99.0],
            }
        )
    )
    assert "true_price" not in bare_price_df.columns


def test_mondrian_bucket_calibration_and_html_report(tmp_path: Path) -> None:
    """Verify Mondrian per-bucket margins, structured outputs, and zero loose PNGs."""
    out_dir = tmp_path / "full_out"
    res = run_pipeline(n_days=90, bonds_per_day=25, seed=42, output_dir=out_dir)
    for fname in ("valuations.csv", "backtest_trades.csv", "calibration.csv", "metrics.json", "bench.json", "report.html"):
        assert (out_dir / fname).exists(), f"Missing output file: {fname}"
    assert not list(out_dir.glob("*.png")), "Expected zero loose PNG files in outputs/"
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "Mondrian CQR" in html_text
    assert "Peer-Avg Baseline" in html_text
    assert "data:image/png;base64," in html_text
    assert res["metrics"]["bucket_coverage"][90]["illiquid"]["count"] > 0


def test_yyyymmdd_maturity_date_derivation_and_direct_predict_freq_guard() -> None:
    """Verify YYYYMMDD dates paired with maturity_date do not become 1970 epoch-ns."""
    raw = pd.DataFrame(
        {
            "asset_id": ["A1", "A2"],
            "trade_date": [20260602, "2026-06-03"],
            "maturity_date": ["2029-12-02", 20300603],
            "coupon_rate": ["8.0%", 0.075],
            "rating": ["AA", "BBB"],
        }
    )
    clean = validate_and_prepare_bond_df(raw)
    assert clean["trade_date"].tolist() == ["2026-06-02", "2026-06-03"]
    assert 3.4 <= float(clean["years_to_maturity"].iloc[0]) <= 3.6
    assert 3.9 <= float(clean["years_to_maturity"].iloc[1]) <= 4.1

    syn = generate_synthetic_bond_market(n_days=25, bonds_per_day=10, seed=42)
    tr, cal, te = split_chronological(syn)
    m = IlliquidBondValuationModel(seed=42).fit(tr, cal)
    bad = te.iloc[:2].copy()
    bad["freq"] = 2.5
    with pytest.raises(ValueError, match="freq"):
        m.predict(bad)

"""Single-command end-to-end entry point for illiquid asset valuation & calibration."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import generate_synthetic_bond_market, load_bond_csv
from src.evaluate import (
    compute_peer_baseline_metrics,
    evaluate_predictions,
    save_structured_outputs,
)
from src.model import IlliquidBondValuationModel


def _observation_hashes(df: pd.DataFrame) -> set[str]:
    """Build stable per-row hashes to detect train/evaluation observation overlap."""
    hashes: set[str] = set()
    for row in df.itertuples(index=False):
        key = (
            f"{row.bond_id}|{row.trade_date}|{float(row.coupon_rate):.6f}|"
            f"{float(row.years_to_maturity):.4f}|{float(row.govt_yield):.6f}"
        )
        hashes.add(hashlib.sha256(key.encode("utf-8")).hexdigest())
    return hashes


def split_chronological(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a chronologically ordered DataFrame into non-overlapping date windows."""
    ordered = df.sort_values(["trade_date", "bond_id"], kind="mergesort").reset_index(drop=True)
    unique_dates = ordered["trade_date"].unique()
    n_dates = len(unique_dates)
    if n_dates < 5:
        raise ValueError(f"Need at least 5 distinct trade_date values to split, got {n_dates}.")

    train_end = max(int(round(n_dates * train_frac)), 2)
    cal_end = max(int(round(n_dates * (train_frac + cal_frac))), train_end + 1)
    if cal_end >= n_dates:
        cal_end = n_dates - 1
        train_end = min(train_end, cal_end - 1)

    train_dates = set(unique_dates[:train_end])
    cal_dates = set(unique_dates[train_end:cal_end])
    test_dates = set(unique_dates[cal_end:])

    train_df = ordered[ordered["trade_date"].isin(train_dates)].reset_index(drop=True)
    cal_df = ordered[ordered["trade_date"].isin(cal_dates)].reset_index(drop=True)
    test_df = ordered[ordered["trade_date"].isin(test_dates)].reset_index(drop=True)
    return train_df, cal_df, test_df


def resolve_input_csvs(
    csv_path: str | None,
    input_dir: str | Path,
    use_input: bool,
    synthetic: bool,
    auto_input: bool = False,
) -> list[str]:
    """Decide which CSV paths (if any) to score, without blocking non-interactive runs."""
    if csv_path is not None:
        return [csv_path]
    if synthetic:
        return []

    dir_path = Path(input_dir)
    if not dir_path.exists():
        return []

    found = sorted(dir_path.glob("*.csv"))
    if not found:
        return []

    if use_input or auto_input:
        return [str(p) for p in found]

    # Only prompt when an interactive human terminal is attached; never hang headless runs.
    if sys.stdin.isatty():
        names = ", ".join(p.name for p in found)
        answer = input(f"Found CSV(s) in {dir_path}/ [{names}]. Run on these CSV(s)? [y/N]: ").strip().lower()
        if answer in ("y", "yes"):
            return [str(p) for p in found]

    return []


def run_pipeline(
    csv_path: str | None = None,
    train_csv_path: str | None = None,
    n_days: int = 180,
    bonds_per_day: int = 30,
    seed: int = 42,
    output_dir: str | Path = "outputs",
    output_prefix: str = "",
) -> dict[str, object]:
    """Train, calibrate, evaluate, and export structured asset valuation outputs."""
    t_start = time.perf_counter()

    if csv_path is not None:
        raw_df = load_bond_csv(csv_path)
        source_label = f"external CSV ({csv_path})"
    else:
        raw_df = generate_synthetic_bond_market(
            n_days=n_days,
            bonds_per_day=bonds_per_day,
            seed=seed,
        )
        source_label = f"synthetic asset market (n_days={n_days}, assets/day={bonds_per_day}, seed={seed})"

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if csv_path is None:
        train_df, cal_df, target_df = split_chronological(raw_df)
        calibration_mode = "Chronological synthetic holdout (60% train / 20% cal / 20% test)"
    else:
        target_df = raw_df
        if train_csv_path is not None:
            hist_df = load_bond_csv(train_csv_path)
            if "credit_spread_bps" not in hist_df.columns:
                raise ValueError("--train-csv must contain 'credit_spread_bps'.")

            overlap = _observation_hashes(hist_df) & _observation_hashes(target_df)
            if overlap:
                raise ValueError(
                    f"Training/calibration CSV overlaps evaluation CSV on {len(overlap)} observation(s); "
                    "out-of-sample evaluation requires strictly disjoint observations."
                )

            unique_hist = hist_df["trade_date"].unique()
            if len(unique_hist) >= 2:
                cut = min(max(int(round(len(unique_hist) * 0.75)), 1), len(unique_hist) - 1)
                train_dates = set(unique_hist[:cut])
                train_df = hist_df[hist_df["trade_date"].isin(train_dates)].reset_index(drop=True)
                cal_df = hist_df[~hist_df["trade_date"].isin(train_dates)].reset_index(drop=True)
            else:
                if len(hist_df) < 10:
                    raise ValueError(
                        "Single-date --train-csv needs at least 10 rows for an independent train/calibration split."
                    )
                split_idx = int(round(len(hist_df) * 0.75))
                train_df = hist_df.iloc[:split_idx].reset_index(drop=True)
                cal_df = hist_df.iloc[split_idx:].reset_index(drop=True)
            calibration_mode = f"External historical tape ({train_csv_path})"
        else:
            ref_df = generate_synthetic_bond_market(n_days=n_days, bonds_per_day=bonds_per_day, seed=seed)
            train_df, cal_df, _ = split_chronological(ref_df)
            calibration_mode = "Synthetic fixed-income reference (pass --train-csv for domain calibration)"

    has_ground_truth = (
        not target_df.empty
        and "true_price" in target_df.columns
        and bool(target_df["true_price"].notna().all())
    )

    t_fit_start = time.perf_counter()
    model = IlliquidBondValuationModel(seed=seed)
    model.fit(train_df, cal_df)
    fit_seconds = time.perf_counter() - t_fit_start

    t_inf_start = time.perf_counter()
    preds_df = model.predict(target_df)
    inf_seconds = max(time.perf_counter() - t_inf_start, 1e-9)
    assets_per_sec = len(target_df) / inf_seconds

    print("=" * 72)
    print("YUBI ILLIQUID ASSET VALUATION & UNCERTAINTY CALIBRATION ENGINE")
    print("=" * 72)
    print(f"Data Source      : {source_label}")
    print(f"Calibration Mode : {calibration_mode}")
    print(f"Rows (Train/Cal) : {len(train_df)} / {len(cal_df)} | Scored Assets: {len(target_df)}")
    print(f"Train+Cal Time   : {fit_seconds:.3f} s")
    print(f"Inference Speed  : {assets_per_sec:,.0f} assets/sec ({inf_seconds * 1000:.2f} ms total)")

    if csv_path is not None and train_csv_path is None and not target_df.empty:
        yield_gap = abs(float(target_df["govt_yield"].median()) - float(train_df["govt_yield"].median()))
        unknown_frac = float((target_df["rating"] == "UNKNOWN").mean())
        if yield_gap > 0.015 or unknown_frac > 0.30:
            print(
                f"DOMAIN WARNING   : External CSV differs from synthetic reference "
                f"(yield_gap={yield_gap*100:.2f}%, unknown_ratings={unknown_frac*100:.1f}%); "
                "provide --train-csv for representative calibration."
            )
    if not all(model.calibration_valid_.values()):
        invalid_lvls = [f"{int(round(k*100))}%" for k, ok in model.calibration_valid_.items() if not ok]
        print(f"WARNING          : Insufficient calibration weight at {invalid_lvls}; widened to domain limits.")

    metrics: dict[str, object] = {}
    baseline: dict[str, float] | None = None
    if has_ground_truth:
        metrics = evaluate_predictions(target_df, preds_df, model.confidence_levels)
        test_features = model.feature_builder.transform(target_df)
        baseline = compute_peer_baseline_metrics(
            target_df, test_features["peer_rating_mean_bps"].to_numpy(dtype=np.float64)
        )
        print("-" * 72)
        spread_str = (
            f"Spread MAE = {metrics['spread_mae_bps']:.2f} bps"
            if pd.notna(metrics["spread_mae_bps"])
            else "Spread MAE = N/A (price-only CSV)"
        )
        print(
            f"Point Accuracy   : Price MAE = {metrics['price_mae']:.4f} | "
            f"Price RMSE = {metrics['price_rmse']:.4f} | {spread_str}"
        )
        print(
            f"Peer-Avg Baseline: Price MAE = {baseline['baseline_price_mae']:.4f} | "
            f"Spread MAE = {baseline['baseline_spread_mae_bps']:.2f} bps"
        )
        print("-" * 72)
        print(f"{'Level':>7} | {'Target':>7} | {'Empirical':>9} | {'Avg Width':>9} | {'Liquid W':>9} | {'Illiquid W':>10}")
        for pct, row in metrics["coverage"].items():
            print(
                f"{pct:>6}% | {row['target']*100:>6.1f}% | {row['empirical_coverage']*100:>8.2f}% | "
                f"{row['avg_price_width']:>9.3f} | {row['liquid_avg_width']:>9.3f} | {row['illiquid_avg_width']:>10.3f}"
            )
        b90 = metrics.get("bucket_coverage", {}).get(90, {})
        if b90:
            parts = []
            for label, key in [("<=5d", "liquid"), ("5-20d", "semi_liquid"), (">20d", "illiquid")]:
                if key in b90 and b90[key]["count"] > 0:
                    parts.append(f"{label}: {b90[key]['coverage']*100:.1f}% (n={int(b90[key]['count'])})")
            if parts:
                print("90% By Liquidity : " + " | ".join(parts))

    total_runtime = time.perf_counter() - t_start
    bench_info = {
        "n_train": len(train_df),
        "n_cal": len(cal_df),
        "n_scored": len(target_df),
        "fit_seconds": fit_seconds,
        "inference_ms": inf_seconds * 1000.0,
        "assets_per_sec": assets_per_sec,
        "total_runtime_seconds": total_runtime,
        "seed": seed,
    }
    saved = save_structured_outputs(
        target_df=target_df,
        preds_df=preds_df,
        metrics=metrics if metrics else {"coverage": {}, "bucket_coverage": {}},
        baseline=baseline,
        bench_info=bench_info,
        output_dir=out_path,
        prefix=output_prefix,
    )
    print("-" * 72)
    print("Saved Outputs    : " + ", ".join(str(p) for p in saved.values()))

    if not preds_df.empty:
        print("-" * 72)
        display_df = preds_df.rename(columns={"bond_id": "asset_id"})
        sample_cols = [
            "asset_id",
            "rating",
            "days_since_last_trade",
            "price_low_90",
            "pred_price",
            "price_high_90",
        ]
        print("Sample Predictions (first 5 scored assets):")
        print(display_df[sample_cols].head(5).to_string(index=False))

    print(f"Total Runtime    : {time.perf_counter() - t_start:.2f} s")
    print("=" * 72)
    return {"metrics": metrics, "fit_seconds": fit_seconds, "assets_per_sec": assets_per_sec}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run illiquid asset valuation and conformal uncertainty calibration."
    )
    parser.add_argument("--csv", type=str, default=None, help="Optional path or HTTPS URL to unseen asset CSV.")
    parser.add_argument("--train-csv", type=str, default=None, help="Optional labeled historical CSV for training/calibration.")
    parser.add_argument("--input-dir", type=str, default="input", help="Folder scanned for optional CSVs (default: input).")
    parser.add_argument("--use-input", action="store_true", help="Automatically score all CSVs in input/ without prompting.")
    parser.add_argument("--auto-input", action="store_true", help="Score input/*.csv if present, otherwise run synthetic evaluation.")
    parser.add_argument("--synthetic", action="store_true", help="Ignore input/ and run the built-in synthetic benchmark.")
    parser.add_argument("--n-days", type=int, default=180, help="Synthetic trading days (default: 180).")
    parser.add_argument("--bonds-per-day", type=int, default=30, help="Assets per day (default: 30).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for structured outputs.")
    args = parser.parse_args()

    selected_csvs = resolve_input_csvs(
        csv_path=args.csv,
        input_dir=args.input_dir,
        use_input=args.use_input,
        synthetic=args.synthetic,
        auto_input=args.auto_input,
    )

    if not selected_csvs:
        run_pipeline(
            csv_path=None,
            n_days=args.n_days,
            bonds_per_day=args.bonds_per_day,
            seed=args.seed,
            output_dir=args.output_dir,
        )
        return

    for csv_item in selected_csvs:
        prefix = "" if len(selected_csvs) == 1 else f"{Path(csv_item).stem}_"
        run_pipeline(
            csv_path=csv_item,
            train_csv_path=args.train_csv,
            n_days=args.n_days,
            bonds_per_day=args.bonds_per_day,
            seed=args.seed,
            output_dir=args.output_dir,
            output_prefix=prefix,
        )


if __name__ == "__main__":
    main()

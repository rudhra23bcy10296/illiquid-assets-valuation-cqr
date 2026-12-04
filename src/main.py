"""Single-command end-to-end entry point for illiquid bond valuation & calibration."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.data import generate_synthetic_bond_market, load_bond_csv
from src.evaluate import evaluate_predictions, save_diagnostic_plots
from src.model import IlliquidBondValuationModel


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


def run_pipeline(
    csv_path: str | None = None,
    n_days: int = 180,
    bonds_per_day: int = 30,
    seed: int = 42,
    output_dir: str | Path = "outputs",
) -> dict[str, object]:
    """Train, calibrate, evaluate, and export predictions & charts."""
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
        source_label = f"synthetic bond market (n_days={n_days}, bonds/day={bonds_per_day}, seed={seed})"

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Self-split only when input has enough chronological dates and rows;
    # small or unlabeled external CSVs train/calibrate on the reference market first.
    can_self_split = (
        "credit_spread_bps" in raw_df.columns
        and raw_df["trade_date"].nunique() >= 15
        and len(raw_df) >= 60
    )
    if can_self_split:
        train_df, cal_df, target_df = split_chronological(raw_df)
        has_ground_truth = "true_price" in target_df.columns
    else:
        ref_df = generate_synthetic_bond_market(n_days=n_days, bonds_per_day=bonds_per_day, seed=seed)
        train_df, cal_df, _ = split_chronological(ref_df)
        target_df = raw_df
        has_ground_truth = "credit_spread_bps" in target_df.columns and "true_price" in target_df.columns

    t_fit_start = time.perf_counter()
    model = IlliquidBondValuationModel(seed=seed)
    model.fit(train_df, cal_df)
    fit_seconds = time.perf_counter() - t_fit_start

    t_inf_start = time.perf_counter()
    preds_df = model.predict(target_df)
    inf_seconds = max(time.perf_counter() - t_inf_start, 1e-9)
    bonds_per_sec = len(target_df) / inf_seconds

    preds_csv = out_path / "predictions.csv"
    preds_df.to_csv(preds_csv, index=False)

    print("=" * 72)
    print("YUBI ILLIQUID BOND VALUATION & UNCERTAINTY CALIBRATION ENGINE")
    print("=" * 72)
    print(f"Data Source      : {source_label}")
    print(f"Rows (Train/Cal) : {len(train_df)} / {len(cal_df)} | Scored Rows: {len(target_df)}")
    print(f"Train+Cal Time   : {fit_seconds:.3f} s")
    print(f"Inference Speed  : {bonds_per_sec:,.0f} bonds/sec ({inf_seconds * 1000:.2f} ms total)")

    metrics: dict[str, object] = {}
    if has_ground_truth and "true_price" in target_df.columns:
        metrics = evaluate_predictions(target_df, preds_df, model.confidence_levels)
        plots = save_diagnostic_plots(target_df, preds_df, metrics, out_path)
        print("-" * 72)
        print(
            f"Point Accuracy   : Price MAE = {metrics['price_mae']:.4f} | "
            f"Price RMSE = {metrics['price_rmse']:.4f} | "
            f"Spread MAE = {metrics['spread_mae_bps']:.2f} bps"
        )
        print("-" * 72)
        print(f"{'Level':>7} | {'Target':>7} | {'Empirical':>9} | {'Avg Width':>9} | {'Liquid W':>9} | {'Illiquid W':>10}")
        for pct, row in metrics["coverage"].items():
            print(
                f"{pct:>6}% | {row['target']*100:>6.1f}% | {row['empirical_coverage']*100:>8.2f}% | "
                f"{row['avg_price_width']:>9.3f} | {row['liquid_avg_width']:>9.3f} | {row['illiquid_avg_width']:>10.3f}"
            )
        print("-" * 72)
        print(f"Saved Outputs    : {preds_csv}, " + ", ".join(str(p) for p in plots))
    else:
        print(f"Saved Outputs    : {preds_csv} (no ground-truth labels in external CSV)")

    print("-" * 72)
    sample_cols = [
        "bond_id",
        "rating",
        "days_since_last_trade",
        "price_low_90",
        "pred_price",
        "price_high_90",
    ]
    print("Sample Predictions (first 5 scored bonds):")
    print(preds_df[sample_cols].head(5).to_string(index=False))
    print(f"Total Runtime    : {time.perf_counter() - t_start:.2f} s")
    print("=" * 72)
    return {"metrics": metrics, "fit_seconds": fit_seconds, "bonds_per_sec": bonds_per_sec}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run illiquid fixed-income valuation and conformal uncertainty calibration."
    )
    parser.add_argument("--csv", type=str, default=None, help="Optional path to unseen bond CSV.")
    parser.add_argument("--n-days", type=int, default=180, help="Synthetic trading days (default: 180).")
    parser.add_argument("--bonds-per-day", type=int, default=30, help="Bonds per day (default: 30).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for CSV & PNG outputs.")
    args = parser.parse_args()

    run_pipeline(
        csv_path=args.csv,
        n_days=args.n_days,
        bonds_per_day=args.bonds_per_day,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

"""Quantitative evaluation, calibration diagnostics, and summary visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def evaluate_predictions(
    test_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    confidence_levels: tuple[float, ...] = (0.80, 0.90, 0.95),
) -> dict[str, Any]:
    """Compute accuracy, empirical coverage, calibration gap, and liquidity split metrics."""
    if "true_price" not in test_df.columns:
        raise ValueError("test_df must contain 'true_price' for evaluation.")
    if test_df.empty:
        return {"n_test": 0, "price_mae": float("nan"), "price_rmse": float("nan"), "spread_mae_bps": float("nan"), "spread_rmse_bps": float("nan"), "coverage": {}}

    y_price = test_df["true_price"].to_numpy(dtype=np.float64)
    p_price = preds_df["pred_price"].to_numpy(dtype=np.float64)
    p_spread = preds_df["pred_spread_bps"].to_numpy(dtype=np.float64)
    staleness = test_df["days_since_last_trade"].to_numpy(dtype=np.float64)

    price_mae = float(np.mean(np.abs(y_price - p_price)))
    price_rmse = float(np.sqrt(np.mean((y_price - p_price) ** 2)))

    if "credit_spread_bps" in test_df.columns:
        y_spread = pd.to_numeric(test_df["credit_spread_bps"], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(y_spread) & np.isfinite(p_spread)
        if np.any(valid):
            spread_mae = float(np.mean(np.abs(y_spread[valid] - p_spread[valid])))
            spread_rmse = float(np.sqrt(np.mean((y_spread[valid] - p_spread[valid]) ** 2)))
        else:
            spread_mae = float("nan")
            spread_rmse = float("nan")
    else:
        spread_mae = float("nan")
        spread_rmse = float("nan")

    liquid_mask = staleness <= 5.0
    illiquid_mask = staleness >= 20.0

    coverage_report: dict[int, dict[str, float]] = {}
    for c in sorted(confidence_levels):
        pct = int(round(c * 100))
        lo = preds_df[f"price_low_{pct}"].to_numpy(dtype=np.float64)
        hi = preds_df[f"price_high_{pct}"].to_numpy(dtype=np.float64)
        widths = hi - lo
        covered = (y_price >= lo) & (y_price <= hi)

        emp_cov = float(np.mean(covered))
        avg_width = float(np.mean(widths))
        liq_width = float(np.mean(widths[liquid_mask])) if np.any(liquid_mask) else float("nan")
        illiq_width = float(np.mean(widths[illiquid_mask])) if np.any(illiquid_mask) else float("nan")

        coverage_report[pct] = {
            "target": float(c),
            "empirical_coverage": emp_cov,
            "calibration_gap": emp_cov - float(c),
            "avg_price_width": avg_width,
            "liquid_avg_width": liq_width,
            "illiquid_avg_width": illiq_width,
        }

    return {
        "n_test": len(test_df),
        "price_mae": price_mae,
        "price_rmse": price_rmse,
        "spread_mae_bps": spread_mae,
        "spread_rmse_bps": spread_rmse,
        "coverage": coverage_report,
    }


def save_diagnostic_plots(
    test_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    metrics: dict[str, Any],
    output_dir: str | Path,
) -> list[Path]:
    """Save clean calibration & liquidity-uncertainty plots to ``output_dir``."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Plot 1: Target vs Empirical Coverage
    levels = sorted(metrics["coverage"].keys())
    if not levels:
        return saved

    targets = [metrics["coverage"][k]["target"] * 100.0 for k in levels]
    empirical = [metrics["coverage"][k]["empirical_coverage"] * 100.0 for k in levels]

    min_axis = max(0.0, min(min(targets), min(empirical)) - 5.0)
    max_axis = min(100.0, max(max(targets), max(empirical)) + 3.0)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot([min_axis, max_axis], [min_axis, max_axis], linestyle="--", color="gray", label="Ideal Calibration")
    ax.plot(targets, empirical, marker="o", linewidth=2.2, color="#1f6feb", label="CQR Empirical")
    for t, e in zip(targets, empirical):
        ax.annotate(f"{e:.1f}%", (t, e), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.set_title("Conformal Calibration Curve (Out-of-Sample Test Set)")
    ax.set_xlabel("Target Confidence (%)")
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_xlim(min_axis, max_axis)
    ax.set_ylim(min_axis, 100.5)
    ax.grid(alpha=0.25)
    ax.legend()
    p1 = out_path / "calibration_curve.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # Plot 2: Interval Width vs Illiquidity (Staleness) at primary confidence level
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    primary_pct = 90 if 90 in metrics["coverage"] else levels[len(levels) // 2]
    staleness = test_df["days_since_last_trade"].to_numpy(dtype=np.float64)
    width_col = f"price_width_{primary_pct}"
    width_vals = preds_df[width_col].to_numpy(dtype=np.float64)
    ax.scatter(staleness, width_vals, alpha=0.35, s=16, color="#0d9488", edgecolor="none")

    max_stale = max(float(np.max(staleness)), 10.0)
    bins = np.linspace(0.0, max_stale + 1e-9, 8)
    bin_idx = np.digitize(staleness, bins)
    bx, by = [], []
    for b in range(1, len(bins)):
        mask = bin_idx == b
        if np.any(mask):
            bx.append(float(np.mean(staleness[mask])))
            by.append(float(np.mean(width_vals[mask])))
    if bx:
        ax.plot(bx, by, color="#b91c1c", linewidth=2.2, marker="s", label=f"Binned Mean {primary_pct}% Width")
        ax.legend()

    ax.set_title(f"{primary_pct}% Price Interval Width vs. Days Since Last Trade")
    ax.set_xlabel("Days Since Last Trade (Staleness / Illiquidity)")
    ax.set_ylabel(f"{primary_pct}% Confidence Interval Width (Price Points)")
    ax.grid(alpha=0.25)
    p2 = out_path / "liquidity_uncertainty.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    return saved

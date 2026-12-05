"""Quantitative evaluation, structured exports, and self-contained HTML report."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.bond_math import price_bonds_vectorized
from src.model import LIQUIDITY_BUCKETS, assign_liquidity_buckets


def compute_peer_baseline_metrics(
    test_df: pd.DataFrame,
    peer_rating_spreads_bps: np.ndarray,
) -> dict[str, float]:
    """Compute a simple rating-peer-average baseline for fair comparison."""
    if test_df.empty or "true_price" not in test_df.columns:
        return {"baseline_price_mae": float("nan"), "baseline_spread_mae_bps": float("nan")}

    faces = test_df["face_value"].to_numpy(dtype=np.float64)
    coupons = test_df["coupon_rate"].to_numpy(dtype=np.float64)
    maturities = test_df["years_to_maturity"].to_numpy(dtype=np.float64)
    gov_y = test_df["govt_yield"].to_numpy(dtype=np.float64)
    freqs = test_df["freq"].to_numpy(dtype=np.int64) if "freq" in test_df.columns else 2

    base_prices = price_bonds_vectorized(
        faces, coupons, maturities, gov_y, peer_rating_spreads_bps, freq=freqs
    )
    y_price = test_df["true_price"].to_numpy(dtype=np.float64)
    base_price_mae = float(np.mean(np.abs(y_price - base_prices)))

    if "credit_spread_bps" in test_df.columns:
        y_spread = pd.to_numeric(test_df["credit_spread_bps"], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(y_spread)
        base_spread_mae = (
            float(np.mean(np.abs(y_spread[valid] - peer_rating_spreads_bps[valid])))
            if np.any(valid)
            else float("nan")
        )
    else:
        base_spread_mae = float("nan")

    return {"baseline_price_mae": base_price_mae, "baseline_spread_mae_bps": base_spread_mae}


def evaluate_predictions(
    test_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    confidence_levels: tuple[float, ...] = (0.80, 0.90, 0.95),
) -> dict[str, Any]:
    """Compute accuracy, empirical coverage, calibration gap, and Mondrian bucket breakdown."""
    if "true_price" not in test_df.columns:
        raise ValueError("test_df must contain 'true_price' for evaluation.")
    if test_df.empty:
        return {
            "n_test": 0,
            "price_mae": float("nan"),
            "price_rmse": float("nan"),
            "spread_mae_bps": float("nan"),
            "spread_rmse_bps": float("nan"),
            "coverage": {},
            "bucket_coverage": {},
        }

    y_price = test_df["true_price"].to_numpy(dtype=np.float64)
    p_price = preds_df["pred_price"].to_numpy(dtype=np.float64)
    p_spread = preds_df["pred_spread_bps"].to_numpy(dtype=np.float64)
    staleness = test_df["days_since_last_trade"].to_numpy(dtype=np.float64)
    buckets = assign_liquidity_buckets(staleness)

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

    liquid_mask = buckets == "liquid"
    illiquid_mask = buckets == "illiquid"

    coverage_report: dict[int, dict[str, float]] = {}
    bucket_report: dict[int, dict[str, dict[str, float]]] = {}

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

        b_dict: dict[str, dict[str, float]] = {}
        for b_name in LIQUIDITY_BUCKETS:
            b_mask = buckets == b_name
            count = int(np.sum(b_mask))
            b_dict[b_name] = {
                "count": float(count),
                "coverage": float(np.mean(covered[b_mask])) if count > 0 else float("nan"),
                "avg_width": float(np.mean(widths[b_mask])) if count > 0 else float("nan"),
            }
        bucket_report[pct] = b_dict

    return {
        "n_test": len(test_df),
        "price_mae": price_mae,
        "price_rmse": price_rmse,
        "spread_mae_bps": spread_mae,
        "spread_rmse_bps": spread_rmse,
        "coverage": coverage_report,
        "bucket_coverage": bucket_report,
    }


def _fig_to_base64(fig: plt.Figure) -> str:
    """Render a Matplotlib figure in memory to base64 PNG without touching disk."""
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _render_embedded_charts(
    test_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    metrics: dict[str, Any],
) -> list[tuple[str, str]]:
    """Build in-memory base64 PNG charts for embedding into report.html."""
    levels = sorted(metrics.get("coverage", {}).keys())
    if not levels or test_df.empty:
        return []

    charts: list[tuple[str, str]] = []
    targets = [metrics["coverage"][k]["target"] * 100.0 for k in levels]
    empirical = [metrics["coverage"][k]["empirical_coverage"] * 100.0 for k in levels]

    min_axis = max(0.0, min(min(targets), min(empirical)) - 5.0)
    max_axis = min(100.0, max(max(targets), max(empirical)) + 3.0)

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot([min_axis, max_axis], [min_axis, max_axis], linestyle="--", color="gray", label="Ideal Calibration")
    ax.plot(targets, empirical, marker="o", linewidth=2.2, color="#1f6feb", label="Mondrian CQR")
    for t, e in zip(targets, empirical):
        ax.annotate(f"{e:.1f}%", (t, e), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.set_title("Conformal Calibration Curve (Out-of-Sample Assets)")
    ax.set_xlabel("Target Confidence (%)")
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_xlim(min_axis, max_axis)
    ax.set_ylim(min_axis, 100.5)
    ax.grid(alpha=0.25)
    ax.legend()
    charts.append(("Conformal Calibration Curve", _fig_to_base64(fig)))

    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    primary_pct = 90 if 90 in metrics["coverage"] else levels[len(levels) // 2]
    staleness = test_df["days_since_last_trade"].to_numpy(dtype=np.float64)
    width_vals = preds_df[f"price_width_{primary_pct}"].to_numpy(dtype=np.float64)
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

    ax.set_title(f"{primary_pct}% Price Interval Width vs. Asset Staleness")
    ax.set_xlabel("Days Since Last Trade (Asset Illiquidity)")
    ax.set_ylabel(f"{primary_pct}% Confidence Interval Width (Price Points)")
    ax.grid(alpha=0.25)
    charts.append(("Liquidity Uncertainty Profile", _fig_to_base64(fig)))

    return charts


def _json_safe(obj: Any) -> Any:
    """Convert NumPy scalars/NaNs into standard JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else round(val, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def save_structured_outputs(
    target_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    metrics: dict[str, Any],
    baseline: dict[str, float] | None,
    bench_info: dict[str, Any],
    output_dir: str | Path,
    prefix: str = "",
) -> dict[str, Path]:
    """Write valuations, backtest trades, calibration, metrics, bench, and report.html (no loose PNGs)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Export clean asset-named valuations.csv while keeping internal DataFrame clean.
    export_df = preds_df.rename(columns={"bond_id": "asset_id"})
    valuations_path = out_path / f"{prefix}valuations.csv"
    export_df.to_csv(valuations_path, index=False)

    # Export backtest_trades.csv (predictions joined with observed price/spread when available).
    backtest_df = export_df.copy()
    if "true_price" in target_df.columns:
        backtest_df["observed_price"] = target_df["true_price"].to_numpy(dtype=np.float64)
    if "credit_spread_bps" in target_df.columns:
        backtest_df["observed_spread_bps"] = target_df["credit_spread_bps"].to_numpy()
    backtest_path = out_path / f"{prefix}backtest_trades.csv"
    backtest_df.to_csv(backtest_path, index=False)

    # Export calibration.csv across confidence levels.
    cal_rows = []
    for pct, row in sorted(metrics.get("coverage", {}).items()):
        cal_rows.append(
            {
                "level_pct": pct,
                "target_coverage": row["target"],
                "empirical_coverage": row["empirical_coverage"],
                "calibration_gap": row["calibration_gap"],
                "avg_price_width": row["avg_price_width"],
                "liquid_avg_width": row["liquid_avg_width"],
                "illiquid_avg_width": row["illiquid_avg_width"],
            }
        )
    calibration_path = out_path / f"{prefix}calibration.csv"
    pd.DataFrame(cal_rows).to_csv(calibration_path, index=False)

    # Export metrics.json & bench.json.
    metrics_payload = _json_safe({**metrics, **(baseline or {})})
    metrics_path = out_path / f"{prefix}metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    bench_path = out_path / f"{prefix}bench.json"
    bench_path.write_text(json.dumps(_json_safe(bench_info), indent=2), encoding="utf-8")

    # Export self-contained report.html with embedded in-memory charts.
    charts = _render_embedded_charts(target_df, preds_df, metrics)
    img_blocks = [
        f'<img src="data:image/png;base64,{b64}" alt="{html.escape(title)}" />'
        for title, b64 in charts
    ]

    cov_rows = []
    for pct, row in sorted(metrics.get("coverage", {}).items()):
        cov_rows.append(
            f"<tr><td>{pct}%</td><td>{row['target']*100:.1f}%</td>"
            f"<td>{row['empirical_coverage']*100:.2f}%</td><td>{row['avg_price_width']:.3f}</td>"
            f"<td>{row['liquid_avg_width']:.3f}</td><td>{row['illiquid_avg_width']:.3f}</td></tr>"
        )

    b90 = metrics.get("bucket_coverage", {}).get(90, {})
    bucket_rows = []
    for b_name in LIQUIDITY_BUCKETS:
        if b_name in b90:
            r = b90[b_name]
            cov_str = f"{r['coverage']*100:.2f}%" if np.isfinite(r["coverage"]) else "N/A"
            w_str = f"{r['avg_width']:.3f}" if np.isfinite(r["avg_width"]) else "N/A"
            bucket_rows.append(f"<tr><td>{b_name}</td><td>{int(r['count'])}</td><td>{cov_str}</td><td>{w_str}</td></tr>")

    sample_cols = [
        c
        for c in (
            "asset_id",
            "rating",
            "days_since_last_trade",
            "liquidity_bucket",
            "pred_spread_bps",
            "price_low_90",
            "pred_price",
            "price_high_90",
        )
        if c in export_df.columns
    ]
    sample_html = export_df[sample_cols].head(15).to_html(index=False, float_format=lambda x: f"{x:.3f}")

    base_mae_str = (
        f"{baseline['baseline_price_mae']:.4f}"
        if baseline and np.isfinite(baseline.get("baseline_price_mae", float("nan")))
        else "N/A"
    )
    mae_str = (
        f"{metrics['price_mae']:.4f}"
        if metrics and np.isfinite(metrics.get("price_mae", float("nan")))
        else "N/A"
    )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Illiquid Asset Valuation Report</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1050px;margin:2rem auto;padding:0 1rem;color:#1f2937;background:#f9fafb}}
h1,h2{{color:#111827}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem;margin:1rem 0}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:1rem}} .val{{font-size:1.5rem;font-weight:700;color:#1d4ed8}}
table{{border-collapse:collapse;width:100%;background:#fff;margin:1rem 0}} th,td{{border:1px solid #e5e7eb;padding:8px 10px;text-align:right}}
th:first-child,td:first-child{{text-align:left}} th{{background:#f3f4f6}} .imgs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:1rem}}
img{{width:100%;border:1px solid #e5e7eb;border-radius:8px;background:#fff}}
</style></head><body>
<h1>Illiquid Asset Valuation &amp; Uncertainty Calibration Report</h1>
<div class="cards">
  <div class="card"><div>Scored Assets</div><div class="val">{len(export_df)}</div></div>
  <div class="card"><div>Model Price MAE</div><div class="val">{mae_str}</div></div>
  <div class="card"><div>Peer-Avg Baseline MAE</div><div class="val">{base_mae_str}</div></div>
</div>
<h2>Overall Coverage &amp; Width</h2>
<table><tr><th>Level</th><th>Target</th><th>Empirical</th><th>Avg Width</th><th>Liquid Width</th><th>Illiquid Width</th></tr>{''.join(cov_rows)}</table>
<h2>90% Conditional Coverage by Liquidity Bucket (Mondrian CQR)</h2>
<table><tr><th>Liquidity Bucket</th><th>Count</th><th>90% Coverage</th><th>Avg Width</th></tr>{''.join(bucket_rows)}</table>
<div class="imgs">{''.join(img_blocks)}</div>
<h2>Sample Asset Predictions (Top 15)</h2>
{sample_html}
</body></html>"""
    report_path = out_path / f"{prefix}report.html"
    report_path.write_text(doc, encoding="utf-8")

    return {
        "valuations": valuations_path,
        "backtest_trades": backtest_path,
        "calibration": calibration_path,
        "metrics": metrics_path,
        "bench": bench_path,
        "report": report_path,
    }

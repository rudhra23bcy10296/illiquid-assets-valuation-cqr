**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Rudhra Sitholey
**Institution & Roll Identifier:** VIT Bhopal University | 23BCY10296
**GitHub Repository Link:** https://github.com/rudhra23bcy10296/illiquid-bond-valuation-cqr
**Target Commit Hash:** [Pending final freeze – exact SHA before Sunday 2:00 PM IST]

## 1. Problem Definition
Illiquid corporate bonds often go 30–90 days without trading, leaving marks stale. Point prices hide liquidation and model uncertainty, while naive intervals undercover during credit stress or invert below zero. Yubi needs an inference engine outputting fair prices plus calibrated, liquidity-aware confidence intervals (`80%`, `90%`, `95%`) without look-ahead bias.

## 2. Solution Approach with Usecase
The offline CLI (`python -m src.main`) runs end-to-end:
1. **Ingest:** Generate a multi-regime bond market or score any external CSV (`bond_id`, `trade_date`, `rating`, `sector`, `coupon_rate`, `years_to_maturity`, `govt_yield`, `days_since_last_trade`).
2. **Causal Features:** Compute strictly prior-date (`date < t`) peer spreads and a liquidity scale factor.
3. **Predict & Calibrate:** Estimate credit spread (bps) quantiles, calibrate conformal margins on a held-out chronological split, and convert spreads via discounted cash flows into positive price bounds (`price_low`, `pred_price`, `price_high`).

**Trade-Off:** Modeling *credit spread* instead of raw price adapts automatically when risk-free yields move.

## 3. User Interface Design
A clean CLI prints point error, empirical coverage, liquid vs. illiquid widths, throughput, and sample predictions, exporting `outputs/predictions.csv`, `calibration_curve.png`, and `liquidity_uncertainty.png`.

## 4. System Architecture & Technical Approach
* **Deterministic Pricing (`src/bond_math.py`):** Vectorized DCF pricer converts `(govt_yield + credit_spread_bps, coupon, maturity)` into full present value, guaranteeing prices `> 0` and monotonicity in spread.
* **Causal Features (`src/features.py`):** `TimeSafeFeatureBuilder` aggregates peer spreads over `date < t` during training and freezes priors for inference without synthetic lookup tables.
* **Weighted CQR (`src/model.py`):** `HistGradientBoostingRegressor` models point/quantile spreads, wrapped in **Liquidity-Scaled Recency-Weighted CQR** (`half_life_days = max(4.2, span_days / 8.5)` on `cal_df`) so stale bonds get wider bounds without double-counting heteroskedasticity.

## 5. Invariants, Concurrency & Edge Conditions
Automated `pytest` (`22` checks) proves five invariants:
1. **Positivity:** All prices/bounds are finite and `> 0`.
2. **Ordering:** `price_low_p <= pred_price <= price_high_p`.
3. **Nesting:** `95%` encloses `90%`, enclosing `80%`.
4. **Zero Leakage:** Future-date poisoning leaves earlier training features unchanged; dropping test targets yields identical predictions.
5. **Reproducibility:** Identical outputs across Windows and Linux Docker.

Stress tests cover `0`-row/single-date CSVs, `None`/lowercase/distressed ratings (`CCC`, `D`), aliases (`isin`, `coupon`, `ttm`, `maturity_date`), `%`-suffix & `YYYYMMDD` dates, `NaN` cells, `freq` in `{0,1,2,4,12}`, `--train-csv`, and duplicate indices.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Windows 10 (12 CPUs) & Linux Docker (`python:3.11.9-slim`), pinned `numpy==2.1.3`, `pandas==2.2.3`, `scikit-learn==1.5.2`, `scipy==1.14.1`.
**1× Baseline (5,400 rows; Train/Cal/Test = 3,240/1,080/1,080; `seed=42`):**
* **Accuracy:** Price MAE `1.0278`, RMSE `1.4140`, Spread MAE `26.09 bps`.
* **Coverage & Width:** `80%` → `81.85%` (Liquid `3.24` vs. Illiquid `5.37`); `90%` → `90.74%` (`4.06` vs. `6.69`); `95%` → `94.54%` (`5.09` vs. `8.49`).
* **Speed:** `6.18 s` fit+cal, `11,683 bonds/sec` inference.
**10× Scale (54,000 rows):** `13.48 s` fit, `17,968 bonds/sec` inference, Price MAE `0.9543`, `80%/90%/95%` coverage `79.96% / 89.76% / 94.38%`.

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Off:** `HistGradientBoostingRegressor` + CQR beats deep quantile nets on CPU speed (~6 s), zero GPU need, and interpretability.
* **10×–100× Bottlenecks & Fixes:**
  1. Sequential 7-model `fit()` (`13.48 s` at 10×); parallelize with `joblib.Parallel` or multi-quantile boosting.
  2. Python day-slice loop in `fit_transform()`; replace with vectorized `groupby().cumsum()`.
  3. Dense `(N, max_n)` matrix in `price_bonds_vectorized()`; chunk batches or use closed-form annuities at `1M+` bonds.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Used:** Antigravity AI coding assistant (Gemini) for scaffolding, tests, and adversarial review.
* **Flaw Diagnosed & Fixed:** Initial unweighted CQR assumed exchangeability across `cal_df`, undercovering (`72.04% / 84.17% / 91.57%`) under stress regimes. **Calendar-day Recency-Weighted CQR** restored calibration (`81.85% / 90.74% / 94.54%`). Two adversarial audits also caught synthetic spread priors in `src/features.py`, liquidity double-counting, `NaN` `trade_date` crashes, and `0.50%` parsing bugs—all resolved and regression-tested.

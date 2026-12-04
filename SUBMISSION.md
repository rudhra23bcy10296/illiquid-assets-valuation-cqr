**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Rudhra Sitholey
**Institution & Roll Identifier:** VIT Bhopal University | 23BCY10296
**GitHub Repository Link:** https://github.com/rudhra23bcy10296/illiquid-bond-valuation-cqr
**Target Commit Hash:** [Pending final freeze – exact SHA before Sunday 2:00 PM IST]

## 1. Problem Definition
Illiquid corporate bonds often go 30–90 days without trading, leaving market marks stale. A single point price hides liquidation and model uncertainty, whereas naive intervals either undercover during credit stress or produce invalid negative prices. Yubi requires an inference engine producing both fair price estimates and calibrated, liquidity-aware confidence intervals (`80%`, `90%`, `95%`) that generalize to unseen bonds without look-ahead bias.

## 2. Solution Approach with Usecase
The offline CLI pipeline (`python -m src.main`) runs end-to-end for risk-desk valuation:
1. **Ingest:** Generate a multi-regime corporate bond market or load any external CSV (`bond_id`, `trade_date`, `rating`, `sector`, `coupon_rate`, `years_to_maturity`, `govt_yield`, `days_since_last_trade`), safely sanitizing missing fields.
2. **Causal Features:** Compute strictly prior-date (`date < t`) peer spreads and a liquidity-staleness scale factor.
3. **Predict & Calibrate:** Estimate credit spread (bps) quantiles, calibrate finite-sample conformal margins on a chronological calibration set, and map spreads via discounted cash flows into nested price bounds (`price_low`, `pred_price`, `price_high`).

**Trade-Off:** Predicting *credit spread* rather than raw price ensures valuations adapt automatically when benchmark government yields shift.

## 3. User Interface Design
A clean CLI prints point accuracy, empirical vs. target coverage, liquid vs. illiquid interval widths, inference throughput, and sample bond predictions, while saving `outputs/predictions.csv`, `calibration_curve.png`, and `liquidity_uncertainty.png`.

## 4. System Architecture & Technical Approach
* **Deterministic Pricing (`src/bond_math.py`):** Vectorized discounted cash-flow (DCF) pricer maps `(govt_yield + credit_spread_bps, coupon, maturity)` to full present value, mathematically guaranteeing prices `> 0` and strict monotonicity in spread.
* **Causal Features (`src/features.py`):** `TimeSafeFeatureBuilder` aggregates rating/sector peer spreads strictly over `date < t` during training and freezes lookup priors for calibration, test, and unseen CSV scoring.
* **Spread Model & Weighted CQR (`src/model.py`):** `HistGradientBoostingRegressor` models point and quantile spreads, wrapped in **Liquidity-Scaled Recency-Weighted Conformalized Quantile Regression (CQR)** (`0.85` daily decay on `cal_df`) so stale bonds automatically receive wider bounds.

## 5. Invariants, Concurrency & Edge Conditions
Automated `pytest` tests (`17` checks) verify five core invariants:
1. **Positivity & Finiteness:** All prices and bounds are finite and `> 0`.
2. **Bound Ordering:** `price_low_p <= pred_price <= price_high_p` per bond.
3. **Nested Confidence:** `95%` encloses `90%`, which encloses `80%`, enforced outward without shrinking coverage.
4. **Zero Time Leakage:** Poisoning future training dates leaves earlier features unchanged; dropping test targets yields identical predictions.
5. **Reproducibility:** Fixed seeds produce bit-for-bit identical outputs across Windows and Linux Docker.

Stress tests cover `None`/unseen ratings (`"CC_UNSEEN"`), unseen sectors, missing liquidity proxies, zero-coupon bonds, and unlabeled CSVs.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Windows 10 (12 CPUs) & Linux Docker (`python:3.11.9-slim`), pinned `numpy==2.1.3`, `pandas==2.2.3`, `scikit-learn==1.5.2`, `scipy==1.14.1`.
**1× Baseline (5,400 rows; Train/Cal/Test = 3,240/1,080/1,080; `seed=42`):**
* **Accuracy:** Price MAE = `0.9693`, Price RMSE = `1.3433`, Spread MAE = `24.79 bps`.
* **Coverage & Sharpness:** `80%` → `81.20%` (Liquid `2.97` vs. Illiquid `5.63`); `90%` → `91.57%` (`3.90` vs. `7.38`); `95%` → `93.89%` (`4.54` vs. `9.00`).
* **Speed:** `3.89 s` fit+calibrate, `16,985 bonds/sec` inference (`4.18 s` total in Docker).
* **10× Scale (54,000 rows):** `8.94 s` fit, `25,776 bonds/sec` inference, Price MAE = `0.9391`, `80%/90%/95%` coverage = `79.50% / 89.34% / 94.79%`.

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Off:** Selected `HistGradientBoostingRegressor` + CQR over deep quantile networks for `< 4 s` CPU training, zero GPU dependency, and transparent calibration.
* **10×–100× Bottlenecks & Fixes:**
  1. `fit()` trains 7 tree ensembles sequentially (`8.94 s` at 10×, ~95% of runtime); parallelize across cores via `joblib.Parallel` or use multi-quantile boosting.
  2. `fit_transform()` uses a Python day-slice loop (`0.022 s -> 0.139 s` at 10×); replace with vectorized `groupby().cumsum()`.
  3. `price_bonds_vectorized()` allocates a dense `(N, max_n)` matrix; chunk batches or use closed-form annuity formulas (`O(1)` memory) at `1M+` bonds.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Used:** Antigravity AI coding assistant (Gemini) for modular scaffolding, invariant tests, and diagnostics.
* **Flaw Diagnosed & Fixed:** The initial CQR calibrator used unweighted split quantiles assuming exchangeability across `cal_df`. Under our chronological stress-regime shift, out-of-sample coverage dropped (`72.04%` at 80%, `84.17%` at 90%, `91.57%` at 95%). An initial attempt updating `TimeSafeFeatureBuilder` priors on `cal_df` *after* calibration worsened MAE (`0.969 -> 1.012`) due to calibration/test feature mismatch. Removing that mutation and switching to **Recency-Weighted Conformal Quantiles** (`0.85` daily decay) restored calibration (`81.20% / 91.57% / 93.89%`) without leakage.

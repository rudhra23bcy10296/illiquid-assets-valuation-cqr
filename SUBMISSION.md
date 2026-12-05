- **Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
- **Candidate Name:** Rudhra Sitholey
- **Institution & Roll Identifier:** VIT Bhopal University | 23BCY10296
- **GitHub Repository Link:** https://github.com/rudhra23bcy10296/illiquid-bond-valuation-cqr
- **Target Commit Hash:** Pending final freeze before Sunday 2:00 PM IST (see `main` `HEAD` submitted via portal)

## 1. Problem Definition
Illiquid fixed-income assets often go 20–120 days without trading, leaving observed marks noisy and stale. Point estimates mask liquidation risk, while global intervals undercover stale assets during credit stress or invert below zero. Yubi needs an inference engine outputting fair prices plus calibrated, liquidity-aware confidence intervals (`80%`, `90%`, `95%`) without look-ahead bias.

## 2. Solution Approach with Usecase
`make run` executes end-to-end inside Docker:
1. **Ingest:** Automatically scores any CSV placed in `input/` (`--auto-input`), or simulates a multi-regime market (~34% `>20d` stale assets) when `input/` is empty.
2. **Causal Features:** Compute strictly prior-date (`date < t`) peer spreads and a liquidity scale factor.
3. **Predict & Calibrate:** Estimate spread (bps) quantiles, calibrate Mondrian CQR margins per liquidity bucket (`<=5d`, `5–20d`, `>20d`), convert spreads via DCF math into positive price bounds, and run all 26 automated checks.

**Trade-Off:** Modeling *credit spread* instead of raw price adapts automatically when benchmark yields shift.

## 3. User Interface Design
CLI prints model vs. Peer-Average baseline MAE, overall and per-bucket coverage, and throughput (`assets/sec`), writing `valuations.csv`, `backtest_trades.csv`, `calibration.csv`, `metrics.json`, `bench.json`, and self-contained `report.html` (embedded charts, zero loose PNGs) to `outputs/`.

## 4. System Architecture & Technical Approach
* **Deterministic Pricing (`src/bond_math.py`):** Vectorized DCF pricer maps `(govt_yield + credit_spread_bps, coupon, maturity)` into dirty/invoice PV (`> 0`, monotonic in spread), converting `clean_price` via `accrued_interest_vectorized()`.
* **Causal Features (`src/features.py`):** `TimeSafeFeatureBuilder` aggregates `date < t` peer spreads without synthetic lookup tables.
* **Mondrian CQR (`src/model.py`):** `HistGradientBoostingRegressor` models point/quantile spreads, calibrated via **Mondrian Recency-Weighted CQR** (`5.0`-day half-life heuristic assuming local approximate exchangeability; pooled fallback when `< 25` rows). Insufficient weight returns `+inf` and flags `calibration_valid_`.

## 5. Invariants, Concurrency & Edge Conditions
Automated `pytest` (`26` checks) verifies:
1. **Positivity:** Finite prices/bounds `> 0`.
2. **Ordering:** `price_low_p <= pred_price <= price_high_p`.
3. **Nesting:** `95%` encloses `90%`, enclosing `80%`.
4. **Zero Leakage:** Future-date poisoning leaves earlier features unchanged; `--train-csv` rejects evaluation overlap via SHA-256 keys.
5. **Reproducibility:** Identical outputs across Windows and Linux Docker (`requirements.lock`).

Stress tests cover `0`-row/single-date CSVs, `clean_price`, `CCC`/`D`/missing ratings, strict rejection of `IssueDate`/`Duration`/`freq=0.5/2.5`, and insufficient calibration weight.

## 6. Empirical Benchmarks & Performance Metrics
**Hardware/Env:** AMD Ryzen 5 5500U (12 threads), 13.8 GB RAM; Windows 10 & Linux Docker (`python:3.11.9-slim`). Note: `true_price` represents noisy observed prints rather than noiseless latent value.
* **1× (`seed=42`, 5,400 rows):** Price MAE `1.2173` vs. Peer-Avg Baseline `1.4047`; Coverage `82.69% / 91.11% / 94.17%`; 90% Buckets `<=5d: 88.0%`, `5-20d: 93.6%`, `>20d: 93.1%` (Illiquid width `8.14` vs. Liquid `3.70`); `8.56 s` fit, `7,583 assets/sec`.
* **8-Seed Summary (`[0,1,7,13,21,42,77,99]`):** Price MAE `1.1880 ± 0.1561` (Baseline `1.4326`); Coverage `77.85±4.24% / 88.62±3.08% / 93.52±2.16%`; 90% Buckets `<=5d: 86.8%`, `5-20d: 88.1%`, `>20d: 91.2%`.
* **10× (`54,000` rows):** `18.09 s` fit, `12,406 assets/sec`, MAE `1.1054` (Baseline `1.4060`), Coverage `78.98% / 88.64% / 93.77%` (`<=5d: 88.9%`, `5-20d: 88.6%`, `>20d: 88.4%`).

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Off:** `HistGradientBoostingRegressor` + Mondrian CQR trades heavy Kalman/NSS curve complexity for transparent, fast CPU training and zero-drift invariants.
* **10×–100× Bottlenecks:** Sequential 7-model `fit()` (`18.09 s` at 10×) → parallelize via `joblib.Parallel`; Python day-loop in `fit_transform()` → vectorized `groupby().cumsum()`; dense `(N, max_n)` pricing matrix → chunked batches at `1M+` rows.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Used:** Antigravity AI coding assistant (Gemini) and ChatGPT mock-interviewer reviews.
* **Flaw Diagnosed & Fixed:** In `src/bond_math.py`, `price_bonds_vectorized()` originally cast `freq` to `int64` *before* validating (`np.asarray(freq, dtype=np.int64)`), silently truncating invalid floats (`0.5 -> 0`, `2.5 -> 2`, `4.8 -> 4`) while scalar `price_bond()` rejected them—violating scalar/vector parity. Added `_validate_and_cast_freqs()` to enforce finite integer checks before casting, plus regression tests across all invalid values. Also fixed global-CQR illiquid undercoverage (`>20d`) using Mondrian bucket calibration.

# Illiquid Asset Valuation & Uncertainty Calibration

**Yubi Engineering Campus Challenge — Problem Statement #2**

An offline fixed-income inference engine that prices illiquid corporate assets and outputs calibrated nested confidence intervals (`80%`, `90%`, `95%`) using **Credit Spread Modeling + Mondrian Liquidity-Bucketed Conformalized Quantile Regression (CQR)**.

---

## One-Command Execution (< 3 Minutes, Offline)

```bash
make run
```
*(Builds the pinned Docker container, scores any `.csv` placed inside `input/` — or simulates & evaluates the built-in 5,400-asset market if `input/` is empty — writes all reports to `outputs/`, and runs all `25` invariant & edge-case tests.)*

Without `make` (Linux/macOS/`cmd.exe`):
```bash
docker build -t yubi-asset-valuation . && docker run --rm -v "${PWD}/input:/app/input" -v "${PWD}/outputs:/app/outputs" yubi-asset-valuation
```

---

## Outputs (`outputs/`)

| File | Contents |
|---|---|
| `valuations.csv` | One row per scored asset: `asset_id`, spread, price, nested `80%/90%/95%` bounds, and liquidity bucket |
| `backtest_trades.csv` | Out-of-sample scored assets joined with observed price and spread when available |
| `calibration.csv` | Empirical coverage, calibration gap, and interval widths across confidence levels |
| `metrics.json` | Accuracy, Peer-Average baseline MAE, overall coverage, and Mondrian per-bucket coverage |
| `bench.json` | Fit/calibration time, inference latency, and throughput (`assets/sec`) |
| `report.html` | Self-contained visual HTML dashboard with embedded calibration & liquidity charts |

---

## Architectural Execution Flow

1. **Market Data & Schema Validation (`src/data.py`)**
   - Generates a reproducible multi-regime corporate asset market (`AAA`–`B`, 7 sectors, macro rate shifts, ~34% thinly traded `>20d` assets) or loads & sanitizes external CSVs.
2. **Strictly Time-Safe Features (`src/features.py`)**
   - Builds causal peer-spread statistics (`trade_date < current_date` only during training; frozen lookup tables for calibration, test, and unseen CSV scoring) plus a positive `illiquidity_score`.
3. **Spread Regression + Mondrian CQR (`src/model.py`)**
   - Trains `HistGradientBoostingRegressor` point and quantile spread models (`bps`).
   - Calibrates separate recency-weighted CQR margins (`half_life_days = 5.0` heuristic) per Mondrian liquidity bucket (`<=5d`, `5–20d`, `>20d`, with pooled fallback) and enforces outward nested bounds.
4. **Deterministic Pricing (`src/bond_math.py`)**
   - Maps `(govt_yield + predicted_spread_bps, coupon_rate, years_to_maturity)` through an exact vectorized discounted cash-flow (DCF) pricer—guaranteeing strictly positive prices and monotonic bound ordering.
5. **Diagnostics & Structured Export (`src/evaluate.py`, `src/main.py`)**
   - Compares against a Peer-Average baseline, reports overall & per-bucket conditional coverage, and exports the 6 structured files in `outputs/`.

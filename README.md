# Illiquid Asset Valuation & Uncertainty Calibration

**Yubi Engineering Campus Challenge — Problem Statement #2**

An offline fixed-income inference engine that values non-actively traded corporate assets and attaches **calibrated, liquidity-aware nested confidence intervals (`80%`, `90%`, `95%`)** to every price using **Spread-Space Gradient Boosting + Mondrian Liquidity-Bucketed Conformalized Quantile Regression (CQR)**.

---

## One-Command Execution (< 3 Minutes, Offline)

### If `make` is installed (Linux / macOS / WSL / Windows with GnuWin32 Make)
```bash
make run
```

### On machines without `make` (copy & paste directly)
- **Linux / macOS / Git Bash:**
  ```bash
  docker build -t yubi-asset-valuation . && docker run --rm -v "$(pwd)/input:/app/input" -v "$(pwd)/outputs:/app/outputs" yubi-asset-valuation
  ```
- **Windows (`cmd.exe`):**
  ```bat
  docker build -t yubi-asset-valuation . && docker run --rm -v "%CD%/input:/app/input" -v "%CD%/outputs:/app/outputs" yubi-asset-valuation
  ```
- **Windows (`PowerShell`):**
  ```powershell
  docker build -t yubi-asset-valuation .; if ($?) { docker run --rm -v "${PWD}/input:/app/input" -v "${PWD}/outputs:/app/outputs" yubi-asset-valuation }
  ```

Each of the commands above builds the pinned Docker image (`python:3.11.9-slim`, 21 hash/version-locked packages via `requirements.lock`), mounts `input/` and `outputs/`, and automatically executes:

1. **Case 1 (Empty `input/` folder):** Simulates a 5,400-asset multi-regime corporate market (~34% thinly traded `>20d` assets), runs chronological `60/20/20` train/calibration/test evaluation, compares against a Peer-Average baseline, and writes all 6 reports to `outputs/`.
2. **Case 2 (One or more `.csv` files in `input/`):** Automatically detects and scores every `.csv` in `input/` (without blocking for interactive prompts), enforces schema & overlap checks, and writes structured outputs to `outputs/`.
3. **Full Verification:** Immediately runs the entire **26-test** `pytest` invariant, unit, and adversarial stress suite inside the container.

### Other Ways to Run (Tests Only, Local Python, or Custom CSV Flags)

| Environment / Goal | Command |
|---|---|
| **Tests only inside Docker (`26` checks)** | `make test` *(or without `make`: `docker build -t yubi-asset-valuation . && docker run --rm yubi-asset-valuation pytest -v`)* |
| **Local Python (`3.11`, no Docker)** | `pip install -e . && python -m src.main --auto-input && pytest -v` *(or `make local`)* |
| **Score specific CSV / URL** | `python -m src.main --csv path/to/eval.csv --output-dir outputs` |
| **Train & calibrate on custom historical tape** | `python -m src.main --train-csv path/to/history.csv --csv path/to/eval.csv --output-dir outputs` |

*(Note: When running `python -m src.main` interactively without `--auto-input` or `--synthetic` while CSVs exist in `input/`, the CLI prompts `[y/N]` before scoring `input/*.csv`.)*

---

## Data Contract (Bring Your Own Data)

External CSVs passed via `input/` or `--csv` are validated and normalized by `validate_and_prepare_bond_df` (`src/data.py`).

### Required Columns

| Canonical Column | Accepted Aliases (case/underscore-insensitive) | Expected Semantics & Validation |
|---|---|---|
| `bond_id` | `asset_id`, `isin`, `cusip`, `ric`, `ticker`, `asset_name`, `bond_name`, `symbol`, `id` | Asset identifier (`NaN`/blank → `"BOND_UNKNOWN"`) |
| `trade_date` | `date`, `as_of_date`, `pricing_date`, `valuation_date`, `dateweek` | Observation/quote date (`YYYY-MM-DD`, mixed, or `YYYYMMDD` ints). Missing `trade_date` raises `ValueError`. |
| `coupon_rate` | `coupon`, `coupon_pct`, `coupon_rate_pct` | Annual coupon rate. Percentage-scale inputs (`"8.5%"` or `> 1.0`) normalize automatically to decimals. |
| `years_to_maturity` | `ttm`, `tenor`, `maturity_years`, `remaining_maturity`, `resmatr` *(or derived from `maturity_date`)* | Remaining years to maturity, clipped safely to `[1e-3, 100.0]`. |

### Optional & Ground-Truth Columns

| Column | Accepted Aliases | Fallback / Behavior |
|---|---|---|
| `rating` | `credit_rating`, `asset_rating`, `bond_rating`, `rrating` | Uppercased; `None`/`NR`/blank → `"UNKNOWN"`. Distressed grades (`CCC`–`D`) rank riskier than `B`. |
| `sector` | `asset_class`, `industry`, `issuer_sector`, `sector_name` | Missing/blank → `"UNKNOWN"`. |
| `govt_yield` | `gsec_yield`, `benchmark_yield`, `treasury_yield`, `risk_free_rate`, `rf_rate` | Benchmark risk-free rate (`%` normalized; missing → median or `0.065`). |
| `days_since_last_trade` | `staleness`, `days_since_trade`, `age_days`, `illiquidity_days` | Missing → conservative `60.0` days (treated as illiquid). |
| `face_value`, `freq` | `par_value`, `face`; `frequency`, `coupon_freq` | Defaults `100.0` and `2`; valid integer `freq ∈ {0, 1, 2, 4, 12}` (non-numeric text raises `ValueError`). |
| `bid_ask_bps`, `issue_size_cr`, `avg_daily_volume_lakhs` | — | Optional liquidity proxies with conservative fallbacks. |
| `credit_spread_bps` | `observed_spread_bps`, `spread_bps`, `spread` | Optional target spread in basis points (never read during `predict()`). |
| `clean_price` / `true_price` | `clean_price`; `dirty_price`, `market_price`, `weekly_price` | `clean_price` converts automatically to dirty/invoice convention via `accrued_interest_vectorized()`. |

### Strict Data Hygiene Rules
- **Semantic Guard:** `IssueDate` (origination) and `Duration` are intentionally **not** mapped to `trade_date` / `years_to_maturity`; bare ambiguous `Price` without convention is not assumed to be dirty price.
- **Overlap Rejection:** `--train-csv` computes SHA-256 observation keys and raises `ValueError` on any overlap with `--csv`.
- **Single-Date Historical Safety:** Single-date `--train-csv` uses a disjoint 75/25 row split (`>= 10` rows required; never falls back to `cal_df = train_df`).
- **Domain Shift Warning:** Emits `DOMAIN WARNING` when external CSVs diverge from the synthetic reference (`yield_gap > 1.5%` or `> 30%` unknown ratings).

---

## System Architecture & Methodology

1. **Market Data & Regime Simulation (`src/data.py`):**
   Simulates a 180-day corporate fixed-income universe across 12 credit ratings (`AAA`–`B`), 7 sectors, upward-sloping Nelson-Siegel-like benchmark yields, a late-sample credit-tightening shock (`day_fraction > 0.72`), and a bimodal liquidity distribution (~34% thinly traded `>20d` assets) with heteroskedastic spread noise.
2. **Causal Feature Engineering (`src/features.py`):**
   `TimeSafeFeatureBuilder` computes rolling peer-spread averages and standard deviations strictly over prior dates (`date < t`) during training—with zero synthetic spread lookup tables—and freezes lookup statistics for calibration and inference.
3. **Spread Modeling + Mondrian CQR (`src/model.py`):**
   - Trains `HistGradientBoostingRegressor` models in **credit spread space (bps)** (point squared-error + quantile pairs for `80%`, `90%`, `95%`), so valuations respond automatically when benchmark yields move.
   - Calibrates **Mondrian Recency-Weighted CQR** separately across three staleness buckets (`liquid <= 5d`, `semi_liquid 5–20d`, `illiquid > 20d`, falling back to pooled if `< 25` rows) using a `5.0`-day calendar half-life heuristic (assuming local approximate weighted exchangeability) and mild within-bucket scaling.
   - Insufficient effective calibration weight returns `+inf` and flags `calibration_valid_`. Outward bound sorting enforces nested confidence intervals.
4. **Deterministic Pricing Core (`src/bond_math.py`):**
   Vectorized discounted cash-flow (DCF) pricer maps `(govt_yield + credit_spread_bps, coupon_rate, years_to_maturity)` to dirty/invoice present value (`>= 1e-300`), strictly decreasing in spread. Validates finite integer `freq ∈ {0, 1, 2, 4, 12}` before casting, matching scalar `price_bond()` to machine precision.
5. **Diagnostics & Structured Exports (`src/evaluate.py`, `src/main.py`):**
   Evaluates accuracy against a Peer-Average spread baseline, computes overall and per-bucket empirical coverage, renders charts in memory, and exports 6 structured files to `outputs/`.

---

## Non-Negotiable System Invariants (`26` Automated Tests)

| Test Suite | Coverage |
|---|---|
| `tests/test_smoke.py` | Verifies all pinned scientific and test libraries import cleanly. |
| `tests/test_bond_math_and_data.py` | Par pricing parity, scalar-vs-vectorized exactness, spread monotonicity & positivity, `brentq` implied-spread round-trip, accrued interest, synthetic dispersion, CSV missing-field sanitization. |
| `tests/test_invariants.py` | **1. Positivity/Finiteness**, **2. Bound Ordering** (`low <= point <= high`), **3. Nested Confidence** (`95% ⊇ 90% ⊇ 80%`), **4. Zero Time Leakage** (future-date poisoning & target dropping), **5. Reproducibility**, plus adversarial tests (`0`-row/1-date CSVs, `%` units, `YYYYMMDD` dates, `pd.NA`, duplicate indices, `clean_price` → dirty conversion, invalid/float `freq` parity, insufficient weight `+inf`, overlap rejection, Mondrian buckets, and `report.html`). |

---

## Empirical Benchmarks & Honest Limitations

Measured on **AMD Ryzen 5 5500U (12 threads), 13.8 GB RAM** across Windows 10 and Linux Docker (`python:3.11.9-slim`). *Note: `true_price` represents noisy observed market prints rather than noiseless latent fair value.*

| Benchmark | Point Price MAE | Peer-Avg Baseline MAE | 80% Cov | 90% Cov | 95% Cov | 90% Buckets (`<=5d` / `5-20d` / `>20d`) | Speed |
|---|---|---|---|---|---|---|---|
| **1× (`seed=42`, 5,400 rows)** | `1.2173` | `1.4047` | `82.69%` | `91.11%` | `94.17%` | `88.0%` / `93.6%` / `93.1%` | `~4–9 s` (`7.6k–16k assets/s`) |
| **8-Seed Mean ± Std** | `1.1880 ± 0.1561` | `1.4326` | `77.85 ± 4.24%` | `88.62 ± 3.08%` | `93.52 ± 2.16%` | `86.8%` / `88.1%` / `91.2%` | — |
| **10× (`seed=42`, 54,000 rows)** | `1.1054` | `1.4060` | `78.98%` | `88.64%` | `93.77%` | `88.9%` / `88.6%` / `88.4%` | `18.09 s` fit (`12.4k assets/s`) |

- **Illiquid Width Adaptation (`1×`):** At 90% confidence, illiquid (`>20d`) intervals average **`8.14`** price points vs. **`3.70`** for liquid (`<=5d`) assets.

---

## Outputs (`outputs/`)

| File | Contents |
|---|---|
| `valuations.csv` | One row per scored asset: `asset_id`, `trade_date`, `rating`, `days_since_last_trade`, `liquidity_bucket`, `pred_spread_bps`, `pred_price`, and `80%/90%/95%` spread/price bounds |
| `backtest_trades.csv` | Scored out-of-sample rows joined with `observed_price` and `observed_spread_bps` when present |
| `calibration.csv` | Nominal vs. empirical coverage, calibration gap, and liquid/illiquid interval widths |
| `metrics.json` | Point MAE/RMSE, Peer-Average baseline MAE, overall coverage, and Mondrian bucket breakdown |
| `bench.json` | Train/calibration sizes, fit seconds, inference milliseconds, throughput (`assets/sec`), and seed |
| `report.html` | Self-contained visual HTML dashboard with embedded calibration & staleness charts (zero loose PNGs) |

---

## Repository Structure

```text
.
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.lock     # Pinned direct + transitive dependencies (21 packages)
├── input/                # Drop-in folder for optional external CSVs
├── src/
│   ├── __init__.py
│   ├── bond_math.py      # Vectorized & scalar DCF pricing, accrued interest, spread solver
│   ├── data.py           # Multi-regime market generator & strict CSV schema/unit sanitizer
│   ├── features.py       # Strictly causal (date < t) peer & liquidity feature builder
│   ├── model.py          # Spread quantile regressors & Mondrian recency-weighted CQR
│   ├── evaluate.py       # Baseline comparison, Mondrian metrics, report.html, JSON/CSV exports
│   └── main.py           # CLI entry point, --train-csv overlap guard, --auto-input handler
└── tests/
    ├── test_smoke.py
    ├── test_bond_math_and_data.py
    └── test_invariants.py
```

# Illiquid Asset Valuation & Uncertainty Calibration

**Yubi Engineering Campus Challenge — Problem Statement #2**

An offline, deterministic-math-backed fixed-income valuation engine that prices illiquid corporate bonds and outputs calibrated nested confidence intervals (`80%`, `90%`, `95%`) using **Credit Spread Modeling + Liquidity-Scaled Recency-Weighted Conformalized Quantile Regression (CQR)**.

---

## One-Command Execution (< 3 Minutes, Offline)

### Option A: Docker (Recommended — Single-Line End-to-End Run)
```bash
docker build -t yubi-bond-valuation . && docker run --rm yubi-bond-valuation
```
To run the automated invariant & unit test suite (`22` checks) inside Docker:
```bash
docker run --rm yubi-bond-valuation pytest -v
```
*(Or run everything—pipeline + all tests—in one line: `docker build -t yubi-bond-valuation . && docker run --rm yubi-bond-valuation && docker run --rm yubi-bond-valuation pytest -q`.)*

### Option B: Local Python 3.11 / Makefile
```bash
pip install -e . && python -m src.main
```
Or with `make`: `make run` / `make test` / `make docker-run`.

### Option C: Scoring Your Own CSV (File, URL, or `input/` Folder)
- **Drop any `.csv` inside `input/`** and run `python -m src.main` (interactive terminal asks `[y/N]` whether to score `input/*.csv` or run the default benchmark; use `--use-input` for non-interactive runs or `--synthetic` to ignore `input/`).
- **Or pass a path / HTTPS URL directly:**
```bash
python -m src.main --csv path/to/unseen_bonds.csv --output-dir outputs
python -m src.main --train-csv path/to/history.csv --csv path/to/eval.csv --output-dir outputs
docker run --rm -v "${PWD}/input:/app/input" -v "${PWD}/outputs:/app/outputs" yubi-bond-valuation python -m src.main --use-input
```
*(Supports standard fixed-income aliases like `isin`/`ric`, `date`, `coupon`, `ttm`/`maturity_date`, `gsec_yield`, `market_price`, percent vs. decimal rate normalization, `freq` in `{0, 1, 2, 4, 12}`, and missing values.)*

---

## Architectural Execution Flow

1. **Market Data & Schema Validation (`src/data.py`)**
   - Generates a reproducible multi-regime corporate bond market (`AAA`–`B`, 7 sectors, macro rate shifts, heteroskedastic illiquidity noise) or loads & sanitizes any external CSV.
2. **Strictly Time-Safe Features (`src/features.py`)**
   - Builds causal peer-spread statistics (`trade_date < current_date` only during training; frozen lookup tables for calibration, test, and unseen CSV scoring) plus a positive `illiquidity_score` from staleness, bid-ask width, and volume.
3. **Spread Regression + Liquidity-Scaled CQR (`src/model.py`)**
   - Trains `HistGradientBoostingRegressor` point and quantile spread models (`bps`).
   - Calibrates finite-sample recency-weighted conformal margins (`half_life_days = max(4.2, span_days / 8.5)` on `cal_df`) and enforces outward nested bounds.
4. **Deterministic Bond Pricing (`src/bond_math.py`)**
   - Maps `(govt_yield + predicted_spread_bps, coupon_rate, years_to_maturity)` through an exact vectorized discounted cash-flow (DCF) pricer—guaranteeing strictly positive prices and monotonic bound ordering.
5. **Diagnostics & Outputs (`src/evaluate.py`, `src/main.py`)**
   - Writes `outputs/predictions.csv`, `outputs/calibration_curve.png`, and `outputs/liquidity_uncertainty.png`, and reports MAE/RMSE, empirical coverage, liquid vs. illiquid interval widths, and throughput.

---

## Repository Structure

```text
.
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── input/                # Optional drop-in folder for external evaluation CSVs
├── src/
│   ├── __init__.py
│   ├── bond_math.py      # Vectorized & scalar DCF bond pricing + spread solver
│   ├── data.py           # Synthetic bond market generator + unseen CSV loader
│   ├── features.py       # Causal (no future leakage) peer & liquidity features
│   ├── model.py          # Spread quantile regressors + weighted CQR calibration
│   ├── evaluate.py       # Accuracy, empirical coverage, width, and PNG plots
│   └── main.py           # Single CLI entry point
└── tests/
    ├── test_smoke.py
    ├── test_bond_math_and_data.py
    └── test_invariants.py # Positivity, ordering, nesting, zero-leakage, stress tests
```

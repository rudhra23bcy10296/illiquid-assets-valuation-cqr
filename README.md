# Illiquid Asset Valuation & Uncertainty Calibration

**Yubi Engineering Campus Challenge — Problem Statement #2**

An offline fixed-income valuation engine that prices illiquid corporate bonds and outputs calibrated nested confidence intervals (`80%`, `90%`, `95%`) using **Credit Spread Modeling + Mondrian Liquidity-Bucketed Conformalized Quantile Regression (CQR)**.

---

## One-Command Execution (< 3 Minutes, Offline)

**1. Build & Run Sample Evaluation:**
```bash
docker build -t yubi-bond-valuation . && docker run --rm yubi-bond-valuation
```
*(Or simply `make run` on Linux/macOS.)*

**2. Run Invariant & Edge-Case Test Suite (`25` checks):**
```bash
docker run --rm yubi-bond-valuation pytest -v
```

**3. All-in-One (Build + Run + All Tests):**
```bash
docker build -t yubi-bond-valuation . && docker run --rm yubi-bond-valuation && docker run --rm yubi-bond-valuation pytest -q
```

---

## Optional: Score Your Own CSV in Docker

Place any `.csv` inside `input/` and mount `input/` + `outputs/` to score it and save results (`predictions.csv`, `report.html`, and PNG charts) on your machine:
```bash
docker run --rm -v "${PWD}/input:/app/input" -v "${PWD}/outputs:/app/outputs" yubi-bond-valuation python -m src.main --use-input
```

---

## Architectural Execution Flow

1. **Market Data & Schema Validation (`src/data.py`)**
   - Generates a reproducible multi-regime corporate bond market (`AAA`–`B`, 7 sectors, macro rate shifts, ~34% thinly traded `>20d` bonds) or loads & sanitizes external CSVs.
2. **Strictly Time-Safe Features (`src/features.py`)**
   - Builds causal peer-spread statistics (`trade_date < current_date` only during training; frozen lookup tables for calibration, test, and unseen CSV scoring) plus a positive `illiquidity_score`.
3. **Spread Regression + Mondrian CQR (`src/model.py`)**
   - Trains `HistGradientBoostingRegressor` point and quantile spread models (`bps`).
   - Calibrates separate recency-weighted CQR margins (`half_life_days = 5.0` heuristic) per Mondrian liquidity bucket (`<=5d`, `5–20d`, `>20d`, with pooled fallback) and enforces outward nested bounds.
4. **Deterministic Bond Pricing (`src/bond_math.py`)**
   - Maps `(govt_yield + predicted_spread_bps, coupon_rate, years_to_maturity)` through an exact vectorized discounted cash-flow (DCF) pricer—guaranteeing strictly positive prices and monotonic bound ordering.
5. **Diagnostics & Outputs (`src/evaluate.py`, `src/main.py`)**
   - Compares against a Peer-Average baseline, reports overall & per-bucket conditional coverage, and writes `outputs/predictions.csv`, `outputs/report.html`, `calibration_curve.png`, and `liquidity_uncertainty.png`.

---

## Repository Structure

```text
.
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.lock     # Pinned direct + transitive dependencies
├── input/                # Optional drop-in folder for external evaluation CSVs
├── src/
│   ├── __init__.py
│   ├── bond_math.py      # Vectorized & scalar DCF bond pricing + spread solver
│   ├── data.py           # Synthetic bond market generator + unseen CSV loader
│   ├── features.py       # Causal (no future leakage) peer & liquidity features
│   ├── model.py          # Spread quantile regressors + Mondrian CQR calibration
│   ├── evaluate.py       # Baseline comparison, bucket coverage, plots, report.html
│   └── main.py           # Single CLI entry point
└── tests/
    ├── test_smoke.py
    ├── test_bond_math_and_data.py
    └── test_invariants.py # Positivity, ordering, nesting, zero-leakage, stress tests
```

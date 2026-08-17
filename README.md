# VN-Index Market & Portfolio Analysis — Rebuilt

A cleaned, reproducible rebuild of the supplied VN-Index statistical-analysis project.

## Scope

The rebuild preserves the original project's analytical blocks:

1. VN-Index market performance and risk metrics
2. Macro factors: M2, GDP, CPI, USD/VND
3. USD/VND vs VN-Index correlation, OLS and Granger causality
4. VN-Index ARIMA forecasting
5. SARIMAX/ARIMAX with CPI and USD growth + Logistic Regression probability
6. Hidden Markov Model (HMM) volatility regimes
7. International market comparison
8. VN30 correlation analysis
9. Markowitz optimization with CAPM and historical expected returns
10. Risk Parity optimization
11. Rolling backtests with transaction costs / slippage

## Data included

The supplied dataset archive is copied into `data/raw/`.

- `data/raw/VNINDEX.csv`
- `data/raw/USD_VND.csv`
- `data/raw/DOWJONES.csv`
- `data/raw/Macroeconomics/*.csv`
- `data/raw/VN30/*.csv`
- `data/raw/DJIA/DJIA_30_CSV/*.csv`

The supplied M2 monthly file referenced by the original ARIMAX notebook is **not present in the uploaded dataset archive**. The ARIMAX pipeline therefore treats M2 as optional. The original notebook also referenced external comparison-market files (DSEX, MASI, TASI, WIG20, S&P500) that are not present in the supplied dataset archive; those inputs are optional.

## Important reproducibility notes

The original notebooks were built in Google Colab and contain hard-coded Google Drive paths and package-install cells. This rebuild removes those environment-specific dependencies and uses project-relative paths.

The original notebooks are retained under `notebooks/original/` for traceability. They are not the recommended entry point because they still contain their original Colab paths.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/run_analysis.py
```

Outputs are written to `outputs/`.

## Main modules

```text
src/
├── data/
│   └── loaders.py
├── market/
│   ├── metrics.py
│   ├── macro.py
│   └── comparison.py
├── models/
│   ├── arima.py
│   ├── arimax.py
│   └── hmm_regime.py
├── portfolio/
│   ├── covariance.py
│   ├── expected_returns.py
│   ├── markowitz.py
│   ├── risk_parity.py
│   └── backtest.py
└── visualization/
    └── plots.py
```

## Methodology inherited from the supplied project

- 252 trading-day lookback for covariance / rolling portfolio estimation
- 126 trading-day rebalance interval for portfolio backtests
- Ledoit–Wolf covariance shrinkage
- long-only optimization
- 15% maximum asset weight
- 35% maximum sector weight
- Risk-free annual rate: 3.5%
- Markowitz expected-return variants: CAPM and historical mean
- Risk Parity equal-risk-contribution objective
- HMM with 3 volatility regimes
- ARIMAX/SARIMAX uses CPI and USD growth as exogenous variables

## Validation against the supplied report

Using the supplied `VNINDEX.csv` and `USD_VND.csv`, the rebuilt USD/VND analysis reproduces the report's core figures:
- Pearson correlation ≈ -0.1932
- OLS beta ≈ -1.5645
- R² ≈ 0.0373

The supplied VN30 folder contains exactly 30 constituent CSV files. The supplied VN-Index file contains duplicate dates; the rebuild preserves the raw data for traceability, while time-series forecasting explicitly de-duplicates dates before reindexing.
# Vietnam-Stock-Market-Analysis-Portfolio-Optimization

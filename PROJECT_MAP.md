# Mapping: Original notebooks → rebuilt project

| Original notebook | Rebuilt location |
|---|---|
| `Phan_tich_USDVND_VNINDEX.ipynb` | `src/market/macro.py` + `notebooks/02_macro_usdvnd.ipynb` |
| `ARIMAX_CPI_USDVND.ipynb` | `src/market/macro.py` + `src/models/arimax.py` + `scripts/run_arimax.py` |
| `ARIMA_ForVNINDEX.ipynb` | `src/models/arima.py` + `notebooks/03_arima_arimax.ipynb` |
| `Hidden_Markov_Model_For Market Regime.ipynb` | `src/models/hmm_regime.py` + `scripts/run_hmm.py` |
| `MarketComparison.ipynb` | `src/market/metrics.py` + `src/market/comparison.py` |
| `Heatmap_market_stocks.ipynb` | `src/visualization/plots.py` |
| `Marko - Wirtz model.ipynb` | `src/portfolio/covariance.py`, `expected_returns.py`, `markowitz.py`, `backtest.py` |
| `Risk_Parity.ipynb` | `src/portfolio/risk_parity.py` + `backtest.py` |
| `ARIMA_dowjones.ipynb` | `src/models/arima.py` |
| `ARIMA_dowjones_analysis.ipynb` | `src/models/arima.py` |

The original notebooks are retained unchanged under `notebooks/original/`.

from pathlib import Path
import sys
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.data.loaders import load_vnindex,load_usdvnd,load_vn30,load_dowjones,load_macro
from src.market.metrics import calculate_market_metrics
from src.market.macro import prepare_usdvnd_vnindex,usd_vnd_ols,usd_vnd_correlation
from src.market.comparison import normalize_prices
from src.portfolio.covariance import ledoit_wolf_cov
from src.portfolio.expected_returns import capm_expected_returns,historical_expected_returns
from src.portfolio.markowitz import optimize_max_sharpe
from src.portfolio.risk_parity import optimize_risk_parity,risk_contributions
from src.portfolio.backtest import portfolio_nav,performance
from src.visualization.plots import save_correlation_heatmap

OUT=ROOT/"outputs"; (OUT/"tables").mkdir(parents=True,exist_ok=True); (OUT/"figures").mkdir(parents=True,exist_ok=True)

def main():
    vni=load_vnindex(); usd=load_usdvnd(); vn30=load_vn30()
    vni_unique=vni.drop_duplicates("time",keep="last").copy()
    print(f"VNINDEX: {vni['time'].min().date()} -> {vni['time'].max().date()}, {len(vni):,} rows")
    print(f"VN30 constituents loaded: {vn30['symbol'].nunique()}")

    # Market metrics
    metrics=pd.DataFrame({"VN-Index":calculate_market_metrics(vni)}).T
    metrics.to_csv(OUT/"tables/vnindex_metrics.csv")

    # USD/VND analysis
    fx=prepare_usdvnd_vnindex(vni,usd)
    corr,p=usd_vnd_correlation(fx); ols=usd_vnd_ols(fx)
    print(f"USD/VND vs VN-Index return correlation: {corr:.4f} (p={p:.3e})")
    print(f"OLS beta: {ols.params['ret_usdvnd']:.4f}, R2: {ols.rsquared:.4f}")
    pd.DataFrame({"beta":[ols.params["ret_usdvnd"]],"p_value":[ols.pvalues["ret_usdvnd"]],"r_squared":[ols.rsquared]}).to_csv(OUT/"tables/usdvnd_ols.csv",index=False)

    # VN30 correlation
    price_wide=vn30.pivot(index="time",columns="symbol",values="close").sort_index().ffill().bfill()
    save_correlation_heatmap(price_wide,OUT/"figures/vn30_price_correlation.png","VN30 Price Correlation")
    ret=price_wide.pct_change().dropna()
    save_correlation_heatmap(ret,OUT/"figures/vn30_return_correlation.png","VN30 Return Correlation")

    # Portfolio example: last 252 observations up to 2025-10-31
    window=price_wide.loc[: "2025-10-31"].tail(252)
    cov=ledoit_wolf_cov(window)
    market=vni_unique.set_index("time")["close"].pct_change().rename("market").reindex(window.index).dropna()
    stock_ret=window.pct_change().dropna()
    common=stock_ret.index.intersection(market.index)
    mu_capm=capm_expected_returns(stock_ret.loc[common],market.loc[common])
    mu_hist=historical_expected_returns(window)
    sector_map={t:("Banks" if t in {"ACB","BID","CTG","HDB","MBB","SHB","STB","TCB","TPB","VCB","VIB","VPB"} else
                "Real Estate" if t in {"BCM","PDR","VHM","VIC","VRE"} else
                "Energy" if t in {"GAS","PLX","POW"} else
                "Consumer" if t in {"MSN","SAB","VNM"} else
                "Materials" if t in {"GVR","HPG"} else
                "Financial Services" if t=="SSI" else
                "Technology" if t=="FPT" else
                "Retail" if t=="MWG" else
                "Airlines" if t=="VJC" else "Other") for t in window.columns}
    w_capm=optimize_max_sharpe(mu_capm.reindex(window.columns).fillna(0),cov,sector_map=sector_map)
    w_hist=optimize_max_sharpe(mu_hist.reindex(window.columns).fillna(0),cov,sector_map=sector_map)
    w_rp=optimize_risk_parity(cov,sector_map=sector_map)
    weights=pd.DataFrame({"CAPM":w_capm,"Historical":w_hist,"RiskParity":w_rp})
    weights.to_csv(OUT/"tables/latest_portfolio_weights.csv")
    print("\nTop weights:")
    print(weights.sort_values("CAPM",ascending=False).head(10))

    # Save macro availability
    macro=load_macro()
    print("\nMacro files available:",list(macro))
    print("Done. See outputs/.")

if __name__=="__main__":
    main()

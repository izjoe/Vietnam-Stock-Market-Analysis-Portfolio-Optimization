from pathlib import Path
import sys, pandas as pd, numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data.loaders import load_vn30
from src.portfolio.covariance import ledoit_wolf_cov
from src.portfolio.expected_returns import historical_expected_returns
from src.portfolio.markowitz import optimize_max_sharpe
from src.portfolio.risk_parity import optimize_risk_parity
from src.portfolio.backtest import portfolio_nav,performance

vn30=load_vn30()
prices=vn30.pivot(index="time",columns="symbol",values="close").sort_index().ffill().bfill()
prices=prices.loc["2020-01-01":"2025-12-31"]
sector_map={t:("Banks" if t in {"ACB","BID","CTG","HDB","MBB","SHB","STB","TCB","TPB","VCB","VIB","VPB"} else
"Real Estate" if t in {"BCM","PDR","VHM","VIC","VRE"} else "Energy" if t in {"GAS","PLX","POW"} else
"Consumer" if t in {"MSN","SAB","VNM"} else "Materials" if t in {"GVR","HPG"} else
"Financial Services" if t=="SSI" else "Technology" if t=="FPT" else "Retail" if t=="MWG" else
"Airlines" if t=="VJC" else "Other") for t in prices.columns}

weight_dates={}
for i,date in enumerate(prices.index):
    if i<252 or (i-252)%126!=0: continue
    hist=prices.iloc[i-252:i]
    cov=ledoit_wolf_cov(hist)
    mu=historical_expected_returns(hist)
    w=optimize_max_sharpe(mu,cov,sector_map=sector_map)
    rp=optimize_risk_parity(cov,sector_map=sector_map)
    weight_dates[date]=w
weights=pd.DataFrame(weight_dates).T
rp_weights=pd.DataFrame({d:optimize_risk_parity(ledoit_wolf_cov(prices.iloc[max(0,i-252):i]),sector_map=sector_map) for i,d in enumerate(prices.index) if i>=252 and (i-252)%126==0}).T
nav=portfolio_nav(prices,weights,transaction_cost=.02,slippage=.005)
rp_nav=portfolio_nav(prices,rp_weights,transaction_cost=.02,slippage=0)
res=pd.DataFrame({"Markowitz":nav,"RiskParity":rp_nav})
res.to_csv(ROOT/"outputs/tables/portfolio_nav.csv")
pd.DataFrame({k:performance(v) for k,v in res.items()}).T.to_csv(ROOT/"outputs/tables/portfolio_metrics.csv")
print(pd.DataFrame({k:performance(v) for k,v in res.items()}).T)

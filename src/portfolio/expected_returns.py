import numpy as np
import pandas as pd
import statsmodels.api as sm

def capm_expected_returns(stock_returns, market_returns, risk_free_annual=0.035, periods=252):
    rf_daily=(1+risk_free_annual)**(1/periods)-1
    rows=[]
    m=market_returns.rename("r_mkt").dropna()
    for ticker in stock_returns.columns:
        s=stock_returns[ticker].dropna().rename("r_stock")
        z=pd.concat([s,m],axis=1).dropna()
        if len(z)<20: continue
        fit=sm.OLS(z["r_stock"],sm.add_constant(z["r_mkt"])).fit()
        beta=fit.params["r_mkt"]
        er_daily=rf_daily+beta*(z["r_mkt"].mean()-rf_daily)
        rows.append((ticker,beta,er_daily*periods))
    return pd.DataFrame(rows,columns=["ticker","beta","expected_return"]).set_index("ticker")["expected_return"]

def historical_expected_returns(prices, periods=252):
    r=prices.pct_change().dropna()
    n=len(r)
    if n==0: return pd.Series(index=prices.columns,dtype=float)
    return ((1+r).prod()**(periods/n)-1)

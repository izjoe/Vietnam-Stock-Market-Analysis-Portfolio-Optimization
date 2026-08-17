import numpy as np
import pandas as pd

def portfolio_nav(prices, weights_by_date, transaction_cost=0.0, slippage=0.0):
    prices=prices.sort_index().ffill().bfill()
    returns=prices.pct_change().fillna(0)
    dates=prices.index
    weights=pd.DataFrame(weights_by_date).T if isinstance(weights_by_date,dict) else weights_by_date.copy()
    weights.index=pd.to_datetime(weights.index)
    weights=weights.reindex(dates).ffill().fillna(0)
    weights=weights.reindex(columns=prices.columns).fillna(0)
    nav=pd.Series(index=dates,dtype=float)
    value=1.0
    prev_w=pd.Series(0.0,index=prices.columns)
    for i,date in enumerate(dates):
        w=weights.loc[date]
        if i==0: prev_w=w.copy()
        turnover=(w-prev_w).abs().sum()
        if turnover>0 and i>0:
            value*=max(0,1-transaction_cost*turnover-slippage*turnover)
        value*=1+float((w*returns.loc[date]).sum())
        nav.loc[date]=value
        prev_w=w.copy()
    return nav

def performance(nav):
    r=nav.pct_change().dropna()
    total=nav.iloc[-1]/nav.iloc[0]-1
    years=(nav.index[-1]-nav.index[0]).days/365.25
    cagr=(1+total)**(1/years)-1 if years>0 else np.nan
    dd=nav/nav.cummax()-1
    vol=r.std()*np.sqrt(252)
    sharpe=r.mean()/r.std()*np.sqrt(252) if r.std() else np.nan
    downside=r[r<0].std()
    sortino=r.mean()/downside*np.sqrt(252) if downside else np.nan
    return {"total_return":total,"cagr":cagr,"annualized_volatility":vol,
            "max_drawdown":dd.min(),"sharpe":sharpe,"sortino":sortino,
            "calmar":cagr/abs(dd.min()) if dd.min() else np.nan}

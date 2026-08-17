import numpy as np
import pandas as pd
from scipy.optimize import minimize

def optimize_max_sharpe(mu, cov, max_weight=0.15, sector_map=None, sector_cap=0.35, rf=0.0):
    tickers=list(mu.index)
    mu=mu.reindex(tickers).fillna(0).astype(float)
    cov=cov.reindex(index=tickers,columns=tickers).fillna(0).astype(float)
    n=len(tickers)
    def objective(w):
        vol=np.sqrt(max(w@cov.values@w,1e-18))
        return -(w@mu.values-rf)/vol
    cons=[{"type":"eq","fun":lambda w: w.sum()-1}]
    if sector_map:
        groups={}
        for i,t in enumerate(tickers):
            groups.setdefault(sector_map.get(t,"Other"),[]).append(i)
        for idx in groups.values():
            cons.append({"type":"ineq","fun":lambda w,idx=idx: sector_cap-w[idx].sum()})
    x0=np.repeat(1/n,n)
    bounds=[(0,max_weight)]*n
    res=minimize(objective,x0,bounds=bounds,constraints=cons,method="SLSQP",options={"maxiter":1000,"ftol":1e-10})
    if not res.success:
        w=x0.copy()
    else:
        w=res.x
    w=np.clip(w,0,max_weight)
    w=w/w.sum()
    return pd.Series(w,index=tickers)

def risk_metrics(weights,mu,cov,rf=0.0):
    r=float(weights@mu.reindex(weights.index).fillna(0))
    vol=float(np.sqrt(weights.values@cov.loc[weights.index,weights.index].values@weights.values))
    return {"expected_return":r,"volatility":vol,"sharpe":(r-rf)/vol if vol else np.nan}

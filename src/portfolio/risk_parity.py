import numpy as np
import pandas as pd
from scipy.optimize import minimize

def optimize_risk_parity(cov, max_weight=0.15, sector_map=None, sector_cap=0.35):
    tickers=list(cov.index)
    cov=cov.loc[tickers,tickers].values.astype(float)
    n=len(tickers)
    def obj(w):
        vol=np.sqrt(max(w@cov@w,1e-18))
        rc=w*(cov@w)/vol
        return np.sum((rc-rc.mean())**2)
    cons=[{"type":"eq","fun":lambda w:w.sum()-1}]
    if sector_map:
        groups={}
        for i,t in enumerate(tickers):
            groups.setdefault(sector_map.get(t,"Other"),[]).append(i)
        for idx in groups.values():
            cons.append({"type":"ineq","fun":lambda w,idx=idx: sector_cap-w[idx].sum()})
    x0=np.repeat(1/n,n)
    res=minimize(obj,x0,bounds=[(0,max_weight)]*n,constraints=cons,method="SLSQP",
                 options={"maxiter":2000,"ftol":1e-12})
    w=res.x if res.success else x0
    w=np.clip(w,0,max_weight); w=w/w.sum()
    return pd.Series(w,index=tickers)

def risk_contributions(weights,cov):
    w=weights.values
    sigma=cov.loc[weights.index,weights.index].values
    vol=np.sqrt(w@sigma@w)
    rc=w*(sigma@w)/vol
    return pd.Series(rc,index=weights.index)

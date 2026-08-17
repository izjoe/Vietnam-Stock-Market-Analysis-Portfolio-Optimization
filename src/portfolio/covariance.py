import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

def log_return_matrix(prices):
    return np.log(prices/prices.shift(1)).dropna(how="all")

def ledoit_wolf_cov(prices, annualize=True, periods=252):
    r=log_return_matrix(prices).replace([np.inf,-np.inf],np.nan).fillna(0)
    cov=LedoitWolf().fit(r.values).covariance_
    out=pd.DataFrame(cov,index=r.columns,columns=r.columns)
    return out*periods if annualize else out

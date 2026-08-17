import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr
from statsmodels.tsa.stattools import grangercausalitytests

def prepare_usdvnd_vnindex(vnindex, usdvnd):
    v=vnindex[["time","close"]].rename(columns={"close":"VNINDEX"}).copy()
    u=usdvnd[["time","close"]].rename(columns={"close":"USDVND"}).copy()
    df=v.merge(u,on="time",how="inner").sort_values("time")
    df["ret_usdvnd"]=np.log(df["USDVND"]/df["USDVND"].shift(1))*100
    df["ret_vni"]=np.log(df["VNINDEX"]/df["VNINDEX"].shift(1))*100
    return df.dropna().reset_index(drop=True)

def usd_vnd_ols(df):
    x=sm.add_constant(df["ret_usdvnd"])
    return sm.OLS(df["ret_vni"],x).fit()

def usd_vnd_correlation(df):
    corr,p=pearsonr(df["ret_usdvnd"],df["ret_vni"])
    return corr,p

def usd_vnd_granger(df,maxlag=10):
    return grangercausalitytests(df[["ret_vni","ret_usdvnd"]].dropna(),maxlag=maxlag,verbose=False)

def prepare_monthly_macro(vnindex, gdp=None, cpi=None, usd_monthly=None, m2=None):
    v=vnindex.copy()
    v["time"]=pd.to_datetime(v["time"])
    v=v.set_index("time")["close"].resample("ME").last().rename("VNIndex").to_frame()
    v["Return"]=np.log(v["VNIndex"]/v["VNIndex"].shift(1))
    v["Target"]=(v["Return"]>0).astype(int)
    pieces=[v]
    if gdp is not None:
        g=gdp.copy()
        def qdate(row):
            try:
                month={"Q1":3,"Q2":6,"Q3":9,"Q4":12}[row["Quarter"]]
                return pd.Timestamp(int(row["Year"]),month,1)+pd.offsets.MonthEnd(0)
            except Exception:return pd.NaT
        g["Date"]=g.apply(qdate,axis=1)
        g=g.dropna(subset=["Date"]).set_index("Date")["GDP_Growth_YoY"].resample("ME").interpolate().rename("GDP_Growth")
        pieces.append(g)
    if cpi is not None:
        c=cpi.copy(); c["Date"]=pd.to_datetime(c["Month"],errors="coerce")
        c=c.dropna(subset=["Date"]).set_index("Date")["Inflation_yoy_%"].resample("ME").last().rename("CPI")
        pieces.append(c)
    if usd_monthly is not None:
        u=usd_monthly.copy(); u["Date"]=pd.to_datetime(u["Month"],errors="coerce")
        u=u.dropna(subset=["Date"]).set_index("Date")["USD_VND_ExchangeRate"].resample("ME").last().rename("USDVND")
        pieces.append(u)
    if m2 is not None:
        m=m2.copy(); m["Date"]=pd.to_datetime(m["Month"],errors="coerce")
        m=m.dropna(subset=["Date"]).set_index("Date")
        if "MoM_%" in m: s=m["MoM_%"].resample("ME").last()
        elif "M2_VND_billion" in m: s=m["M2_VND_billion"].resample("ME").last().pct_change()*100
        else: s=None
        if s is not None: pieces.append(s.rename("M2_Growth"))
    out=pd.concat(pieces,axis=1).sort_index()
    out=out.loc["2020-01-01":"2025-10-31"].ffill().bfill().fillna(0)
    if "USDVND" in out:
        out["USD_Growth"]=np.log(out["USDVND"]/out["USDVND"].shift(1)).fillna(0)
    return out

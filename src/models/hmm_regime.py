import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

def make_volatility_features(vnindex):
    x=vnindex.copy()
    x["time"]=pd.to_datetime(x["time"],errors="coerce")
    x=x.sort_values("time")
    x["return"]=np.log(x["close"]/x["close"].shift(1))
    x["vol20"]=x["return"].rolling(20).std()
    x["vol60"]=x["return"].rolling(60).std()
    x["parkinson"]=(1/(4*np.log(2)))*(np.log(x["high"]/x["low"]))**2
    return x.dropna(subset=["vol20","vol60","parkinson"]).reset_index(drop=True)

def fit_hmm_regimes(vnindex, start_year=2010, end_year=2025, n_states=3):
    from hmmlearn.hmm import GaussianHMM
    x=make_volatility_features(vnindex)
    x=x[(x["time"].dt.year>=start_year)&(x["time"].dt.year<=end_year)].reset_index(drop=True)
    features=["vol20","vol60","parkinson"]
    scaler=StandardScaler()
    X=scaler.fit_transform(x[features])
    model=GaussianHMM(n_components=n_states,covariance_type="full",n_iter=500,random_state=42)
    model.fit(X)
    x["state"]=model.predict(X)
    means=x.groupby("state")["vol20"].mean().sort_values()
    labels={state:label for state,label in zip(means.index,["low_vol","medium_vol","high_vol"])}
    x["regime"]=x["state"].map(labels)
    loglik=model.score(X)
    k=n_states*(n_states-1)+(n_states-1)+n_states*len(features)+n_states*(len(features)*(len(features)+1)/2)
    aic=2*k-2*loglik
    bic=np.log(len(X))*k-2*loglik
    expected=x["state"].map(x.groupby("state")["vol20"].mean())
    rmse=np.sqrt(mean_squared_error(x["vol20"],expected))
    return model,scaler,x,{"loglik":loglik,"aic":aic,"bic":bic,"rmse_vol20":rmse,"state_means":means}

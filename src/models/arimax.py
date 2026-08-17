import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from statsmodels.tsa.statespace.sarimax import SARIMAX

def extrapolate_series(series, steps=6, lookback=24):
    y=np.asarray(series.dropna().values[-lookback:],dtype=float)
    X=np.arange(len(y)).reshape(-1,1)
    model=LinearRegression().fit(X,y)
    return model.predict(np.arange(len(y),len(y)+steps).reshape(-1,1))

def fit_sarimax_forecast(df, target="Return", exog_cols=("CPI","USD_Growth"), steps=6,
                         order=(1,0,0), forecast_log_price=False):
    work=df.copy().dropna(subset=[target,*exog_cols])
    future_idx=pd.date_range(work.index[-1]+pd.offsets.MonthEnd(1),periods=steps,freq="ME")
    future_exog=pd.DataFrame(index=future_idx)
    for col in exog_cols:
        future_exog[col]=extrapolate_series(work[col],steps)
    endog=np.log(work["VNIndex"]) if forecast_log_price else work[target]
    model=SARIMAX(endog,exog=work[list(exog_cols)],order=order,trend="c")
    result=model.fit(disp=False)
    fc=result.get_forecast(steps=steps,exog=future_exog)
    pred=fc.predicted_mean
    if forecast_log_price: pred=np.exp(pred)
    return result,pred,future_exog

def train_direction_classifier(df, fitted_return, future_exog):
    cols=["CPI","USD_Growth"]
    X=df[cols].copy()
    X["Pred_Return"]=pd.Series(fitted_return,index=df.index)
    y=df["Target"].astype(int)
    model=LogisticRegression(random_state=42,max_iter=1000).fit(X,y)
    xf=future_exog.copy()
    xf["Pred_Return"]=np.asarray(fitted_return)[-1] if len(fitted_return)==0 else np.asarray(future_exog.get("Pred_Return",np.zeros(len(xf))))
    return model

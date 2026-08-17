import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA

def prepare_price_series(df, date_col="time", price_col="close"):
    x=df[[date_col,price_col]].copy()
    x[date_col]=pd.to_datetime(x[date_col],errors="coerce")
    x[price_col]=pd.to_numeric(x[price_col],errors="coerce")
    x=x.dropna().sort_values(date_col).drop_duplicates(subset=[date_col], keep="last").set_index(date_col)[price_col]
    return x.asfreq("B").ffill()

def adf_test(series):
    stat,p,*_,crit=adfuller(series.dropna())
    return {"statistic":stat,"p_value":p,"critical_values":crit}

def fit_arima(series, order=(1,1,0)):
    return ARIMA(series,order=order).fit()

def auto_order(series, max_p=5, max_q=5):
    try:
        import pmdarima as pm
        model=pm.auto_arima(series,start_p=0,start_q=0,max_p=max_p,max_q=max_q,d=1,seasonal=False,
                             trace=False,error_action="ignore",suppress_warnings=True,information_criterion="aic")
        return model.order
    except Exception:
        return (1,1,0)

def forecast_price(series, order=None, steps=30):
    order=order or auto_order(np.log(series))
    model=ARIMA(np.log(series),order=order).fit()
    fc=model.get_forecast(steps=steps)
    mean=np.exp(fc.predicted_mean)
    ci=np.exp(fc.conf_int())
    return mean,ci,model

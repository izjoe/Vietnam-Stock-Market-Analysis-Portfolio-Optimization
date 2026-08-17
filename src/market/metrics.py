import numpy as np
import pandas as pd

def log_returns(price):
    return np.log(price / price.shift(1)).dropna()

def max_drawdown_from_log_returns(r):
    wealth=np.exp(r.cumsum())
    peak=wealth.cummax()
    return ((wealth-peak)/peak).min()

def calculate_market_metrics(df, start_year=2020, end_year=2025, date_col="time", price_col="close"):
    data=df.copy()
    data[date_col]=pd.to_datetime(data[date_col], errors="coerce")
    data[price_col]=pd.to_numeric(data[price_col], errors="coerce")
    data=data.dropna(subset=[date_col,price_col]).sort_values(date_col)
    data=data[(data[date_col].dt.year>=start_year)&(data[date_col].dt.year<=end_year)]
    r=np.log(data[price_col]/data[price_col].shift(1)).dropna()
    dates=data.loc[r.index,date_col]
    total_return=np.exp(r.sum())-1
    years=max((dates.iloc[-1]-dates.iloc[0]).days/365.25,1e-12)
    cagr=(1+total_return)**(1/years)-1
    dd=max_drawdown_from_log_returns(r)
    daily_vol=r.std()
    daily_sharpe=r.mean()/daily_vol if daily_vol else np.nan
    downside=r[r<0].std()
    daily_sortino=r.mean()/downside if downside else np.nan
    monthly=data.set_index(date_col)[price_col].resample("ME").last().pipe(log_returns)
    yearly=data.set_index(date_col)[price_col].resample("YE").last().pipe(log_returns)
    return {
        "total_return":total_return,"cagr":cagr,"max_drawdown":dd,
        "calmar_ratio":cagr/abs(dd) if dd else np.nan,
        "daily_mean":r.mean(),"daily_vol":daily_vol,
        "daily_sharpe":daily_sharpe,"daily_sortino":daily_sortino,
        "daily_skew":r.skew(),"daily_kurt":r.kurt(),
        "best_day":r.max(),"worst_day":r.min(),
        "monthly_mean":monthly.mean(),"monthly_vol":monthly.std(),
        "monthly_sharpe":monthly.mean()/monthly.std() if monthly.std() else np.nan,
        "monthly_sortino":monthly.mean()/monthly[monthly<0].std() if monthly[monthly<0].std() else np.nan,
        "best_month":monthly.max(),"worst_month":monthly.min(),
        "avg_up_month":monthly[monthly>0].mean(),"avg_down_month":monthly[monthly<0].mean(),
        "yearly_mean":yearly.mean(),"yearly_vol":yearly.std(),
        "yearly_sharpe":yearly.mean()/yearly.std() if yearly.std() else np.nan,
        "yearly_sortino":yearly.mean()/yearly[yearly<0].std() if yearly[yearly<0].std() else np.nan,
        "best_year":yearly.max(),"worst_year":yearly.min(),
        "win_year_perc":(yearly>0).mean(),
        "twelve_month_win_perc":(monthly.rolling(12).sum()>0).mean()
    }

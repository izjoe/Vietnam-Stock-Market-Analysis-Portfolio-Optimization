from .metrics import calculate_market_metrics
import pandas as pd

def compare_markets(named_frames, start_year=2020, end_year=2025):
    rows={}
    for name,df in named_frames.items():
        rows[name]=calculate_market_metrics(df,start_year,end_year)
    return pd.DataFrame(rows).T

def normalize_prices(named_frames, start="2020-01-01", end="2025-12-31"):
    out={}
    for name,df in named_frames.items():
        x=df.copy()
        date_col="time" if "time" in x else "date"
        x[date_col]=pd.to_datetime(x[date_col],errors="coerce")
        x=x.dropna(subset=[date_col,"close"]).sort_values(date_col).set_index(date_col)["close"]
        x=x.loc[start:end]
        if len(x): out[name]=x/x.iloc[0]*100
    return pd.DataFrame(out)

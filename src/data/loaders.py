from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "raw"

def parse_numeric(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    s = series.astype(str).str.replace(",", "", regex=False).str.strip()
    s = s.str.replace("%", "", regex=False)
    return pd.to_numeric(s, errors="coerce")

def load_vnindex(path=RAW / "VNINDEX.csv"):
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    for c in ["open","high","low","close","volume"]:
        if c in df:
            df[c] = parse_numeric(df[c])
    return df.dropna(subset=["time","close"]).sort_values("time").reset_index(drop=True)

def load_usdvnd(path=RAW / "USD_VND.csv"):
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    for c in ["open","high","low","close","volume"]:
        if c in df:
            df[c] = parse_numeric(df[c])
    return df.dropna(subset=["time","close"]).sort_values("time").reset_index(drop=True)

def load_stock(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    date_col = next(c for c in df.columns if c in {"time","date","ngày"})
    df = df.rename(columns={date_col:"time"})
    df["time"] = pd.to_datetime(df["time"], errors="coerce", dayfirst=False)
    if "close" not in df:
        raise ValueError(f"No close column in {path}")
    df["close"] = parse_numeric(df["close"])
    df["symbol"] = df.get("symbol", Path(path).stem.upper())
    return df.dropna(subset=["time","close"])[["time","close","symbol"]].sort_values("time")

def load_vn30(folder=RAW/"VN30"):
    frames=[]
    for path in sorted(Path(folder).glob("*.csv")):
        frames.append(load_stock(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["time","close","symbol"])

def load_dowjones(path=RAW/"DOWJONES.csv"):
    df=pd.read_csv(path)
    df["date"]=pd.to_datetime(df["Ngày"], dayfirst=True, errors="coerce")
    df["close"]=parse_numeric(df["Lần cuối"])
    return df.dropna(subset=["date","close"]).sort_values("date")[["date","close"]]

def load_macro():
    out={}
    gdp=RAW/"Macroeconomics/gdpgrowth.csv"
    cpi=RAW/"Macroeconomics/Inflation.csv"
    usd=RAW/"Macroeconomics/USD_VND_ExchangeRate_2020_2025.csv"
    if gdp.exists(): out["gdp"]=pd.read_csv(gdp)
    if cpi.exists(): out["cpi"]=pd.read_csv(cpi)
    if usd.exists(): out["usd_monthly"]=pd.read_csv(usd)
    return out

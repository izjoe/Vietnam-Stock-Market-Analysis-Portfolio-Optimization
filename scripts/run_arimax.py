from pathlib import Path
import sys, pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data.loaders import load_vnindex,load_macro
from src.market.macro import prepare_monthly_macro
from src.models.arimax import fit_sarimax_forecast

macro=load_macro()
df=prepare_monthly_macro(load_vnindex(),macro.get("gdp"),macro.get("cpi"),macro.get("usd_monthly"))
if not {"CPI","USD_Growth"}.issubset(df.columns):
    raise RuntimeError("CPI/USD_Growth are required for ARIMAX.")
result,pred,future_exog=fit_sarimax_forecast(df,target="Return",exog_cols=("CPI","USD_Growth"),steps=6,order=(1,0,0))
out=pd.DataFrame({"Forecast_Return":pred.values},index=future_exog.index)
out.to_csv(ROOT/"outputs/tables/arimax_forecast.csv")
print(out)

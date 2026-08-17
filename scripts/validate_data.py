from pathlib import Path
import sys, pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data.loaders import load_vnindex,load_usdvnd,load_vn30,load_dowjones
for name,fn in [("VNINDEX",load_vnindex),("USD/VND",load_usdvnd),("VN30",load_vn30),("DJIA",load_dowjones)]:
    df=fn()
    print(f"{name}: shape={df.shape}")
    print(df.head(2))

from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data.loaders import load_vnindex
from src.models.hmm_regime import fit_hmm_regimes

model,scaler,df,metrics=fit_hmm_regimes(load_vnindex())
print(metrics)
df.to_csv(ROOT/"outputs/tables/hmm_regimes.csv",index=False)

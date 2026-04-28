import sys
sys.path.insert(0, "src")
from datasets_ import load_xpia_df, xpia_train_val_indices
df = load_xpia_df()
idx = xpia_train_val_indices(df)
print("full df rows", len(df))
print({k: len(v) for k, v in idx.items()})

import os
os.environ["XPIA_LIMIT_MAL"] = "1000"
os.environ["XPIA_LIMIT_BEN"] = "600"
# need to reload to re-read env
import importlib, datasets_
importlib.reload(datasets_)
df2 = datasets_.load_xpia_df()
idx2 = datasets_.xpia_train_val_indices(df2)
print("limited df rows", len(df2), "mal/ben", int(df2["y_is_malicious"].sum()), len(df2) - int(df2["y_is_malicious"].sum()))
print({k: len(v) for k, v in idx2.items()})

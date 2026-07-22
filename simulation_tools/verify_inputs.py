import torch
import pandas as pd
import numpy as np

df = pd.read_parquet("/home/guojing/GitRepo/EgoVLA_Release/data/ha_dataset/egodex_overfit/EgoDex_Image_0_0000.parquet")
# print out if there are any infinites or nans in the raw data
for col in df.columns:
    if "hand_pose" in col or "mano_parameters" in col:
        has_nan = df[col].apply(lambda x: np.isnan(x).any() if isinstance(x, (np.ndarray, list)) else pd.isna(x)).any()
        has_inf = df[col].apply(lambda x: np.isinf(x).any() if isinstance(x, (np.ndarray, list)) else False).any()
        if has_nan or has_inf:
            print(f"{col} has NaN: {has_nan}, has Inf: {has_inf}")


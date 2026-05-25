import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import qmc
from sklearn.preprocessing import StandardScaler, normalize
from numpy.random import default_rng
from scipy.stats import qmc

# ========= Parameter =========
in_path  = "./PU_data/dataset_12D.xlsx"
sample_num = 12
LHS_SEED = 2576

out_dir  = f"./PU_initial_data"
os.makedirs(out_dir, exist_ok=True)

# ========= Function =========
def nearest_index(x, X):
    d2 = np.sum((X - x) ** 2, axis=1)
    return int(np.argmin(d2))

def fps_next(rem_idx, sel_idx, X):
    if len(sel_idx) == 0:
        mean = X.mean(axis=0, keepdims=True)
        d2 = np.sum((X[rem_idx] - mean) ** 2, axis=1)
        return rem_idx[int(np.argmax(d2))]
    dists = []
    for r in rem_idx:
        d2_min = np.min(np.sum((X[r] - X[sel_idx]) ** 2, axis=1))
        dists.append(d2_min)
    return rem_idx[int(np.argmax(dists))]

# ========= Main code =========
df = pd.read_excel(in_path)
df_valid = df.dropna()

Y_cols = ["Strain at Break (%)", "Stress at Break (MPa)", "Strain at Break Error", "Stress at Break Error"]
X_cols = df.drop(columns=Y_cols)
X_raw = np.vstack(X_cols.values)
N, D = X_raw.shape
assert D == 12

X_metric  = normalize(X_raw, norm="l2")

rng = default_rng(LHS_SEED)
sampler = qmc.LatinHypercube(d=D, seed=LHS_SEED)
lhs_unit = sampler.random(sample_num)

mins = X_metric.min(axis=0)
maxs = X_metric.max(axis=0)
lhs_points = lhs_unit * (maxs - mins) + mins  # (k, D)

selected_indices = []
for lp in lhs_points:
    idx = nearest_index(lp, X_metric)
    selected_indices.append(idx)

selected_indices = list(dict.fromkeys(selected_indices))

while len(selected_indices) < sample_num:
    remain = [i for i in range(N) if i not in selected_indices]
    if not remain:
        break
    nxt = fps_next(remain, selected_indices, X_metric)
    selected_indices.append(nxt)

sample_df = df_valid.iloc[selected_indices].reset_index(drop=True)
sample_df.to_excel(os.path.join(out_dir, "LHS.xlsx"), index=False)

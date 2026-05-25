import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.cluster import KMeans

# ========= Parameter =========
in_path      = "./PU_data/dataset_12D.xlsx"
sample_num = 12
SEED = 2576
out_dir      = f"./PU_initial_data"
os.makedirs(out_dir, exist_ok=True)

# ========= Function =========

def allocate_counts_per_group(keys, k_total: int):
    keys = np.array(keys)
    uniq, counts = np.unique(keys, return_counts=True, axis=0)
    weights = counts / counts.sum()
    alloc = np.floor(weights * k_total).astype(int)
    remainder = k_total - alloc.sum()
    fracs = (weights * k_total) - np.floor(weights * k_total)
    order = np.argsort(-fracs)
    for idx in order[:remainder]:
        alloc[idx] += 1
    return {tuple(k): int(a) for k, a in zip(uniq, alloc)}

def fps_indices(X: np.ndarray, k: int, seed: int = 0):
    n = X.shape[0]
    if k >= n:
        return list(range(n))

    mean = X.mean(axis=0, keepdims=True)
    mean = normalize(mean, norm="l2")
    dmin = 1.0 - (X @ mean.T).ravel()
    
    # i0 = int(np.argmax(dmin))
    rng = np.random.default_rng(seed)
    i0 = rng.integers(0, n)
    selected = [i0]
    
    dmin = 1.0 - (X @ X[i0].reshape(-1,1)).ravel()

    for _ in range(1, k):
        idx_next = int(np.argmax(dmin))
        selected.append(idx_next)
        new_d = 1.0 - (X @ X[idx_next].reshape(-1,1)).ravel()
        dmin = np.minimum(dmin, new_d)
    return selected

# ========= Main code =========
df = pd.read_excel(in_path)
df_valid = df.dropna()

Y_cols = ["Strain at Break (%)", "Stress at Break (MPa)", "Strain at Break Error", "Stress at Break Error"]
X_cols = df_valid.drop(columns=Y_cols)
X_raw = np.vstack(X_cols.values)

X_metric = normalize(X_raw, norm="l2")

selected_idx = []

keys = list(zip(df_valid["M_value"].astype(int).tolist(), df_valid["K_value"].astype(int).tolist()))
alloc = allocate_counts_per_group(keys, sample_num)

for grp, kgrp in alloc.items():
    mask = (df_valid["M_value"].astype(int) == grp[0]) & (df_valid["K_value"].astype(int) == grp[1])
    Xi = X_metric[mask.values]
    idx_local = np.where(mask.values)[0]
    
    if kgrp <= 0 or Xi.shape[0] == 0:
        continue
    picks_local = fps_indices(Xi, kgrp, seed=i)
    selected_idx.extend(idx_local[picks_local].tolist())
    

df_sel = df_valid.iloc[selected_idx].copy().reset_index(drop=True)
df_sel.to_excel(os.path.join(out_dir, "maximin.xlsx"), index=False)
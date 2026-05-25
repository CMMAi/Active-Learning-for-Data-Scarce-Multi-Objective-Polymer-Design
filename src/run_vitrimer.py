import os
os.environ['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'

import pandas as pd
import numpy as np
import torch
import random
import matplotlib.pyplot as plt
from paretoset import paretoset

from botorch import fit_gpytorch_mll
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.models.transforms.outcome import Standardize
from botorch.utils.transforms import normalize
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.optim.optimize import optimize_acqf_discrete
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated

# ======================
# Reproducibility
# ======================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

tkwargs = {
    "dtype": torch.float64,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}
print("tkwargs:", tkwargs)

# ======================
# User config
# ======================
BATCH_SIZE = 4
MC_SAMPLES = 1024

FACTOR_COLS_4D = ["acid_1", "acid_2", "acid_3", "acid_4"]

KEY_COLS = ["acid_1", "acid_2", "acid_3", "acid_4"]

OBJ_COLS = ["Young's Modulus", "SRT"]


# ======================
# Helpers
# ======================
def require_cols(df: pd.DataFrame, cols, name="df"):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"[{name}] Missing columns: {missing}")

def initialize_model(train_x, train_obj, bounds):
    train_x_n = normalize(train_x, bounds)
    models = []
    for i in range(train_obj.shape[-1]):
        y = train_obj[..., i:i+1]
        models.append(SingleTaskGP(train_x_n, y, outcome_transform=Standardize(m=1)))
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    return mll, model

def optimize_qnehvi_botorch(model, bounds, train_x, train_obj, sampler, ref_point, factor_tensor):
    train_x_n = normalize(train_x, bounds)
    factor_n = normalize(factor_tensor, bounds)

    acq = qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=ref_point.tolist(),
        X_baseline=train_x_n,
        sampler=sampler,
        prune_baseline=True,
        objective=IdentityMCMultiOutputObjective(outcomes=list(range(train_obj.shape[-1]))),
    )

    candidates, _ = optimize_acqf_discrete(
        acq_function=acq,
        q=BATCH_SIZE,
        choices=factor_n
    )
    return candidates

def match_candidates_to_choice_indices(candidates: torch.Tensor, choices: torch.Tensor, tol: float = 1e-8):
    idx_list = []
    for i in range(candidates.shape[0]):
        diff = torch.abs(choices - candidates[i].unsqueeze(0))
        dist = diff.max(dim=1).values
        j = torch.argmin(dist).item()
        if dist[j].item() > tol:
            print(f"[WARN] candidate {i} matched with dist={dist[j].item():.3e} > tol={tol}")
        idx_list.append(j)
    return idx_list

def get_new_df(selected_rows_df: pd.DataFrame, model_qnehvi, bounds, factor_cols, obj_cols):
    x = torch.tensor(selected_rows_df[factor_cols].astype(float).values, **tkwargs)
    x_n = normalize(x, bounds)

    with torch.no_grad():
        post = model_qnehvi.posterior(x_n)
        mean_trans = post.mean.detach().cpu().numpy()              
        std_trans  = post.variance.sqrt().detach().cpu().numpy() 

    mean_orig = restore_values(mean_trans, obj_cols)
    std_orig = restore_uncertainty(mean_trans, std_trans, obj_cols)

    out = selected_rows_df[KEY_COLS].copy()
    out[obj_cols] = mean_orig
    out[[f"{c}_std" for c in obj_cols]] = std_orig
    
    return out

def restore_values(data_array, obj_cols):
    restored = np.array(data_array, copy=True)
    if "SRT" in obj_cols:
        srt_idx = obj_cols.index("SRT")
        restored[:, srt_idx] = 10 ** (-restored[:, srt_idx])
    return restored

def restore_uncertainty(mean_array, std_array, obj_cols):
    restored_std = np.array(std_array, copy=True)
    if "SRT" in obj_cols:
        srt_idx = obj_cols.index("SRT")
        srt_mean_orig = 10 ** (-mean_array[:, srt_idx])
        restored_std[:, srt_idx] = std_array[:, srt_idx] * srt_mean_orig * np.log(10)
    return restored_std


# ======================
# Main
# ======================
def main():
    result_dir = "./vitrimer_results"
    os.makedirs(result_dir, exist_ok=True)

    FULL_PATH = "./data/design_space.xlsx"
    INIT_PATH = "./data/initial_candidate.xlsx"

    # ---- Load full data ----
    data = pd.read_excel(FULL_PATH)
    require_cols(data, FACTOR_COLS_4D, "data")

    # ---- Load initial data ----
    initial_data = pd.read_excel(INIT_PATH).dropna().copy()
    require_cols(initial_data, FACTOR_COLS_4D , "initial_data")
    # ---- Transform SRT ----
    initial_data["SRT"] = -np.log10(initial_data["SRT"].astype(float))

    # ---- Bounds from full data features (4D only) ----
    X_all = data[FACTOR_COLS_4D].astype(float).values
    lb = X_all.min(axis=0)
    ub = X_all.max(axis=0)
    same = (ub - lb) < 1e-12
    ub[same] = lb[same] + 1.0
    bounds = torch.tensor(np.vstack([lb, ub]), **tkwargs)

    train_data = initial_data.copy()
    # ---- Build candidate pool by key (robust) ----
    merged_df = data.merge(
        train_data[KEY_COLS].drop_duplicates(),
        on=KEY_COLS,
        how="left",
        indicator=True
    )
    factor = merged_df[merged_df["_merge"] == "left_only"].copy().reset_index(drop=True)
    factor = factor.drop(columns=["_merge"])
    factor_tensor = torch.tensor(factor[FACTOR_COLS_4D].astype(float).values, **tkwargs)

    # ---- Train GP ----
    train_x = torch.tensor(train_data[FACTOR_COLS_4D].astype(float).values, **tkwargs)
    train_obj = torch.tensor(train_data[OBJ_COLS].astype(float).values, **tkwargs)

    mll, model = initialize_model(train_x, train_obj, bounds)
    fit_gpytorch_mll(mll)
    model.train()

    ref_point = train_obj.mean(dim=0) + train_obj.std(dim=0) * torch.tensor([-0.5, -0.5], **tkwargs)
    q_sampler = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]))
    candidates_n = optimize_qnehvi_botorch(
        model=model,
        bounds=bounds,
        train_x=train_x,
        train_obj=train_obj,
        sampler=q_sampler,
        ref_point=ref_point,
        factor_tensor=factor_tensor,
    )

    # Map candidates back to factor indices
    factor_n = normalize(factor_tensor, bounds)
    idxs = match_candidates_to_choice_indices(candidates_n, factor_n, tol=1e-8)

    selected = factor.iloc[idxs].copy()

    # Prediction table (key + pred mean/std)
    new_df = get_new_df(selected[FACTOR_COLS_4D], model, bounds, FACTOR_COLS_4D, OBJ_COLS)

    selected = selected.merge(new_df, on=KEY_COLS, how="left", suffixes=("", "_pred"))
    print(selected)
    selected.to_csv(f"{result_dir}/next_batch.csv", index=False)

if __name__ == "__main__":
    main()

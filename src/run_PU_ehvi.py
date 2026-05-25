import os
os.environ['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'

import time
import warnings
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from paretoset import paretoset

from botorch import fit_gpytorch_mll
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.models.transforms.outcome import Standardize
from botorch.utils.transforms import normalize, unnormalize
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
tkwargs = {
    "dtype": torch.double,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

print("tkwargs:", tkwargs)

# ===== User config =====
BATCH_SIZE = 4
NUM_RESTARTS = 20
RAW_SAMPLES = 2048
MC_SAMPLES = 2048

ITER_NUM = 5

# 12D feature columns (assumed to exist in input dataset)
FEAT_COLS_12D = [f"D{i}" for i in range(1, 7)] + [f"I{i}" for i in range(1, 5)] + ["M_value", "K_value"]

# objective columns
OBJ_COLS = ["Strain at Break (%)", "Stress at Break (MPa)"]


# =========================
# Utilities
# =========================
def ensure_row_id(df: pd.DataFrame, name="df") -> pd.DataFrame:
    """Ensure df has a stable row_id."""
    if "row_id" not in df.columns:
        df = df.copy()
        df["row_id"] = np.arange(len(df), dtype=int)
    # force int
    df["row_id"] = df["row_id"].astype(int)
    return df


def require_columns(df: pd.DataFrame, cols, name="df"):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"[{name}] Missing columns: {missing}")


def map_initial_row_ids_by_12d(data: pd.DataFrame, initial: pd.DataFrame, feat_cols, decimals=6) -> pd.DataFrame:
    if "row_id" in initial.columns:
        return initial

    data_key = data[feat_cols].round(decimals).copy()
    data_key["row_id"] = data["row_id"].values

    init_key = initial[feat_cols].round(decimals).copy()
    init_key["_init_idx"] = np.arange(len(initial), dtype=int)

    merged = init_key.merge(data_key, on=feat_cols, how="left")
    if merged["row_id"].isna().any():
        bad = merged[merged["row_id"].isna()]
        raise ValueError(
            "Some initial rows could not be mapped back to data by 12D features.\n"
        )

    initial2 = initial.copy()
    row_id_by_init_idx = merged.sort_values("_init_idx")["row_id"].astype(int).values
    initial2["row_id"] = row_id_by_init_idx
    return initial2


def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mse = np.mean((y_true - y_pred) ** 2, axis=0)
    rmse = np.sqrt(mse)

    y_range = np.max(y_true, axis=0) - np.min(y_true, axis=0)
    y_range[y_range == 0] = 1.0
    nrmse = rmse / y_range

    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=0)
    ss_tot[ss_tot == 0] = 1.0
    r2 = 1.0 - (ss_res / ss_tot)

    return rmse, nrmse, r2


def get_hypervolume_step(pareto_set_sorted_xy: np.ndarray) -> float:
    pareto_set = pareto_set_sorted_xy
    if len(pareto_set) == 0:
        return 0.0
    volume = 0.0
    for i in range(len(pareto_set)):
        if i == 0:
            volume += pareto_set[i][0] * pareto_set[i][1]
        else:
            volume += (pareto_set[i][0] - pareto_set[i-1][0]) * pareto_set[i][1]
    return float(volume)


def plot_pareto_step(pareto_arr, base_x, base_y, color, label=None):
    n = pareto_arr.shape[0]
    if n == 0:
        return
    if n == 1:
        x0, y0 = pareto_arr[0, 0], pareto_arr[0, 1]
        plt.plot((base_x, x0), (y0, y0), color=color, label=label)
        plt.plot((x0, x0), (y0, base_y), color=color)
        return

    for k in range(n):
        xk, yk = pareto_arr[k, 0], pareto_arr[k, 1]
        if k == 0:
            plt.plot((base_x, xk), (yk, yk), color=color, label=label)
        else:
            x_prev = pareto_arr[k-1, 0]
            plt.plot((x_prev, xk), (yk, yk), color=color)

        if k < n - 1:
            y_next = pareto_arr[k + 1, 1]
        else:
            y_next = base_y
        plt.plot((xk, xk), (yk, y_next), color=color)


# =========================
# BoTorch model + acquisition
# =========================
def initialize_model(train_x, train_obj, bounds):
    """
    train_x: (N,d) in ORIGINAL space; will be normalized inside
    bounds: (2,d)
    """
    train_x_n = normalize(train_x, bounds)
    models = []
    for i in range(train_obj.shape[-1]):
        train_y = train_obj[..., i:i+1]
        models.append(SingleTaskGP(train_x_n, train_y, outcome_transform=Standardize(m=1)))
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    return mll, model


def optimize_qnehvi_discrete_greedy(
    model,
    bounds,
    train_x,
    train_obj,
    sampler,
    ref_point,
    factor_tensor,
):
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

    pending = factor_n.clone()
    pending_ids = torch.arange(pending.shape[0], device=tkwargs["device"])

    candidates = torch.empty((0, factor_tensor.shape[1]), **tkwargs)
    chosen_local_ids = []

    for i in range(BATCH_SIZE):
        if pending.shape[0] == 0:
            break

        if i == 0:
            temp_batches = pending.unsqueeze(1)  # (M,1,d)
        else:
            temp_batches = torch.cat(
                [
                    candidates.unsqueeze(0).expand(pending.shape[0], -1, -1),  # (M,i,d)
                    pending.unsqueeze(1),                                       # (M,1,d)
                ],
                dim=1
            )  # (M,i+1,d)

        with torch.no_grad():
            acq_vals = acq(temp_batches)  # (M,)

        best_idx = torch.argmax(acq_vals)
        best_candidate = pending[best_idx].unsqueeze(0)

        candidates = torch.cat([candidates, best_candidate], dim=0)
        chosen_local_ids.append(int(pending_ids[best_idx].item()))

        mask = torch.ones(pending.shape[0], dtype=torch.bool, device=tkwargs["device"])
        mask[best_idx] = False
        pending = pending[mask]
        pending_ids = pending_ids[mask]

    return candidates, chosen_local_ids


def get_ehvi_values(model, ref_point, train_x, train_obj, candidates_norm, bounds):
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]))
    train_x_n = normalize(train_x, bounds)

    acq = qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=ref_point.tolist() if isinstance(ref_point, torch.Tensor) else list(ref_point),
        X_baseline=train_x_n,
        sampler=sampler,
        prune_baseline=True,
        objective=IdentityMCMultiOutputObjective(outcomes=list(range(train_obj.shape[-1]))),
    )

    vals = []
    with torch.no_grad():
        for i in range(candidates_norm.shape[0]):
            v = acq(candidates_norm[i].view(1, 1, -1))  # shape (1,)
            vals.append(float(v.item()))
    return vals


def predict_mean_std(model, x_unnorm, bounds):
    x_n = normalize(x_unnorm, bounds)
    means = []
    stds = []
    with torch.no_grad():
        for m in model.models:
            post = m.posterior(x_n)
            mu = post.mean.detach().cpu().numpy().reshape(-1)
            var = post.variance.detach().cpu().numpy().reshape(-1)
            means.append(mu)
            stds.append(np.sqrt(var))
    mean = np.stack(means, axis=1)
    std = np.stack(stds, axis=1)
    return mean, std


# =========================
# Main loop
# =========================
def main():
    al_list = ["maximin", "LHS"]
    DATA_PATH = "./PU_data/dataset_12D.xlsx"
    for al_value in al_list:
        RESULT_DIR = f'./PU_initial_data/ehvi_{al_value}'
        INITIAL_PATH = f"./PU_initial_data/{al_value}.xlsx"
        os.makedirs(RESULT_DIR, exist_ok=True)

        data = pd.read_excel(DATA_PATH)
        data = ensure_row_id(data, "data")
        require_columns(data, FEAT_COLS_12D + OBJ_COLS + ["row_id"], "data")

        mins = data[FEAT_COLS_12D].min(axis=0).values.astype(float)
        maxs = data[FEAT_COLS_12D].max(axis=0).values.astype(float)
        bounds = torch.tensor([mins, maxs], **tkwargs)

        initial_data = pd.read_excel(INITIAL_PATH)
        initial_data = ensure_row_id(initial_data, "initial_data")
        require_columns(initial_data, FEAT_COLS_12D + ["row_id"], "initial_data")

        if not set(OBJ_COLS).issubset(initial_data.columns):
            if "row_id" not in initial_data.columns or initial_data["row_id"].nunique() != len(initial_data):
                initial_data = map_initial_row_ids_by_12d(data, initial_data, FEAT_COLS_12D)

            initial_data = initial_data.merge(
                data[["row_id"] + OBJ_COLS],
                on="row_id",
                how="left",
                validate="one_to_one"
            )
            if initial_data[OBJ_COLS].isna().any().any():
                raise ValueError("initial_data missing objective values after mapping by row_id.")

        p_truth = pd.DataFrame({"Strain": data[OBJ_COLS[0]], "Stress": data[OBJ_COLS[1]]})
        mask_truth = paretoset(p_truth, sense=["max", "max"])
        pareto_truth = p_truth[mask_truth].values
        pareto_truth = np.array(sorted(pareto_truth, key=lambda x: x[0]))

        HV_hist = []

        for it in range(ITER_NUM):
            if it == 0:
                train_data = initial_data.copy()
            else:
                train_data = pd.read_csv(f"{RESULT_DIR}/train_data_{it}_iter.csv")
                train_data = ensure_row_id(train_data, "train_data")
                require_columns(train_data, FEAT_COLS_12D + OBJ_COLS + ["row_id"], "train_data")

            train_row_ids = set(train_data["row_id"].astype(int).tolist())
            factor = data[~data["row_id"].isin(train_row_ids)].copy().reset_index(drop=True)
            factor_tensor = torch.tensor(factor[FEAT_COLS_12D].values, **tkwargs)

            all_df = pd.DataFrame({"strain": train_data[OBJ_COLS[0]], "stress": train_data[OBJ_COLS[1]]})
            mask_all = paretoset(all_df, sense=["max", "max"])
            pareto_all = all_df[mask_all].values
            pareto_all = np.array(sorted(pareto_all, key=lambda x: x[0]))

            HV_hist.append(get_hypervolume_step(pareto_all))
            np.save(f"{RESULT_DIR}/BAL.npy", np.array(HV_hist))

            train_x = torch.tensor(train_data[FEAT_COLS_12D].values, **tkwargs)
            train_obj = torch.tensor(train_data[OBJ_COLS].values, **tkwargs)

            mll, model = initialize_model(train_x, train_obj, bounds)
            fit_gpytorch_mll(mll)

            model.train()

            ref_point = train_obj.mean(dim=0) + train_obj.std(dim=0) * torch.tensor([-0.5, -0.5], **tkwargs)
            q_sampler = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]))
            candidates_norm, chosen_local_ids = optimize_qnehvi_discrete_greedy(
                model=model,
                bounds=bounds,
                train_x=train_x,
                train_obj=train_obj,
                sampler=q_sampler,
                ref_point=ref_point,
                factor_tensor=factor_tensor,
            )

            new_x = unnormalize(candidates_norm.detach(), bounds=bounds)

            pred_mean, pred_std = predict_mean_std(model, new_x, bounds)
            ehvi_vals = get_ehvi_values(model, ref_point, train_x, train_obj, candidates_norm, bounds)

            new_df = pd.DataFrame(new_x.detach().cpu().numpy(), columns=FEAT_COLS_12D)
            new_df["Strain_pred"] = pred_mean[:, 0]
            new_df["Stress_pred"] = pred_mean[:, 1]
            new_df["Strain_std"] = pred_std[:, 0]
            new_df["Stress_std"] = pred_std[:, 1]
            new_df["ehvi"] = ehvi_vals
            new_df.to_csv(f"{RESULT_DIR}/selected_candidates_{it+1}_iter.csv", index=False)
            
            selected_true = factor.iloc[chosen_local_ids].copy()
            train_data_updated = pd.concat([train_data, selected_true], ignore_index=True)
            train_data_updated.to_csv(f"{RESULT_DIR}/train_data_{it+1}_iter.csv", index=False)


        final_train = pd.read_csv(f"{RESULT_DIR}/train_data_{ITER_NUM}_iter.csv")
        final_train = ensure_row_id(final_train, "final_train")
        require_columns(final_train, FEAT_COLS_12D + OBJ_COLS + ["row_id"], "final_train")

        all_df = pd.DataFrame({"strain": final_train[OBJ_COLS[0]], "stress": final_train[OBJ_COLS[1]]})
        mask_all = paretoset(all_df, sense=["max", "max"])
        pareto_all = all_df[mask_all].values
        pareto_all = np.array(sorted(pareto_all, key=lambda x: x[0]))

        HV_hist.append(get_hypervolume_step(pareto_all))
        np.save(f"{RESULT_DIR}/BAL.npy", np.array(HV_hist))


if __name__ == "__main__":
    main()

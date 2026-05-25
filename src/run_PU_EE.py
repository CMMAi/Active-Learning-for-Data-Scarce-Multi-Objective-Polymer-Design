import pandas as pd
import numpy as np
import sys
import os
os.environ['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'
import torch

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from mpl_toolkits.mplot3d import Axes3D

from paretoset import paretoset

np.random.seed(seed=97)

tkwargs = {
    "dtype": torch.double,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

from botorch.models.gp_regression import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.models.transforms.outcome import Standardize
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.transforms import normalize, unnormalize
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

from botorch.acquisition.multi_objective.monte_carlo import (
    qNoisyExpectedHypervolumeImprovement,
)

from botorch.acquisition.multi_objective.logei import (
    qLogNoisyExpectedHypervolumeImprovement,
)

from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.optim.optimize import optimize_acqf, optimize_acqf_list
from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization
from botorch.utils.sampling import sample_simplex

import time
import warnings

from botorch import fit_gpytorch_mll
from botorch.exceptions import BadInitialCandidatesWarning
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated

def get_hypervolume(pareto_set):
    volume = 0
    for i in range(len(pareto_set)):
        if i == 0:
            volume += pareto_set[i][0] * pareto_set[i][1]
        else:
            volume += (pareto_set[i][0] - pareto_set[i-1][0]) * pareto_set[i][1]
    return volume

def initialize_model(train_x, train_obj, bounds):
    # define models for objective and constraint
    train_x = normalize(train_x, bounds)
    models = []
    for i in range(train_obj.shape[-1]):
        train_y = train_obj[..., i:i+1]
        models.append(
            SingleTaskGP(train_x, train_y, outcome_transform=Standardize(m=1)) 
        )
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    return mll, model


def uncertainty_sample(factor, train_data, sample_num, combined):
    indices = np.argsort(combined)[-sample_num:][::-1]
    selected = factor.iloc[indices].copy()
    new_train_data = pd.concat([train_data, selected], ignore_index=True)
    new_factor = factor.drop(factor.index[indices]).reset_index(drop=True)
    return new_factor, new_train_data, selected

def main():
    iter_num = 5
    al_list = ["maximin", "LHS"]
    sample_num = 4
    for al_value in al_list:
        result_dir = f'./PU_initial_data/EE_{al_value}'
        
        if not os.path.exists(result_dir):
            os.makedirs(result_dir, exist_ok=True)

        data = pd.read_excel("./PU_data/dataset_12D.xlsx")
        initial_data = pd.read_excel(f"./PU_initial_data/{al_value}.xlsx")

        factor_cols = ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'I1', 'I2', 'I3', 'I4', 'M_value', 'K_value']
        obj_cols = ['Strain at Break (%)', 'Stress at Break (MPa)']

        mins = data[factor_cols].min(axis=0).values.astype(float)
        maxs = data[factor_cols].max(axis=0).values.astype(float)
        bounds = torch.tensor([mins, maxs], **tkwargs)

        p = pd.DataFrame({
                    "Strain":data["Strain at Break (%)"],
                    "Stress":data["Stress at Break (MPa)"]})
        mask = paretoset(p, sense = ["max", "max"])
        pareto = p[mask]
        pareto = pareto.values
        pareto = np.array(sorted(pareto, key = lambda x : x[0]))
        
        HV = []
        for i in range(iter_num):
            if i == 0:
                train_data = initial_data
            else:
                train_data = pd.read_csv(f"{result_dir}/train_data_{i}_iter.csv")

            train_x = np.array(train_data[factor_cols])
            train_x = torch.tensor(train_x, **tkwargs)
            train_obj = torch.tensor(np.array(train_data[obj_cols]), **tkwargs)

            mll_qnehvi, model_qnehvi = initialize_model(train_x, train_obj, bounds)
            fit_gpytorch_mll(mll_qnehvi)

            factor = data
            existing = train_data[factor_cols]
            factor = factor[~factor[factor_cols].apply(tuple, axis=1).isin(existing.apply(tuple, axis=1))]
            ### Prediction on Candidate Data ###
            print("\n--- Starting Prediction on Candidate Data ---")

            model_qnehvi.eval()

            factor_x = torch.tensor(np.array(factor[factor_cols]), **tkwargs)
            factor_x_normalized = normalize(factor_x, bounds)
            with torch.no_grad():
                posterior_factor = model_qnehvi.posterior(factor_x_normalized)
            mean_pred = posterior_factor.mean
            variance_pred = posterior_factor.variance 
            std_pred = torch.sqrt(variance_pred)
            mean_pred_np = mean_pred.detach().cpu().numpy()
            std_pred_np = std_pred.detach().cpu().numpy()
            mean_strain = mean_pred_np[:, 0]
            mean_stress = mean_pred_np[:, 1]
            std_strain = std_pred_np[:, 0]
            std_stress = std_pred_np[:, 1]
            u = (std_strain - std_strain.min()) / (std_strain.max() - std_strain.min())
            s = (std_stress - std_stress.min()) / (std_stress.max() - std_stress.min())
            combined = u + s

            all = pd.DataFrame({
                        "strain": train_data["Strain at Break (%)"],
                        "stress": train_data["Stress at Break (MPa)"]})
            all_mask = paretoset(all, sense = ["max", "max"])
            pareto_all = all[all_mask]
            pareto_all = pareto_all.values
            pareto_all = np.array(sorted(pareto_all, key = lambda x : x[0]))

            HV = list(HV)
            HV.append(get_hypervolume(pareto_all))
            HV = np.array(HV)
            np.save(f"./{result_dir}/BAL.npy", HV)

            pre = pd.DataFrame({
                            "MO":mean_strain.reshape(1,-1)[0],
                            "EL":mean_stress.reshape(1,-1)[0]})
            pre_mask = paretoset(pre, sense = ["max", "max"])
            pareto_pre = pre[pre_mask]
            pareto_pre = pareto_pre.values
            pareto_pre = np.array(sorted(pareto_pre, key = lambda x : x[0]))

            if i < 3:
                factor, train_data, selected = uncertainty_sample(factor, train_data, sample_num, combined)
            else:
                indices = []
                count = 0
                for j in range(len(pre_mask)):
                    if pre_mask[j] == True and count < 4:
                        indices.append(j)
                        count += 1
                train_data = train_data.reset_index(drop=True)
                factor = factor.reset_index(drop=True)
                train_data = pd.concat([train_data, factor.iloc[indices].reset_index(drop=True)], ignore_index=True)
                factor = factor.drop(indices)
                train_data = train_data.reset_index(drop=True)
                factor = factor.reset_index(drop=True)
            train_data.to_csv(f'{result_dir}/train_data_{i+1}_iter.csv', index=False)

        HV = list(HV)
        HV.append(get_hypervolume(pareto_all))
        HV = np.array(HV)
        np.save(f"./{result_dir}/BAL.npy", HV)
    
if __name__ == "__main__":
    main()
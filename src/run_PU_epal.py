import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.fixes")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.gaussian_process.kernels")
from pyepal import PALSklearn
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from paretoset import paretoset
import os


def measure(index, data): 
    return data.iloc[index]

def make_matern_gpr(n_features, nu=2.5, random_state=None):
    ard_ls = np.ones(n_features)
    k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=ard_ls, length_scale_bounds=(1e-2, 1e4), nu=nu
    ) + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-8, 1e-1))
    return GaussianProcessRegressor(
        kernel=k, normalize_y=True, n_restarts_optimizer=5, random_state=random_state
    )

def get_hypervolume(pareto_set):
    volume = 0
    for i in range(len(pareto_set)):
        if i == 0:
            volume += pareto_set[i][0] * pareto_set[i][1]
        else:
            volume += (pareto_set[i][0] - pareto_set[i-1][0]) * pareto_set[i][1]
    return volume

def main():
    pool_method = "fro"
    use_coef_var = True
    al_list = ["maximin", "LHS"]
    for al_value in al_list:
        result_dir = f'./PU_initial_data/epal_{al_value}'
        if not os.path.exists(result_dir):
            os.makedirs(result_dir, exist_ok=True)
        INITIAL_PATH = f"./PU_initial_data/{al_value}.xlsx"
        current_data = pd.read_excel(INITIAL_PATH)

        
        ### Data Loading and Preprocessing ###
        data = pd.read_excel("./PU_data/dataset_12D.xlsx")

        p = pd.DataFrame({
                    "Strain":data["Strain at Break (%)"],
                    "Stress":data["Stress at Break (MPa)"]})
        mask = paretoset(p, sense = ["max", "max"])
        pareto = p[mask]
        pareto = pareto.values
        pareto = np.array(sorted(pareto, key = lambda x : x[0]))
        y_cols = ["Strain at Break (%)", "Stress at Break (MPa)"]
        ye_cols = ["Strain at Break Error", "Stress at Break Error"]
        X = data.drop(columns=y_cols)
        X = X.drop(columns=ye_cols)
        X = X.astype(float).to_numpy()
        Y = data[y_cols]
        Y = Y.astype(float).to_numpy()

        key_cols = ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'I1', 'I2', 'I3', 'I4', 'M_value', 'K_value']
        train_idx = (
            data.reset_index()
                .merge(current_data[key_cols].drop_duplicates(), on=key_cols, how="inner")["index"]
                .to_numpy()
        )
        print(train_idx)
        all = pd.DataFrame({
                    "strain": current_data["Strain at Break (%)"],
                    "stress": current_data["Stress at Break (MPa)"]})
        all_mask = paretoset(all, sense = ["max", "max"])
        pareto_all = all[all_mask]
        pareto_all = pareto_all.values
        pareto_all = np.array(sorted(pareto_all, key = lambda x : x[0]))

        HV = []
        HV.append(get_hypervolume(pareto_all))
        HV = np.array(HV)
        np.save(f"./{result_dir}/BAL.npy", HV)

        gpr_objective_0 = make_matern_gpr(X.shape[1], nu=1.5, random_state=456)
        gpr_objective_1 = make_matern_gpr(X.shape[1], nu=1.5, random_state=789)
        palbotorch = PALSklearn(X, [gpr_objective_0, gpr_objective_1], 2)
        sampled_indices = np.array(train_idx)
        measurements = Y[train_idx] 
        palbotorch.update_train_set(sampled_indices, measurements)
        count = 0
        while sum(palbotorch.unclassified) > 0: 
            new_index = palbotorch.run_one_step(batch_size=4, pooling_method=pool_method, use_coef_var=use_coef_var)
            print(palbotorch)
            count += 1
            if new_index is not None:
                print("==================")
                palbotorch.update_train_set(new_index, Y[new_index])
                current_data = pd.concat([current_data, data.iloc[new_index]], ignore_index=True)
                current_data.to_csv(f"./{result_dir}/train_data_{count}_iter.csv", index=False)
                all = pd.DataFrame({
                    "strain": current_data["Strain at Break (%)"],
                    "stress": current_data["Stress at Break (MPa)"]})
                all_mask = paretoset(all, sense = ["max", "max"])
                pareto_all = all[all_mask]
                pareto_all = pareto_all.values
                pareto_all = np.array(sorted(pareto_all, key = lambda x : x[0]))
                HV = list(HV)
                HV.append(get_hypervolume(pareto_all))
                HV = np.array(HV)
                np.save(f"./{result_dir}/BAL.npy", HV)

            else:
                print("no sample")
                break

            if count >4:
                break
        
        current_data.to_csv(f"./{result_dir}/epal_sampled_data.csv", index=False)


if __name__ == "__main__":
    main()
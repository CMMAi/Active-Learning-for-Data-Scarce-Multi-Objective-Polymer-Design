import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from paretoset import paretoset

sample_num = 12

df = pd.read_excel("./data/design_space.xlsx")

X = df[["acid_1", "acid_2", "acid_3", "acid_4"]].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

def maximin_sampling(X, k):
    idx = np.random.randint(0, len(X))
    selected = [idx]

    for _ in range(1, k):
        dist_to_selected = np.min(
            np.linalg.norm(X[:, None, :] - X[selected][None, :, :], axis=2),
            axis=1
        )
        next_idx = np.argmax(dist_to_selected)
        selected.append(next_idx)

    return selected

selected_indices = maximin_sampling(X_scaled, sample_num)
sample_df = df.iloc[selected_indices].reset_index(drop=True)

print("Selected index", selected_indices)
print(sample_df)
sample_df.to_excel("./data/initial_candidate.xlsx", index=False)